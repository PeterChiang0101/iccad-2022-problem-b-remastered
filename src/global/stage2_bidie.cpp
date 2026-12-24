#include "placer3d/global_placer.hpp"
#include "placer3d/fft2d.hpp"
#include "global/common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <omp.h>
#include <random>
#include <vector>

namespace placer3d {

using namespace global_detail;

CoreRegion computeCoreRegion(const Design& design,
                             Area req_bot_area,
                             Area req_top_area,
                             double core_density) {
    CoreRegion cr;
    cr.lx = design.die_lx;
    cr.ux = design.die_ux;
    cr.ly = design.die_ly;
    cr.uy = design.die_uy;
    cr.row_lo[0] = 0; cr.row_hi[0] = design.rows[0].repeat_cnt;
    cr.row_lo[1] = 0; cr.row_hi[1] = design.rows[1].repeat_cnt;

    if (core_density <= 0.0 || design.numInsts() <= 32) {
        cr.active = false;
        return cr;
    }

    const double dens = std::clamp(core_density, 0.70, 0.98);
    const double need_bot = static_cast<double>(req_bot_area) / dens;
    const double need_top = static_cast<double>(req_top_area) / dens;
    const double need_max = std::max(need_bot, need_top);

    const Coord max_w = std::min(design.rows[0].row_length, design.rows[1].row_length);
    const Coord max_h = std::min(design.rows[0].repeat_cnt * design.rows[0].row_height,
                                 design.rows[1].repeat_cnt * design.rows[1].row_height);
    const double full_usable_area = static_cast<double>(max_w) * static_cast<double>(max_h);

    if (need_max >= 0.97 * full_usable_area) {
        cr.active = false;
        return cr;
    }

    Coord max_cell_w = 1;
    for (int32_t i = 0; i < design.numInsts(); ++i) {
        max_cell_w = std::max({max_cell_w, design.cellW(i, Die::Bottom), design.cellW(i, Die::Top)});
    }

    const double side = std::sqrt(need_max);
    const double hc_f = std::min<double>(max_h, std::max(side, need_max / std::max<double>(1.0, max_w)));
    double wc_f = std::min<double>(max_w, std::max(side, need_max / std::max<double>(1.0, hc_f)));
    wc_f = std::max<double>(wc_f, std::min<double>(max_w, 4.0 * max_cell_w));

    Coord c_wc = std::min<Coord>(max_w, static_cast<Coord>(std::ceil(wc_f)));

    for (int k = 0; k < 2; ++k) {
        const double need_k = (k == 1) ? need_top : need_bot;
        const int32_t R = design.rows[k].repeat_cnt;
        const Coord rh  = design.rows[k].row_height;
        int32_t min_rows = static_cast<int32_t>(std::ceil(need_k / (static_cast<double>(c_wc) * rh)));
        if (min_rows > R) {
            min_rows = R;
            c_wc = std::min<Coord>(max_w, static_cast<Coord>(std::ceil(need_k / (static_cast<double>(R) * rh))));
        }
        min_rows = std::clamp(min_rows, 1, R);
        const int32_t r_mid = R / 2;
        int32_t r0 = std::max(0, r_mid - min_rows / 2);
        int32_t r1 = std::min(R, r0 + min_rows);
        r0 = std::max(0, r1 - min_rows);
        cr.row_lo[k] = r0;
        cr.row_hi[k] = r1;
    }

    for (int k = 0; k < 2; ++k) {
        const double raw_k = static_cast<double>((k == 1) ? req_top_area : req_bot_area);
        const Coord rh = design.rows[k].row_height;
        const int32_t R = design.rows[k].repeat_cnt;
        Coord max_wk = 1;
        for (int32_t i = 0; i < design.numInsts(); ++i) {
            max_wk = std::max(max_wk, design.cellW(i, (k == 1) ? Die::Top : Die::Bottom));
        }
        int32_t num_r = cr.row_hi[k] - cr.row_lo[k];
        const double avg_row_used_w = raw_k / (std::max(1, num_r) * static_cast<double>(rh));
        const Coord min_safe_w = static_cast<Coord>(std::ceil(avg_row_used_w + 2.0 * max_wk));
        if (c_wc < min_safe_w && c_wc < max_w) {
            c_wc = std::min(max_w, min_safe_w);
        }
        const double target_h = std::max(static_cast<double>(num_r) * rh,
                                         std::min<double>(max_h, ((k == 1) ? need_top : need_bot) / std::max<double>(1.0, c_wc)));
        int32_t min_rows = std::clamp(static_cast<int32_t>(std::ceil(target_h / rh)), 1, R);
        const int32_t r_mid = R / 2;
        int32_t r0 = std::max(0, r_mid - min_rows / 2);
        int32_t r1 = std::min(R, r0 + min_rows);
        r0 = std::max(0, r1 - min_rows);
        cr.row_lo[k] = r0;
        cr.row_hi[k] = r1;
    }
    const Coord sx = std::max(design.rows[0].start_x, design.rows[1].start_x);
    cr.lx = sx + (max_w - c_wc) / 2;
    cr.ux = cr.lx + c_wc;
    cr.ly = std::min(design.rows[0].start_y + cr.row_lo[0] * design.rows[0].row_height,
                     design.rows[1].start_y + cr.row_lo[1] * design.rows[1].row_height);
    cr.uy = std::max(design.rows[0].start_y + cr.row_hi[0] * design.rows[0].row_height,
                     design.rows[1].start_y + cr.row_hi[1] * design.rows[1].row_height);
    cr.active = true;
    return cr;
}

void runStage2BiDie(const Design& design,
                    const std::vector<Die>& inst_die,
                    GlobalPlacementState& state,
                    const GlobalPlacerParams& params) {
    const int32_t N = design.numInsts();
    const int32_t M = design.numNets();
    const int32_t P = design.numPins();

    Area raw_area_top = 0, raw_area_bot = 0;
    for (int32_t i = 0; i < N; ++i) {
        if (inst_die[i] == Die::Top) raw_area_top += design.cellArea(i, Die::Top);
        else raw_area_bot += design.cellArea(i, Die::Bottom);
    }
    const CoreRegion core = computeCoreRegion(design, raw_area_bot, raw_area_top, params.core_density);
    state.core = core;

    const Coord origin_x = core.lx;
    const Coord origin_y = core.ly;
    const Coord core_w   = core.ux - core.lx;
    const Coord core_h   = core.uy - core.ly;

    const double S = 1.0 / static_cast<double>(std::max(core_w, core_h));
    const double W = core_w * S;
    const double H = core_h * S;
    const double die_area = W * H;

    if (params.verbose && core.active) {
        std::printf("  [CoreBox] [%d,%d]x[%d,%d] (%dx%d vs die %dx%d, area=%.1f%%)\n",
                    core.lx, core.ux, core.ly, core.uy, core_w, core_h,
                    design.dieW(), design.dieH(),
                    100.0 * (static_cast<double>(core_w) * core_h) / static_cast<double>(design.dieArea()));
    }

    const int nx = chooseBinDim(N, params.bin_dim_override);
    const int ny = nx;
    const size_t n_bins = static_cast<size_t>(nx) * ny;
    const double bw = W / nx;
    const double bh = H / ny;
    const double inv_bw = 1.0 / bw;
    const double inv_bh = 1.0 / bh;
    const double inv_bin_area = inv_bw * inv_bh;

    const double min_stretch_w = std::sqrt(2.0) * bw;
    const double min_stretch_h = std::sqrt(2.0) * bh;

    std::vector<int32_t> net_to_cross(M, -1);
    std::vector<int32_t> cross_nets;
    cross_nets.reserve(M / 2);
    for (int32_t n = 0; n < M; ++n) {
        bool ht = false, hb = false;
        for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
            if (inst_die[design.net_pins[p].inst_id] == Die::Top) ht = true;
            else hb = true;
            if (ht && hb) break;
        }
        if (ht && hb) {
            net_to_cross[n] = static_cast<int32_t>(cross_nets.size());
            cross_nets.push_back(n);
        }
    }
    const int32_t C = static_cast<int32_t>(cross_nets.size());

    std::vector<double> cw(N), ch(N), ca(N), chw(N), chh(N), csc(N);
    double real_area_top = 0.0, real_area_bot = 0.0;
    double avg_wt = 0.0, avg_ht = 0.0, avg_wb = 0.0, avg_hb = 0.0;
    int32_t cnt_top = 0, cnt_bot = 0;

    for (int32_t i = 0; i < N; ++i) {
        const Die d = inst_die[i];
        cw[i] = design.cellW(i, d) * S;
        ch[i] = design.cellH(i, d) * S;
        ca[i] = cw[i] * ch[i];
        const double sw = std::max(cw[i], min_stretch_w);
        const double sh = std::max(ch[i], min_stretch_h);
        chw[i] = 0.5 * sw;
        chh[i] = 0.5 * sh;
        csc[i] = ca[i] / (sw * sh);
        if (d == Die::Top) {
            real_area_top += ca[i];
            avg_wt += cw[i]; avg_ht += ch[i];
            ++cnt_top;
        } else {
            real_area_bot += ca[i];
            avg_wb += cw[i]; avg_hb += ch[i];
            ++cnt_bot;
        }
    }
    avg_wt /= std::max(1, cnt_top);
    avg_ht /= std::max(1, cnt_top);
    avg_wb /= std::max(1, cnt_bot);
    avg_hb /= std::max(1, cnt_bot);

    std::vector<double> pin_off_x(P), pin_off_y(P);
    for (int32_t p = 0; p < P; ++p) {
        const auto& np = design.net_pins[p];
        const Die d = inst_die[np.inst_id];
        const auto off = design.pinOffset(np.inst_id, np.pin_id, d);
        pin_off_x[p] = (off.dx - 0.5 * design.cellW(np.inst_id, d)) * S;
        pin_off_y[p] = (off.dy - 0.5 * design.cellH(np.inst_id, d)) * S;
    }

    const double t_pitch_x = design.termPitchX() * S;
    const double t_pitch_y = design.termPitchY() * S;
    const double t_area = t_pitch_x * t_pitch_y;
    const double t_sw = std::max(t_pitch_x, min_stretch_w);
    const double t_sh = std::max(t_pitch_y, min_stretch_h);
    const double t_hw = 0.5 * t_sw;
    const double t_hh = 0.5 * t_sh;
    const double t_sc = t_area / (t_sw * t_sh);
    const double t_minx = (design.termMinX() - origin_x) * S;
    const double t_maxx = (design.termMaxX() - origin_x) * S;
    const double t_miny = (design.termMinY() - origin_y) * S;
    const double t_maxy = (design.termMaxY() - origin_y) * S;

    const double target_den = (params.stage2_target_density > 0.0)
        ? params.stage2_target_density
        : params.target_density;
    const int max_fillers = std::max(256, std::min(N, 60000));
    const FillerSpec fspec_top = makeFillers(std::max(0.0, target_den * die_area - real_area_top),
                                             avg_wt, avg_ht, max_fillers);
    const FillerSpec fspec_bot = makeFillers(std::max(0.0, target_den * die_area - real_area_bot),
                                             avg_wb, avg_hb, max_fillers);
    const double real_term_area = C * t_area;
    const bool use_term_field = (C > 0 && params.term_den_scale > 0.0 && t_area > 0.0);
    const FillerSpec fspec_term = use_term_field
        ? makeFillers(std::max(0.0, 0.98 * die_area - real_term_area),
                      t_pitch_x, t_pitch_y, std::min(C + 256, 30000))
        : FillerSpec{};

    const int32_t NT = fspec_top.count;
    const int32_t NB = fspec_bot.count;
    const int32_t NF = fspec_term.count;
    const int32_t off_term  = N;
    const int32_t off_ftop  = N + C;
    const int32_t off_fbot  = off_ftop + NT;
    const int32_t off_fterm = off_fbot + NB;
    const int32_t total_objs = off_fterm + NF;

    auto makeFillerGeom = [&](const FillerSpec& fs, double& hw, double& hh, double& area, double& sc) {
        area = fs.w * fs.h;
        double sw = std::max(fs.w, min_stretch_w);
        double sh = std::max(fs.h, min_stretch_h);
        hw = 0.5 * sw;
        hh = 0.5 * sh;
        sc = (area > 0.0) ? (area / (sw * sh)) : 0.0;
    };
    double ft_hw, ft_hh, ft_a, ft_sc;
    double fb_hw, fb_hh, fb_a, fb_sc;
    double fm_hw, fm_hh, fm_a, fm_sc;
    makeFillerGeom(fspec_top,  ft_hw, ft_hh, ft_a, ft_sc);
    makeFillerGeom(fspec_bot,  fb_hw, fb_hh, fb_a, fb_sc);
    makeFillerGeom(fspec_term, fm_hw, fm_hh, fm_a, fm_sc);

    const bool dp_opt = params.dreamplace_opt;
    const InstToPinMap inst_to_pin = buildInstToPinMap(design);
    std::vector<double> wl_precond = dp_opt
        ? buildHyperedgeWLPrecond(design)
        : std::vector<double>(N, 1.0);
    if (!dp_opt) {
        for (int32_t i = 0; i < N; ++i) {
            wl_precond[i] = std::max(1.0, static_cast<double>(inst_to_pin.start[i + 1] - inst_to_pin.start[i]));
        }
    }
    std::vector<double> term_wl_precond(C, 2.0);
    if (dp_opt) {
        for (int32_t c = 0; c < C; ++c) {
            const int32_t n = cross_nets[c];
            int nt = 0, nb = 0;
            for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
                if (inst_die[design.net_pins[p].inst_id] == Die::Top) ++nt;
                else ++nb;
            }
            term_wl_precond[c] = std::max(0.2, 1.0 / std::max(1, nt) + 1.0 / std::max(1, nb));
        }
    }

    std::mt19937 rng(params.seed + 1337);
    std::uniform_real_distribution<double> u_small(-0.01, 0.01);
    std::vector<double> x(total_objs), y(total_objs);
    if (params.stage2_fresh_start || static_cast<int32_t>(state.x.size()) != N) {
        for (int32_t i = 0; i < N; ++i) {
            x[i] = std::clamp(0.5 * W + u_small(rng) * W, 0.5 * cw[i], W - 0.5 * cw[i]);
            y[i] = std::clamp(0.5 * H + u_small(rng) * H, 0.5 * ch[i], H - 0.5 * ch[i]);
        }
    } else {
        for (int32_t i = 0; i < N; ++i) {
            x[i] = std::clamp((state.x[i] - origin_x) * S, 0.5 * cw[i], W - 0.5 * cw[i]);
            y[i] = std::clamp((state.y[i] - origin_y) * S, 0.5 * ch[i], H - 0.5 * ch[i]);
        }
    }
    for (int32_t c = 0; c < C; ++c) {
        const int32_t n = cross_nets[c];
        double sx = 0.0, sy = 0.0;
        int cnt = 0;
        for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
            const int32_t inst = design.net_pins[p].inst_id;
            sx += x[inst] + pin_off_x[p];
            sy += y[inst] + pin_off_y[p];
            ++cnt;
        }
        x[off_term + c] = std::clamp(sx / std::max(1, cnt), t_minx, t_maxx);
        y[off_term + c] = std::clamp(sy / std::max(1, cnt), t_miny, t_maxy);
    }
    for (int32_t k = 0; k < NT; ++k) {
        samplePerimeterRing(rng, W, H, fspec_top.w, fspec_top.h,
                            real_area_top / std::max(1e-12, die_area),
                            x[off_ftop + k], y[off_ftop + k]);
    }
    for (int32_t k = 0; k < NB; ++k) {
        samplePerimeterRing(rng, W, H, fspec_bot.w, fspec_bot.h,
                            real_area_bot / std::max(1e-12, die_area),
                            x[off_fbot + k], y[off_fbot + k]);
    }
    for (int32_t k = 0; k < NF; ++k) {
        samplePerimeterRing(rng, W, H, fspec_term.w, fspec_term.h,
                            real_term_area / std::max(1e-12, die_area),
                            x[off_fterm + k], y[off_fterm + k]);
    }

    auto clampAll = [&](std::vector<double>& cx, std::vector<double>& cy) {
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            cx[i] = std::clamp(cx[i], 0.5 * cw[i], W - 0.5 * cw[i]);
            cy[i] = std::clamp(cy[i], 0.5 * ch[i], H - 0.5 * ch[i]);
        }
#pragma omp parallel for schedule(static) if (C > 2000)
        for (int32_t c = 0; c < C; ++c) {
            cx[off_term + c] = std::clamp(cx[off_term + c], t_minx, t_maxx);
            cy[off_term + c] = std::clamp(cy[off_term + c], t_miny, t_maxy);
        }
        for (int32_t k = 0; k < NT; ++k) {
            cx[off_ftop + k] = std::clamp(cx[off_ftop + k], 0.5 * fspec_top.w, W - 0.5 * fspec_top.w);
            cy[off_ftop + k] = std::clamp(cy[off_ftop + k], 0.5 * fspec_top.h, H - 0.5 * fspec_top.h);
        }
        for (int32_t k = 0; k < NB; ++k) {
            cx[off_fbot + k] = std::clamp(cx[off_fbot + k], 0.5 * fspec_bot.w, W - 0.5 * fspec_bot.w);
            cy[off_fbot + k] = std::clamp(cy[off_fbot + k], 0.5 * fspec_bot.h, H - 0.5 * fspec_bot.h);
        }
        for (int32_t k = 0; k < NF; ++k) {
            cx[off_fterm + k] = std::clamp(cx[off_fterm + k], 0.5 * fspec_term.w, W - 0.5 * fspec_term.w);
            cy[off_fterm + k] = std::clamp(cy[off_fterm + k], 0.5 * fspec_term.h, H - 0.5 * fspec_term.h);
        }
    };

    ElectrostaticField2D field_top(nx, ny, W, H);
    ElectrostaticField2D field_bot(nx, ny, W, H);
    ElectrostaticField2D field_term(nx, ny, W, H);

    std::vector<double> rho_top(n_bins), rho_bot(n_bins), rho_term(n_bins);
    std::vector<double> ex_top(n_bins), ey_top(n_bins);
    std::vector<double> ex_bot(n_bins), ey_bot(n_bins);
    std::vector<double> ex_term(n_bins), ey_term(n_bins);

    const int n_threads = std::max(1, omp_get_max_threads());
    std::vector<std::vector<double>> rho_top_tls(n_threads, std::vector<double>(n_bins, 0.0));
    std::vector<std::vector<double>> rho_bot_tls(n_threads, std::vector<double>(n_bins, 0.0));
    std::vector<std::vector<double>> rho_term_tls(use_term_field ? n_threads : 1,
                                                  std::vector<double>(use_term_field ? n_bins : 1, 0.0));

    std::vector<double> pin_gx(P, 0.0), pin_gy(P, 0.0);
    std::vector<double> wl_gx(N + C, 0.0), wl_gy(N + C, 0.0);
    std::vector<double> den_gx(total_objs, 0.0), den_gy(total_objs, 0.0);

    double cur_hpwl = 0.0, cur_ovf_top = 1.0, cur_ovf_bot = 1.0, cur_ovf_term = 0.0;
    double lam_top = 0.0, lam_bot = 0.0, lam_term = 0.0;
    const double gamma_min_s2 = 0.36 * params.gamma_scale * bw;
    const double gamma_max_s2 = std::max(3.8 * params.gamma_scale * bw, 0.018 * params.gamma_scale);
    double gamma = dp_opt ? computeGammaDreamPlace(1.0, bw, params.gamma_scale) : gamma_max_s2;

    auto evalGrad = [&](const std::vector<double>& cx,
                        const std::vector<double>& cy,
                        bool init_lam,
                        std::vector<double>& out_gx,
                        std::vector<double>& out_gy) {
        const double inv_g = 1.0 / gamma;
        double hpwl_sum = 0.0;

#pragma omp parallel for reduction(+ : hpwl_sum) schedule(dynamic, 128) if (M > 1000)
        for (int32_t n = 0; n < M; ++n) {
            const int32_t p0 = design.net_pin_start[n];
            const int32_t p1 = design.net_pin_start[n + 1];
            const int deg = p1 - p0;
            if (deg <= 1) continue;

            const int32_t cid = net_to_cross[n];
            if (cid < 0) {
                double xs_s[64], ys_s[64], gxs_s[64], gys_s[64];
                double *xs = xs_s, *ys = ys_s, *gxs = gxs_s, *gys = gys_s;
                if (deg > 64) {
                    thread_local std::vector<double> heap;
                    if (static_cast<int>(heap.size()) < deg * 4) heap.resize(static_cast<size_t>(deg) * 4);
                    xs = heap.data(); ys = xs + deg; gxs = ys + deg; gys = gxs + deg;
                }
                for (int k = 0; k < deg; ++k) {
                    const int32_t p = p0 + k;
                    const int32_t inst = design.net_pins[p].inst_id;
                    xs[k] = cx[inst] + pin_off_x[p];
                    ys[k] = cy[inst] + pin_off_y[p];
                }
                hpwl_sum += computeWA1D(xs, gxs, deg, inv_g);
                hpwl_sum += computeWA1D(ys, gys, deg, inv_g);
                for (int k = 0; k < deg; ++k) {
                    pin_gx[p0 + k] = gxs[k];
                    pin_gy[p0 + k] = gys[k];
                }
            } else {
                const int cap = deg + 1;
                double tx_s[65], ty_s[65], gtx_s[65], gty_s[65];
                double bx_s[65], by_s[65], gbx_s[65], gby_s[65];
                int32_t tp_s[65], bp_s[65];
                double *tx = tx_s, *ty = ty_s, *gtx = gtx_s, *gty = gty_s;
                double *bx = bx_s, *by = by_s, *gbx = gbx_s, *gby = gby_s;
                int32_t *tp = tp_s, *bp = bp_s;
                if (cap > 65) {
                    thread_local std::vector<double> heap_d;
                    thread_local std::vector<int32_t> heap_i;
                    if (static_cast<int>(heap_d.size()) < cap * 8) heap_d.resize(static_cast<size_t>(cap) * 8);
                    if (static_cast<int>(heap_i.size()) < cap * 2) heap_i.resize(static_cast<size_t>(cap) * 2);
                    tx  = heap_d.data();
                    ty  = tx  + cap; gtx = ty  + cap; gty = gtx + cap;
                    bx  = gty + cap; by  = bx  + cap; gbx = by  + cap; gby = gbx + cap;
                    tp  = heap_i.data();
                    bp  = tp + cap;
                }
                int nt = 0, nb = 0;
                for (int k = 0; k < deg; ++k) {
                    const int32_t p = p0 + k;
                    const int32_t inst = design.net_pins[p].inst_id;
                    const double px = cx[inst] + pin_off_x[p];
                    const double py = cy[inst] + pin_off_y[p];
                    if (inst_die[inst] == Die::Top) {
                        tx[nt] = px; ty[nt] = py; tp[nt] = p; ++nt;
                    } else {
                        bx[nb] = px; by[nb] = py; bp[nb] = p; ++nb;
                    }
                }
                const double term_x = cx[off_term + cid];
                const double term_y = cy[off_term + cid];
                tx[nt] = term_x; ty[nt] = term_y; ++nt;
                bx[nb] = term_x; by[nb] = term_y; ++nb;

                hpwl_sum += computeWA1D(tx, gtx, nt, inv_g);
                hpwl_sum += computeWA1D(ty, gty, nt, inv_g);
                hpwl_sum += computeWA1D(bx, gbx, nb, inv_g);
                hpwl_sum += computeWA1D(by, gby, nb, inv_g);

                for (int k = 0; k < nt - 1; ++k) {
                    pin_gx[tp[k]] = gtx[k];
                    pin_gy[tp[k]] = gty[k];
                }
                for (int k = 0; k < nb - 1; ++k) {
                    pin_gx[bp[k]] = gbx[k];
                    pin_gy[bp[k]] = gby[k];
                }
                wl_gx[off_term + cid] = gtx[nt - 1] + gbx[nb - 1];
                wl_gy[off_term + cid] = gty[nt - 1] + gby[nb - 1];
            }
        }
        cur_hpwl = hpwl_sum / S;

#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            double sx = 0.0, sy = 0.0;
            for (int32_t idx = inst_to_pin.start[i]; idx < inst_to_pin.start[i + 1]; ++idx) {
                const int32_t p = inst_to_pin.pin_indices[idx];
                sx += pin_gx[p];
                sy += pin_gy[p];
            }
            wl_gx[i] = sx;
            wl_gy[i] = sy;
        }

#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            auto& rt = rho_top_tls[tid];
            auto& rb = rho_bot_tls[tid];
            std::fill(rt.begin(), rt.end(), 0.0);
            std::fill(rb.begin(), rb.end(), 0.0);
            if (use_term_field) {
                auto& rm = rho_term_tls[tid];
                std::fill(rm.begin(), rm.end(), 0.0);
            }

#pragma omp for schedule(static)
            for (int32_t i = 0; i < N; ++i) {
                double* dst = (inst_die[i] == Die::Top) ? rt.data() : rb.data();
                addBoxToDensity(cx[i], cy[i], chw[i], chh[i], csc[i] * inv_bin_area,
                                nx, ny, inv_bw, inv_bh, bw, bh, dst);
            }
            if (use_term_field) {
                auto& rm = rho_term_tls[tid];
#pragma omp for schedule(static)
                for (int32_t c = 0; c < C; ++c) {
                    addBoxToDensity(cx[off_term + c], cy[off_term + c], t_hw, t_hh,
                                    t_sc * inv_bin_area, nx, ny, inv_bw, inv_bh, bw, bh, rm.data());
                }
            }
        }

        double ovf_t = 0.0, ovf_b = 0.0, ovf_m = 0.0;
        const double bin_area = bw * bh;
#pragma omp parallel for reduction(+ : ovf_t, ovf_b, ovf_m) schedule(static)
        for (size_t b = 0; b < n_bins; ++b) {
            double st = 0.0, sb = 0.0, sm = 0.0;
            for (int t = 0; t < n_threads; ++t) {
                st += rho_top_tls[t][b];
                sb += rho_bot_tls[t][b];
                if (use_term_field) sm += rho_term_tls[t][b];
            }
            rho_top[b] = st;
            rho_bot[b] = sb;
            if (st > target_den) ovf_t += (st - target_den) * bin_area;
            if (sb > target_den) ovf_b += (sb - target_den) * bin_area;
            if (use_term_field) {
                rho_term[b] = sm;
                if (sm > 1.0) ovf_m += (sm - 1.0) * bin_area;
            }
        }
        cur_ovf_top  = ovf_t / std::max(1e-12, real_area_top);
        cur_ovf_bot  = ovf_b / std::max(1e-12, real_area_bot);
        cur_ovf_term = use_term_field ? (ovf_m / std::max(1e-12, real_term_area)) : 0.0;

        if (NT > 0 || NB > 0 || NF > 0) {
#pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                auto& rt = rho_top_tls[tid];
                auto& rb = rho_bot_tls[tid];
                std::fill(rt.begin(), rt.end(), 0.0);
                std::fill(rb.begin(), rb.end(), 0.0);
                if (use_term_field) {
                    auto& rm = rho_term_tls[tid];
                    std::fill(rm.begin(), rm.end(), 0.0);
                }
#pragma omp for schedule(static)
                for (int32_t k = 0; k < NT; ++k) {
                    addBoxToDensity(cx[off_ftop + k], cy[off_ftop + k], ft_hw, ft_hh,
                                    ft_sc * inv_bin_area, nx, ny, inv_bw, inv_bh, bw, bh, rt.data());
                }
#pragma omp for schedule(static)
                for (int32_t k = 0; k < NB; ++k) {
                    addBoxToDensity(cx[off_fbot + k], cy[off_fbot + k], fb_hw, fb_hh,
                                    fb_sc * inv_bin_area, nx, ny, inv_bw, inv_bh, bw, bh, rb.data());
                }
                if (use_term_field) {
                    auto& rm = rho_term_tls[tid];
#pragma omp for schedule(static)
                    for (int32_t k = 0; k < NF; ++k) {
                        addBoxToDensity(cx[off_fterm + k], cy[off_fterm + k], fm_hw, fm_hh,
                                        fm_sc * inv_bin_area, nx, ny, inv_bw, inv_bh, bw, bh, rm.data());
                    }
                }
            }
#pragma omp parallel for schedule(static)
            for (size_t b = 0; b < n_bins; ++b) {
                double st = 0.0, sb = 0.0, sm = 0.0;
                for (int t = 0; t < n_threads; ++t) {
                    st += rho_top_tls[t][b];
                    sb += rho_bot_tls[t][b];
                    if (use_term_field) sm += rho_term_tls[t][b];
                }
                rho_top[b] += st;
                rho_bot[b] += sb;
                if (use_term_field) rho_term[b] += sm;
            }
        }

        field_top.solve(rho_top, ex_top, ey_top, nullptr);
        field_bot.solve(rho_bot, ex_bot, ey_bot, nullptr);
        if (use_term_field) {
            field_term.solve(rho_term, ex_term, ey_term, nullptr);
        }

#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const bool is_top = (inst_die[i] == Die::Top);
            double fx = 0.0, fy = 0.0, dummy = 0.0;
            integrateField(cx[i], cy[i], chw[i], chh[i], csc[i],
                           nx, ny, inv_bw, inv_bh, bw, bh,
                           is_top ? ex_top.data() : ex_bot.data(),
                           is_top ? ey_top.data() : ey_bot.data(),
                           nullptr, fx, fy, dummy);
            den_gx[i] = -fx;
            den_gy[i] = -fy;
        }
#pragma omp parallel for schedule(static) if (C > 1000)
        for (int32_t c = 0; c < C; ++c) {
            if (use_term_field) {
                double fx = 0.0, fy = 0.0, dummy = 0.0;
                integrateField(cx[off_term + c], cy[off_term + c], t_hw, t_hh, t_sc,
                               nx, ny, inv_bw, inv_bh, bw, bh,
                               ex_term.data(), ey_term.data(), nullptr, fx, fy, dummy);
                den_gx[off_term + c] = -fx;
                den_gy[off_term + c] = -fy;
            } else {
                den_gx[off_term + c] = 0.0;
                den_gy[off_term + c] = 0.0;
            }
        }
#pragma omp parallel for schedule(static) if (NT > 1000)
        for (int32_t k = 0; k < NT; ++k) {
            double fx = 0.0, fy = 0.0, dummy = 0.0;
            integrateField(cx[off_ftop + k], cy[off_ftop + k], ft_hw, ft_hh, ft_sc,
                           nx, ny, inv_bw, inv_bh, bw, bh,
                           ex_top.data(), ey_top.data(), nullptr, fx, fy, dummy);
            den_gx[off_ftop + k] = -fx;
            den_gy[off_ftop + k] = -fy;
        }
#pragma omp parallel for schedule(static) if (NB > 1000)
        for (int32_t k = 0; k < NB; ++k) {
            double fx = 0.0, fy = 0.0, dummy = 0.0;
            integrateField(cx[off_fbot + k], cy[off_fbot + k], fb_hw, fb_hh, fb_sc,
                           nx, ny, inv_bw, inv_bh, bw, bh,
                           ex_bot.data(), ey_bot.data(), nullptr, fx, fy, dummy);
            den_gx[off_fbot + k] = -fx;
            den_gy[off_fbot + k] = -fy;
        }
        if (use_term_field) {
#pragma omp parallel for schedule(static) if (NF > 1000)
            for (int32_t k = 0; k < NF; ++k) {
                double fx = 0.0, fy = 0.0, dummy = 0.0;
                integrateField(cx[off_fterm + k], cy[off_fterm + k], fm_hw, fm_hh, fm_sc,
                               nx, ny, inv_bw, inv_bh, bw, bh,
                               ex_term.data(), ey_term.data(), nullptr, fx, fy, dummy);
                den_gx[off_fterm + k] = -fx;
                den_gy[off_fterm + k] = -fy;
            }
        }

        if (init_lam) {
            double wt = 0.0, dt = 0.0, wb = 0.0, db = 0.0, wm = 0.0, dm = 0.0;
            for (int32_t i = 0; i < N; ++i) {
                if (inst_die[i] == Die::Top) {
                    wt += std::abs(wl_gx[i]) + std::abs(wl_gy[i]);
                    dt += std::abs(den_gx[i]) + std::abs(den_gy[i]);
                } else {
                    wb += std::abs(wl_gx[i]) + std::abs(wl_gy[i]);
                    db += std::abs(den_gx[i]) + std::abs(den_gy[i]);
                }
            }
            for (int32_t c = 0; c < C; ++c) {
                wm += std::abs(wl_gx[off_term + c]) + std::abs(wl_gy[off_term + c]);
                dm += std::abs(den_gx[off_term + c]) + std::abs(den_gy[off_term + c]);
            }
            const double r0 = params.stage2_fresh_start ? params.init_den_ratio : params.stage2_warm_den;
            lam_top  = r0 * wt / std::max(1e-18, dt);
            lam_bot  = r0 * wb / std::max(1e-18, db);
            lam_term = use_term_field ? (params.term_den_scale * r0 * wm / std::max(1e-18, dm)) : 0.0;
        }

        const double den_pre_scale = dp_opt
            ? (params.den_pre_alpha * std::max(gamma, bw))
            : (params.late_sharpen_gamma
                ? std::max(0.0078, 1.0 * bw)
                : std::max(0.008, 1.5 * gamma));
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const double lam = (inst_die[i] == Die::Top) ? lam_top : lam_bot;
            const double pre = 1.0 / std::max(1.0, wl_precond[i] + lam * ca[i] * den_pre_scale);
            out_gx[i] = (wl_gx[i] + lam * den_gx[i]) * pre;
            out_gy[i] = (wl_gy[i] + lam * den_gy[i]) * pre;
        }
#pragma omp parallel for schedule(static) if (C > 1000)
        for (int32_t c = 0; c < C; ++c) {
            const double tw = term_wl_precond[c];
            const double pre = 1.0 / std::max(dp_opt ? 1.0 : 2.0, tw + lam_term * t_area * den_pre_scale);
            out_gx[off_term + c] = (wl_gx[off_term + c] + lam_term * den_gx[off_term + c]) * pre;
            out_gy[off_term + c] = (wl_gy[off_term + c] + lam_term * den_gy[off_term + c]) * pre;
        }
#pragma omp parallel for schedule(static) if (NT > 1000)
        for (int32_t k = 0; k < NT; ++k) {
            const double pre = 1.0 / std::max(1.0, lam_top * ft_a * den_pre_scale);
            out_gx[off_ftop + k] = (lam_top * den_gx[off_ftop + k]) * pre;
            out_gy[off_ftop + k] = (lam_top * den_gy[off_ftop + k]) * pre;
        }
#pragma omp parallel for schedule(static) if (NB > 1000)
        for (int32_t k = 0; k < NB; ++k) {
            const double pre = 1.0 / std::max(1.0, lam_bot * fb_a * den_pre_scale);
            out_gx[off_fbot + k] = (lam_bot * den_gx[off_fbot + k]) * pre;
            out_gy[off_fbot + k] = (lam_bot * den_gy[off_fbot + k]) * pre;
        }
        if (use_term_field) {
#pragma omp parallel for schedule(static) if (NF > 1000)
            for (int32_t k = 0; k < NF; ++k) {
                const double pre = 1.0 / std::max(1.0, lam_term * fm_a * den_pre_scale);
                out_gx[off_fterm + k] = (lam_term * den_gx[off_fterm + k]) * pre;
                out_gy[off_fterm + k] = (lam_term * den_gy[off_fterm + k]) * pre;
            }
        }
    };

    std::vector<double> vx = x, vy = y;
    std::vector<double> x_prev = x, y_prev = y;
    std::vector<double> gx(total_objs, 0.0), gy(total_objs, 0.0);
    std::vector<double> gx_prev(total_objs, 0.0), gy_prev(total_objs, 0.0);

    evalGrad(vx, vy, true, gx, gy);

    double ak = 1.0;
    double step_size = dp_opt ? 0.002 : 0.003;
    double prev_hpwl = cur_hpwl;
    const double ref_dhpwl = std::max(1.0, (dp_opt ? params.ref_dhpwl_scale : 0.025) *
                                           design.dieW() * std::sqrt(static_cast<double>(M)));

    for (int32_t i = 0; i < total_objs; ++i) {
        x[i] = vx[i] - step_size * gx[i];
        y[i] = vy[i] - step_size * gy[i];
    }
    clampAll(x, y);
    gx_prev = gx; gy_prev = gy;
    x_prev = vx;  y_prev = vy;
    vx = x; vy = y;

    std::vector<double> x_next(total_objs), y_next(total_objs);
    std::vector<double> gx_tmp(dp_opt ? total_objs : 0), gy_tmp(dp_opt ? total_objs : 0);
    const double max_disp = (params.max_disp_cap > 0.0)
        ? params.max_disp_cap
        : (dp_opt ? std::max(0.012, 6.0 * bw) : 0.020);

    // Best low-overflow snapshot & divergence guard (prevents late-stage lam blowup on giant-cell dies)
    std::vector<double> snap_x, snap_y;
    double best_snap_score = std::numeric_limits<double>::infinity();
    double best_snap_hpwl  = std::numeric_limits<double>::infinity();
    double best_snap_ovf   = 1.0;
    double best_ovf_seen   = 1.0;
    int ovf_stall_iters    = 0;

    int iters_done = 0;
    for (int iter = 1; iter <= params.max_iters_stage2; ++iter) {
        iters_done = iter;
        const double ovf = std::max(cur_ovf_top, cur_ovf_bot);
        if (dp_opt) {
            gamma = computeGammaDreamPlace(ovf, bw, params.gamma_scale);
        } else if (params.late_sharpen_gamma) {
            const double coef = std::clamp(20.0 * (ovf - 0.10), -1.0, 1.0);
            gamma = (1.2 * params.gamma_scale * bw) * std::pow(10.0, 0.5 * coef);
        } else {
            const double t_ovf = std::clamp((ovf - 0.04) / 0.86, 0.0, 1.0);
            gamma = gamma_min_s2 * std::pow(gamma_max_s2 / gamma_min_s2, t_ovf);
        }

        if (!dp_opt || iter == 1) {
            evalGrad(vx, vy, false, gx, gy);
        }

        double dv2 = 0.0, dg2 = 0.0;
#pragma omp parallel for reduction(+ : dv2, dg2) schedule(static) if (N + C > 2000)
        for (int32_t i = 0; i < N + C; ++i) {
            const double dx = vx[i] - x_prev[i];
            const double dy = vy[i] - y_prev[i];
            const double dgx = gx[i] - gx_prev[i];
            const double dgy = gy[i] - gy_prev[i];
            dv2 += dx * dx + dy * dy;
            dg2 += dgx * dgx + dgy * dgy;
        }
        if (dv2 > 1e-24 && dg2 > 1e-24) {
            const double lip_step = std::sqrt(dv2 / dg2);
            step_size = std::clamp(std::min(lip_step, 1.35 * step_size), 1e-4, dp_opt ? 0.028 : 0.035);
        }

        const double ak_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * ak * ak));
        const double beta = (ak - 1.0) / ak_next;

        auto takeStep = [&](double alpha_s) {
#pragma omp parallel for schedule(static) if (total_objs > 2000)
            for (int32_t i = 0; i < total_objs; ++i) {
                double dx = -alpha_s * gx[i];
                double dy = -alpha_s * gy[i];
                const double norm = std::hypot(dx, dy);
                if (norm > max_disp) {
                    const double sc = max_disp / norm;
                    dx *= sc;
                    dy *= sc;
                }
                x_next[i] = vx[i] + dx;
                y_next[i] = vy[i] + dy;
            }
            clampAll(x_next, y_next);
        };

        if (dp_opt) {
            // Backtrack only when step severely overshoots (avoids 4x evalGrad overhead on smooth steps)
            double alpha_k = step_size;
            for (int bt = 0; bt < 2; ++bt) {
                takeStep(alpha_k);
                evalGrad(x_next, y_next, false, gx_tmp, gy_tmp);
                double ldv2 = 0.0, ldg2 = 0.0;
#pragma omp parallel for reduction(+ : ldv2, ldg2) schedule(static) if (N + C > 2000)
                for (int32_t i = 0; i < N + C; ++i) {
                    const double dx = x_next[i] - vx[i];
                    const double dy = y_next[i] - vy[i];
                    const double dgx = gx_tmp[i] - gx[i];
                    const double dgy = gy_tmp[i] - gy[i];
                    ldv2 += dx * dx + dy * dy;
                    ldg2 += dgx * dgx + dgy * dgy;
                }
                if (ldv2 > 1e-24 && ldg2 > 1e-24) {
                    const double est_lip = std::sqrt(ldv2 / ldg2);
                    if (est_lip >= 0.80 * alpha_k || alpha_k <= 2e-4) {
                        step_size = std::clamp(std::min(est_lip, 1.35 * alpha_k), 1e-4, 0.028);
                        break;
                    }
                    alpha_k = std::max(1e-4, 0.90 * est_lip);
                    step_size = alpha_k;
                } else {
                    break;
                }
            }
        } else {
            takeStep(step_size);
        }
        ak = ak_next;

        x_prev = vx; y_prev = vy;
        gx_prev = gx; gy_prev = gy;

#pragma omp parallel for schedule(static) if (total_objs > 2000)
        for (int32_t i = 0; i < total_objs; ++i) {
            vx[i] = x_next[i] + beta * (x_next[i] - x[i]);
            vy[i] = y_next[i] + beta * (y_next[i] - y[i]);
        }
        clampAll(vx, vy);

        x.swap(x_next);
        y.swap(y_next);

        if (dp_opt) {
            evalGrad(vx, vy, false, gx, gy);
        }

        double mu_base = dp_opt
            ? updateDensityMultiplierDreamPlace(cur_hpwl, prev_hpwl, ref_dhpwl, ovf)
            : std::clamp(std::pow(1.05, 1.0 - (cur_hpwl - prev_hpwl) / ref_dhpwl), 1.005, 1.06);
        const double max_ovf_cur = std::max(cur_ovf_top, cur_ovf_bot);
        if (max_ovf_cur < 0.09 && !snap_x.empty() && cur_hpwl > 1.015 * best_snap_hpwl) {
            mu_base = std::min(mu_base, 1.010);
        }
        if (cur_ovf_top > params.stop_overflow * 0.85) lam_top *= mu_base;
        if (cur_ovf_bot > params.stop_overflow * 0.85) lam_bot *= mu_base;
        if (use_term_field && cur_ovf_term > 0.08) lam_term *= mu_base;
        prev_hpwl = cur_hpwl;

        if (params.verbose && (iter % 50 == 0 || iter == 1)) {
            std::printf("  [Stage2-2D] iter=%3d HPWL=%.0f ovf=(top:%.3f bot:%.3f term:%.3f) step=%.4f\n",
                        iter, cur_hpwl, cur_ovf_top, cur_ovf_bot, cur_ovf_term, step_size);
        }

        const double mean_ovf = 0.5 * (cur_ovf_top + cur_ovf_bot);
        const double max_ovf  = std::max(cur_ovf_top, cur_ovf_bot);
        const double snap_lim = std::max(0.085, params.stop_overflow + 0.030);
        if (iter >= 35 && max_ovf <= snap_lim) {
            const double excess = std::max(0.0, max_ovf - params.stop_overflow);
            const double score = cur_hpwl * (1.0 + 3.0 * excess);
            if (score < best_snap_score) {
                best_snap_score = score;
                best_snap_hpwl  = cur_hpwl;
                best_snap_ovf   = max_ovf;
                snap_x = x;
                snap_y = y;
            }
        }
        if (max_ovf < best_ovf_seen - 0.002) {
            best_ovf_seen = max_ovf;
            ovf_stall_iters = 0;
        } else if (max_ovf <= snap_lim) {
            ++ovf_stall_iters;
        }
        if (iter >= 35 && ((max_ovf < params.stop_overflow) ||
                           (mean_ovf < params.stop_overflow && max_ovf < params.stop_overflow * 1.15))) {
            if (params.verbose) {
                std::printf("  [Stage2-2D] converged at iter=%d HPWL=%.0f ovf=(top:%.3f bot:%.3f term:%.3f)\n",
                            iter, cur_hpwl, cur_ovf_top, cur_ovf_bot, cur_ovf_term);
            }
            break;
        }
        if (iter >= 80 && !snap_x.empty() &&
            ((cur_hpwl > 1.10 * best_snap_hpwl && max_ovf <= snap_lim) ||
             (ovf_stall_iters >= 40 && max_ovf <= snap_lim))) {
            x.swap(snap_x);
            y.swap(snap_y);
            cur_hpwl = best_snap_hpwl;
            if (params.verbose) {
                std::printf("  [Stage2-2D] early-stop restore at iter=%d best_HPWL=%.0f best_ovf=%.3f (stall=%d)\n",
                            iter, best_snap_hpwl, best_snap_ovf, ovf_stall_iters);
            }
            break;
        }
    }
    if (!snap_x.empty() && cur_hpwl > 1.02 * best_snap_hpwl &&
        best_snap_ovf <= params.stop_overflow + 0.015) {
        x.swap(snap_x);
        y.swap(snap_y);
    }

    if (params.polish_iters > 0) {
        vx = x;
        vy = y;
        const double ovf_cap = std::max(std::max(cur_ovf_top, cur_ovf_bot) + 0.004,
                                        params.stop_overflow + 0.005);
        gamma = 0.20 * params.gamma_scale * bw;
        std::vector<double> best_x = x, best_y = y;
        double best_polish_score = std::numeric_limits<double>::infinity();

        for (int p_iter = 1; p_iter <= params.polish_iters; ++p_iter) {
            evalGrad(vx, vy, false, gx, gy);

            const double ovf = std::max(cur_ovf_top, cur_ovf_bot);
            if (ovf <= ovf_cap && cur_hpwl < best_polish_score) {
                best_polish_score = cur_hpwl;
                best_x = vx;
                best_y = vy;
            }
            if (cur_ovf_top > params.stop_overflow) lam_top *= 1.015;
            if (cur_ovf_bot > params.stop_overflow) lam_bot *= 1.015;

            double dv2 = 0.0, dg2 = 0.0;
#pragma omp parallel for reduction(+ : dv2, dg2) schedule(static) if (N + C > 2000)
            for (int32_t i = 0; i < N + C; ++i) {
                const double dx = vx[i] - x_prev[i];
                const double dy = vy[i] - y_prev[i];
                const double dgx = gx[i] - gx_prev[i];
                const double dgy = gy[i] - gy_prev[i];
                dv2 += dx * dx + dy * dy;
                dg2 += dgx * dgx + dgy * dgy;
            }
            if (dv2 > 1e-24 && dg2 > 1e-24) {
                step_size = std::clamp(std::sqrt(dv2 / dg2), 1e-4, 0.008);
            } else {
                step_size = 0.003;
            }

            std::vector<double> x_next(total_objs), y_next(total_objs);
            const double max_disp = 0.003;
#pragma omp parallel for schedule(static) if (total_objs > 2000)
            for (int32_t i = 0; i < total_objs; ++i) {
                double dx = -step_size * gx[i];
                double dy = -step_size * gy[i];
                const double norm = std::hypot(dx, dy);
                if (norm > max_disp) {
                    const double sc = max_disp / norm;
                    dx *= sc;
                    dy *= sc;
                }
                x_next[i] = vx[i] + dx;
                y_next[i] = vy[i] + dy;
            }
            clampAll(x_next, y_next);

            x_prev = vx; y_prev = vy;
            gx_prev = gx; gy_prev = gy;

            const double damp_beta = 0.45;
#pragma omp parallel for schedule(static) if (total_objs > 2000)
            for (int32_t i = 0; i < total_objs; ++i) {
                vx[i] = x_next[i] + damp_beta * (x_next[i] - x[i]);
                vy[i] = y_next[i] + damp_beta * (y_next[i] - y[i]);
            }
            clampAll(vx, vy);
            x.swap(x_next);
            y.swap(y_next);
        }
        if (best_polish_score < std::numeric_limits<double>::infinity()) {
            x.swap(best_x);
            y.swap(best_y);
        }
        if (params.verbose) {
            std::printf("  [Stage2-Polish] best_HPWL=%.0f\n", best_polish_score);
        }
    }

    state.x.resize(N);
    state.y.resize(N);
    state.iters_stage2 = iters_done;
    state.final_ovf_stage2 = std::max(cur_ovf_top, cur_ovf_bot);
    for (int32_t i = 0; i < N; ++i) {
        state.x[i] = origin_x + x[i] / S;
        state.y[i] = origin_y + y[i] / S;
    }
    state.tx.assign(M, 0.5 * (design.die_lx + design.die_ux));
    state.ty.assign(M, 0.5 * (design.die_ly + design.die_uy));
    for (int32_t c = 0; c < C; ++c) {
        const int32_t n = cross_nets[c];
        state.tx[n] = origin_x + x[off_term + c] / S;
        state.ty[n] = origin_y + y[off_term + c] / S;
    }
}

}  // namespace placer3d
