#include "placer3d/global_placer.hpp"
#include "placer3d/fft2d.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <random>
#include <vector>

namespace placer3d {

namespace {

int chooseBinDim(int32_t num_insts, int override_dim) {
    if (override_dim > 0) return override_dim;
    if (num_insts <= 512) return 32;
    if (num_insts <= 6000) return 128;
    if (num_insts <= 60000) return 256;
    return 512;
}

struct InstToPinMap {
    std::vector<int32_t> start;
    std::vector<int32_t> pin_indices;  // indices into design.net_pins
};

InstToPinMap buildInstToPinMap(const Design& d) {
    const int32_t n_insts = d.numInsts();
    const int32_t n_nets  = d.numNets();
    std::vector<int32_t> deg(n_insts, 0);
    for (const auto& np : d.net_pins) ++deg[np.inst_id];

    InstToPinMap m;
    m.start.assign(n_insts + 1, 0);
    for (int32_t i = 0; i < n_insts; ++i) m.start[i + 1] = m.start[i] + deg[i];
    m.pin_indices.resize(m.start[n_insts]);
    std::vector<int32_t> cur = m.start;
    for (int32_t n = 0; n < n_nets; ++n) {
        for (int32_t p = d.net_pin_start[n]; p < d.net_pin_start[n + 1]; ++p) {
            m.pin_indices[cur[d.net_pins[p].inst_id]++] = p;
        }
    }
    return m;
}

// Compute 1D WA wirelength & exact per-entry gradients for vals[0..k-1].
// Returns exact HPWL (max - min) for monitoring.
inline double computeWA1D(const double* vals, double* grads, int k, double inv_gamma) {
    if (k <= 1) {
        if (k == 1) grads[0] = 0.0;
        return 0.0;
    }
    double vmin = vals[0], vmax = vals[0];
    for (int i = 1; i < k; ++i) {
        if (vals[i] < vmin) vmin = vals[i];
        if (vals[i] > vmax) vmax = vals[i];
    }
    double sp = 0.0, tp = 0.0, sm = 0.0, tm = 0.0;
    // Stack buffer for small nets (99% of nets have deg <= 64)
    double ep_stack[64], em_stack[64];
    std::vector<double> ep_heap, em_heap;
    double* ep = ep_stack;
    double* em = em_stack;
    if (k > 64) {
        ep_heap.resize(k);
        em_heap.resize(k);
        ep = ep_heap.data();
        em = em_heap.data();
    }
    for (int i = 0; i < k; ++i) {
        const double v = vals[i];
        const double a = std::exp((v - vmax) * inv_gamma);
        const double b = std::exp((vmin - v) * inv_gamma);
        ep[i] = a;
        em[i] = b;
        sp += a;
        tp += v * a;
        sm += b;
        tm += v * b;
    }
    const double wp = tp / sp;
    const double wm = tm / sm;
    const double inv_sp = 1.0 / sp;
    const double inv_sm = 1.0 / sm;
    for (int i = 0; i < k; ++i) {
        const double v = vals[i];
        const double gp = (ep[i] * inv_sp) * (1.0 + (v - wp) * inv_gamma);
        const double gm = (em[i] * inv_sm) * (1.0 - (v - wm) * inv_gamma);
        grads[i] = gp - gm;
    }
    return vmax - vmin;
}

// Accumulate stretched box overlap density of one object into grid rho (size nx*ny).
// Object center (cx, cy), stretched half-sizes (hw, hh), effective charge density scale `weight`.
// Here `weight` is already multiplied by (real_area / (4*hw*hh)) * (1 / bin_area).
inline void addBoxToDensity(double cx, double cy, double hw, double hh, double weight,
                            int nx, int ny, double inv_bw, double inv_bh,
                            double bw, double bh, double* rho) {
    if (weight <= 0.0) return;
    const double lx = cx - hw;
    const double rx = cx + hw;
    const double ly = cy - hh;
    const double ry = cy + hh;

    int j0 = static_cast<int>(std::floor(lx * inv_bw));
    int j1 = static_cast<int>(std::floor(rx * inv_bw));
    int k0 = static_cast<int>(std::floor(ly * inv_bh));
    int k1 = static_cast<int>(std::floor(ry * inv_bh));
    if (j0 < 0) j0 = 0;
    if (j1 >= nx) j1 = nx - 1;
    if (k0 < 0) k0 = 0;
    if (k1 >= ny) k1 = ny - 1;

    for (int k = k0; k <= k1; ++k) {
        const double by0 = k * bh;
        const double by1 = by0 + bh;
        const double ovy = std::min(ry, by1) - std::max(ly, by0);
        if (ovy <= 0.0) continue;
        const double wy = weight * ovy;
        double* row = rho + static_cast<size_t>(k) * nx;
        for (int j = j0; j <= j1; ++j) {
            const double bx0 = j * bw;
            const double bx1 = bx0 + bw;
            const double ovx = std::min(rx, bx1) - std::max(lx, bx0);
            if (ovx > 0.0) {
                row[j] += wy * ovx;
            }
        }
    }
}

// Integrate electric field (ex, ey) and optional potential phi over stretched box.
// Returns (fx, fy, phi_int) where fx = sum(area_ov * ex), fy = sum(area_ov * ey),
// phi_int = sum(area_ov * phi).
// Note: gradient of electrostatic energy U w.r.t. cx is -fx, w.r.t. cy is -fy, w.r.t. z is +phi_int.
inline void integrateField(double cx, double cy, double hw, double hh, double area_scale,
                           int nx, int ny, double inv_bw, double inv_bh,
                           double bw, double bh,
                           const double* ex, const double* ey, const double* phi,
                           double& out_fx, double& out_fy, double& out_phi) {
    out_fx = 0.0;
    out_fy = 0.0;
    out_phi = 0.0;
    if (area_scale <= 0.0) return;

    const double lx = cx - hw;
    const double rx = cx + hw;
    const double ly = cy - hh;
    const double ry = cy + hh;

    int j0 = static_cast<int>(std::floor(lx * inv_bw));
    int j1 = static_cast<int>(std::floor(rx * inv_bw));
    int k0 = static_cast<int>(std::floor(ly * inv_bh));
    int k1 = static_cast<int>(std::floor(ry * inv_bh));
    if (j0 < 0) j0 = 0;
    if (j1 >= nx) j1 = nx - 1;
    if (k0 < 0) k0 = 0;
    if (k1 >= ny) k1 = ny - 1;

    for (int k = k0; k <= k1; ++k) {
        const double by0 = k * bh;
        const double by1 = by0 + bh;
        const double ovy = std::min(ry, by1) - std::max(ly, by0);
        if (ovy <= 0.0) continue;
        const double sy = area_scale * ovy;
        const size_t row_off = static_cast<size_t>(k) * nx;
        for (int j = j0; j <= j1; ++j) {
            const double bx0 = j * bw;
            const double bx1 = bx0 + bw;
            const double ovx = std::min(rx, bx1) - std::max(lx, bx0);
            if (ovx > 0.0) {
                const double w = sy * ovx;
                const size_t idx = row_off + j;
                out_fx += w * ex[idx];
                out_fy += w * ey[idx];
                if (phi) out_phi += w * phi[idx];
            }
        }
    }
}

struct FillerSpec {
    int count = 0;
    double w  = 0.0;
    double h  = 0.0;
};

FillerSpec makeFillers(double total_filler_area, double avg_w, double avg_h, int max_fillers) {
    FillerSpec fs;
    if (total_filler_area <= 1e-12 || avg_w <= 0.0 || avg_h <= 0.0) return fs;
    double cell_area = avg_w * avg_h;
    int cnt = static_cast<int>(std::round(total_filler_area / cell_area));
    if (cnt < 1) cnt = 1;
    if (cnt > max_fillers) {
        double scale = std::sqrt(static_cast<double>(cnt) / max_fillers);
        avg_w *= scale;
        avg_h *= scale;
        cnt = max_fillers;
    }
    // Adjust w slightly so count * w * h == total_filler_area exactly
    double exact_w = total_filler_area / (cnt * avg_h);
    fs.count = cnt;
    fs.w = exact_w;
    fs.h = avg_h;
    return fs;
}

// Sample a filler center (fx, fy) inside [0.5*fw, W - 0.5*fw] x [0.5*fh, H - 0.5*fh]
// restricted to the OUTER PERIMETER RING outside the central real-cell expansion box!
// Prevents filler bubbles from ever getting trapped inside real cells (Gauss's Law).
template <typename RNG>
inline void samplePerimeterRing(RNG& rng, double W, double H, double fw, double fh,
                                double real_area_frac, double& out_x, double& out_y) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double x_lo = std::min(0.5 * W, 0.5 * fw);
    const double x_hi = std::max(x_lo, W - 0.5 * fw);
    const double y_lo = std::min(0.5 * H, 0.5 * fh);
    const double y_hi = std::max(y_lo, H - 0.5 * fh);

    const double s_in = std::sqrt(std::clamp(real_area_frac * 0.82, 0.0, 0.82));
    const double in_lx = 0.5 * W * (1.0 - s_in);
    const double in_ux = 0.5 * W * (1.0 + s_in);
    const double in_ly = 0.5 * H * (1.0 - s_in);
    const double in_uy = 0.5 * H * (1.0 + s_in);

    for (int tries = 0; tries < 32; ++tries) {
        const double rx = x_lo + u01(rng) * (x_hi - x_lo);
        const double ry = y_lo + u01(rng) * (y_hi - y_lo);
        if (rx < in_lx || rx > in_ux || ry < in_ly || ry > in_uy) {
            out_x = rx;
            out_y = ry;
            return;
        }
    }
    out_x = x_lo + u01(rng) * (x_hi - x_lo);
    out_y = y_lo + u01(rng) * (y_hi - y_lo);
}

// Project z in [0, 1]^N so sum(z_i * a_top_i) <= max_top AND sum((1-z_i) * a_bot_i) <= max_bot.
void projectZFeasible(std::vector<double>& z,
                      const std::vector<double>& a_top,
                      const std::vector<double>& a_bot,
                      double max_top,
                      double max_bot) {
    const size_t n = z.size();
    double sum_top = 0.0, sum_bot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        z[i] = std::clamp(z[i], 0.0, 1.0);
        sum_top += z[i] * a_top[i];
        sum_bot += (1.0 - z[i]) * a_bot[i];
    }

    if (sum_top > max_top) {
        // Decrease z via uniform shift tau in [-1, 0]
        double lo = -1.0, hi = 0.0;
        for (int it = 0; it < 28; ++it) {
            double mid = 0.5 * (lo + hi);
            double s = 0.0;
            for (size_t i = 0; i < n; ++i) {
                s += std::clamp(z[i] + mid, 0.0, 1.0) * a_top[i];
            }
            if (s > max_top) hi = mid;
            else lo = mid;
        }
        for (size_t i = 0; i < n; ++i) {
            z[i] = std::clamp(z[i] + lo, 0.0, 1.0);
        }
    }

    sum_bot = 0.0;
    for (size_t i = 0; i < n; ++i) sum_bot += (1.0 - z[i]) * a_bot[i];
    if (sum_bot > max_bot) {
        // Increase z via uniform shift tau in [0, 1]
        double lo = 0.0, hi = 1.0;
        for (int it = 0; it < 28; ++it) {
            double mid = 0.5 * (lo + hi);
            double s = 0.0;
            for (size_t i = 0; i < n; ++i) {
                s += (1.0 - std::clamp(z[i] + mid, 0.0, 1.0)) * a_bot[i];
            }
            if (s > max_bot) lo = mid;
            else hi = mid;
        }
        for (size_t i = 0; i < n; ++i) {
            z[i] = std::clamp(z[i] + hi, 0.0, 1.0);
        }
    }
}

}  // namespace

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

    // Minimum-perimeter square-ish core [Wc x Hc]
    const double side = std::sqrt(need_max);
    const double hc_f = std::min<double>(max_h, std::max(side, need_max / std::max<double>(1.0, max_w)));
    double wc_f = std::min<double>(max_w, std::max(side, need_max / std::max<double>(1.0, hc_f)));
    wc_f = std::max<double>(wc_f, std::min<double>(max_w, 4.0 * max_cell_w));

    Coord c_wc = std::min<Coord>(max_w, static_cast<Coord>(std::ceil(wc_f)));

    // Snap vertical intervals cleanly to row counts on both dies, widening c_wc if needed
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

    // Keep CoreBox strictly square-ish (never flatten H below W when W widens for cell slack!)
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
        // Keep height at least min(max_h, c_wc) if needed so aspect ratio stays ~1:1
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

GlobalPlacementState runStage1True3D(const Design& design,
                                     const GlobalPlacerParams& params) {
    const int32_t N = design.numInsts();
    const int32_t M = design.numNets();
    const int32_t P = design.numPins();

    // Normalize coordinates to [0, W] x [0, H] with max(W, H) = 1.0
    const double S = 1.0 / static_cast<double>(std::max(design.dieW(), design.dieH()));
    const double W = design.dieW() * S;
    const double H = design.dieH() * S;
    const double die_area = W * H;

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

    // Precompute normalized cell geometry on Top (1) and Bottom (0)
    std::vector<double> w_top(N), h_top(N), a_top(N), hw_top(N), hh_top(N), scale_top(N);
    std::vector<double> w_bot(N), h_bot(N), a_bot(N), hw_bot(N), hh_bot(N), scale_bot(N);
    double sum_all_top = 0.0, sum_all_bot = 0.0;
    double avg_w_top = 0.0, avg_h_top = 0.0, avg_w_bot = 0.0, avg_h_bot = 0.0;

    for (int32_t i = 0; i < N; ++i) {
        w_top[i] = design.cellW(i, Die::Top) * S;
        h_top[i] = design.cellH(i, Die::Top) * S;
        a_top[i] = w_top[i] * h_top[i];
        const double swt = std::max(w_top[i], min_stretch_w);
        const double sht = std::max(h_top[i], min_stretch_h);
        hw_top[i] = 0.5 * swt;
        hh_top[i] = 0.5 * sht;
        scale_top[i] = a_top[i] / (swt * sht);
        sum_all_top += a_top[i];
        avg_w_top += w_top[i];
        avg_h_top += h_top[i];

        w_bot[i] = design.cellW(i, Die::Bottom) * S;
        h_bot[i] = design.cellH(i, Die::Bottom) * S;
        a_bot[i] = w_bot[i] * h_bot[i];
        const double swb = std::max(w_bot[i], min_stretch_w);
        const double shb = std::max(h_bot[i], min_stretch_h);
        hw_bot[i] = 0.5 * swb;
        hh_bot[i] = 0.5 * shb;
        scale_bot[i] = a_bot[i] / (swb * shb);
        sum_all_bot += a_bot[i];
        avg_w_bot += w_bot[i];
        avg_h_bot += h_bot[i];
    }
    avg_w_top /= std::max(1, N);
    avg_h_top /= std::max(1, N);
    avg_w_bot /= std::max(1, N);
    avg_h_bot /= std::max(1, N);

    // Feasible area bounds & initial target top fraction
    const double max_area_top = (design.max_util[dieIdx(Die::Top)] / 100.0) * die_area;
    const double max_area_bot = (design.max_util[dieIdx(Die::Bottom)] / 100.0) * die_area;
    const double f_max = std::min(1.0, max_area_top / std::max(1e-18, sum_all_top));
    const double f_min = std::max(0.0, 1.0 - max_area_bot / std::max(1e-18, sum_all_bot));
    double f_init = 0.5 * (f_min + f_max);
    if (sum_all_top < sum_all_bot * 0.99) {
        f_init = f_min + std::clamp(params.f_bias, 0.0, 1.0) * (f_max - f_min);
    } else if (sum_all_bot < sum_all_top * 0.99) {
        f_init = f_min + (1.0 - std::clamp(params.f_bias, 0.0, 1.0)) * (f_max - f_min);
    }
    f_init = std::clamp(f_init, 0.05, 0.95);

    const double est_top_area = f_init * sum_all_top;
    const double est_bot_area = (1.0 - f_init) * sum_all_bot;

    const double target_den = params.target_density;
    const int max_fillers = std::max(256, std::min(N, 60000));
    const FillerSpec fspec_top = makeFillers(std::max(0.0, target_den * die_area - est_top_area),
                                             avg_w_top, avg_h_top, max_fillers);
    const FillerSpec fspec_bot = makeFillers(std::max(0.0, target_den * die_area - est_bot_area),
                                             avg_w_bot, avg_h_bot, max_fillers);

    const int32_t NT = fspec_top.count;
    const int32_t NB = fspec_bot.count;
    const int32_t total_objs = N + NT + NB;

    const double f_swt = std::max(fspec_top.w, min_stretch_w);
    const double f_sht = std::max(fspec_top.h, min_stretch_h);
    const double f_hwt = 0.5 * f_swt, f_hht = 0.5 * f_sht;
    const double f_at  = fspec_top.w * fspec_top.h;
    const double f_sct = (f_at > 0) ? (f_at / (f_swt * f_sht)) : 0.0;

    const double f_swb = std::max(fspec_bot.w, min_stretch_w);
    const double f_shb = std::max(fspec_bot.h, min_stretch_h);
    const double f_hwb = 0.5 * f_swb, f_hhb = 0.5 * f_shb;
    const double f_ab  = fspec_bot.w * fspec_bot.h;
    const double f_scb = (f_ab > 0) ? (f_ab / (f_swb * f_shb)) : 0.0;

    // Precompute pin offsets relative to cell center (averaged across top/bot for Stage 1)
    std::vector<double> pin_off_x(P), pin_off_y(P);
    for (int32_t p = 0; p < P; ++p) {
        const auto& np = design.net_pins[p];
        const auto ot = design.pinOffset(np.inst_id, np.pin_id, Die::Top);
        const auto ob = design.pinOffset(np.inst_id, np.pin_id, Die::Bottom);
        const double dxt = (ot.dx - 0.5 * design.cellW(np.inst_id, Die::Top)) * S;
        const double dyt = (ot.dy - 0.5 * design.cellH(np.inst_id, Die::Top)) * S;
        const double dxb = (ob.dx - 0.5 * design.cellW(np.inst_id, Die::Bottom)) * S;
        const double dyb = (ob.dy - 0.5 * design.cellH(np.inst_id, Die::Bottom)) * S;
        pin_off_x[p] = f_init * dxt + (1.0 - f_init) * dxb;
        pin_off_y[p] = f_init * dyt + (1.0 - f_init) * dyb;
    }

    const InstToPinMap inst_to_pin = buildInstToPinMap(design);

    // Precompute wirelength preconditioner weight per instance (sum of 1/(deg-1) or pin count)
    std::vector<double> wl_precond(N, 1.0);
    for (int32_t i = 0; i < N; ++i) {
        int32_t pdeg = inst_to_pin.start[i + 1] - inst_to_pin.start[i];
        wl_precond[i] = std::max(1.0, static_cast<double>(pdeg));
    }

    // Initialize coordinates (x, y for all objects, z for real cells)
    std::mt19937 rng(params.seed);
    std::uniform_real_distribution<double> u_small(-0.01, 0.01);
    std::uniform_real_distribution<double> u_unit(0.0, 1.0);

    std::vector<double> x(total_objs), y(total_objs), z(N);
    if (params.pin_density_z_init) {
        std::vector<double> pd(N);
        for (int32_t i = 0; i < N; ++i) {
            const double deg = std::max(1.0, static_cast<double>(design.inst_net_start[i + 1] - design.inst_net_start[i]));
            pd[i] = deg / std::max(1e-18, a_top[i]);
        }
        std::vector<int32_t> ord(N);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) { return pd[a] > pd[b]; });
        double cum_top = 0.0;
        for (int32_t idx : ord) {
            if (cum_top + a_top[idx] <= max_area_top * 0.99) {
                z[idx] = std::clamp(0.85 + u_small(rng), 0.70, 0.95);
                cum_top += a_top[idx];
            } else {
                z[idx] = std::clamp(0.15 + u_small(rng), 0.05, 0.30);
            }
        }
    } else {
        for (int32_t i = 0; i < N; ++i) {
            z[i] = std::clamp(f_init + u_small(rng), 0.01, 0.99);
        }
    }
    for (int32_t i = 0; i < N; ++i) {
        x[i] = std::clamp(0.5 * W + u_small(rng) * W, 0.5 * w_bot[i], W - 0.5 * w_bot[i]);
        y[i] = std::clamp(0.5 * H + u_small(rng) * H, 0.5 * h_bot[i], H - 0.5 * h_bot[i]);
    }
    for (int32_t k = 0; k < NT; ++k) {
        samplePerimeterRing(rng, W, H, 2.0 * f_hwt, 2.0 * f_hht,
                            est_top_area / std::max(1e-12, die_area), x[N + k], y[N + k]);
    }
    for (int32_t k = 0; k < NB; ++k) {
        samplePerimeterRing(rng, W, H, 2.0 * f_hwb, 2.0 * f_hhb,
                            est_bot_area / std::max(1e-12, die_area), x[N + NT + k], y[N + NT + k]);
    }
    projectZFeasible(z, a_top, a_bot, max_area_top, max_area_bot);

    // Nesterov state
    std::vector<double> vx = x, vy = y, vz = z;
    std::vector<double> x_prev = x, y_prev = y, z_prev = z;
    std::vector<double> gx(total_objs, 0.0), gy(total_objs, 0.0), gz(N, 0.0);
    std::vector<double> gx_prev(total_objs, 0.0), gy_prev(total_objs, 0.0), gz_prev(N, 0.0);

    std::vector<double> pin_gx(P, 0.0), pin_gy(P, 0.0), pin_gz(P, 0.0);
    std::vector<double> wl_gx(N, 0.0), wl_gy(N, 0.0), wl_gz(N, 0.0);
    std::vector<double> den_gx(total_objs, 0.0), den_gy(total_objs, 0.0), den_gz(N, 0.0);

    ElectrostaticField2D field_top(nx, ny, W, H);
    ElectrostaticField2D field_bot(nx, ny, W, H);
    std::vector<double> rho_top(n_bins), rho_bot(n_bins);
    std::vector<double> ex_top(n_bins), ey_top(n_bins), phi_top(n_bins);
    std::vector<double> ex_bot(n_bins), ey_bot(n_bins), phi_bot(n_bins);

    const int n_threads = std::max(1, omp_get_max_threads());
    std::vector<std::vector<double>> rho_top_tls(n_threads, std::vector<double>(n_bins, 0.0));
    std::vector<std::vector<double>> rho_bot_tls(n_threads, std::vector<double>(n_bins, 0.0));

    auto clampCoords = [&](std::vector<double>& cx, std::vector<double>& cy, std::vector<double>& cz) {
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const double hw = 0.5 * (cz[i] * w_top[i] + (1.0 - cz[i]) * w_bot[i]);
            const double hh = 0.5 * (cz[i] * h_top[i] + (1.0 - cz[i]) * h_bot[i]);
            cx[i] = std::clamp(cx[i], hw, W - hw);
            cy[i] = std::clamp(cy[i], hh, H - hh);
        }
#pragma omp parallel for schedule(static) if (NT + NB > 2000)
        for (int32_t k = 0; k < NT; ++k) {
            cx[N + k] = std::clamp(cx[N + k], 0.5 * fspec_top.w, W - 0.5 * fspec_top.w);
            cy[N + k] = std::clamp(cy[N + k], 0.5 * fspec_top.h, H - 0.5 * fspec_top.h);
        }
#pragma omp parallel for schedule(static) if (NT + NB > 2000)
        for (int32_t k = 0; k < NB; ++k) {
            cx[N + NT + k] = std::clamp(cx[N + NT + k], 0.5 * fspec_bot.w, W - 0.5 * fspec_bot.w);
            cy[N + NT + k] = std::clamp(cy[N + NT + k], 0.5 * fspec_bot.h, H - 0.5 * fspec_bot.h);
        }
        projectZFeasible(cz, a_top, a_bot, max_area_top, max_area_bot);
    };

    // Evaluate WL + Density gradients at (cx, cy, cz)
    double cur_hpwl = 0.0, cur_ovf_top = 1.0, cur_ovf_bot = 1.0;
    double lambda_den = 0.0;
    const double gamma_min_xy = 0.40 * params.gamma_scale * bw;
    const double gamma_max_xy = std::max(4.2 * params.gamma_scale * bw, 0.020 * params.gamma_scale);
    double gamma_xy = gamma_max_xy;
    const double gamma_z = 0.12;
    const double z_wl_w = params.z_wl_weight;

    auto evalGrad = [&](const std::vector<double>& cx,
                        const std::vector<double>& cy,
                        const std::vector<double>& cz,
                        double lam,
                        bool init_lam_only,
                        std::vector<double>& out_gx,
                        std::vector<double>& out_gy,
                        std::vector<double>& out_gz) {
        const double inv_gxy = 1.0 / gamma_xy;
        const double inv_gz  = 1.0 / gamma_z;
        double hpwl_sum = 0.0;

        // 1. Wirelength gradient over nets
#pragma omp parallel for reduction(+ : hpwl_sum) schedule(dynamic, 128) if (M > 1000)
        for (int32_t n = 0; n < M; ++n) {
            const int32_t p0 = design.net_pin_start[n];
            const int32_t p1 = design.net_pin_start[n + 1];
            const int deg = p1 - p0;
            if (deg <= 1) continue;

            double xs_s[64], ys_s[64], zs_s[64];
            double gxs_s[64], gys_s[64], gzs_s[64];
            std::vector<double> heap;
            double *xs = xs_s, *ys = ys_s, *zs = zs_s;
            double *gxs = gxs_s, *gys = gys_s, *gzs = gzs_s;
            if (deg > 64) {
                heap.resize(static_cast<size_t>(deg) * 6);
                xs  = heap.data();
                ys  = xs  + deg;
                zs  = ys  + deg;
                gxs = zs  + deg;
                gys = gxs + deg;
                gzs = gys + deg;
            }
            for (int k = 0; k < deg; ++k) {
                const int32_t p = p0 + k;
                const int32_t inst = design.net_pins[p].inst_id;
                xs[k] = cx[inst] + pin_off_x[p];
                ys[k] = cy[inst] + pin_off_y[p];
                zs[k] = cz[inst];
            }
            hpwl_sum += computeWA1D(xs, gxs, deg, inv_gxy);
            hpwl_sum += computeWA1D(ys, gys, deg, inv_gxy);
            computeWA1D(zs, gzs, deg, inv_gz);

            // Multi-pin nets suffer higher penalty if split across dies
            const double zw = z_wl_w * std::min(2.5, 0.6 + 0.25 * (deg - 1));
            for (int k = 0; k < deg; ++k) {
                const int32_t p = p0 + k;
                pin_gx[p] = gxs[k];
                pin_gy[p] = gys[k];
                pin_gz[p] = zw * gzs[k];
            }
        }
        cur_hpwl = hpwl_sum / S;

#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            double sx = 0.0, sy = 0.0, sz = 0.0;
            for (int32_t idx = inst_to_pin.start[i]; idx < inst_to_pin.start[i + 1]; ++idx) {
                const int32_t p = inst_to_pin.pin_indices[idx];
                sx += pin_gx[p];
                sy += pin_gy[p];
                sz += pin_gz[p];
            }
            wl_gx[i] = sx;
            wl_gy[i] = sy;
            wl_gz[i] = sz;
        }

        // 2a. Build REAL-cell-only top & bottom density maps to compute exact real overflow
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            auto& rt = rho_top_tls[tid];
            auto& rb = rho_bot_tls[tid];
            std::fill(rt.begin(), rt.end(), 0.0);
            std::fill(rb.begin(), rb.end(), 0.0);

#pragma omp for schedule(static)
            for (int32_t i = 0; i < N; ++i) {
                const double zi = cz[i];
                if (zi > 1e-6) {
                    addBoxToDensity(cx[i], cy[i], hw_top[i], hh_top[i],
                                    zi * scale_top[i] * inv_bin_area,
                                    nx, ny, inv_bw, inv_bh, bw, bh, rt.data());
                }
                if (1.0 - zi > 1e-6) {
                    addBoxToDensity(cx[i], cy[i], hw_bot[i], hh_bot[i],
                                    (1.0 - zi) * scale_bot[i] * inv_bin_area,
                                    nx, ny, inv_bw, inv_bh, bw, bh, rb.data());
                }
            }
        }

        double ovf_top_area = 0.0, ovf_bot_area = 0.0;
        const double bin_area = bw * bh;
#pragma omp parallel for reduction(+ : ovf_top_area, ovf_bot_area) schedule(static)
        for (size_t b = 0; b < n_bins; ++b) {
            double st = 0.0, sb = 0.0;
            for (int t = 0; t < n_threads; ++t) {
                st += rho_top_tls[t][b];
                sb += rho_bot_tls[t][b];
            }
            rho_top[b] = st;
            rho_bot[b] = sb;
            if (st > target_den) ovf_top_area += (st - target_den) * bin_area;
            if (sb > target_den) ovf_bot_area += (sb - target_den) * bin_area;
        }
        double real_top_area = 0.0, real_bot_area = 0.0;
        for (int32_t i = 0; i < N; ++i) {
            real_top_area += cz[i] * a_top[i];
            real_bot_area += (1.0 - cz[i]) * a_bot[i];
        }
        cur_ovf_top = ovf_top_area / std::max(1e-12, real_top_area);
        cur_ovf_bot = ovf_bot_area / std::max(1e-12, real_bot_area);

        // 2b. Add filler cells to density maps for Poisson solver
        if (NT > 0 || NB > 0) {
#pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                auto& rt = rho_top_tls[tid];
                auto& rb = rho_bot_tls[tid];
                std::fill(rt.begin(), rt.end(), 0.0);
                std::fill(rb.begin(), rb.end(), 0.0);
#pragma omp for schedule(static)
                for (int32_t k = 0; k < NT; ++k) {
                    addBoxToDensity(cx[N + k], cy[N + k], f_hwt, f_hht,
                                    f_sct * inv_bin_area,
                                    nx, ny, inv_bw, inv_bh, bw, bh, rt.data());
                }
#pragma omp for schedule(static)
                for (int32_t k = 0; k < NB; ++k) {
                    addBoxToDensity(cx[N + NT + k], cy[N + NT + k], f_hwb, f_hhb,
                                    f_scb * inv_bin_area,
                                    nx, ny, inv_bw, inv_bh, bw, bh, rb.data());
                }
            }
#pragma omp parallel for schedule(static)
            for (size_t b = 0; b < n_bins; ++b) {
                double st = 0.0, sb = 0.0;
                for (int t = 0; t < n_threads; ++t) {
                    st += rho_top_tls[t][b];
                    sb += rho_bot_tls[t][b];
                }
                rho_top[b] += st;
                rho_bot[b] += sb;
            }
        }

        // 3. Solve 2D Poisson equations for both dies
        field_top.solve(rho_top, ex_top, ey_top, &phi_top);
        field_bot.solve(rho_bot, ex_bot, ey_bot, &phi_bot);

        // 4. Integrate electric forces & potentials
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const double zi = cz[i];
            double fxt = 0.0, fyt = 0.0, phit = 0.0;
            double fxb = 0.0, fyb = 0.0, phib = 0.0;
            integrateField(cx[i], cy[i], hw_top[i], hh_top[i], scale_top[i],
                           nx, ny, inv_bw, inv_bh, bw, bh,
                           ex_top.data(), ey_top.data(), phi_top.data(),
                           fxt, fyt, phit);
            integrateField(cx[i], cy[i], hw_bot[i], hh_bot[i], scale_bot[i],
                           nx, ny, inv_bw, inv_bh, bw, bh,
                           ex_bot.data(), ey_bot.data(), phi_bot.data(),
                           fxb, fyb, phib);
            // Gradient of U w.r.t. (x, y) is -(z*F_top + (1-z)*F_bot)
            den_gx[i] = -(zi * fxt + (1.0 - zi) * fxb);
            den_gy[i] = -(zi * fyt + (1.0 - zi) * fyb);
            // Gradient of U w.r.t. z is +(phi_top - phi_bot)
            den_gz[i] = (phit - phib);
        }
#pragma omp parallel for schedule(static) if (NT > 1000)
        for (int32_t k = 0; k < NT; ++k) {
            double fx = 0.0, fy = 0.0, dummy = 0.0;
            integrateField(cx[N + k], cy[N + k], f_hwt, f_hht, f_sct,
                           nx, ny, inv_bw, inv_bh, bw, bh,
                           ex_top.data(), ey_top.data(), nullptr, fx, fy, dummy);
            den_gx[N + k] = -fx;
            den_gy[N + k] = -fy;
        }
#pragma omp parallel for schedule(static) if (NB > 1000)
        for (int32_t k = 0; k < NB; ++k) {
            double fx = 0.0, fy = 0.0, dummy = 0.0;
            integrateField(cx[N + NT + k], cy[N + NT + k], f_hwb, f_hhb, f_scb,
                           nx, ny, inv_bw, inv_bh, bw, bh,
                           ex_bot.data(), ey_bot.data(), nullptr, fx, fy, dummy);
            den_gx[N + NT + k] = -fx;
            den_gy[N + NT + k] = -fy;
        }

        if (init_lam_only) {
            double wl_norm = 0.0, den_norm = 0.0;
            for (int32_t i = 0; i < N; ++i) {
                wl_norm  += std::abs(wl_gx[i]) + std::abs(wl_gy[i]);
                den_norm += std::abs(den_gx[i]) + std::abs(den_gy[i]);
            }
            lambda_den = params.init_den_ratio * wl_norm / std::max(1e-18, den_norm);
            lam = lambda_den;
        }

        // 5. Combine + diagonal preconditioning (ramp z binarity smoothly once ovf < 0.35)
        const double ovf_now = std::max(cur_ovf_top, cur_ovf_bot);
        const double bin_ramp = std::clamp((0.35 - ovf_now) / 0.25, 0.0, 1.0);
        const double z_bin_w = params.z_bin_weight * bin_ramp;
        const double den_pre_scale = params.late_sharpen_gamma
            ? std::max(0.0078, 1.0 * bw)
            : std::max(0.008, 1.5 * gamma_xy);
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const double avg_a = cz[i] * a_top[i] + (1.0 - cz[i]) * a_bot[i];
            const double pre_xy = 1.0 / std::max(1.0, wl_precond[i] + lam * avg_a * den_pre_scale);
            out_gx[i] = (wl_gx[i] + lam * den_gx[i]) * pre_xy;
            out_gy[i] = (wl_gy[i] + lam * den_gy[i]) * pre_xy;

            // Binarity term: z_bin_w * d/dz [z(1-z)] = z_bin_w * (1 - 2z)
            const double bin_g = z_bin_w * (1.0 - 2.0 * cz[i]);
            const double pre_z = 1.0 / std::max(1.0, wl_precond[i] * z_wl_w + lam * (a_top[i] + a_bot[i]) * den_pre_scale);
            out_gz[i] = (wl_gz[i] + lam * den_gz[i] + bin_g) * pre_z;
        }
#pragma omp parallel for schedule(static) if (NT + NB > 1000)
        for (int32_t k = 0; k < NT; ++k) {
            const double pre = 1.0 / std::max(1.0, lam * f_at * den_pre_scale);
            out_gx[N + k] = (lam * den_gx[N + k]) * pre;
            out_gy[N + k] = (lam * den_gy[N + k]) * pre;
        }
#pragma omp parallel for schedule(static) if (NT + NB > 1000)
        for (int32_t k = 0; k < NB; ++k) {
            const double pre = 1.0 / std::max(1.0, lam * f_ab * den_pre_scale);
            out_gx[N + NT + k] = (lam * den_gx[N + NT + k]) * pre;
            out_gy[N + NT + k] = (lam * den_gy[N + NT + k]) * pre;
        }
    };

    // Initial evaluation to calibrate lambda_den
    evalGrad(vx, vy, vz, 0.0, true, gx, gy, gz);

    double ak = 1.0;
    double step_size = 0.005;
    double prev_hpwl = cur_hpwl;
    const double ref_dhpwl = std::max(1.0, 0.03 * design.dieW() * std::sqrt(static_cast<double>(M)));

    // Take one small initial gradient step to bootstrap Lipschitz estimate
    for (int32_t i = 0; i < total_objs; ++i) {
        x[i] = vx[i] - step_size * gx[i];
        y[i] = vy[i] - step_size * gy[i];
    }
    for (int32_t i = 0; i < N; ++i) z[i] = vz[i] - step_size * gz[i];
    clampCoords(x, y, z);

    gx_prev = gx; gy_prev = gy; gz_prev = gz;
    x_prev = vx;  y_prev = vy;  z_prev = vz;
    vx = x; vy = y; vz = z;

    for (int iter = 1; iter <= params.max_iters_stage1; ++iter) {
        const double ovf = std::max(cur_ovf_top, cur_ovf_bot);
        if (params.late_sharpen_gamma) {
            const double coef = std::clamp(20.0 * (ovf - 0.10), -1.0, 1.0);
            gamma_xy = (1.4 * params.gamma_scale * bw) * std::pow(10.0, 0.5 * coef);
        } else {
            const double t_ovf = std::clamp((ovf - 0.04) / 0.86, 0.0, 1.0);
            gamma_xy = gamma_min_xy * std::pow(gamma_max_xy / gamma_min_xy, t_ovf);
        }

        evalGrad(vx, vy, vz, lambda_den, false, gx, gy, gz);

        // Estimate Lipschitz step size from real cells
        double dv2 = 0.0, dg2 = 0.0;
#pragma omp parallel for reduction(+ : dv2, dg2) schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const double dx = vx[i] - x_prev[i];
            const double dy = vy[i] - y_prev[i];
            const double dz = vz[i] - z_prev[i];
            const double dgx = gx[i] - gx_prev[i];
            const double dgy = gy[i] - gy_prev[i];
            const double dgz = gz[i] - gz_prev[i];
            dv2 += dx * dx + dy * dy + dz * dz;
            dg2 += dgx * dgx + dgy * dgy + dgz * dgz;
        }
        if (dv2 > 1e-24 && dg2 > 1e-24) {
            double lip_step = std::sqrt(dv2 / dg2);
            step_size = std::clamp(std::min(lip_step, 1.35 * step_size), 1e-4, 0.04);
        }

        // Nesterov update with smooth late displacement decay
        const double ak_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * ak * ak));
        const double beta = (ak - 1.0) / ak_next;

        std::vector<double> x_next(total_objs), y_next(total_objs), z_next(N);
        const double max_disp = 0.025;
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
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            double dz = std::clamp(-step_size * gz[i], -0.05, 0.05);
            z_next[i] = vz[i] + dz;
        }
        clampCoords(x_next, y_next, z_next);
        ak = ak_next;

        // Save previous reference point & gradients for next Lipschitz estimate
        x_prev = vx; y_prev = vy; z_prev = vz;
        gx_prev = gx; gy_prev = gy; gz_prev = gz;

#pragma omp parallel for schedule(static) if (total_objs > 2000)
        for (int32_t i = 0; i < total_objs; ++i) {
            vx[i] = x_next[i] + beta * (x_next[i] - x[i]);
            vy[i] = y_next[i] + beta * (y_next[i] - y[i]);
        }
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            vz[i] = z_next[i] + beta * (z_next[i] - z[i]);
        }
        clampCoords(vx, vy, vz);

        x.swap(x_next);
        y.swap(y_next);
        z.swap(z_next);

        // Adaptive density weight multiplier (ePlace/DREAMPlace schedule)
        const double dhpwl = cur_hpwl - prev_hpwl;
        double mu = std::pow(1.05, 1.0 - dhpwl / ref_dhpwl);
        mu = std::clamp(mu, 1.005, 1.06);
        lambda_den *= mu;
        prev_hpwl = cur_hpwl;

        if (params.verbose && (iter % 50 == 0 || iter == 1)) {
            std::printf("  [Stage1-3D] iter=%3d HPWL=%.0f ovf_top=%.3f ovf_bot=%.3f step=%.4f lam=%.2e\n",
                        iter, cur_hpwl, cur_ovf_top, cur_ovf_bot, step_size, lambda_den);
        }

        if (iter >= 60 && std::max(cur_ovf_top, cur_ovf_bot) < params.stop_overflow) {
            if (params.verbose) {
                std::printf("  [Stage1-3D] converged at iter=%d HPWL=%.0f ovf=(%.3f, %.3f)\n",
                            iter, cur_hpwl, cur_ovf_top, cur_ovf_bot);
            }
            break;
        }
    }

    GlobalPlacementState out;
    out.x.resize(N);
    out.y.resize(N);
    out.z = z;
    out.tx.assign(M, 0.5 * (design.die_lx + design.die_ux));
    out.ty.assign(M, 0.5 * (design.die_ly + design.die_uy));
    for (int32_t i = 0; i < N; ++i) {
        out.x[i] = design.die_lx + x[i] / S;
        out.y[i] = design.die_ly + y[i] / S;
    }
    return out;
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
    const double die_area = W * H;  // Normalized active core area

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

    // Identify crossing nets and index them 0..C-1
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

    // Exact per-cell geometry based on assigned die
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

    // Exact pin offsets relative to cell center on assigned die
    std::vector<double> pin_off_x(P), pin_off_y(P);
    for (int32_t p = 0; p < P; ++p) {
        const auto& np = design.net_pins[p];
        const Die d = inst_die[np.inst_id];
        const auto off = design.pinOffset(np.inst_id, np.pin_id, d);
        pin_off_x[p] = (off.dx - 0.5 * design.cellW(np.inst_id, d)) * S;
        pin_off_y[p] = (off.dy - 0.5 * design.cellH(np.inst_id, d)) * S;
    }

    // Terminal effective dimensions (inflated by spacing for electrostatic spreading)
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

    const double target_den = params.target_density;
    const int max_fillers = std::max(256, std::min(N, 60000));
    const FillerSpec fspec_top = makeFillers(std::max(0.0, target_den * die_area - real_area_top),
                                             avg_wt, avg_ht, max_fillers);
    const FillerSpec fspec_bot = makeFillers(std::max(0.0, target_den * die_area - real_area_bot),
                                             avg_wb, avg_hb, max_fillers);
    const double real_term_area = C * t_area;
    const bool use_term_field = (C > 0 && params.term_den_scale > 0.0);
    const FillerSpec fspec_term = use_term_field
        ? makeFillers(std::max(0.0, 0.98 * die_area - real_term_area),
                      t_pitch_x, t_pitch_y, std::min(C + 256, 30000))
        : FillerSpec{};

    const int32_t NT = fspec_top.count;
    const int32_t NB = fspec_bot.count;
    const int32_t NF = fspec_term.count;
    // Object layout: [0..N-1] cells, [N..N+C-1] terminals, [N+C..+NT] top fillers, [+NB] bot fillers, [+NF] term fillers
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

    const InstToPinMap inst_to_pin = buildInstToPinMap(design);
    std::vector<double> wl_precond(N, 1.0);
    for (int32_t i = 0; i < N; ++i) {
        wl_precond[i] = std::max(1.0, static_cast<double>(inst_to_pin.start[i + 1] - inst_to_pin.start[i]));
    }

    // Initialize cells: fresh from die center OR warm-start from Stage 1
    std::mt19937 rng(params.seed + 1337);
    std::uniform_real_distribution<double> u_unit(0.0, 1.0);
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
    // Initialize crossing terminals at midpoint of top & bottom net pin centroids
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
    // Initialize fillers strictly in the OUTER PERIMETER RING (prevents Swiss-cheese center bubbles!)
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
    double gamma = gamma_max_s2;

    auto evalGrad = [&](const std::vector<double>& cx,
                        const std::vector<double>& cy,
                        bool init_lam,
                        std::vector<double>& out_gx,
                        std::vector<double>& out_gy) {
        const double inv_g = 1.0 / gamma;
        double hpwl_sum = 0.0;

        // 1. Exact 2-die WA wirelength (Top subnet + Bottom subnet, coupled via terminal)
#pragma omp parallel for reduction(+ : hpwl_sum) schedule(dynamic, 128) if (M > 1000)
        for (int32_t n = 0; n < M; ++n) {
            const int32_t p0 = design.net_pin_start[n];
            const int32_t p1 = design.net_pin_start[n + 1];
            const int deg = p1 - p0;
            if (deg <= 1) continue;

            const int32_t cid = net_to_cross[n];
            if (cid < 0) {
                // Single-die net
                double xs_s[64], ys_s[64], gxs_s[64], gys_s[64];
                std::vector<double> heap;
                double *xs = xs_s, *ys = ys_s, *gxs = gxs_s, *gys = gys_s;
                if (deg > 64) {
                    heap.resize(static_cast<size_t>(deg) * 4);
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
                // Cross-die net: separate Top + Terminal and Bottom + Terminal WA
                const int cap = deg + 1;
                double tx_s[65], ty_s[65], gtx_s[65], gty_s[65];
                double bx_s[65], by_s[65], gbx_s[65], gby_s[65];
                int32_t tp_s[65], bp_s[65];
                std::vector<double> heap_d;
                std::vector<int32_t> heap_i;
                double *tx = tx_s, *ty = ty_s, *gtx = gtx_s, *gty = gty_s;
                double *bx = bx_s, *by = by_s, *gbx = gbx_s, *gby = gby_s;
                int32_t *tp = tp_s, *bp = bp_s;
                if (cap > 65) {
                    heap_d.resize(static_cast<size_t>(cap) * 8);
                    heap_i.resize(static_cast<size_t>(cap) * 2);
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

        // 2a. Build REAL-only Top, Bottom, and Terminal density maps for exact real overflow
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

        // 2b. Add fillers into density maps for Poisson solver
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

        // 3. Solve 2D Poisson fields
        field_top.solve(rho_top, ex_top, ey_top, nullptr);
        field_bot.solve(rho_bot, ex_bot, ey_bot, nullptr);
        if (use_term_field) {
            field_term.solve(rho_term, ex_term, ey_term, nullptr);
        }

        // 4. Integrate electric fields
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
            // Calibrate initial density weight (tiny for fresh-start, moderate for warm-start)
            const double r0 = params.stage2_fresh_start ? params.init_den_ratio : params.stage2_warm_den;
            lam_top  = r0 * wt / std::max(1e-18, dt);
            lam_bot  = r0 * wb / std::max(1e-18, db);
            lam_term = use_term_field ? (params.term_den_scale * r0 * wm / std::max(1e-18, dm)) : 0.0;
        }

        // 5. Combine + scale-invariant diagonal preconditioning
        const double den_pre_scale = params.late_sharpen_gamma
            ? std::max(0.0078, 1.0 * bw)
            : std::max(0.008, 1.5 * gamma);
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const double lam = (inst_die[i] == Die::Top) ? lam_top : lam_bot;
            const double pre = 1.0 / std::max(1.0, wl_precond[i] + lam * ca[i] * den_pre_scale);
            out_gx[i] = (wl_gx[i] + lam * den_gx[i]) * pre;
            out_gy[i] = (wl_gy[i] + lam * den_gy[i]) * pre;
        }
#pragma omp parallel for schedule(static) if (C > 1000)
        for (int32_t c = 0; c < C; ++c) {
            const double pre = 1.0 / std::max(2.0, 2.0 + lam_term * t_area * den_pre_scale);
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
    double step_size = 0.003;
    double prev_hpwl = cur_hpwl;
    const double ref_dhpwl = std::max(1.0, 0.025 * design.dieW() * std::sqrt(static_cast<double>(M)));

    for (int32_t i = 0; i < total_objs; ++i) {
        x[i] = vx[i] - step_size * gx[i];
        y[i] = vy[i] - step_size * gy[i];
    }
    clampAll(x, y);
    gx_prev = gx; gy_prev = gy;
    x_prev = vx;  y_prev = vy;
    vx = x; vy = y;

    for (int iter = 1; iter <= params.max_iters_stage2; ++iter) {
        const double ovf = std::max(cur_ovf_top, cur_ovf_bot);
        if (params.late_sharpen_gamma) {
            const double coef = std::clamp(20.0 * (ovf - 0.10), -1.0, 1.0);
            gamma = (1.2 * params.gamma_scale * bw) * std::pow(10.0, 0.5 * coef);
        } else {
            const double t_ovf = std::clamp((ovf - 0.04) / 0.86, 0.0, 1.0);
            gamma = gamma_min_s2 * std::pow(gamma_max_s2 / gamma_min_s2, t_ovf);
        }

        evalGrad(vx, vy, false, gx, gy);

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
            step_size = std::clamp(std::min(lip_step, 1.35 * step_size), 1e-4, 0.035);
        }

        const double ak_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * ak * ak));
        const double beta = (ak - 1.0) / ak_next;

        std::vector<double> x_next(total_objs), y_next(total_objs);
        const double max_disp = 0.020;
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

        // Per-layer density weight update
        const double dhpwl = cur_hpwl - prev_hpwl;
        double mu_base = std::clamp(std::pow(1.05, 1.0 - dhpwl / ref_dhpwl), 1.005, 1.06);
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
        if (iter >= 35 && ((max_ovf < params.stop_overflow) ||
                           (mean_ovf < params.stop_overflow && max_ovf < params.stop_overflow * 1.15))) {
            if (params.verbose) {
                std::printf("  [Stage2-2D] converged at iter=%d HPWL=%.0f ovf=(top:%.3f bot:%.3f term:%.3f)\n",
                            iter, cur_hpwl, cur_ovf_top, cur_ovf_bot, cur_ovf_term);
            }
            break;
        }
    }

    // Stationary Ultra-Sharp Local Polish Tail: freeze lambda, sharpen gamma to pin-level (0.20*bw),
    // and run damped momentum steps so cells settle cleanly into exact local equilibrium.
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

    // Write back unnormalized continuous coordinates
    state.x.resize(N);
    state.y.resize(N);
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

GlobalPlacementState runStage1Shrunk2D(const Design& design,
                                       const GlobalPlacerParams& params) {
    const int32_t N = design.numInsts();
    const int32_t M = design.numNets();
    const int32_t P = design.numPins();

    // Estimate Top & Bottom areas to define the exact compact square core window!
    double sum_top = 0.0, sum_bot = 0.0;
    for (int32_t i = 0; i < N; ++i) {
        sum_top += static_cast<double>(design.cellArea(i, Die::Top));
        sum_bot += static_cast<double>(design.cellArea(i, Die::Bottom));
    }
    const double die_a_raw = static_cast<double>(design.dieArea());
    const double f_max = std::min(1.0, (design.max_util[1] / 100.0) * die_a_raw / std::max(1.0, sum_top));
    const double f_min = std::max(0.0, 1.0 - (design.max_util[0] / 100.0) * die_a_raw / std::max(1.0, sum_bot));
    const double f_est = (sum_top < sum_bot) ? (f_min + 0.85 * (f_max - f_min)) : 0.5 * (f_min + f_max);

    const Area est_top_raw = static_cast<Area>(f_est * sum_top);
    const Area est_bot_raw = static_cast<Area>((1.0 - f_est) * sum_bot);
    const CoreRegion core = computeCoreRegion(design, est_bot_raw, est_top_raw, params.core_density);

    const Coord origin_x = core.lx;
    const Coord origin_y = core.ly;
    const Coord core_w   = core.ux - core.lx;
    const Coord core_h   = core.uy - core.ly;

    const double S = 1.0 / static_cast<double>(std::max(core_w, core_h));
    const double W = core_w * S;
    const double H = core_h * S;
    const double die_area = W * H;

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

    // Inside the compact core, scale effective 3D cells to fill ~95% of the core!
    // Almost ZERO fillers needed -> 100% solid, bubble-free global 2D topology!
    const double target_2d_area = (core.active ? 0.90 : std::clamp(0.5 * ((est_top_raw + est_bot_raw) / die_a_raw), 0.55, 0.88)) * die_area;

    std::vector<double> cw(N), ch(N), ca(N), chw(N), chh(N), csc(N);
    double raw_eff_area = 0.0;
    for (int32_t i = 0; i < N; ++i) {
        const double wt = design.cellW(i, Die::Top) * S;
        const double ht = design.cellH(i, Die::Top) * S;
        const double wb = design.cellW(i, Die::Bottom) * S;
        const double hb = design.cellH(i, Die::Bottom) * S;
        cw[i] = f_est * wt + (1.0 - f_est) * wb;
        ch[i] = f_est * ht + (1.0 - f_est) * hb;
        raw_eff_area += cw[i] * ch[i];
    }
    const double shrink = std::sqrt(target_2d_area / std::max(1e-18, raw_eff_area));
    double real_area = 0.0, avg_w = 0.0, avg_h = 0.0;
    for (int32_t i = 0; i < N; ++i) {
        cw[i] *= shrink;
        ch[i] *= shrink;
        ca[i] = cw[i] * ch[i];
        const double sw = std::max(cw[i], min_stretch_w);
        const double sh = std::max(ch[i], min_stretch_h);
        chw[i] = 0.5 * sw;
        chh[i] = 0.5 * sh;
        csc[i] = ca[i] / (sw * sh);
        real_area += ca[i];
        avg_w += cw[i];
        avg_h += ch[i];
    }
    avg_w /= std::max(1, N);
    avg_h /= std::max(1, N);

    const double target_den = params.target_density;
    const int max_fillers = std::max(256, std::min(N, 60000));
    const FillerSpec fspec = makeFillers(std::max(0.0, target_den * die_area - real_area),
                                         avg_w, avg_h, max_fillers);
    const int32_t NF = fspec.count;
    const int32_t total_objs = N + NF;
    const double f_a = fspec.w * fspec.h;
    const double f_sw = std::max(fspec.w, min_stretch_w);
    const double f_sh = std::max(fspec.h, min_stretch_h);
    const double f_hw = 0.5 * f_sw, f_hh = 0.5 * f_sh;
    const double f_sc = (f_a > 0.0) ? (f_a / (f_sw * f_sh)) : 0.0;

    std::vector<double> pin_off_x(P), pin_off_y(P);
    for (int32_t p = 0; p < P; ++p) {
        const auto& np = design.net_pins[p];
        const auto ot = design.pinOffset(np.inst_id, np.pin_id, Die::Top);
        const auto ob = design.pinOffset(np.inst_id, np.pin_id, Die::Bottom);
        const double dxt = (ot.dx - 0.5 * design.cellW(np.inst_id, Die::Top)) * S;
        const double dyt = (ot.dy - 0.5 * design.cellH(np.inst_id, Die::Top)) * S;
        const double dxb = (ob.dx - 0.5 * design.cellW(np.inst_id, Die::Bottom)) * S;
        const double dyb = (ob.dy - 0.5 * design.cellH(np.inst_id, Die::Bottom)) * S;
        pin_off_x[p] = shrink * (f_est * dxt + (1.0 - f_est) * dxb);
        pin_off_y[p] = shrink * (f_est * dyt + (1.0 - f_est) * dyb);
    }

    const InstToPinMap inst_to_pin = buildInstToPinMap(design);
    std::vector<double> wl_precond(N, 1.0);
    for (int32_t i = 0; i < N; ++i) {
        wl_precond[i] = std::max(1.0, static_cast<double>(inst_to_pin.start[i + 1] - inst_to_pin.start[i]));
    }

    std::mt19937 rng(params.seed + 555);
    std::uniform_real_distribution<double> u_small(-0.01, 0.01);
    std::uniform_real_distribution<double> u_unit(0.0, 1.0);
    std::vector<double> x(total_objs), y(total_objs);
    for (int32_t i = 0; i < N; ++i) {
        x[i] = std::clamp(0.5 * W + u_small(rng) * W, 0.5 * cw[i], W - 0.5 * cw[i]);
        y[i] = std::clamp(0.5 * H + u_small(rng) * H, 0.5 * ch[i], H - 0.5 * ch[i]);
    }
    for (int32_t k = 0; k < NF; ++k) {
        samplePerimeterRing(rng, W, H, fspec.w, fspec.h,
                            real_area / std::max(1e-12, die_area),
                            x[N + k], y[N + k]);
    }

    auto clampAll = [&](std::vector<double>& cx, std::vector<double>& cy) {
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            cx[i] = std::clamp(cx[i], 0.5 * cw[i], W - 0.5 * cw[i]);
            cy[i] = std::clamp(cy[i], 0.5 * ch[i], H - 0.5 * ch[i]);
        }
        for (int32_t k = 0; k < NF; ++k) {
            cx[N + k] = std::clamp(cx[N + k], 0.5 * fspec.w, W - 0.5 * fspec.w);
            cy[N + k] = std::clamp(cy[N + k], 0.5 * fspec.h, H - 0.5 * fspec.h);
        }
    };

    ElectrostaticField2D field(nx, ny, W, H);
    std::vector<double> rho(n_bins), ex(n_bins), ey(n_bins);
    const int n_threads = std::max(1, omp_get_max_threads());
    std::vector<std::vector<double>> rho_tls(n_threads, std::vector<double>(n_bins, 0.0));

    std::vector<double> pin_gx(P, 0.0), pin_gy(P, 0.0);
    std::vector<double> wl_gx(N, 0.0), wl_gy(N, 0.0);
    std::vector<double> den_gx(total_objs, 0.0), den_gy(total_objs, 0.0);

    double cur_hpwl = 0.0, cur_ovf = 1.0, lam = 0.0;
    const double gamma_min_s1 = 0.36 * params.gamma_scale * bw;
    const double gamma_max_s1 = std::max(3.8 * params.gamma_scale * bw, 0.020 * params.gamma_scale);
    double gamma = gamma_max_s1;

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

            double xs_s[64], ys_s[64], gxs_s[64], gys_s[64];
            std::vector<double> heap;
            double *xs = xs_s, *ys = ys_s, *gxs = gxs_s, *gys = gys_s;
            if (deg > 64) {
                heap.resize(static_cast<size_t>(deg) * 4);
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

        // Real-only density first
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            auto& r = rho_tls[tid];
            std::fill(r.begin(), r.end(), 0.0);
#pragma omp for schedule(static)
            for (int32_t i = 0; i < N; ++i) {
                addBoxToDensity(cx[i], cy[i], chw[i], chh[i], csc[i] * inv_bin_area,
                                nx, ny, inv_bw, inv_bh, bw, bh, r.data());
            }
        }
        double ovf_area = 0.0;
        const double bin_area = bw * bh;
#pragma omp parallel for reduction(+ : ovf_area) schedule(static)
        for (size_t b = 0; b < n_bins; ++b) {
            double s = 0.0;
            for (int t = 0; t < n_threads; ++t) s += rho_tls[t][b];
            rho[b] = s;
            if (s > target_den) ovf_area += (s - target_den) * bin_area;
        }
        cur_ovf = ovf_area / std::max(1e-12, real_area);

        // Add fillers
        if (NF > 0) {
#pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                auto& r = rho_tls[tid];
                std::fill(r.begin(), r.end(), 0.0);
#pragma omp for schedule(static)
                for (int32_t k = 0; k < NF; ++k) {
                    addBoxToDensity(cx[N + k], cy[N + k], f_hw, f_hh, f_sc * inv_bin_area,
                                    nx, ny, inv_bw, inv_bh, bw, bh, r.data());
                }
            }
#pragma omp parallel for schedule(static)
            for (size_t b = 0; b < n_bins; ++b) {
                double s = 0.0;
                for (int t = 0; t < n_threads; ++t) s += rho_tls[t][b];
                rho[b] += s;
            }
        }

        field.solve(rho, ex, ey, nullptr);

#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            double fx = 0.0, fy = 0.0, dummy = 0.0;
            integrateField(cx[i], cy[i], chw[i], chh[i], csc[i],
                           nx, ny, inv_bw, inv_bh, bw, bh, ex.data(), ey.data(), nullptr, fx, fy, dummy);
            den_gx[i] = -fx;
            den_gy[i] = -fy;
        }
#pragma omp parallel for schedule(static) if (NF > 1000)
        for (int32_t k = 0; k < NF; ++k) {
            double fx = 0.0, fy = 0.0, dummy = 0.0;
            integrateField(cx[N + k], cy[N + k], f_hw, f_hh, f_sc,
                           nx, ny, inv_bw, inv_bh, bw, bh, ex.data(), ey.data(), nullptr, fx, fy, dummy);
            den_gx[N + k] = -fx;
            den_gy[N + k] = -fy;
        }

        if (init_lam) {
            double wn = 0.0, dn = 0.0;
            for (int32_t i = 0; i < N; ++i) {
                wn += std::abs(wl_gx[i]) + std::abs(wl_gy[i]);
                dn += std::abs(den_gx[i]) + std::abs(den_gy[i]);
            }
            lam = params.init_den_ratio * wn / std::max(1e-18, dn);
        }

        const double den_pre_scale = params.late_sharpen_gamma
            ? std::max(0.0078, 1.0 * bw)
            : std::max(0.008, 1.5 * gamma);
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const double pre = 1.0 / std::max(1.0, wl_precond[i] + lam * ca[i] * den_pre_scale);
            out_gx[i] = (wl_gx[i] + lam * den_gx[i]) * pre;
            out_gy[i] = (wl_gy[i] + lam * den_gy[i]) * pre;
        }
#pragma omp parallel for schedule(static) if (NF > 1000)
        for (int32_t k = 0; k < NF; ++k) {
            const double pre = 1.0 / std::max(1.0, lam * f_a * den_pre_scale);
            out_gx[N + k] = (lam * den_gx[N + k]) * pre;
            out_gy[N + k] = (lam * den_gy[N + k]) * pre;
        }
    };

    std::vector<double> vx = x, vy = y;
    std::vector<double> x_prev = x, y_prev = y;
    std::vector<double> gx(total_objs, 0.0), gy(total_objs, 0.0);
    std::vector<double> gx_prev(total_objs, 0.0), gy_prev(total_objs, 0.0);

    evalGrad(vx, vy, true, gx, gy);

    double ak = 1.0;
    double step_size = 0.005;
    double prev_hpwl = cur_hpwl;
    const double ref_dhpwl = std::max(1.0, 0.025 * design.dieW() * std::sqrt(static_cast<double>(M)));

    for (int32_t i = 0; i < total_objs; ++i) {
        x[i] = vx[i] - step_size * gx[i];
        y[i] = vy[i] - step_size * gy[i];
    }
    clampAll(x, y);
    gx_prev = gx; gy_prev = gy;
    x_prev = vx;  y_prev = vy;
    vx = x; vy = y;

    for (int iter = 1; iter <= params.max_iters_stage1; ++iter) {
        if (params.late_sharpen_gamma) {
            const double coef = std::clamp(20.0 * (cur_ovf - 0.10), -1.0, 1.0);
            gamma = (1.2 * params.gamma_scale * bw) * std::pow(10.0, 0.5 * coef);
        } else {
            const double t_ovf = std::clamp((cur_ovf - 0.04) / 0.86, 0.0, 1.0);
            gamma = gamma_min_s1 * std::pow(gamma_max_s1 / gamma_min_s1, t_ovf);
        }

        evalGrad(vx, vy, false, gx, gy);

        double dv2 = 0.0, dg2 = 0.0;
#pragma omp parallel for reduction(+ : dv2, dg2) schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const double dx = vx[i] - x_prev[i];
            const double dy = vy[i] - y_prev[i];
            const double dgx = gx[i] - gx_prev[i];
            const double dgy = gy[i] - gy_prev[i];
            dv2 += dx * dx + dy * dy;
            dg2 += dgx * dgx + dgy * dgy;
        }
        if (dv2 > 1e-24 && dg2 > 1e-24) {
            const double lip_step = std::sqrt(dv2 / dg2);
            step_size = std::clamp(std::min(lip_step, 1.35 * step_size), 1e-4, 0.04);
        }

        const double ak_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * ak * ak));
        const double beta = (ak - 1.0) / ak_next;

        std::vector<double> x_next(total_objs), y_next(total_objs);
        const double max_disp = 0.022;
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

        const double dhpwl = cur_hpwl - prev_hpwl;
        double mu = std::clamp(std::pow(1.05, 1.0 - dhpwl / ref_dhpwl), 1.005, 1.06);
        lam *= mu;
        prev_hpwl = cur_hpwl;

        if (params.verbose && (iter % 50 == 0 || iter == 1)) {
            std::printf("  [Shrunk2D] iter=%3d HPWL=%.0f ovf=%.3f step=%.4f lam=%.2e\n",
                        iter, cur_hpwl, cur_ovf, step_size, lam);
        }
        if (iter >= 50 && cur_ovf < params.stop_overflow) {
            if (params.verbose) {
                std::printf("  [Shrunk2D] converged at iter=%d HPWL=%.0f ovf=%.3f\n",
                            iter, cur_hpwl, cur_ovf);
            }
            break;
        }
    }

    GlobalPlacementState out;
    out.core = core;
    out.x.resize(N);
    out.y.resize(N);
    out.z.assign(N, f_est);
    out.tx.assign(M, 0.5 * (design.die_lx + design.die_ux));
    out.ty.assign(M, 0.5 * (design.die_ly + design.die_uy));
    for (int32_t i = 0; i < N; ++i) {
        out.x[i] = origin_x + x[i] / S;
        out.y[i] = origin_y + y[i] / S;
    }
    return out;
}

}  // namespace placer3d
