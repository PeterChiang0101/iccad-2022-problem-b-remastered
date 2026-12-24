#include "placer3d/global_placer.hpp"
#include "placer3d/fft2d.hpp"
#include "global/common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <omp.h>
#include <random>
#include <vector>

namespace placer3d {

using namespace global_detail;

GlobalPlacementState runStage1Shrunk2D(const Design& design,
                                       const GlobalPlacerParams& params) {
    const int32_t N = design.numInsts();
    const int32_t M = design.numNets();
    const int32_t P = design.numPins();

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

    std::mt19937 rng(params.seed + 555);
    std::uniform_real_distribution<double> u_small(-0.01, 0.01);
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
    double gamma = dp_opt ? computeGammaDreamPlace(1.0, bw, params.gamma_scale) : gamma_max_s1;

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

        const double den_pre_scale = dp_opt
            ? (params.den_pre_alpha * std::max(gamma, bw))
            : (params.late_sharpen_gamma
                ? std::max(0.0078, 1.0 * bw)
                : std::max(0.008, 1.5 * gamma));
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
    double step_size = dp_opt ? 0.002 : 0.005;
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
        : (dp_opt ? std::max(0.012, 6.0 * bw) : 0.022);

    int iters_done = 0;
    for (int iter = 1; iter <= params.max_iters_stage1; ++iter) {
        iters_done = iter;
        if (dp_opt) {
            gamma = computeGammaDreamPlace(cur_ovf, bw, params.gamma_scale);
        } else if (params.late_sharpen_gamma) {
            const double coef = std::clamp(20.0 * (cur_ovf - 0.10), -1.0, 1.0);
            gamma = (1.2 * params.gamma_scale * bw) * std::pow(10.0, 0.5 * coef);
        } else {
            const double t_ovf = std::clamp((cur_ovf - 0.04) / 0.86, 0.0, 1.0);
            gamma = gamma_min_s1 * std::pow(gamma_max_s1 / gamma_min_s1, t_ovf);
        }

        if (!dp_opt || iter == 1) {
            evalGrad(vx, vy, false, gx, gy);
        }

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
            step_size = std::clamp(std::min(lip_step, 1.35 * step_size), 1e-4, dp_opt ? 0.03 : 0.04);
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
            double alpha_k = step_size;
            for (int bt = 0; bt < 2; ++bt) {
                takeStep(alpha_k);
                evalGrad(x_next, y_next, false, gx_tmp, gy_tmp);
                double ldv2 = 0.0, ldg2 = 0.0;
#pragma omp parallel for reduction(+ : ldv2, ldg2) schedule(static) if (N > 2000)
                for (int32_t i = 0; i < N; ++i) {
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
                        step_size = std::clamp(std::min(est_lip, 1.35 * alpha_k), 1e-4, 0.03);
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

        const double mu = dp_opt
            ? updateDensityMultiplierDreamPlace(cur_hpwl, prev_hpwl, ref_dhpwl, cur_ovf)
            : std::clamp(std::pow(1.05, 1.0 - (cur_hpwl - prev_hpwl) / ref_dhpwl), 1.005, 1.06);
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
    out.iters_stage1 = iters_done;
    out.final_ovf_stage1 = cur_ovf;
    for (int32_t i = 0; i < N; ++i) {
        out.x[i] = origin_x + x[i] / S;
        out.y[i] = origin_y + y[i] / S;
    }
    return out;
}

}  // namespace placer3d
