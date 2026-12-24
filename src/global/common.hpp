#pragma once

#include "placer3d/design.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace placer3d::global_detail {

inline int chooseBinDim(int32_t num_insts, int override_dim) {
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

inline InstToPinMap buildInstToPinMap(const Design& d) {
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
// Specializes deg <= 1 and deg == 2, uses stack buffers for deg <= 64,
// and thread-local scratch buffers for high-degree nets to avoid per-net heap churn.
inline double computeWA1D(const double* vals, double* grads, int k, double inv_gamma) {
    if (k <= 1) {
        if (k == 1) grads[0] = 0.0;
        return 0.0;
    }
    if (k == 2) {
        const double v0 = vals[0], v1 = vals[1];
        if (v0 == v1) {
            grads[0] = 0.0;
            grads[1] = 0.0;
            return 0.0;
        }
        const bool swapped = (v0 > v1);
        const double vmin = swapped ? v1 : v0;
        const double vmax = swapped ? v0 : v1;
        const double diff = vmax - vmin;
        const double e = std::exp(-diff * inv_gamma);
        const double sp = 1.0 + e;
        const double inv_sp = 1.0 / sp;
        const double wp = (vmax + vmin * e) * inv_sp;
        const double wm = (vmin + vmax * e) * inv_sp;
        const double g_max = (inv_sp * (1.0 + (vmax - wp) * inv_gamma)) -
                             ((e * inv_sp) * (1.0 - (vmax - wm) * inv_gamma));
        const double g_min = -g_max;
        if (swapped) {
            grads[0] = g_max;
            grads[1] = g_min;
        } else {
            grads[0] = g_min;
            grads[1] = g_max;
        }
        return diff;
    }

    double vmin = vals[0], vmax = vals[0];
    for (int i = 1; i < k; ++i) {
        if (vals[i] < vmin) vmin = vals[i];
        if (vals[i] > vmax) vmax = vals[i];
    }
    double sp = 0.0, tp = 0.0, sm = 0.0, tm = 0.0;
    double ep_stack[64], em_stack[64];
    double* ep = ep_stack;
    double* em = em_stack;
    if (k > 64) {
        thread_local std::vector<double> ep_heap, em_heap;
        if (static_cast<int>(ep_heap.size()) < k) {
            ep_heap.resize(k);
            em_heap.resize(k);
        }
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

// Accumulate stretched box overlap density of one object into 2D grid rho (size nx*ny).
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

// Integrate 2D electric field (ex, ey) and optional potential phi over stretched box.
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

inline FillerSpec makeFillers(double total_filler_area, double avg_w, double avg_h, int max_fillers) {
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
    double exact_w = total_filler_area / (cnt * avg_h);
    fs.count = cnt;
    fs.w = exact_w;
    fs.h = avg_h;
    return fs;
}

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

inline void projectZFeasible(std::vector<double>& z,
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

inline std::vector<double> buildHyperedgeWLPrecond(const Design& d) {
    const int32_t N = d.numInsts();
    std::vector<double> pre(N, 0.0);
    for (int32_t i = 0; i < N; ++i) {
        double s = 0.0;
        for (int32_t ip = d.inst_pin_start[i]; ip < d.inst_pin_start[i + 1]; ++ip) {
            const int32_t deg = d.netDegree(d.inst_pins[ip].net_id);
            if (deg >= 2) {
                s += 1.0 / static_cast<double>(deg - 1);
            }
        }
        pre[i] = std::max(0.1, s);
    }
    return pre;
}

// RePlAce / DREAMPlace density multiplier update allowing gentle back-off early
// while preventing limit cycles below ovf = 0.25.
inline double updateDensityMultiplierDreamPlace(double cur_hpwl, double prev_hpwl,
                                                  double ref_dhpwl, double cur_ovf) noexcept {
    const double dhpwl = cur_hpwl - prev_hpwl;
    const double mu_min = (cur_ovf >= 0.25) ? 0.97 : 1.003;
    return std::clamp(std::pow(1.04, 1.0 - dhpwl / std::max(1.0, ref_dhpwl)), mu_min, 1.04);
}

// Compute WA smoothing gamma from overflow using DREAMPlace-style log schedule.
inline double computeGammaDreamPlace(double ovf, double bw, double gamma_scale) noexcept {
    const double coef = std::clamp(20.0 * (ovf - 0.10), -1.0, 1.0);
    return (1.6 * gamma_scale * bw) * std::pow(10.0, 0.65 * coef);
}

// Adaptive optimization controller monitoring overflow reduction rate and HPWL progression.
struct AdaptiveScheduleState {
    double prev_ovf = 1.0;
    int stagnant_iters = 0;
    double gamma_tighten = 1.0;

    double updateDensityMultiplier(double cur_hpwl, double prev_hpwl, double ref_dhpwl,
                                   double cur_ovf, bool enabled) {
        const double dhpwl = cur_hpwl - prev_hpwl;
        double mu = std::clamp(std::pow(1.05, 1.0 - dhpwl / ref_dhpwl), 1.005, 1.06);
        if (!enabled) {
            prev_ovf = cur_ovf;
            return mu;
        }
        const double ovf_drop = prev_ovf - cur_ovf;
        if (ovf_drop < 0.0015 && cur_ovf > 0.08) {
            ++stagnant_iters;
            if (stagnant_iters >= 8) {
                mu = std::min(1.09, mu * 1.025);
                gamma_tighten = std::max(0.75, gamma_tighten * 0.98);
            }
        } else {
            stagnant_iters = 0;
            if (ovf_drop > 0.015) {
                mu = std::max(1.004, mu * 0.992);
            }
        }
        prev_ovf = cur_ovf;
        return mu;
    }
};

}  // namespace placer3d::global_detail
