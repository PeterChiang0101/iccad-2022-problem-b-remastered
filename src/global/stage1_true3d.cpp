#include "placer3d/global_placer.hpp"
#include "placer3d/fft2d.hpp"
#include "placer3d/fft3d.hpp"
#include "global/common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <omp.h>
#include <random>
#include <vector>

namespace placer3d {

using namespace global_detail;

namespace {

inline double evalBiSpan1D(double t_lo, double t_hi, bool t_has,
                           double b_lo, double b_hi, bool b_has,
                           bool use_bihpwl) noexcept {
    if (!t_has && !b_has) return 0.0;
    if (t_has && !b_has) return t_hi - t_lo;
    if (!t_has && b_has) return b_hi - b_lo;
    const double full_span = std::max(t_hi, b_hi) - std::min(t_lo, b_lo);
    if (!use_bihpwl) return full_span;
    return std::max(full_span, (t_hi - t_lo) + (b_hi - b_lo));
}

struct Top2Box1D {
    double min1 = std::numeric_limits<double>::infinity();
    double min2 = std::numeric_limits<double>::infinity();
    int32_t min1_idx = -1;
    double max1 = -std::numeric_limits<double>::infinity();
    double max2 = -std::numeric_limits<double>::infinity();
    int32_t max1_idx = -1;

    inline void add(int32_t idx, double lo, double hi) noexcept {
        if (lo < min1) {
            min2 = min1;
            min1 = lo;
            min1_idx = idx;
        } else if (lo < min2) {
            min2 = lo;
        }
        if (hi > max1) {
            max2 = max1;
            max1 = hi;
            max1_idx = idx;
        } else if (hi > max2) {
            max2 = hi;
        }
    }

    inline void exclude(int32_t idx, double& out_lo, double& out_hi) const noexcept {
        out_lo = (idx == min1_idx) ? min2 : min1;
        out_hi = (idx == max1_idx) ? max2 : max1;
    }
};

struct UniqueNetCSR {
    std::vector<int32_t> net_start;
    std::vector<UniqueNetInst> uinsts;
    std::vector<int32_t> inst_start;
    std::vector<int32_t> inst_uindices;  // indices into uinsts
};

UniqueNetCSR buildUniqueNetCSR(const Design& d, double S) {
    const int32_t M = d.numNets();
    const int32_t N = d.numInsts();
    UniqueNetCSR csr;
    csr.net_start.assign(M + 1, 0);
    csr.uinsts.reserve(d.numPins());

    // Build per-net unique-instance entries merging duplicate pins on the same instance.
    std::vector<int32_t> local_idx;
    for (int32_t n = 0; n < M; ++n) {
        csr.net_start[n] = static_cast<int32_t>(csr.uinsts.size());
        const int32_t p0 = d.net_pin_start[n];
        const int32_t p1 = d.net_pin_start[n + 1];
        const int32_t deg = p1 - p0;
        if (deg <= 0) continue;

        // Collect (inst_id, pin_id) and sort by inst_id (small nets stay fast in place)
        std::vector<std::pair<int32_t, int32_t>> items;
        items.reserve(deg);
        for (int32_t p = p0; p < p1; ++p) {
            items.emplace_back(d.net_pins[p].inst_id, d.net_pins[p].pin_id);
        }
        std::sort(items.begin(), items.end());

        size_t i = 0;
        while (i < items.size()) {
            const int32_t inst = items[i].first;
            const double hwt = 0.5 * d.cellW(inst, Die::Top);
            const double hht = 0.5 * d.cellH(inst, Die::Top);
            const double hwb = 0.5 * d.cellW(inst, Die::Bottom);
            const double hhb = 0.5 * d.cellH(inst, Die::Bottom);

            UniqueNetInst u;
            u.inst_id = inst;
            constexpr double INF = std::numeric_limits<double>::infinity();
            u.min_dxt = u.min_dyt = u.min_dxb = u.min_dyb = INF;
            u.max_dxt = u.max_dyt = u.max_dxb = u.max_dyb = -INF;

            while (i < items.size() && items[i].first == inst) {
                const int32_t pid = items[i].second;
                const auto ot = d.pinOffset(inst, pid, Die::Top);
                const auto ob = d.pinOffset(inst, pid, Die::Bottom);
                const double dxt = (ot.dx - hwt) * S;
                const double dyt = (ot.dy - hht) * S;
                const double dxb = (ob.dx - hwb) * S;
                const double dyb = (ob.dy - hhb) * S;
                u.min_dxt = std::min(u.min_dxt, dxt);
                u.max_dxt = std::max(u.max_dxt, dxt);
                u.min_dyt = std::min(u.min_dyt, dyt);
                u.max_dyt = std::max(u.max_dyt, dyt);
                u.min_dxb = std::min(u.min_dxb, dxb);
                u.max_dxb = std::max(u.max_dxb, dxb);
                u.min_dyb = std::min(u.min_dyb, dyb);
                u.max_dyb = std::max(u.max_dyb, dyb);
                ++i;
            }
            csr.uinsts.push_back(u);
        }
    }
    csr.net_start[M] = static_cast<int32_t>(csr.uinsts.size());

    std::vector<int32_t> deg(N, 0);
    for (const auto& u : csr.uinsts) ++deg[u.inst_id];
    csr.inst_start.assign(N + 1, 0);
    for (int32_t i = 0; i < N; ++i) csr.inst_start[i + 1] = csr.inst_start[i] + deg[i];
    csr.inst_uindices.resize(csr.inst_start[N]);
    std::vector<int32_t> cur = csr.inst_start;
    for (int32_t idx = 0; idx < static_cast<int32_t>(csr.uinsts.size()); ++idx) {
        csr.inst_uindices[cur[csr.uinsts[idx].inst_id]++] = idx;
    }
    return csr;
}

inline double computeNetBiHPWLAndFDAImpl(const UniqueNetInst* uinsts,
                                         int32_t count,
                                         const double* cx,
                                         const double* cy,
                                         const uint8_t* delta,
                                         double z_max,
                                         bool use_bihpwl,
                                         bool use_fda,
                                         double fda_weight,
                                         double* out_gz) {
    if (count <= 0) return 0.0;
    Top2Box1D tx, ty, bx, by;
    int32_t tc = 0, bc = 0;

    for (int32_t k = 0; k < count; ++k) {
        const auto& u = uinsts[k];
        const double x = cx[u.inst_id];
        const double y = cy[u.inst_id];
        if (delta[u.inst_id]) {
            ++tc;
            tx.add(k, x + u.min_dxt, x + u.max_dxt);
            ty.add(k, y + u.min_dyt, y + u.max_dyt);
        } else {
            ++bc;
            bx.add(k, x + u.min_dxb, x + u.max_dxb);
            by.add(k, y + u.min_dyb, y + u.max_dyb);
        }
    }

    const double cur_w =
        evalBiSpan1D(tx.min1, tx.max1, tc > 0, bx.min1, bx.max1, bc > 0, use_bihpwl) +
        evalBiSpan1D(ty.min1, ty.max1, tc > 0, by.min1, by.max1, bc > 0, use_bihpwl);

    if (!use_fda || out_gz == nullptr) return cur_w;
    if (count == 1) {
        out_gz[0] = 0.0;
        return cur_w;
    }

    const double fda_scale = fda_weight * (4.0 / z_max);
    for (int32_t k = 0; k < count; ++k) {
        const auto& u = uinsts[k];
        const int32_t id = u.inst_id;
        const bool is_top = (delta[id] != 0);
        const double x = cx[id];
        const double y = cy[id];

        int32_t tc_ex = tc, bc_ex = bc;
        double tlx_ex = tx.min1, tux_ex = tx.max1, tly_ex = ty.min1, tuy_ex = ty.max1;
        double blx_ex = bx.min1, bux_ex = bx.max1, bly_ex = by.min1, buy_ex = by.max1;

        if (is_top) {
            --tc_ex;
            tx.exclude(k, tlx_ex, tux_ex);
            ty.exclude(k, tly_ex, tuy_ex);
        } else {
            --bc_ex;
            bx.exclude(k, blx_ex, bux_ex);
            by.exclude(k, bly_ex, buy_ex);
        }

        // Evaluate exact BiHPWL (or Plain HPWL if !use_bihpwl) when instance u is on Top
        const double ut_lx = x + u.min_dxt, ut_ux = x + u.max_dxt;
        const double ut_ly = y + u.min_dyt, ut_uy = y + u.max_dyt;
        const double t1_lx = (tc_ex > 0) ? std::min(tlx_ex, ut_lx) : ut_lx;
        const double t1_ux = (tc_ex > 0) ? std::max(tux_ex, ut_ux) : ut_ux;
        const double t1_ly = (tc_ex > 0) ? std::min(tly_ex, ut_ly) : ut_ly;
        const double t1_uy = (tc_ex > 0) ? std::max(tuy_ex, ut_uy) : ut_uy;
        const double w_top =
            evalBiSpan1D(t1_lx, t1_ux, true, blx_ex, bux_ex, bc_ex > 0, use_bihpwl) +
            evalBiSpan1D(t1_ly, t1_uy, true, bly_ex, buy_ex, bc_ex > 0, use_bihpwl);

        // Evaluate exact BiHPWL (or Plain HPWL if !use_bihpwl) when instance u is on Bottom
        const double ub_lx = x + u.min_dxb, ub_ux = x + u.max_dxb;
        const double ub_ly = y + u.min_dyb, ub_uy = y + u.max_dyb;
        const double b0_lx = (bc_ex > 0) ? std::min(blx_ex, ub_lx) : ub_lx;
        const double b0_ux = (bc_ex > 0) ? std::max(bux_ex, ub_ux) : ub_ux;
        const double b0_ly = (bc_ex > 0) ? std::min(bly_ex, ub_ly) : ub_ly;
        const double b0_uy = (bc_ex > 0) ? std::max(buy_ex, ub_uy) : ub_uy;
        const double w_bot =
            evalBiSpan1D(tlx_ex, tux_ex, tc_ex > 0, b0_lx, b0_ux, true, use_bihpwl) +
            evalBiSpan1D(tly_ex, tuy_ex, tc_ex > 0, b0_ly, b0_uy, true, use_bihpwl);

        out_gz[k] = fda_scale * (w_top - w_bot);
    }
    return cur_w;
}

// Accumulate stretched 3D box overlap density into grid rho (plane-major: (l*ny + k)*nx + j).
// z_lo..z_hi occupies [cz, cz + cell_d]. Weight is already scaled by real_vol / (stretched_vol * bin_vol).
inline void addBoxToDensity3D(double cx, double cy, double cz,
                              double hw, double hh, double cell_d, double weight,
                              int nx, int ny, int nz,
                              double inv_bw, double inv_bh, double inv_bd,
                              double bw, double bh, double bd, double* rho) {
    if (weight <= 0.0) return;
    const double lx = cx - hw, rx = cx + hw;
    const double ly = cy - hh, ry = cy + hh;
    const double lz = cz,      rz = cz + cell_d;

    int j0 = std::clamp(static_cast<int>(std::floor(lx * inv_bw)), 0, nx - 1);
    int j1 = std::clamp(static_cast<int>(std::floor(rx * inv_bw)), 0, nx - 1);
    int k0 = std::clamp(static_cast<int>(std::floor(ly * inv_bh)), 0, ny - 1);
    int k1 = std::clamp(static_cast<int>(std::floor(ry * inv_bh)), 0, ny - 1);
    int l0 = std::clamp(static_cast<int>(std::floor(lz * inv_bd)), 0, nz - 1);
    int l1 = std::clamp(static_cast<int>(std::floor(rz * inv_bd)), 0, nz - 1);

    const size_t plane = static_cast<size_t>(nx) * ny;
    for (int l = l0; l <= l1; ++l) {
        const double bz0 = l * bd;
        const double ovz = std::min(rz, bz0 + bd) - std::max(lz, bz0);
        if (ovz <= 0.0) continue;
        const double wz = weight * ovz;
        const size_t l_off = static_cast<size_t>(l) * plane;
        for (int k = k0; k <= k1; ++k) {
            const double by0 = k * bh;
            const double ovy = std::min(ry, by0 + bh) - std::max(ly, by0);
            if (ovy <= 0.0) continue;
            const double wzy = wz * ovy;
            double* row = rho + l_off + static_cast<size_t>(k) * nx;
            for (int j = j0; j <= j1; ++j) {
                const double bx0 = j * bw;
                const double ovx = std::min(rx, bx0 + bw) - std::max(lx, bx0);
                if (ovx > 0.0) row[j] += wzy * ovx;
            }
        }
    }
}

inline void addBoxToDensity3DAtomic(double cx, double cy, double cz,
                                    double hw, double hh, double cell_d, double weight,
                                    int nx, int ny, int nz,
                                    double inv_bw, double inv_bh, double inv_bd,
                                    double bw, double bh, double bd, double* rho) {
    if (weight <= 0.0) return;
    const double lx = cx - hw, rx = cx + hw;
    const double ly = cy - hh, ry = cy + hh;
    const double lz = cz,      rz = cz + cell_d;

    int j0 = std::clamp(static_cast<int>(std::floor(lx * inv_bw)), 0, nx - 1);
    int j1 = std::clamp(static_cast<int>(std::floor(rx * inv_bw)), 0, nx - 1);
    int k0 = std::clamp(static_cast<int>(std::floor(ly * inv_bh)), 0, ny - 1);
    int k1 = std::clamp(static_cast<int>(std::floor(ry * inv_bh)), 0, ny - 1);
    int l0 = std::clamp(static_cast<int>(std::floor(lz * inv_bd)), 0, nz - 1);
    int l1 = std::clamp(static_cast<int>(std::floor(rz * inv_bd)), 0, nz - 1);

    const size_t plane = static_cast<size_t>(nx) * ny;
    for (int l = l0; l <= l1; ++l) {
        const double bz0 = l * bd;
        const double ovz = std::min(rz, bz0 + bd) - std::max(lz, bz0);
        if (ovz <= 0.0) continue;
        const double wz = weight * ovz;
        const size_t l_off = static_cast<size_t>(l) * plane;
        for (int k = k0; k <= k1; ++k) {
            const double by0 = k * bh;
            const double ovy = std::min(ry, by0 + bh) - std::max(ly, by0);
            if (ovy <= 0.0) continue;
            const double wzy = wz * ovy;
            double* row = rho + l_off + static_cast<size_t>(k) * nx;
            for (int j = j0; j <= j1; ++j) {
                const double bx0 = j * bw;
                const double ovx = std::min(rx, bx0 + bw) - std::max(lx, bx0);
                if (ovx > 0.0) {
                    const double val = wzy * ovx;
#pragma omp atomic
                    row[j] += val;
                }
            }
        }
    }
}

inline void integrateField3D(double cx, double cy, double cz,
                             double hw, double hh, double cell_d, double inv_cell_d_scale,
                             int nx, int ny, int nz,
                             double inv_bw, double inv_bh, double inv_bd,
                             double bw, double bh, double bd,
                             const double* ex, const double* ey, const double* ez,
                             double& out_fx, double& out_fy, double& out_fz) {
    out_fx = out_fy = out_fz = 0.0;
    if (inv_cell_d_scale <= 0.0) return;

    const double lx = cx - hw, rx = cx + hw;
    const double ly = cy - hh, ry = cy + hh;
    const double lz = cz,      rz = cz + cell_d;

    int j0 = std::clamp(static_cast<int>(std::floor(lx * inv_bw)), 0, nx - 1);
    int j1 = std::clamp(static_cast<int>(std::floor(rx * inv_bw)), 0, nx - 1);
    int k0 = std::clamp(static_cast<int>(std::floor(ly * inv_bh)), 0, ny - 1);
    int k1 = std::clamp(static_cast<int>(std::floor(ry * inv_bh)), 0, ny - 1);
    int l0 = std::clamp(static_cast<int>(std::floor(lz * inv_bd)), 0, nz - 1);
    int l1 = std::clamp(static_cast<int>(std::floor(rz * inv_bd)), 0, nz - 1);

    const size_t plane = static_cast<size_t>(nx) * ny;
    for (int l = l0; l <= l1; ++l) {
        const double bz0 = l * bd;
        const double ovz = std::min(rz, bz0 + bd) - std::max(lz, bz0);
        if (ovz <= 0.0) continue;
        const double sz = inv_cell_d_scale * ovz;
        const size_t l_off = static_cast<size_t>(l) * plane;
        for (int k = k0; k <= k1; ++k) {
            const double by0 = k * bh;
            const double ovy = std::min(ry, by0 + bh) - std::max(ly, by0);
            if (ovy <= 0.0) continue;
            const double szy = sz * ovy;
            const size_t row_off = l_off + static_cast<size_t>(k) * nx;
            for (int j = j0; j <= j1; ++j) {
                const double bx0 = j * bw;
                const double ovx = std::min(rx, bx0 + bw) - std::max(lx, bx0);
                if (ovx > 0.0) {
                    const double w = szy * ovx;
                    const size_t idx = row_off + j;
                    out_fx += w * ex[idx];
                    out_fy += w * ey[idx];
                    out_fz += w * ez[idx];
                }
            }
        }
    }
}

int roundPow2Clamped(int v, int lo, int hi) {
    int p = lo;
    while (p < v && p < hi) p <<= 1;
    return std::clamp(p, lo, hi);
}

}  // namespace

double computeNetBiHPWLAndFDA(const std::vector<UniqueNetInst>& uinsts,
                               const std::vector<double>& cx,
                               const std::vector<double>& cy,
                               const std::vector<uint8_t>& delta,
                               double z_max,
                               bool use_bihpwl,
                               bool use_fda,
                               double fda_weight,
                               std::vector<double>& out_gz) {
    out_gz.assign(uinsts.size(), 0.0);
    return computeNetBiHPWLAndFDAImpl(uinsts.data(),
                                      static_cast<int32_t>(uinsts.size()),
                                      cx.data(), cy.data(), delta.data(),
                                      z_max, use_bihpwl, use_fda, fda_weight,
                                      out_gz.data());
}

GlobalPlacementState runStage1True3D(const Design& design,
                                     const GlobalPlacerParams& params) {
    const int32_t N = design.numInsts();
    const int32_t M = design.numNets();
    const int32_t P = design.numPins();

    const double S = 1.0 / static_cast<double>(std::max(design.dieW(), design.dieH()));
    const double W = design.dieW() * S;
    const double H = design.dieH() * S;
    const double die_area = W * H;

    const bool use_3d = params.use_3d_fft;
    const bool free_z = (params.true3d_free_z && use_3d);
    const bool dp_opt = params.dreamplace_opt;
    const int nz = use_3d ? roundPow2Clamped(params.nz_bins, 2, 32) : 1;
    int nx = chooseBinDim(N, params.bin_dim_override);
    if (use_3d && params.bin_dim_override == 0 && !free_z && nz >= 8 && nx > 256) {
        nx = 256;
    }
    const int ny = nx;

    const double Z = std::max(0.05, params.z_max_ratio * std::sqrt(W * H));
    const double z_half = 0.5 * Z;   // Unified cell depth d = Z/2; cell corner z_i in [0, Z/2]
    const double inv_z_half = 1.0 / z_half;

    const size_t n_bins_2d = static_cast<size_t>(nx) * ny;
    const size_t n_bins_3d = n_bins_2d * static_cast<size_t>(nz);
    const double bw = W / nx;
    const double bh = H / ny;
    const double bd = Z / nz;
    const double inv_bw = 1.0 / bw;
    const double inv_bh = 1.0 / bh;
    const double inv_bd = 1.0 / bd;
    const double inv_bin_area = inv_bw * inv_bh;
    const double inv_bin_vol  = inv_bw * inv_bh * inv_bd;

    const double min_stretch_w = std::sqrt(2.0) * bw;
    const double min_stretch_h = std::sqrt(2.0) * bh;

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

    const double u_top = design.max_util[dieIdx(Die::Top)] / 100.0;
    const double u_bot = design.max_util[dieIdx(Die::Bottom)] / 100.0;
    const double max_area_top = u_top * die_area;
    const double max_area_bot = u_bot * die_area;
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
    const double filler_area_top = free_z
        ? std::max(0.0, (target_den - u_top * 0.995) * die_area)
        : std::max(0.0, target_den * die_area - est_top_area);
    const double filler_area_bot = free_z
        ? std::max(0.0, (target_den - u_bot * 0.995) * die_area)
        : std::max(0.0, target_den * die_area - est_bot_area);
    const FillerSpec fspec_top = makeFillers(filler_area_top, avg_w_top, avg_h_top, max_fillers);
    const FillerSpec fspec_bot = makeFillers(filler_area_bot, avg_w_bot, avg_h_bot, max_fillers);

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

    // Precompute BOTH Top and Bottom pin offsets (dynamic attribute update, Paper Eq. 15)
    std::vector<double> pin_off_xt(P), pin_off_yt(P), pin_off_xb(P), pin_off_yb(P);
    for (int32_t p = 0; p < P; ++p) {
        const auto& np = design.net_pins[p];
        const auto ot = design.pinOffset(np.inst_id, np.pin_id, Die::Top);
        const auto ob = design.pinOffset(np.inst_id, np.pin_id, Die::Bottom);
        pin_off_xt[p] = (ot.dx - 0.5 * design.cellW(np.inst_id, Die::Top)) * S;
        pin_off_yt[p] = (ot.dy - 0.5 * design.cellH(np.inst_id, Die::Top)) * S;
        pin_off_xb[p] = (ob.dx - 0.5 * design.cellW(np.inst_id, Die::Bottom)) * S;
        pin_off_yb[p] = (ob.dy - 0.5 * design.cellH(np.inst_id, Die::Bottom)) * S;
    }

    const InstToPinMap inst_to_pin = buildInstToPinMap(design);
    const UniqueNetCSR ucsr = (params.use_fda || params.use_bihpwl) ? buildUniqueNetCSR(design, S) : UniqueNetCSR{};
    std::vector<double> uinst_gz(ucsr.uinsts.size(), 0.0);

    std::vector<double> wl_precond = dp_opt
        ? buildHyperedgeWLPrecond(design)
        : std::vector<double>(N, 1.0);
    if (!dp_opt) {
        for (int32_t i = 0; i < N; ++i) {
            wl_precond[i] = std::max(1.0, static_cast<double>(inst_to_pin.start[i + 1] - inst_to_pin.start[i]));
        }
    }

    // Initialize coordinates: z stores physical corner in [0, Z/2] when use_3d, else normalized [0, 1]
    std::mt19937 rng(params.seed);
    std::uniform_real_distribution<double> u_small(-0.01, 0.01);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> x(total_objs), y(total_objs), z(N);
    std::vector<uint8_t> delta(N, 0);

    const double z_scale = use_3d ? z_half : 1.0;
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
                z[idx] = std::clamp(0.85 + u_small(rng), 0.70, 0.95) * z_scale;
                cum_top += a_top[idx];
            } else {
                z[idx] = std::clamp(0.15 + u_small(rng), 0.05, 0.30) * z_scale;
            }
        }
    } else if (free_z) {
        // Symmetric initialization around z = Z/4 (matching Liao et al. Fig. 4a)
        std::normal_distribution<double> z_norm_dist(0.5, 0.01);
        for (int32_t i = 0; i < N; ++i) {
            z[i] = std::clamp(z_norm_dist(rng), 0.45, 0.55) * z_scale;
        }
    } else {
        for (int32_t i = 0; i < N; ++i) {
            z[i] = std::clamp(f_init + u_small(rng), 0.02, 0.98) * z_scale;
        }
    }
    for (int32_t i = 0; i < N; ++i) {
        x[i] = std::clamp(0.5 * W + u_small(rng) * W, 0.5 * w_bot[i], W - 0.5 * w_bot[i]);
        y[i] = std::clamp(0.5 * H + u_small(rng) * H, 0.5 * h_bot[i], H - 0.5 * h_bot[i]);
    }
    if (free_z) {
        const double tx_lo = std::min(0.5 * W, 0.5 * fspec_top.w), tx_hi = std::max(tx_lo, W - 0.5 * fspec_top.w);
        const double ty_lo = std::min(0.5 * H, 0.5 * fspec_top.h), ty_hi = std::max(ty_lo, H - 0.5 * fspec_top.h);
        for (int32_t k = 0; k < NT; ++k) {
            x[N + k] = tx_lo + u01(rng) * (tx_hi - tx_lo);
            y[N + k] = ty_lo + u01(rng) * (ty_hi - ty_lo);
        }
        const double bx_lo = std::min(0.5 * W, 0.5 * fspec_bot.w), bx_hi = std::max(bx_lo, W - 0.5 * fspec_bot.w);
        const double by_lo = std::min(0.5 * H, 0.5 * fspec_bot.h), by_hi = std::max(by_lo, H - 0.5 * fspec_bot.h);
        for (int32_t k = 0; k < NB; ++k) {
            x[N + NT + k] = bx_lo + u01(rng) * (bx_hi - bx_lo);
            y[N + NT + k] = by_lo + u01(rng) * (by_hi - by_lo);
        }
    } else {
        for (int32_t k = 0; k < NT; ++k) {
            samplePerimeterRing(rng, W, H, 2.0 * f_hwt, 2.0 * f_hht,
                                est_top_area / std::max(1e-12, die_area), x[N + k], y[N + k]);
        }
        for (int32_t k = 0; k < NB; ++k) {
            samplePerimeterRing(rng, W, H, 2.0 * f_hwb, 2.0 * f_hhb,
                                est_bot_area / std::max(1e-12, die_area), x[N + NT + k], y[N + NT + k]);
        }
    }

    std::vector<double> z_norm_buf(free_z ? 0 : N);
    auto clampCoords = [&](std::vector<double>& cx, std::vector<double>& cy, std::vector<double>& cz) {
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const double cz_c = std::clamp(cz[i], 0.0, z_scale);
            cz[i] = cz_c;
            const double zn = use_3d ? (cz_c * inv_z_half) : cz_c;
            if (!free_z) z_norm_buf[i] = zn;
            const bool is_top = (zn >= 0.5);
            const double hw = free_z ? (0.5 * (is_top ? w_top[i] : w_bot[i]))
                                     : (0.5 * (zn * w_top[i] + (1.0 - zn) * w_bot[i]));
            const double hh = free_z ? (0.5 * (is_top ? h_top[i] : h_bot[i]))
                                     : (0.5 * (zn * h_top[i] + (1.0 - zn) * h_bot[i]));
            cx[i] = std::clamp(cx[i], hw, W - hw);
            cy[i] = std::clamp(cy[i], hh, H - hh);
        }
#pragma omp parallel for schedule(static) if (NT > 2000)
        for (int32_t k = 0; k < NT; ++k) {
            cx[N + k] = std::clamp(cx[N + k], 0.5 * fspec_top.w, W - 0.5 * fspec_top.w);
            cy[N + k] = std::clamp(cy[N + k], 0.5 * fspec_top.h, H - 0.5 * fspec_top.h);
        }
#pragma omp parallel for schedule(static) if (NB > 2000)
        for (int32_t k = 0; k < NB; ++k) {
            cx[N + NT + k] = std::clamp(cx[N + NT + k], 0.5 * fspec_bot.w, W - 0.5 * fspec_bot.w);
            cy[N + NT + k] = std::clamp(cy[N + NT + k], 0.5 * fspec_bot.h, H - 0.5 * fspec_bot.h);
        }
        if (!free_z) {
            projectZFeasible(z_norm_buf, a_top, a_bot, max_area_top, max_area_bot);
#pragma omp parallel for schedule(static) if (N > 2000)
            for (int32_t i = 0; i < N; ++i) {
                cz[i] = z_norm_buf[i] * z_scale;
            }
        }
    };
    clampCoords(x, y, z);

    std::vector<double> vx = x, vy = y, vz = z;
    std::vector<double> x_prev = x, y_prev = y, z_prev = z;
    std::vector<double> gx(total_objs, 0.0), gy(total_objs, 0.0), gz(N, 0.0);
    std::vector<double> gx_prev(total_objs, 0.0), gy_prev(total_objs, 0.0), gz_prev(N, 0.0);

    std::vector<double> pin_gx(P, 0.0), pin_gy(P, 0.0), pin_gz(P, 0.0);
    std::vector<double> wl_gx(N, 0.0), wl_gy(N, 0.0), wl_gz(N, 0.0);
    std::vector<double> den_gx(total_objs, 0.0), den_gy(total_objs, 0.0), den_gz(N, 0.0);

    const int n_threads = std::max(1, omp_get_max_threads());

    // Allocate either 3D FFT buffers or Dual-2D FFT buffers
    ElectrostaticField3D field3d;
    std::vector<double> rho3d, ex3d, ey3d, ez3d;
    std::vector<std::vector<double>> rho3d_tls;

    ElectrostaticField2D field_top, field_bot;
    std::vector<double> rho_top, rho_bot, ex_top, ey_top, phi_top, ex_bot, ey_bot, phi_bot;
    std::vector<std::vector<double>> rho_top_tls, rho_bot_tls;

    const bool use_atomic_3d = use_3d &&
        (static_cast<uint64_t>(n_threads) * static_cast<uint64_t>(n_bins_3d) * sizeof(double) > (256ULL << 20));
    if (use_3d) {
        field3d.init(nx, ny, nz, W, H, Z);
        rho3d.assign(n_bins_3d, 0.0);
        ex3d.assign(n_bins_3d, 0.0);
        ey3d.assign(n_bins_3d, 0.0);
        ez3d.assign(n_bins_3d, 0.0);
        if (!use_atomic_3d) {
            rho3d_tls.assign(n_threads, std::vector<double>(n_bins_3d, 0.0));
        }
    } else {
        field_top.init(nx, ny, W, H);
        field_bot.init(nx, ny, W, H);
        rho_top.assign(n_bins_2d, 0.0); rho_bot.assign(n_bins_2d, 0.0);
        ex_top.assign(n_bins_2d, 0.0);  ey_top.assign(n_bins_2d, 0.0); phi_top.assign(n_bins_2d, 0.0);
        ex_bot.assign(n_bins_2d, 0.0);  ey_bot.assign(n_bins_2d, 0.0); phi_bot.assign(n_bins_2d, 0.0);
        rho_top_tls.assign(n_threads, std::vector<double>(n_bins_2d, 0.0));
        rho_bot_tls.assign(n_threads, std::vector<double>(n_bins_2d, 0.0));
    }

    double cur_hpwl = 0.0, cur_ovf_top = 1.0, cur_ovf_bot = 1.0, cur_ovf_3d = 1.0;
    double lambda_den = 0.0;
    const double gamma_min_xy = 0.40 * params.gamma_scale * bw;
    const double gamma_max_xy = std::max(4.2 * params.gamma_scale * bw, 0.020 * params.gamma_scale);
    double gamma_xy = dp_opt ? computeGammaDreamPlace(1.0, bw, params.gamma_scale) : gamma_max_xy;
    double gamma_z_norm = free_z ? params.gamma_z_ratio : 0.12;
    const double z_wl_w = params.z_wl_weight;
    const double fda_w = params.fda_weight;

    auto evalGrad = [&](const std::vector<double>& cx,
                        const std::vector<double>& cy,
                        const std::vector<double>& cz,
                        double lam,
                        bool init_lam_only,
                        std::vector<double>& out_gx,
                        std::vector<double>& out_gy,
                        std::vector<double>& out_gz) {
        const double inv_gxy = 1.0 / gamma_xy;
        const double inv_gz  = 1.0 / (gamma_z_norm * z_scale);

        // Update tentative binary partition delta = P(z) (Paper Eq. 13)
#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const double zn = use_3d ? (cz[i] * inv_z_half) : cz[i];
            delta[i] = (zn >= 0.5) ? 1 : 0;
        }

        // 1. Bistratal Wirelength + Adaptive Planar Gradients (Def. 4 & 5) + Cutsize WA
        double hpwl_sum = 0.0;
#pragma omp parallel for reduction(+ : hpwl_sum) schedule(dynamic, 128) if (M > 1000)
        for (int32_t n = 0; n < M; ++n) {
            const int32_t p0 = design.net_pin_start[n];
            const int32_t p1 = design.net_pin_start[n + 1];
            const int deg = p1 - p0;
            if (deg <= 1) continue;

            // Thread-local scratch for nets larger than 64 pins
            double xs_s[64], ys_s[64], zs_s[64], gxs_s[64], gys_s[64], gzs_s[64];
            double tx_s[64], ty_s[64], bx_s[64], by_s[64];
            double gtx_s[64], gty_s[64], gbx_s[64], gby_s[64];
            int32_t tp_s[64], bp_s[64];
            double *xs = xs_s, *ys = ys_s, *zs = zs_s, *gxs = gxs_s, *gys = gys_s, *gzs = gzs_s;
            double *tx = tx_s, *ty = ty_s, *bx = bx_s, *by = by_s;
            double *gtx = gtx_s, *gty = gty_s, *gbx = gbx_s, *gby = gby_s;
            int32_t *tp = tp_s, *bp = bp_s;
            if (deg > 64) {
                thread_local std::vector<double> hd;
                thread_local std::vector<int32_t> hi;
                const size_t need_d = static_cast<size_t>(deg) * 14;
                const size_t need_i = static_cast<size_t>(deg) * 2;
                if (hd.size() < need_d) hd.resize(need_d);
                if (hi.size() < need_i) hi.resize(need_i);
                double* ptr = hd.data();
                xs = ptr; ptr += deg; ys = ptr; ptr += deg; zs = ptr; ptr += deg;
                gxs = ptr; ptr += deg; gys = ptr; ptr += deg; gzs = ptr; ptr += deg;
                tx = ptr; ptr += deg; ty = ptr; ptr += deg; bx = ptr; ptr += deg; by = ptr; ptr += deg;
                gtx = ptr; ptr += deg; gty = ptr; ptr += deg; gbx = ptr; ptr += deg; gby = ptr;
                tp = hi.data(); bp = tp + deg;
            }

            constexpr double INF = std::numeric_limits<double>::infinity();
            double tlx = INF, tux = -INF, tly = INF, tuy = -INF;
            double blx = INF, bux = -INF, bly = INF, buy = -INF;
            int nt = 0, nb = 0;

            for (int k = 0; k < deg; ++k) {
                const int32_t p = p0 + k;
                const int32_t inst = design.net_pins[p].inst_id;
                const bool is_top = (delta[inst] != 0);
                // Dynamic pin offsets based on tentative partition (Paper Eq. 15)
                const double px = cx[inst] + (is_top ? pin_off_xt[p] : pin_off_xb[p]);
                const double py = cy[inst] + (is_top ? pin_off_yt[p] : pin_off_yb[p]);
                xs[k] = px;
                ys[k] = py;
                zs[k] = cz[inst];
                if (is_top) {
                    tx[nt] = px; ty[nt] = py; tp[nt] = p; ++nt;
                    tlx = std::min(tlx, px);
                    tux = std::max(tux, px);
                    tly = std::min(tly, py);
                    tuy = std::max(tuy, py);
                } else {
                    bx[nb] = px; by[nb] = py; bp[nb] = p; ++nb;
                    blx = std::min(blx, px);
                    bux = std::max(bux, px);
                    bly = std::min(bly, py);
                    buy = std::max(buy, py);
                }
            }

            const double flx = (nt > 0 && nb > 0) ? std::min(tlx, blx) : (nt > 0 ? tlx : blx);
            const double fux = (nt > 0 && nb > 0) ? std::max(tux, bux) : (nt > 0 ? tux : bux);
            const double fly = (nt > 0 && nb > 0) ? std::min(tly, bly) : (nt > 0 ? tly : bly);
            const double fuy = (nt > 0 && nb > 0) ? std::max(tuy, buy) : (nt > 0 ? tuy : buy);

            const bool split_x = params.use_bihpwl && nt > 0 && nb > 0 &&
                                 ((tux - tlx) + (bux - blx) > (fux - flx));
            const bool split_y = params.use_bihpwl && nt > 0 && nb > 0 &&
                                 ((tuy - tly) + (buy - bly) > (fuy - fly));

            if (split_x) {
                hpwl_sum += computeWA1D(tx, gtx, nt, inv_gxy);
                hpwl_sum += computeWA1D(bx, gbx, nb, inv_gxy);
                for (int k = 0; k < nt; ++k) pin_gx[tp[k]] = gtx[k];
                for (int k = 0; k < nb; ++k) pin_gx[bp[k]] = gbx[k];
            } else {
                hpwl_sum += computeWA1D(xs, gxs, deg, inv_gxy);
                for (int k = 0; k < deg; ++k) pin_gx[p0 + k] = gxs[k];
            }

            if (split_y) {
                hpwl_sum += computeWA1D(ty, gty, nt, inv_gxy);
                hpwl_sum += computeWA1D(by, gby, nb, inv_gxy);
                for (int k = 0; k < nt; ++k) pin_gy[tp[k]] = gty[k];
                for (int k = 0; k < nb; ++k) pin_gy[bp[k]] = gby[k];
            } else {
                hpwl_sum += computeWA1D(ys, gys, deg, inv_gxy);
                for (int k = 0; k < deg; ++k) pin_gy[p0 + k] = gys[k];
            }

            computeWA1D(zs, gzs, deg, inv_gz);
            const double zw = free_z ? z_wl_w : (z_wl_w * std::min(2.5, 0.6 + 0.25 * (deg - 1)));
            for (int k = 0; k < deg; ++k) pin_gz[p0 + k] = zw * gzs[k];

            if (params.use_fda) {
                const int32_t u0 = ucsr.net_start[n];
                const int32_t u1 = ucsr.net_start[n + 1];
                computeNetBiHPWLAndFDAImpl(ucsr.uinsts.data() + u0, u1 - u0,
                                           cx.data(), cy.data(), delta.data(),
                                           Z, params.use_bihpwl, true, fda_w,
                                           uinst_gz.data() + u0);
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
            if (params.use_fda) {
                for (int32_t idx = ucsr.inst_start[i]; idx < ucsr.inst_start[i + 1]; ++idx) {
                    sz += uinst_gz[ucsr.inst_uindices[idx]];
                }
            }
            wl_gx[i] = sx;
            wl_gy[i] = sy;
            wl_gz[i] = sz;
        }

        // 2. Density + Poisson solve + force integration
        if (use_3d) {
            if (use_atomic_3d) {
#pragma omp parallel for schedule(static)
                for (size_t b = 0; b < n_bins_3d; ++b) rho3d[b] = 0.0;
#pragma omp parallel for schedule(static)
                for (int32_t i = 0; i < N; ++i) {
                    const bool is_top = (delta[i] != 0);
                    const double hw = is_top ? hw_top[i] : hw_bot[i];
                    const double hh = is_top ? hh_top[i] : hh_bot[i];
                    const double sc = is_top ? scale_top[i] : scale_bot[i];
                    addBoxToDensity3DAtomic(cx[i], cy[i], cz[i], hw, hh, z_half, sc * inv_bin_vol,
                                            nx, ny, nz, inv_bw, inv_bh, inv_bd, bw, bh, bd, rho3d.data());
                }
            } else {
#pragma omp parallel
                {
                    const int tid = omp_get_thread_num();
                    auto& r = rho3d_tls[tid];
                    std::fill(r.begin(), r.end(), 0.0);
#pragma omp for schedule(static)
                    for (int32_t i = 0; i < N; ++i) {
                        const bool is_top = (delta[i] != 0);
                        const double hw = is_top ? hw_top[i] : hw_bot[i];
                        const double hh = is_top ? hh_top[i] : hh_bot[i];
                        const double sc = is_top ? scale_top[i] : scale_bot[i];
                        addBoxToDensity3D(cx[i], cy[i], cz[i], hw, hh, z_half, sc * inv_bin_vol,
                                          nx, ny, nz, inv_bw, inv_bh, inv_bd, bw, bh, bd, r.data());
                    }
                }
            }

            double ovf_top_vol = 0.0, ovf_bot_vol = 0.0;
            const double bin_vol = bw * bh * bd;
            const int nz_half = nz / 2;
#pragma omp parallel for reduction(+ : ovf_top_vol, ovf_bot_vol) schedule(static)
            for (size_t b = 0; b < n_bins_3d; ++b) {
                double s = rho3d[b];
                if (!use_atomic_3d) {
                    s = 0.0;
                    for (int t = 0; t < n_threads; ++t) s += rho3d_tls[t][b];
                    rho3d[b] = s;
                }
                if (s > target_den) {
                    const int l = static_cast<int>(b / n_bins_2d);
                    if (l >= nz_half) ovf_top_vol += (s - target_den) * bin_vol;
                    else              ovf_bot_vol += (s - target_den) * bin_vol;
                }
            }
            double real_top_vol = 0.0, real_bot_vol = 0.0;
#pragma omp parallel for reduction(+ : real_top_vol, real_bot_vol) schedule(static) if (N > 2000)
            for (int32_t i = 0; i < N; ++i) {
                const double zn = std::clamp(cz[i] * inv_z_half, 0.0, 1.0);
                const double ac = (delta[i] != 0) ? a_top[i] : a_bot[i];
                real_top_vol += zn * ac * z_half;
                real_bot_vol += (1.0 - zn) * ac * z_half;
            }
            cur_ovf_top = ovf_top_vol / std::max(1e-12, real_top_vol);
            cur_ovf_bot = ovf_bot_vol / std::max(1e-12, real_bot_vol);
            cur_ovf_3d  = (ovf_top_vol + ovf_bot_vol) / std::max(1e-12, real_top_vol + real_bot_vol);

            if (NT > 0 || NB > 0) {
                if (use_atomic_3d) {
#pragma omp parallel
                    {
#pragma omp for schedule(static)
                        for (int32_t k = 0; k < NT; ++k) {
                            addBoxToDensity3DAtomic(cx[N + k], cy[N + k], z_half, f_hwt, f_hht, z_half, f_sct * inv_bin_vol,
                                                    nx, ny, nz, inv_bw, inv_bh, inv_bd, bw, bh, bd, rho3d.data());
                        }
#pragma omp for schedule(static)
                        for (int32_t k = 0; k < NB; ++k) {
                            addBoxToDensity3DAtomic(cx[N + NT + k], cy[N + NT + k], 0.0, f_hwb, f_hhb, z_half, f_scb * inv_bin_vol,
                                                    nx, ny, nz, inv_bw, inv_bh, inv_bd, bw, bh, bd, rho3d.data());
                        }
                    }
                } else {
#pragma omp parallel
                    {
                        const int tid = omp_get_thread_num();
                        auto& r = rho3d_tls[tid];
                        std::fill(r.begin(), r.end(), 0.0);
#pragma omp for schedule(static)
                        for (int32_t k = 0; k < NT; ++k) {
                            addBoxToDensity3D(cx[N + k], cy[N + k], z_half, f_hwt, f_hht, z_half, f_sct * inv_bin_vol,
                                              nx, ny, nz, inv_bw, inv_bh, inv_bd, bw, bh, bd, r.data());
                        }
#pragma omp for schedule(static)
                        for (int32_t k = 0; k < NB; ++k) {
                            addBoxToDensity3D(cx[N + NT + k], cy[N + NT + k], 0.0, f_hwb, f_hhb, z_half, f_scb * inv_bin_vol,
                                              nx, ny, nz, inv_bw, inv_bh, inv_bd, bw, bh, bd, r.data());
                        }
                    }
#pragma omp parallel for schedule(static)
                    for (size_t b = 0; b < n_bins_3d; ++b) {
                        double s = 0.0;
                        for (int t = 0; t < n_threads; ++t) s += rho3d_tls[t][b];
                        rho3d[b] += s;
                    }
                }
            }

            field3d.solve(rho3d, ex3d, ey3d, ez3d, nullptr);

#pragma omp parallel for schedule(static) if (N > 2000)
            for (int32_t i = 0; i < N; ++i) {
                const bool is_top = (delta[i] != 0);
                const double hw = is_top ? hw_top[i] : hw_bot[i];
                const double hh = is_top ? hh_top[i] : hh_bot[i];
                const double sc = is_top ? scale_top[i] : scale_bot[i];
                double fx = 0.0, fy = 0.0, fz = 0.0;
                integrateField3D(cx[i], cy[i], cz[i], hw, hh, z_half, sc * inv_z_half,
                                 nx, ny, nz, inv_bw, inv_bh, inv_bd, bw, bh, bd,
                                 ex3d.data(), ey3d.data(), ez3d.data(), fx, fy, fz);
                den_gx[i] = -fx;
                den_gy[i] = -fy;
                den_gz[i] = -fz;
            }
#pragma omp parallel for schedule(static) if (NT > 1000)
            for (int32_t k = 0; k < NT; ++k) {
                double fx = 0.0, fy = 0.0, fz = 0.0;
                integrateField3D(cx[N + k], cy[N + k], z_half, f_hwt, f_hht, z_half, f_sct * inv_z_half,
                                 nx, ny, nz, inv_bw, inv_bh, inv_bd, bw, bh, bd,
                                 ex3d.data(), ey3d.data(), ez3d.data(), fx, fy, fz);
                den_gx[N + k] = -fx;
                den_gy[N + k] = -fy;
            }
#pragma omp parallel for schedule(static) if (NB > 1000)
            for (int32_t k = 0; k < NB; ++k) {
                double fx = 0.0, fy = 0.0, fz = 0.0;
                integrateField3D(cx[N + NT + k], cy[N + NT + k], 0.0, f_hwb, f_hhb, z_half, f_scb * inv_z_half,
                                 nx, ny, nz, inv_bw, inv_bh, inv_bd, bw, bh, bd,
                                 ex3d.data(), ey3d.data(), ez3d.data(), fx, fy, fz);
                den_gx[N + NT + k] = -fx;
                den_gy[N + NT + k] = -fy;
            }
        } else {
            // Dual-die 2D electrostatic field fallback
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
                        addBoxToDensity(cx[i], cy[i], hw_top[i], hh_top[i], zi * scale_top[i] * inv_bin_area,
                                        nx, ny, inv_bw, inv_bh, bw, bh, rt.data());
                    }
                    if (1.0 - zi > 1e-6) {
                        addBoxToDensity(cx[i], cy[i], hw_bot[i], hh_bot[i], (1.0 - zi) * scale_bot[i] * inv_bin_area,
                                        nx, ny, inv_bw, inv_bh, bw, bh, rb.data());
                    }
                }
            }
            double ovf_top_area = 0.0, ovf_bot_area = 0.0;
            const double bin_area = bw * bh;
#pragma omp parallel for reduction(+ : ovf_top_area, ovf_bot_area) schedule(static)
            for (size_t b = 0; b < n_bins_2d; ++b) {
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
            cur_ovf_3d  = (ovf_top_area + ovf_bot_area) / std::max(1e-12, real_top_area + real_bot_area);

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
                        addBoxToDensity(cx[N + k], cy[N + k], f_hwt, f_hht, f_sct * inv_bin_area,
                                        nx, ny, inv_bw, inv_bh, bw, bh, rt.data());
                    }
#pragma omp for schedule(static)
                    for (int32_t k = 0; k < NB; ++k) {
                        addBoxToDensity(cx[N + NT + k], cy[N + NT + k], f_hwb, f_hhb, f_scb * inv_bin_area,
                                        nx, ny, inv_bw, inv_bh, bw, bh, rb.data());
                    }
                }
#pragma omp parallel for schedule(static)
                for (size_t b = 0; b < n_bins_2d; ++b) {
                    double st = 0.0, sb = 0.0;
                    for (int t = 0; t < n_threads; ++t) {
                        st += rho_top_tls[t][b];
                        sb += rho_bot_tls[t][b];
                    }
                    rho_top[b] += st;
                    rho_bot[b] += sb;
                }
            }

            field_top.solve(rho_top, ex_top, ey_top, &phi_top);
            field_bot.solve(rho_bot, ex_bot, ey_bot, &phi_bot);

#pragma omp parallel for schedule(static) if (N > 2000)
            for (int32_t i = 0; i < N; ++i) {
                const double zi = cz[i];
                double fxt = 0.0, fyt = 0.0, phit = 0.0;
                double fxb = 0.0, fyb = 0.0, phib = 0.0;
                integrateField(cx[i], cy[i], hw_top[i], hh_top[i], scale_top[i],
                               nx, ny, inv_bw, inv_bh, bw, bh, ex_top.data(), ey_top.data(), phi_top.data(),
                               fxt, fyt, phit);
                integrateField(cx[i], cy[i], hw_bot[i], hh_bot[i], scale_bot[i],
                               nx, ny, inv_bw, inv_bh, bw, bh, ex_bot.data(), ey_bot.data(), phi_bot.data(),
                               fxb, fyb, phib);
                den_gx[i] = -(zi * fxt + (1.0 - zi) * fxb);
                den_gy[i] = -(zi * fyt + (1.0 - zi) * fyb);
                den_gz[i] = (phit - phib);
            }
#pragma omp parallel for schedule(static) if (NT > 1000)
            for (int32_t k = 0; k < NT; ++k) {
                double fx = 0.0, fy = 0.0, dummy = 0.0;
                integrateField(cx[N + k], cy[N + k], f_hwt, f_hht, f_sct,
                               nx, ny, inv_bw, inv_bh, bw, bh, ex_top.data(), ey_top.data(), nullptr, fx, fy, dummy);
                den_gx[N + k] = -fx;
                den_gy[N + k] = -fy;
            }
#pragma omp parallel for schedule(static) if (NB > 1000)
            for (int32_t k = 0; k < NB; ++k) {
                double fx = 0.0, fy = 0.0, dummy = 0.0;
                integrateField(cx[N + NT + k], cy[N + NT + k], f_hwb, f_hhb, f_scb,
                               nx, ny, inv_bw, inv_bh, bw, bh, ex_bot.data(), ey_bot.data(), nullptr, fx, fy, dummy);
                den_gx[N + NT + k] = -fx;
                den_gy[N + NT + k] = -fy;
            }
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

        const double ovf_now = free_z ? cur_ovf_3d : std::max(cur_ovf_top, cur_ovf_bot);
        const double bin_ramp = std::clamp((0.35 - ovf_now) / 0.25, 0.0, 1.0);
        const double z_bin_w = params.z_bin_weight * bin_ramp;
        const double den_pre_scale = dp_opt
            ? (params.den_pre_alpha * std::max(gamma_xy, bw))
            : (params.late_sharpen_gamma
                ? std::max(0.0078, 1.0 * bw)
                : std::max(0.008, 1.5 * gamma_xy));
        const double z_wl_pre_factor = free_z
            ? std::max(z_wl_w, params.use_fda ? (0.5 * fda_w) : 0.0)
            : std::max(z_wl_w, params.use_fda ? (0.5 * fda_w) : 0.0);

#pragma omp parallel for schedule(static) if (N > 2000)
        for (int32_t i = 0; i < N; ++i) {
            const double zn = use_3d ? (cz[i] * inv_z_half) : cz[i];
            const double cur_a = free_z ? ((delta[i] != 0) ? a_top[i] : a_bot[i])
                                        : (zn * a_top[i] + (1.0 - zn) * a_bot[i]);
            const double pre_xy = 1.0 / std::max(1.0, wl_precond[i] + lam * cur_a * den_pre_scale);
            out_gx[i] = (wl_gx[i] + lam * den_gx[i]) * pre_xy;
            out_gy[i] = (wl_gy[i] + lam * den_gy[i]) * pre_xy;

            // Smooth binarity term pushing z toward 0 or z_scale
            const double bin_g = z_bin_w * (1.0 - 2.0 * zn) / z_scale;
            const double den_pre_z = dp_opt
                ? (lam * cur_a * den_pre_scale)
                : (lam * (a_top[i] + a_bot[i]) * den_pre_scale);
            const double pre_z = 1.0 / std::max(1.0, wl_precond[i] * z_wl_pre_factor + den_pre_z);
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

    evalGrad(vx, vy, vz, 0.0, true, gx, gy, gz);

    double ak = 1.0;
    double step_size = dp_opt ? 0.002 : 0.005;
    double prev_hpwl = cur_hpwl;
    const double ref_dhpwl = std::max(1.0, (dp_opt ? params.ref_dhpwl_scale : 0.03) *
                                           design.dieW() * std::sqrt(static_cast<double>(M)));
    AdaptiveScheduleState sched;

    for (int32_t i = 0; i < total_objs; ++i) {
        x[i] = vx[i] - step_size * gx[i];
        y[i] = vy[i] - step_size * gy[i];
    }
    for (int32_t i = 0; i < N; ++i) z[i] = vz[i] - step_size * gz[i];
    clampCoords(x, y, z);

    gx_prev = gx; gy_prev = gy; gz_prev = gz;
    x_prev = vx;  y_prev = vy;  z_prev = vz;
    vx = x; vy = y; vz = z;

    std::vector<double> x_next(total_objs), y_next(total_objs), z_next(N);
    std::vector<double> gx_tmp(dp_opt ? total_objs : 0), gy_tmp(dp_opt ? total_objs : 0), gz_tmp(dp_opt ? N : 0);
    const double max_disp = (params.max_disp_cap > 0.0)
        ? params.max_disp_cap
        : (dp_opt ? std::max(0.012, 6.0 * bw) : 0.025);
    const double max_dz = (dp_opt ? 0.04 : 0.05) * z_scale;

    int iters_done = 0;
    for (int iter = 1; iter <= params.max_iters_stage1; ++iter) {
        iters_done = iter;
        const double ovf = free_z ? cur_ovf_3d : std::max(cur_ovf_top, cur_ovf_bot);
        if (dp_opt) {
            gamma_xy = computeGammaDreamPlace(ovf, bw, params.gamma_scale);
            if (free_z) {
                const double t_ovf = std::clamp((ovf - 0.05) / 0.85, 0.0, 1.0);
                gamma_z_norm = 0.04 + (params.gamma_z_ratio - 0.04) * t_ovf;
            }
        } else if (params.late_sharpen_gamma) {
            const double coef = std::clamp(20.0 * (ovf - 0.10), -1.0, 1.0);
            gamma_xy = (1.4 * params.gamma_scale * bw) * std::pow(10.0, 0.5 * coef);
        } else {
            const double t_ovf = std::clamp((ovf - 0.04) / 0.86, 0.0, 1.0);
            gamma_xy = sched.gamma_tighten * gamma_min_xy * std::pow(gamma_max_xy / gamma_min_xy, t_ovf);
            if (free_z) {
                gamma_z_norm = 0.05 + (params.gamma_z_ratio - 0.05) * t_ovf;
            }
        }

        if (!dp_opt || iter == 1) {
            evalGrad(vx, vy, vz, lambda_den, false, gx, gy, gz);
        }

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
            step_size = std::clamp(std::min(lip_step, 1.35 * step_size), 1e-4, dp_opt ? 0.03 : 0.04);
        }

        const double ak_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * ak * ak));
        const double beta = (ak - 1.0) / ak_next;

        auto takeCandidateStep = [&](double alpha_s) {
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
#pragma omp parallel for schedule(static) if (N > 2000)
            for (int32_t i = 0; i < N; ++i) {
                double dz = std::clamp(-alpha_s * gz[i], -max_dz, max_dz);
                z_next[i] = vz[i] + dz;
            }
            clampCoords(x_next, y_next, z_next);
        };

        if (dp_opt) {
            // Fast 2-trial Lipschitz backtrack (avoids 4x evalGrad overhead on smooth iterations)
            double alpha_k = step_size;
            for (int bt = 0; bt < 2; ++bt) {
                takeCandidateStep(alpha_k);
                // Re-use gx_tmp for gradient at x_next to check Lipschitz condition
                evalGrad(x_next, y_next, z_next, lambda_den, false, gx_tmp, gy_tmp, gz_tmp);
                double ldv2 = 0.0, ldg2 = 0.0;
#pragma omp parallel for reduction(+ : ldv2, ldg2) schedule(static) if (N > 2000)
                for (int32_t i = 0; i < N; ++i) {
                    const double dx = x_next[i] - vx[i];
                    const double dy = y_next[i] - vy[i];
                    const double dz = z_next[i] - vz[i];
                    const double dgx = gx_tmp[i] - gx[i];
                    const double dgy = gy_tmp[i] - gy[i];
                    const double dgz = gz_tmp[i] - gz[i];
                    ldv2 += dx * dx + dy * dy + dz * dz;
                    ldg2 += dgx * dgx + dgy * dgy + dgz * dgz;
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
            takeCandidateStep(step_size);
        }
        ak = ak_next;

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

        if (dp_opt) {
            evalGrad(vx, vy, vz, lambda_den, false, gx, gy, gz);
        }

        const double mu = dp_opt
            ? updateDensityMultiplierDreamPlace(cur_hpwl, prev_hpwl, ref_dhpwl, ovf)
            : sched.updateDensityMultiplier(cur_hpwl, prev_hpwl, ref_dhpwl,
                                              ovf, params.adaptive_schedule);
        lambda_den *= mu;
        prev_hpwl = cur_hpwl;

        if (params.verbose && (iter % 50 == 0 || iter == 1)) {
            int32_t n_top = 0;
            for (int32_t i = 0; i < N; ++i) n_top += delta[i];
            std::printf("  [Stage1-3D%s] iter=%3d BiHPWL=%.0f ovf=(%.3f,%.3f|3d:%.3f) top=%d step=%.4f lam=%.2e g=%.4f\n",
                        use_3d ? "+3DFFT" : "+2D",
                        iter, cur_hpwl, cur_ovf_top, cur_ovf_bot, cur_ovf_3d, n_top, step_size, lambda_den, gamma_xy);
        }

        const double stop_ovf_now = free_z ? cur_ovf_3d : std::max(cur_ovf_top, cur_ovf_bot);
        if (iter >= 60 && stop_ovf_now < params.stop_overflow) {
            if (params.verbose) {
                std::printf("  [Stage1-3D%s] converged at iter=%d BiHPWL=%.0f ovf=(%.3f, %.3f | 3d:%.3f)\n",
                            use_3d ? "+3DFFT" : "+2D",
                            iter, cur_hpwl, cur_ovf_top, cur_ovf_bot, cur_ovf_3d);
            }
            break;
        }
    }

    GlobalPlacementState out;
    out.x.resize(N);
    out.y.resize(N);
    out.z.resize(N);
    out.tx.assign(M, 0.5 * (design.die_lx + design.die_ux));
    out.ty.assign(M, 0.5 * (design.die_ly + design.die_uy));
    out.iters_stage1 = iters_done;
    out.final_ovf_stage1 = free_z ? cur_ovf_3d : std::max(cur_ovf_top, cur_ovf_bot);
    for (int32_t i = 0; i < N; ++i) {
        out.x[i] = design.die_lx + x[i] / S;
        out.y[i] = design.die_ly + y[i] / S;
        out.z[i] = std::clamp(use_3d ? (z[i] * inv_z_half) : z[i], 0.0, 1.0);
    }
    return out;
}

}  // namespace placer3d
