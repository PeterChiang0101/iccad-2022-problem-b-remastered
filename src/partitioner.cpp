#include "placer3d/partitioner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace placer3d {

namespace {

inline double dist1D(double v, double lo, double hi) noexcept {
    if (v < lo) return lo - v;
    if (v > hi) return v - hi;
    return 0.0;
}

// Exact minimum 1D 2-die span with optimal terminal clamped in [tmin, tmax]
inline double minCrossSpan1D(double t_lo, double t_hi, double b_lo, double b_hi,
                             double tmin, double tmax) noexcept {
    const double span = (t_hi - t_lo) + (b_hi - b_lo);
    const double opt_lo = std::min(std::max(t_lo, b_lo), std::min(t_hi, b_hi));
    const double opt_hi = std::max(std::max(t_lo, b_lo), std::min(t_hi, b_hi));
    // Gap if disjoint
    const double gap = std::max(0.0, std::max(t_lo, b_lo) - std::min(t_hi, b_hi));
    // Clamped terminal coordinate closest to [opt_lo, opt_hi]
    double tx = opt_lo;
    if (tmax < opt_lo) tx = tmax;
    else if (tmin > opt_hi) tx = tmin;
    else tx = std::clamp(0.5 * (opt_lo + opt_hi), tmin, tmax);
    // Exact extra detour if tx falls outside [opt_lo, opt_hi]
    const double extra = dist1D(tx, t_lo, t_hi) + dist1D(tx, b_lo, b_hi) - gap;
    return span + gap + std::max(0.0, extra);
}

struct Extrema2 {
    double min1 = 0.0, min2 = 0.0;
    int32_t min1_id = -1;
    double max1 = 0.0, max2 = 0.0;
    int32_t max1_id = -1;

    inline void reset() noexcept {
        min1 = min2 = std::numeric_limits<double>::infinity();
        max1 = max2 = -std::numeric_limits<double>::infinity();
        min1_id = max1_id = -1;
    }
    inline void add(int32_t inst, double lo, double hi) noexcept {
        if (lo < min1) { min2 = min1; min1 = lo; min1_id = inst; }
        else if (lo < min2) { min2 = lo; }
        if (hi > max1) { max2 = max1; max1 = hi; max1_id = inst; }
        else if (hi > max2) { max2 = hi; }
    }
    inline void exclude(int32_t inst, double& lo, double& hi) const noexcept {
        lo = (inst == min1_id) ? min2 : min1;
        hi = (inst == max1_id) ? max2 : max1;
    }
};

struct NetBoxCache {
    int32_t top_cnt = 0;
    int32_t bot_cnt = 0;
    int32_t top_insts = 0;
    int32_t bot_insts = 0;
    double t_minx = 0, t_maxx = 0, t_miny = 0, t_maxy = 0;
    double b_minx = 0, b_maxx = 0, b_miny = 0, b_maxy = 0;
    Extrema2 tx, ty, bx, by;
    double hpwl = 0.0;
};

}  // namespace

std::vector<Die> discretizePartition(const Design& design,
                                     const GlobalPlacementState& state,
                                     bool verbose) {
    const int32_t N = design.numInsts();
    const Area max_top = design.maxArea(Die::Top);
    const Area max_bot = design.maxArea(Die::Bottom);

    std::vector<int32_t> order(N);
    std::iota(order.begin(), order.end(), 0);

    // Sort by continuous z descending (highest Top preference first)
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        if (state.z[a] != state.z[b]) return state.z[a] > state.z[b];
        return a < b;
    });

    std::vector<Die> die(N, Die::Bottom);
    Area top_area = 0;
    Area bot_area = 0;
    for (int32_t i = 0; i < N; ++i) bot_area += design.cellArea(i, Die::Bottom);

    // Determine target Top utilization: if TopTech has smaller cells, pack closer to max_top
    Area total_top_all = 0;
    for (int32_t i = 0; i < N; ++i) total_top_all += design.cellArea(i, Die::Top);
    const bool top_is_smaller = (total_top_all < bot_area);
    const Area target_top = top_is_smaller
        ? static_cast<Area>(max_top * 0.995)
        : static_cast<Area>(max_top * 0.985);

    for (int32_t idx : order) {
        const Area at = design.cellArea(idx, Die::Top);
        const Area ab = design.cellArea(idx, Die::Bottom);
        const bool need_more_on_top = (bot_area > max_bot);
        const bool prefer_top = (state.z[idx] >= 0.5 && top_area + at <= target_top);
        if ((need_more_on_top || prefer_top) && top_area + at <= max_top) {
            die[idx] = Die::Top;
            top_area += at;
            bot_area -= ab;
        }
    }

    // Strict feasibility repair if bot_area still exceeds max_bot (possible on ultra-tight heterogeneous cases)
    if (bot_area > max_bot) {
        // Phase 1: move Bottom cells with smallest (at / ab) ratio to Top while top_area fits
        std::vector<int32_t> bot_cells;
        bot_cells.reserve(N);
        for (int32_t i = 0; i < N; ++i) {
            if (die[i] == Die::Bottom) bot_cells.push_back(i);
        }
        std::sort(bot_cells.begin(), bot_cells.end(), [&](int32_t a, int32_t b) {
            const double ra = static_cast<double>(design.cellArea(a, Die::Top)) /
                              static_cast<double>(design.cellArea(a, Die::Bottom));
            const double rb = static_cast<double>(design.cellArea(b, Die::Top)) /
                              static_cast<double>(design.cellArea(b, Die::Bottom));
            if (std::abs(ra - rb) > 1e-9) return ra < rb;
            return state.z[a] > state.z[b];
        });
        for (int32_t i : bot_cells) {
            if (bot_area <= max_bot) break;
            const Area at = design.cellArea(i, Die::Top);
            const Area ab = design.cellArea(i, Die::Bottom);
            if (top_area + at <= max_top) {
                die[i] = Die::Top;
                top_area += at;
                bot_area -= ab;
            }
        }
    }

    if (bot_area > max_bot) {
        // Phase 2: swap highest-(at/ab) Top cells with lowest-(at/ab) Bottom cells
        std::vector<int32_t> top_cells, bot_cells;
        for (int32_t i = 0; i < N; ++i) {
            if (die[i] == Die::Top) top_cells.push_back(i);
            else bot_cells.push_back(i);
        }
        auto ratio = [&](int32_t i) {
            return static_cast<double>(design.cellArea(i, Die::Top)) /
                   static_cast<double>(design.cellArea(i, Die::Bottom));
        };
        std::sort(top_cells.begin(), top_cells.end(), [&](int32_t a, int32_t b) {
            return ratio(a) > ratio(b);
        });
        std::sort(bot_cells.begin(), bot_cells.end(), [&](int32_t a, int32_t b) {
            return ratio(a) < ratio(b);
        });

        size_t ti = 0, bi = 0;
        while (bot_area > max_bot && ti < top_cells.size() && bi < bot_cells.size()) {
            const int32_t u = top_cells[ti];
            const int32_t v = bot_cells[bi];
            const Area new_top = top_area - design.cellArea(u, Die::Top) + design.cellArea(v, Die::Top);
            const Area new_bot = bot_area + design.cellArea(u, Die::Bottom) - design.cellArea(v, Die::Bottom);
            if (new_top <= max_top && new_bot < bot_area) {
                die[u] = Die::Bottom;
                die[v] = Die::Top;
                top_area = new_top;
                bot_area = new_bot;
                ++ti;
                ++bi;
            } else if (new_top > max_top) {
                ++bi;
            } else {
                ++ti;
            }
        }
    }

    if (verbose) {
        const double die_a = static_cast<double>(design.dieArea());
        std::printf("  [Discretize] TopUtil=%.2f%% (max %d%%), BotUtil=%.2f%% (max %d%%)\n",
                    100.0 * top_area / die_a, design.max_util[1],
                    100.0 * bot_area / die_a, design.max_util[0]);
    }
    return die;
}

std::vector<Die> pinDensityPartition(const Design& design,
                                     double top_fill_frac,
                                     double deg_exponent,
                                     bool verbose) {
    const int32_t N = design.numInsts();

    Area sum_top = 0, sum_bot = 0;
    for (int32_t i = 0; i < N; ++i) {
        sum_top += design.cellArea(i, Die::Top);
        sum_bot += design.cellArea(i, Die::Bottom);
    }
    // Prefer putting high-pin-density cells on the die with smaller cell areas
    const bool prefer_top = (sum_top <= sum_bot);
    const Die primary = prefer_top ? Die::Top : Die::Bottom;
    const Die secondary = otherDie(primary);

    std::vector<double> score(N, 0.0);
    for (int32_t i = 0; i < N; ++i) {
        const double deg = std::max(1.0, static_cast<double>(design.inst_net_start[i + 1] - design.inst_net_start[i]));
        const double a_pri = static_cast<double>(design.cellArea(i, primary));
        score[i] = std::pow(deg, deg_exponent) / std::max(1.0, a_pri);
    }

    std::vector<int32_t> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        if (score[a] != score[b]) return score[a] > score[b];
        return a < b;
    });

    std::vector<Die> die(N, secondary);
    Area pri_area = 0;
    Area sec_area = (secondary == Die::Top) ? sum_top : sum_bot;
    const Area max_pri = design.maxArea(primary);
    const Area max_sec = design.maxArea(secondary);
    const Area target_pri = static_cast<Area>(static_cast<double>(max_pri) * std::clamp(top_fill_frac, 0.5, 1.0));

    for (int32_t i : order) {
        const Area ap = design.cellArea(i, primary);
        const Area as = design.cellArea(i, secondary);
        if ((sec_area > max_sec || pri_area + ap <= target_pri) && pri_area + ap <= max_pri) {
            die[i] = primary;
            pri_area += ap;
            sec_area -= as;
        }
    }

    // Feasibility repair if secondary die still overflows (ratio-aware)
    if (sec_area > max_sec) {
        GlobalPlacementState dummy;
        dummy.z.resize(N);
        for (int32_t i = 0; i < N; ++i) {
            dummy.z[i] = (die[i] == Die::Top) ? 0.9 : 0.1;
        }
        return discretizePartition(design, dummy, verbose);
    }

    if (verbose) {
        const Area ta = (primary == Die::Top) ? pri_area : sec_area;
        const Area ba = (primary == Die::Bottom) ? pri_area : sec_area;
        int32_t nt = 0, nb = 0;
        for (int32_t i = 0; i < N; ++i) {
            if (die[i] == Die::Top) ++nt; else ++nb;
        }
        const double die_a = static_cast<double>(design.dieArea());
        std::printf("  [PinDenPart] Top=%d (%.2f%%/%d%%), Bot=%d (%.2f%%/%d%%)\n",
                    nt, 100.0 * ta / die_a, design.max_util[1],
                    nb, 100.0 * ba / die_a, design.max_util[0]);
    }
    return die;
}

std::vector<Die> localBinPinDensityPartition(const Design& design,
                                             const GlobalPlacementState& state,
                                             int bin_dim,
                                             double deg_exponent,
                                             double top_fill_frac,
                                             bool verbose) {
    const int32_t N = design.numInsts();
    Area sum_top = 0, sum_bot = 0;
    for (int32_t i = 0; i < N; ++i) {
        sum_top += design.cellArea(i, Die::Top);
        sum_bot += design.cellArea(i, Die::Bottom);
    }
    const bool prefer_top = (sum_top <= sum_bot);
    const Die primary = prefer_top ? Die::Top : Die::Bottom;

    // Determine target fraction of primary area globally
    const Area max_pri = design.maxArea(primary);
    const Area target_pri_global = static_cast<Area>(static_cast<double>(max_pri) * std::clamp(top_fill_frac, 0.5, 1.0));
    const double sum_pri = static_cast<double>(prefer_top ? sum_top : sum_bot);
    const double target_frac = std::clamp(static_cast<double>(target_pri_global) / std::max(1.0, sum_pri), 0.1, 0.95);

    const int B = std::max(2, std::min(bin_dim, static_cast<int>(std::sqrt(std::max(1, N)) / 2)));
    const double box_lx = state.core.active ? static_cast<double>(state.core.lx) : static_cast<double>(design.die_lx);
    const double box_ly = state.core.active ? static_cast<double>(state.core.ly) : static_cast<double>(design.die_ly);
    const double box_w  = state.core.active ? static_cast<double>(state.core.ux - state.core.lx) : static_cast<double>(design.dieW());
    const double box_h  = state.core.active ? static_cast<double>(state.core.uy - state.core.ly) : static_cast<double>(design.dieH());
    const double bw = std::max(1.0, box_w / B);
    const double bh = std::max(1.0, box_h / B);

    std::vector<std::vector<int32_t>> bins(static_cast<size_t>(B) * B);
    for (int32_t i = 0; i < N; ++i) {
        int bx = std::clamp(static_cast<int>((state.x[i] - box_lx) / bw), 0, B - 1);
        int by = std::clamp(static_cast<int>((state.y[i] - box_ly) / bh), 0, B - 1);
        bins[static_cast<size_t>(by) * B + bx].push_back(i);
    }

    // Score each cell by normalized rank inside its local spatial bin (combining local area balance + pin density)
    std::vector<double> pd(N);
    for (int32_t i = 0; i < N; ++i) {
        const double deg = std::max(1.0, static_cast<double>(design.inst_net_start[i + 1] - design.inst_net_start[i]));
        pd[i] = std::pow(deg, deg_exponent) / std::max(1.0, static_cast<double>(design.cellArea(i, primary)));
    }

    GlobalPlacementState synth_state = state;
    synth_state.z.assign(N, 0.5);

    for (auto& members : bins) {
        if (members.empty()) continue;
        std::sort(members.begin(), members.end(), [&](int32_t a, int32_t b) {
            if (pd[a] != pd[b]) return pd[a] > pd[b];
            return a < b;
        });
        double bin_pri_total = 0.0;
        for (int32_t id : members) bin_pri_total += static_cast<double>(design.cellArea(id, primary));
        double cum = 0.0;
        for (int32_t id : members) {
            const double a = static_cast<double>(design.cellArea(id, primary));
            // Assign smooth local rank score around threshold `target_frac`
            const double pos = (cum + 0.5 * a) / std::max(1.0, bin_pri_total);
            const double score = 0.5 + (target_frac - pos);  // >0.5 means primary die
            synth_state.z[id] = prefer_top ? std::clamp(score, 0.0, 1.0) : std::clamp(1.0 - score, 0.0, 1.0);
            cum += a;
        }
    }

    return discretizePartition(design, synth_state, verbose);
}

double refinePartitionGeometryAware(const Design& design,
                                    const GlobalPlacementState& state,
                                    std::vector<Die>& inst_die,
                                    const PartitionParams& params) {
    const int32_t N = design.numInsts();
    const int32_t M = design.numNets();
    const int32_t P = design.numPins();
    const Area max_top = design.maxArea(Die::Top);
    const Area max_bot = design.maxArea(Die::Bottom);
    const int32_t max_terms = design.maxGridTerminals();

    // Precompute exact pin coordinates on Top and Bottom for each net pin
    std::vector<double> px_top(P), py_top(P), px_bot(P), py_bot(P);
    for (int32_t p = 0; p < P; ++p) {
        const auto& np = design.net_pins[p];
        const auto ot = design.pinOffset(np.inst_id, np.pin_id, Die::Top);
        const auto ob = design.pinOffset(np.inst_id, np.pin_id, Die::Bottom);
        const double wt = design.cellW(np.inst_id, Die::Top);
        const double ht = design.cellH(np.inst_id, Die::Top);
        const double wb = design.cellW(np.inst_id, Die::Bottom);
        const double hb = design.cellH(np.inst_id, Die::Bottom);
        px_top[p] = state.x[np.inst_id] - 0.5 * wt + ot.dx;
        py_top[p] = state.y[np.inst_id] - 0.5 * ht + ot.dy;
        px_bot[p] = state.x[np.inst_id] - 0.5 * wb + ob.dx;
        py_bot[p] = state.y[np.inst_id] - 0.5 * hb + ob.dy;
    }

    const double tmin_x = design.termMinX();
    const double tmax_x = design.termMaxX();
    const double tmin_y = design.termMinY();
    const double tmax_y = design.termMaxY();

    // Spatial bin grid for local die density balance & local 2-cell swaps (over active core!)
    const int eff_bin_dim = (params.bin_dim > 0)
        ? params.bin_dim
        : ((N > 150000) ? 40 : ((N > 50000) ? 32 : 16));
    const int B = std::max(2, std::min(eff_bin_dim, static_cast<int>(std::sqrt(std::max(1, N)) / 2)));
    const int n_bins = B * B;
    const double box_lx = state.core.active ? static_cast<double>(state.core.lx) : static_cast<double>(design.die_lx);
    const double box_ly = state.core.active ? static_cast<double>(state.core.ly) : static_cast<double>(design.die_ly);
    const double box_w  = state.core.active ? static_cast<double>(state.core.ux - state.core.lx) : static_cast<double>(design.dieW());
    const double box_h  = state.core.active ? static_cast<double>(state.core.uy - state.core.ly) : static_cast<double>(design.dieH());
    const double bw = std::max(1.0, box_w / B);
    const double bh = std::max(1.0, box_h / B);
    const double bin_area = bw * bh;

    std::vector<int32_t> inst_bin(N), inst_bx(N), inst_by(N);
    std::vector<double> bin_area_top(n_bins, 0.0), bin_area_bot(n_bins, 0.0);
    std::vector<std::vector<int32_t>> bin_insts(n_bins);

    Area top_area = 0, bot_area = 0;
    for (int32_t i = 0; i < N; ++i) {
        int bx = std::clamp(static_cast<int>((state.x[i] - box_lx) / bw), 0, B - 1);
        int by = std::clamp(static_cast<int>((state.y[i] - box_ly) / bh), 0, B - 1);
        int b = by * B + bx;
        inst_bin[i] = b;
        inst_bx[i] = bx;
        inst_by[i] = by;
        bin_insts[b].push_back(i);
        if (inst_die[i] == Die::Top) {
            top_area += design.cellArea(i, Die::Top);
            bin_area_top[b] += static_cast<double>(design.cellArea(i, Die::Top));
        } else {
            bot_area += design.cellArea(i, Die::Bottom);
            bin_area_bot[b] += static_cast<double>(design.cellArea(i, Die::Bottom));
        }
    }

    // Helper: compute exact net cache entry with top-2 distinct-instance extrema for O(1) flips
    auto computeNetBox = [&](int32_t n) -> NetBoxCache {
        NetBoxCache c;
        c.tx.reset(); c.ty.reset(); c.bx.reset(); c.by.reset();
        const int32_t p0 = design.net_pin_start[n];
        const int32_t p1 = design.net_pin_start[n + 1];
        const int32_t deg = p1 - p0;

        // Track per-instance min/max to handle duplicate pins on the same instance properly
        if (deg <= 32) {
            int32_t seen_id[32];
            double minx[32], maxx[32], miny[32], maxy[32];
            uint8_t seen_top[32];
            int ns = 0;
            for (int32_t p = p0; p < p1; ++p) {
                const int32_t inst = design.net_pins[p].inst_id;
                const bool is_top = (inst_die[inst] == Die::Top);
                const double px = is_top ? px_top[p] : px_bot[p];
                const double py = is_top ? py_top[p] : py_bot[p];
                if (is_top) ++c.top_cnt; else ++c.bot_cnt;
                int f = -1;
                for (int k = 0; k < ns; ++k) if (seen_id[k] == inst) { f = k; break; }
                if (f < 0) {
                    seen_id[ns] = inst; seen_top[ns] = is_top ? 1 : 0;
                    minx[ns] = maxx[ns] = px; miny[ns] = maxy[ns] = py;
                    ++ns;
                } else {
                    if (px < minx[f]) minx[f] = px;
                    if (px > maxx[f]) maxx[f] = px;
                    if (py < miny[f]) miny[f] = py;
                    if (py > maxy[f]) maxy[f] = py;
                }
            }
            for (int k = 0; k < ns; ++k) {
                if (seen_top[k]) {
                    ++c.top_insts;
                    c.tx.add(seen_id[k], minx[k], maxx[k]);
                    c.ty.add(seen_id[k], miny[k], maxy[k]);
                } else {
                    ++c.bot_insts;
                    c.bx.add(seen_id[k], minx[k], maxx[k]);
                    c.by.add(seen_id[k], miny[k], maxy[k]);
                }
            }
        } else {
            struct InstAcc { int32_t id; double lx, ux, ly, uy; uint8_t is_top; };
            std::vector<InstAcc> acc;
            acc.reserve(deg);
            for (int32_t p = p0; p < p1; ++p) {
                const int32_t inst = design.net_pins[p].inst_id;
                const bool is_top = (inst_die[inst] == Die::Top);
                const double px = is_top ? px_top[p] : px_bot[p];
                const double py = is_top ? py_top[p] : py_bot[p];
                if (is_top) ++c.top_cnt; else ++c.bot_cnt;
                acc.push_back(InstAcc{inst, px, px, py, py, static_cast<uint8_t>(is_top ? 1 : 0)});
            }
            std::sort(acc.begin(), acc.end(), [](const InstAcc& a, const InstAcc& b) { return a.id < b.id; });
            size_t i = 0;
            while (i < acc.size()) {
                const int32_t id = acc[i].id;
                const uint8_t is_top = acc[i].is_top;
                double lx = acc[i].lx, ux = acc[i].ux, ly = acc[i].ly, uy = acc[i].uy;
                ++i;
                while (i < acc.size() && acc[i].id == id) {
                    lx = std::min(lx, acc[i].lx); ux = std::max(ux, acc[i].ux);
                    ly = std::min(ly, acc[i].ly); uy = std::max(uy, acc[i].uy);
                    ++i;
                }
                if (is_top) {
                    ++c.top_insts;
                    c.tx.add(id, lx, ux);
                    c.ty.add(id, ly, uy);
                } else {
                    ++c.bot_insts;
                    c.bx.add(id, lx, ux);
                    c.by.add(id, ly, uy);
                }
            }
        }
        c.t_minx = c.tx.min1; c.t_maxx = c.tx.max1; c.t_miny = c.ty.min1; c.t_maxy = c.ty.max1;
        c.b_minx = c.bx.min1; c.b_maxx = c.bx.max1; c.b_miny = c.by.min1; c.b_maxy = c.by.max1;
        if (c.top_cnt > 0 && c.bot_cnt > 0) {
            c.hpwl = minCrossSpan1D(c.t_minx, c.t_maxx, c.b_minx, c.b_maxx, tmin_x, tmax_x) +
                     minCrossSpan1D(c.t_miny, c.t_maxy, c.b_miny, c.b_maxy, tmin_y, tmax_y);
        } else if (c.top_cnt > 0) {
            c.hpwl = (c.t_maxx - c.t_minx) + (c.t_maxy - c.t_miny);
        } else if (c.bot_cnt > 0) {
            c.hpwl = (c.b_maxx - c.b_minx) + (c.b_maxy - c.b_miny);
        }
        return c;
    };

    std::vector<NetBoxCache> net_cache(M);
    double total_hpwl = 0.0;
    int32_t num_cuts = 0;
    for (int32_t n = 0; n < M; ++n) {
        net_cache[n] = computeNetBox(n);
        total_hpwl += net_cache[n].hpwl;
        if (net_cache[n].top_cnt > 0 && net_cache[n].bot_cnt > 0) ++num_cuts;
    }

    // Fast exact net HPWL evaluation when a single instance `flip_a` is hypothetically flipped
    // (uses O(1) top-2 distinct-instance extrema cache!) or two instances `flip_a, flip_b` are swapped.
    auto evalNetIfFlipped = [&](int32_t n, int32_t flip_a, int32_t flip_b, int32_t& out_cross) -> double {
        const NetBoxCache& c = net_cache[n];

        if (flip_b < 0) {
            const Die old_d = inst_die[flip_a];
            const double wt = design.cellW(flip_a, Die::Top);
            const double ht = design.cellH(flip_a, Die::Top);
            const double wb = design.cellW(flip_a, Die::Bottom);
            const double hb = design.cellH(flip_a, Die::Bottom);
            const double x0 = state.x[flip_a], y0 = state.y[flip_a];

            constexpr double INF = std::numeric_limits<double>::infinity();
            double alx = INF, aux = -INF, aly = INF, auy = -INF;
            int32_t pin_hits = 0;
            for (int32_t ip = design.inst_pin_start[flip_a]; ip < design.inst_pin_start[flip_a + 1]; ++ip) {
                if (design.inst_pins[ip].net_id != n) continue;
                ++pin_hits;
                const int32_t pid = design.inst_pins[ip].pin_id;
                if (old_d == Die::Top) {
                    const auto ob = design.pinOffset(flip_a, pid, Die::Bottom);
                    const double px = x0 - 0.5 * wb + ob.dx;
                    const double py = y0 - 0.5 * hb + ob.dy;
                    alx = std::min(alx, px);
                    aux = std::max(aux, px);
                    aly = std::min(aly, py);
                    auy = std::max(auy, py);
                } else {
                    const auto ot = design.pinOffset(flip_a, pid, Die::Top);
                    const double px = x0 - 0.5 * wt + ot.dx;
                    const double py = y0 - 0.5 * ht + ot.dy;
                    alx = std::min(alx, px);
                    aux = std::max(aux, px);
                    aly = std::min(aly, py);
                    auy = std::max(auy, py);
                }
            }
            if (pin_hits == 0) {
                out_cross = (c.top_cnt > 0 && c.bot_cnt > 0) ? 1 : 0;
                return c.hpwl;
            }

            int32_t ti = c.top_insts, bi = c.bot_insts;
            double tmnx = c.tx.min1, tmxx = c.tx.max1, tmny = c.ty.min1, tmxy = c.ty.max1;
            double bmnx = c.bx.min1, bmxx = c.bx.max1, bmny = c.by.min1, bmxy = c.by.max1;

            if (old_d == Die::Top) {
                --ti;
                if (ti > 0) {
                    c.tx.exclude(flip_a, tmnx, tmxx);
                    c.ty.exclude(flip_a, tmny, tmxy);
                }
                if (bi == 0) {
                    bmnx = alx; bmxx = aux; bmny = aly; bmxy = auy;
                } else {
                    bmnx = std::min(bmnx, alx); bmxx = std::max(bmxx, aux);
                    bmny = std::min(bmny, aly); bmxy = std::max(bmxy, auy);
                }
                ++bi;
            } else {
                --bi;
                if (bi > 0) {
                    c.bx.exclude(flip_a, bmnx, bmxx);
                    c.by.exclude(flip_a, bmny, bmxy);
                }
                if (ti == 0) {
                    tmnx = alx; tmxx = aux; tmny = aly; tmxy = auy;
                } else {
                    tmnx = std::min(tmnx, alx); tmxx = std::max(tmxx, aux);
                    tmny = std::min(tmny, aly); tmxy = std::max(tmxy, auy);
                }
                ++ti;
            }

            out_cross = (ti > 0 && bi > 0) ? 1 : 0;
            if (ti > 0 && bi > 0) {
                return minCrossSpan1D(tmnx, tmxx, bmnx, bmxx, tmin_x, tmax_x) +
                       minCrossSpan1D(tmny, tmxy, bmny, bmxy, tmin_y, tmax_y);
            } else if (ti > 0) {
                return (tmxx - tmnx) + (tmxy - tmny);
            } else if (bi > 0) {
                return (bmxx - bmnx) + (bmxy - bmny);
            }
            return 0.0;
        }

        // Exact scan for simultaneous 2-cell swap
        constexpr double INF  = std::numeric_limits<double>::infinity();
        constexpr double NINF = -std::numeric_limits<double>::infinity();
        double tmnx = INF, tmxx = NINF, tmny = INF, tmxy = NINF;
        double bmnx = INF, bmxx = NINF, bmny = INF, bmxy = NINF;
        int32_t tc = 0, bc = 0;

        for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
            const int32_t inst = design.net_pins[p].inst_id;
            Die d = inst_die[inst];
            if (inst == flip_a || inst == flip_b) d = otherDie(d);
            if (d == Die::Top) {
                ++tc;
                tmnx = std::min(tmnx, px_top[p]); tmxx = std::max(tmxx, px_top[p]);
                tmny = std::min(tmny, py_top[p]); tmxy = std::max(tmxy, py_top[p]);
            } else {
                ++bc;
                bmnx = std::min(bmnx, px_bot[p]); bmxx = std::max(bmxx, px_bot[p]);
                bmny = std::min(bmny, py_bot[p]); bmxy = std::max(bmxy, py_bot[p]);
            }
        }
        out_cross = (tc > 0 && bc > 0) ? 1 : 0;
        if (tc > 0 && bc > 0) {
            return minCrossSpan1D(tmnx, tmxx, bmnx, bmxx, tmin_x, tmax_x) +
                   minCrossSpan1D(tmny, tmxy, bmny, bmxy, tmin_y, tmax_y);
        } else if (tc > 0) {
            return (tmxx - tmnx) + (tmxy - tmny);
        } else if (bc > 0) {
            return (bmxx - bmnx) + (bmxy - bmny);
        }
        return 0.0;
    };

    // Penalty weights calibrated to physical wirelength scale and active utilization
    const double term_pitch = 0.5 * (design.termPitchX() + design.termPitchY());
    const double base_cut_w = (params.cut_penalty_w >= 0.0) ? params.cut_penalty_w : (0.15 * term_pitch);
    const double avg_cell_w = std::sqrt(static_cast<double>(design.dieArea()) / std::max(1, N));
    const double den_w = (params.local_den_w > 0.0) ? params.local_den_w : (2.0 * avg_cell_w * B);
    const double avg_die_util = std::max(static_cast<double>(top_area), static_cast<double>(bot_area)) /
                                std::max(1.0, box_w * box_h);
    const double bin_cap_ratio = std::clamp(avg_die_util + 0.14, 0.80, 0.96);
    const double init_hpwl = total_hpwl;

    auto binOverPenalty = [&](double area) -> double {
        double ratio = area / bin_area;
        if (ratio <= bin_cap_ratio) return 0.0;
        double ov = ratio - bin_cap_ratio;
        return den_w * ov * ov;
    };

    auto curCutWeight = [&]() -> double {
        if (num_cuts > static_cast<int32_t>(max_terms * 0.90)) {
            return base_cut_w * 20.0;
        }
        if (num_cuts > static_cast<int32_t>(max_terms * 0.75)) {
            return base_cut_w * 4.0;
        }
        return base_cut_w;
    };

    if (params.verbose) {
        std::printf("  [PartRefine] init: est_HPWL=%.0f cuts=%d/%d\n",
                    total_hpwl, num_cuts, max_terms);
    }

    std::mt19937 rng(params.seed + 777);
    std::vector<int32_t> order(N);
    std::iota(order.begin(), order.end(), 0);

    // Helper: exact single-cell flip evaluation (returns full objective delta)
    auto evalSingleFlip = [&](int32_t i, double cw,
                              double& out_dhpwl, int32_t& out_dcuts, double& out_dbpen) -> double {
        const Die new_d = otherDie(inst_die[i]);
        const Area at = design.cellArea(i, Die::Top);
        const Area ab = design.cellArea(i, Die::Bottom);
        const int b = inst_bin[i];
        const double old_bpen = binOverPenalty(bin_area_top[b]) + binOverPenalty(bin_area_bot[b]);
        const double new_bt = bin_area_top[b] + ((new_d == Die::Top) ? static_cast<double>(at) : -static_cast<double>(at));
        const double new_bb = bin_area_bot[b] + ((new_d == Die::Bottom) ? static_cast<double>(ab) : -static_cast<double>(ab));
        out_dbpen = (binOverPenalty(new_bt) + binOverPenalty(new_bb)) - old_bpen;

        double dh = 0.0;
        int32_t dc = 0;
        for (int32_t idx = design.inst_net_start[i]; idx < design.inst_net_start[i + 1]; ++idx) {
            const int32_t n = design.inst_nets[idx];
            const int32_t old_cross = (net_cache[n].top_cnt > 0 && net_cache[n].bot_cnt > 0) ? 1 : 0;
            int32_t new_cross = 0;
            const double nh = evalNetIfFlipped(n, i, -1, new_cross);
            dh += (nh - net_cache[n].hpwl);
            dc += (new_cross - old_cross);
        }
        out_dhpwl = dh;
        out_dcuts = dc;
        return dh + cw * dc + out_dbpen;
    };

    auto applySingleFlip = [&](int32_t i, double d_hpwl, int32_t d_cuts) {
        const Die new_d = otherDie(inst_die[i]);
        const Area at = design.cellArea(i, Die::Top);
        const Area ab = design.cellArea(i, Die::Bottom);
        const int b = inst_bin[i];
        inst_die[i] = new_d;
        if (new_d == Die::Top) {
            top_area += at;
            bot_area -= ab;
            bin_area_top[b] += static_cast<double>(at);
            bin_area_bot[b] -= static_cast<double>(ab);
        } else {
            top_area -= at;
            bot_area += ab;
            bin_area_top[b] -= static_cast<double>(at);
            bin_area_bot[b] += static_cast<double>(ab);
        }
        total_hpwl += d_hpwl;
        num_cuts += d_cuts;
        for (int32_t idx = design.inst_net_start[i]; idx < design.inst_net_start[i + 1]; ++idx) {
            const int32_t n = design.inst_nets[idx];
            net_cache[n] = computeNetBox(n);
        }
    };

    // Phase 1: Single-cell FM / greedy coordinate descent passes
    for (int pass = 0; pass < params.fm_passes; ++pass) {
        std::shuffle(order.begin(), order.end(), rng);
        int32_t moves = 0;
        const double cw = curCutWeight();

        for (int32_t i : order) {
            const Die new_d = otherDie(inst_die[i]);
            const Area at = design.cellArea(i, Die::Top);
            const Area ab = design.cellArea(i, Die::Bottom);
            const Area next_top = (new_d == Die::Top) ? (top_area + at) : (top_area - at);
            const Area next_bot = (new_d == Die::Bottom) ? (bot_area + ab) : (bot_area - ab);
            if (next_top > max_top || next_bot > max_bot) continue;

            double d_hpwl = 0.0, d_bpen = 0.0;
            int32_t d_cuts = 0;
            const double delta = evalSingleFlip(i, cw, d_hpwl, d_cuts, d_bpen);
            if (delta < -1e-6) {
                applySingleFlip(i, d_hpwl, d_cuts);
                ++moves;
            }
        }
        if (moves == 0) break;
    }

    std::vector<int32_t> net_mark(M, 0);
    int32_t mark_stamp = 0;
    std::vector<int32_t> affected_nets;
    affected_nets.reserve(64);

    // Helper: evaluate exact 2-cell swap (Top cell `u`, Bottom cell `v`) including local bin density penalty
    auto evalPairSwap = [&](int32_t u, int32_t v, double cw,
                            double& out_dhpwl, int32_t& out_dcuts) -> double {
        const Area atu = design.cellArea(u, Die::Top);
        const Area abu = design.cellArea(u, Die::Bottom);
        const Area atv = design.cellArea(v, Die::Top);
        const Area abv = design.cellArea(v, Die::Bottom);

        double d_bpen = 0.0;
        const int bu = inst_bin[u];
        const int bv = inst_bin[v];
        if (bu == bv) {
            const double old_p = binOverPenalty(bin_area_top[bu]) + binOverPenalty(bin_area_bot[bu]);
            const double nbt = bin_area_top[bu] - static_cast<double>(atu) + static_cast<double>(atv);
            const double nbb = bin_area_bot[bu] + static_cast<double>(abu) - static_cast<double>(abv);
            d_bpen = (binOverPenalty(nbt) + binOverPenalty(nbb)) - old_p;
        } else {
            const double old_pu = binOverPenalty(bin_area_top[bu]) + binOverPenalty(bin_area_bot[bu]);
            const double old_pv = binOverPenalty(bin_area_top[bv]) + binOverPenalty(bin_area_bot[bv]);
            const double nbt_u = bin_area_top[bu] - static_cast<double>(atu);
            const double nbb_u = bin_area_bot[bu] + static_cast<double>(abu);
            const double nbt_v = bin_area_top[bv] + static_cast<double>(atv);
            const double nbb_v = bin_area_bot[bv] - static_cast<double>(abv);
            d_bpen = (binOverPenalty(nbt_u) + binOverPenalty(nbb_u) - old_pu) +
                     (binOverPenalty(nbt_v) + binOverPenalty(nbb_v) - old_pv);
        }

        ++mark_stamp;
        affected_nets.clear();
        for (int32_t idx = design.inst_net_start[u]; idx < design.inst_net_start[u + 1]; ++idx) {
            int32_t n = design.inst_nets[idx];
            if (net_mark[n] != mark_stamp) { net_mark[n] = mark_stamp; affected_nets.push_back(n); }
        }
        for (int32_t idx = design.inst_net_start[v]; idx < design.inst_net_start[v + 1]; ++idx) {
            int32_t n = design.inst_nets[idx];
            if (net_mark[n] != mark_stamp) { net_mark[n] = mark_stamp; affected_nets.push_back(n); }
        }

        double dh = 0.0;
        int32_t dc = 0;
        for (int32_t n : affected_nets) {
            const int32_t old_cross = (net_cache[n].top_cnt > 0 && net_cache[n].bot_cnt > 0) ? 1 : 0;
            int32_t new_cross = 0;
            const double nh = evalNetIfFlipped(n, u, v, new_cross);
            dh += (nh - net_cache[n].hpwl);
            dc += (new_cross - old_cross);
        }
        out_dhpwl = dh;
        out_dcuts = dc;
        return dh + cw * dc + d_bpen;
    };

    auto commitPairSwap = [&](int32_t u, int32_t v, double d_hpwl, int32_t d_cuts) {
        const Area atu = design.cellArea(u, Die::Top);
        const Area abu = design.cellArea(u, Die::Bottom);
        const Area atv = design.cellArea(v, Die::Top);
        const Area abv = design.cellArea(v, Die::Bottom);
        const int bu = inst_bin[u];
        const int bv = inst_bin[v];

        inst_die[u] = Die::Bottom;
        inst_die[v] = Die::Top;
        top_area = top_area - atu + atv;
        bot_area = bot_area + abu - abv;
        bin_area_top[bu] -= static_cast<double>(atu);
        bin_area_bot[bu] += static_cast<double>(abu);
        bin_area_top[bv] += static_cast<double>(atv);
        bin_area_bot[bv] -= static_cast<double>(abv);
        total_hpwl += d_hpwl;
        num_cuts += d_cuts;

        ++mark_stamp;
        for (int32_t idx = design.inst_net_start[u]; idx < design.inst_net_start[u + 1]; ++idx) {
            int32_t n = design.inst_nets[idx];
            if (net_mark[n] != mark_stamp) { net_mark[n] = mark_stamp; net_cache[n] = computeNetBox(n); }
        }
        for (int32_t idx = design.inst_net_start[v]; idx < design.inst_net_start[v + 1]; ++idx) {
            int32_t n = design.inst_nets[idx];
            if (net_mark[n] != mark_stamp) { net_mark[n] = mark_stamp; net_cache[n] = computeNetBox(n); }
        }
    };

    // Phase 2: Global + Net-Connected + Local-Bin Gain-Ordered 2-Cell Top<->Bottom Swaps
    // with lazy gain invalidation (only recompute solo_gain for cells sharing affected
    // nets with deg <= 64 or residing in modified bins).
    std::vector<double> solo_gain(N, 0.0);
    std::vector<uint8_t> gain_dirty(N, 1);
    std::vector<int32_t> net_order(M);
    std::iota(net_order.begin(), net_order.end(), 0);
    double cached_cw = -1.0;

    auto ensureGain = [&](int32_t cid, double cw) -> double {
        if (gain_dirty[cid]) {
            double dh = 0.0, db = 0.0;
            int32_t dc = 0;
            solo_gain[cid] = evalSingleFlip(cid, cw, dh, dc, db);
            gain_dirty[cid] = 0;
        }
        return solo_gain[cid];
    };

    auto invalidateAfterSwap = [&](int32_t u, int32_t v) {
        gain_dirty[u] = 1;
        gain_dirty[v] = 1;
        auto markInstNeighbors = [&](int32_t cid) {
            for (int32_t idx = design.inst_net_start[cid]; idx < design.inst_net_start[cid + 1]; ++idx) {
                const int32_t n = design.inst_nets[idx];
                if (design.netDegree(n) > 64) continue;  // High-deg nets evaluated via O(1) extrema cache
                for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
                    gain_dirty[design.net_pins[p].inst_id] = 1;
                }
            }
        };
        markInstNeighbors(u);
        markInstNeighbors(v);
        for (int32_t cid : bin_insts[inst_bin[u]]) gain_dirty[cid] = 1;
        if (inst_bin[v] != inst_bin[u]) {
            for (int32_t cid : bin_insts[inst_bin[v]]) gain_dirty[cid] = 1;
        }
    };

    for (int pass = 0; pass < params.swap_passes; ++pass) {
        int32_t swaps = 0;
        const double cw = curCutWeight();
        if (cw != cached_cw) {
            std::fill(gain_dirty.begin(), gain_dirty.end(), 1);
            cached_cw = cw;
        }

        // 2A. Net-Connected 2-Cell Swaps across crossing nets (captures strong shared-net synergy)
        std::shuffle(net_order.begin(), net_order.end(), rng);
        for (int32_t n : net_order) {
            if (net_cache[n].top_cnt == 0 || net_cache[n].bot_cnt == 0) continue;
            const int32_t p0 = design.net_pin_start[n];
            const int32_t p1 = design.net_pin_start[n + 1];
            if (p1 - p0 > 20) continue;

            int32_t tops_s[20], bots_s[20];
            int nt = 0, nb = 0;
            for (int32_t p = p0; p < p1; ++p) {
                const int32_t cid = design.net_pins[p].inst_id;
                if (inst_die[cid] == Die::Top) {
                    bool dup = false;
                    for (int k = 0; k < nt; ++k) if (tops_s[k] == cid) { dup = true; break; }
                    if (!dup) tops_s[nt++] = cid;
                } else {
                    bool dup = false;
                    for (int k = 0; k < nb; ++k) if (bots_s[k] == cid) { dup = true; break; }
                    if (!dup) bots_s[nb++] = cid;
                }
            }
            int32_t best_u = -1, best_v = -1, best_dc = 0;
            double best_delta = -1e-6, best_dh = 0.0;
            for (int ti = 0; ti < nt; ++ti) {
                const int32_t u = tops_s[ti];
                const Area atu = design.cellArea(u, Die::Top);
                const Area abu = design.cellArea(u, Die::Bottom);
                for (int bi = 0; bi < nb; ++bi) {
                    const int32_t v = bots_s[bi];
                    if (top_area - atu + design.cellArea(v, Die::Top) > max_top) continue;
                    if (bot_area + abu - design.cellArea(v, Die::Bottom) > max_bot) continue;
                    double dh = 0.0;
                    int32_t dc = 0;
                    const double delta = evalPairSwap(u, v, cw, dh, dc);
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_u = u; best_v = v;
                        best_dh = dh; best_dc = dc;
                    }
                }
            }
            if (best_u >= 0) {
                commitPairSwap(best_u, best_v, best_dh, best_dc);
                invalidateAfterSwap(best_u, best_v);
                ++swaps;
            }
        }

        // 2B. Spatially-Local 3x3-Bin Gain-Ordered 2-Cell Swaps
        // Eliminates bin-boundary walls while strictly preserving Top/Bottom spatial density alignment!
        std::vector<std::vector<int32_t>> b_tops(n_bins), b_bots(n_bins);
        for (int32_t i = 0; i < N; ++i) {
            ensureGain(i, cw);
            const int b = inst_bin[i];
            if (inst_die[i] == Die::Top) b_tops[b].push_back(i);
            else b_bots[b].push_back(i);
        }
        for (int b = 0; b < n_bins; ++b) {
            std::sort(b_tops[b].begin(), b_tops[b].end(), [&](int32_t a, int32_t c) { return solo_gain[a] < solo_gain[c]; });
            std::sort(b_bots[b].begin(), b_bots[b].end(), [&](int32_t a, int32_t c) { return solo_gain[a] < solo_gain[c]; });
        }

        std::vector<int32_t> bin_ord(n_bins);
        std::iota(bin_ord.begin(), bin_ord.end(), 0);
        std::shuffle(bin_ord.begin(), bin_ord.end(), rng);
        std::vector<int32_t> neigh_bots;
        neigh_bots.reserve(256);

        for (int b : bin_ord) {
            auto& tops = b_tops[b];
            if (tops.empty()) continue;
            const int bx0 = b % B;
            const int by0 = b / B;

            // Gather top-gain Bottom candidates across the 3x3 neighboring bins around `b`
            neigh_bots.clear();
            const size_t take_cap = (N > 60000) ? 32 : 16;
            const int try_cap = (N > 60000) ? 36 : 20;
            for (int dy = -1; dy <= 1; ++dy) {
                const int nby = by0 + dy;
                if (nby < 0 || nby >= B) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nbx = bx0 + dx;
                    if (nbx < 0 || nbx >= B) continue;
                    const auto& bb = b_bots[nby * B + nbx];
                    const size_t take = std::min<size_t>(bb.size(), take_cap);
                    for (size_t k = 0; k < take; ++k) {
                        if (inst_die[bb[k]] == Die::Bottom) neigh_bots.push_back(bb[k]);
                    }
                }
            }
            if (neigh_bots.empty()) continue;
            std::sort(neigh_bots.begin(), neigh_bots.end(), [&](int32_t a, int32_t c) {
                return solo_gain[a] < solo_gain[c];
            });

            const size_t top_limit = std::min<size_t>(tops.size(), neigh_bots.size() + take_cap);
            for (size_t ti = 0; ti < top_limit; ++ti) {
                const int32_t u = tops[ti];
                if (inst_die[u] != Die::Top) continue;
                if (solo_gain[u] + solo_gain[neigh_bots[0]] > 400.0) break;

                int32_t best_v = -1, best_dcuts = 0;
                double best_delta = -1e-6, best_dhpwl = 0.0;
                const Area atu = design.cellArea(u, Die::Top);
                const Area abu = design.cellArea(u, Die::Bottom);

                int tried = 0;
                for (size_t bi = 0; bi < neigh_bots.size() && tried < try_cap; ++bi) {
                    const int32_t v = neigh_bots[bi];
                    if (inst_die[v] != Die::Bottom) continue;
                    if (solo_gain[u] + solo_gain[v] > 450.0) break;
                    if (top_area - atu + design.cellArea(v, Die::Top) > max_top) continue;
                    if (bot_area + abu - design.cellArea(v, Die::Bottom) > max_bot) continue;
                    ++tried;

                    double dh = 0.0;
                    int32_t dc = 0;
                    const double delta = evalPairSwap(u, v, cw, dh, dc);
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_v = v;
                        best_dhpwl = dh;
                        best_dcuts = dc;
                    }
                }

                if (best_v >= 0) {
                    commitPairSwap(u, best_v, best_dhpwl, best_dcuts);
                    invalidateAfterSwap(u, best_v);
                    ++swaps;
                }
            }
        }
        if (swaps == 0) break;
    }

    // Phase 3: Connected-Frontier Multi-Cell FM Bursts with Exact Prefix-Sum Rollback
    // Allows moving tightly coupled 3..16 cell clusters across dies via temporary uphill moves,
    // pairing with area-compensating cells whenever TopDie or BottomDie is at max utilization.
    if (params.burst_passes > 0 && params.burst_depth >= 2) {
        std::vector<int32_t> lock_stamp(N, 0);
        std::vector<int32_t> front_stamp(N, 0);
        int32_t burst_id = 0;
        std::vector<int32_t> frontier;
        frontier.reserve(128);

        struct FlipRecord {
            int32_t cid;
            double d_hpwl;
            int32_t d_cuts;
        };
        std::vector<FlipRecord> flip_stack;
        flip_stack.reserve(static_cast<size_t>(params.burst_depth) * 2);
        std::vector<size_t> step_end(params.burst_depth + 1, 0);

        for (int bpass = 0; bpass < params.burst_passes; ++bpass) {
            const double cw = curCutWeight();
            if (cw != cached_cw) {
                std::fill(gain_dirty.begin(), gain_dirty.end(), 1);
                cached_cw = cw;
            }
            int32_t committed_bursts = 0;

            // Build per-bin and global compensator pools sorted by solo flip gain
            std::vector<std::vector<int32_t>> b_evict_top(n_bins), b_evict_bot(n_bins);
            std::vector<int32_t> evict_top, evict_bot;
            evict_top.reserve(N);
            evict_bot.reserve(N);
            std::vector<int32_t> seed_cells;
            seed_cells.reserve(N / 2 + 16);

            for (int32_t i = 0; i < N; ++i) {
                ensureGain(i, cw);
                const int b = inst_bin[i];
                if (inst_die[i] == Die::Top) {
                    b_evict_top[b].push_back(i);
                    evict_top.push_back(i);
                } else {
                    b_evict_bot[b].push_back(i);
                    evict_bot.push_back(i);
                }

                bool has_cut_net = false;
                for (int32_t idx = design.inst_net_start[i]; idx < design.inst_net_start[i + 1]; ++idx) {
                    const int32_t n = design.inst_nets[idx];
                    if (net_cache[n].top_cnt > 0 && net_cache[n].bot_cnt > 0 && design.netDegree(n) <= 24) {
                        has_cut_net = true;
                        break;
                    }
                }
                if (has_cut_net) seed_cells.push_back(i);
            }
            for (int b = 0; b < n_bins; ++b) {
                std::sort(b_evict_top[b].begin(), b_evict_top[b].end(), [&](int32_t a, int32_t c) { return solo_gain[a] < solo_gain[c]; });
                std::sort(b_evict_bot[b].begin(), b_evict_bot[b].end(), [&](int32_t a, int32_t c) { return solo_gain[a] < solo_gain[c]; });
            }
            std::sort(evict_top.begin(), evict_top.end(), [&](int32_t a, int32_t c) { return solo_gain[a] < solo_gain[c]; });
            std::sort(evict_bot.begin(), evict_bot.end(), [&](int32_t a, int32_t c) { return solo_gain[a] < solo_gain[c]; });
            std::shuffle(seed_cells.begin(), seed_cells.end(), rng);

            size_t cur_et = 0, cur_eb = 0;
            const size_t seed_budget = (params.max_burst_seeds > 0)
                ? static_cast<size_t>(params.max_burst_seeds)
                : std::max<size_t>(4500, std::min<size_t>(20000, static_cast<size_t>(N / 8)));
            const size_t max_seeds = std::min<size_t>(seed_cells.size(), seed_budget);

            auto addNeighborsToFrontier = [&](int32_t cid, int32_t bid) {
                for (int32_t idx = design.inst_net_start[cid]; idx < design.inst_net_start[cid + 1]; ++idx) {
                    const int32_t n = design.inst_nets[idx];
                    if (design.netDegree(n) > 20) continue;
                    for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
                        const int32_t nb = design.net_pins[p].inst_id;
                        if (lock_stamp[nb] != bid && front_stamp[nb] != bid && frontier.size() < 96) {
                            front_stamp[nb] = bid;
                            frontier.push_back(nb);
                        }
                    }
                }
            };

            for (size_t si = 0; si < max_seeds; ++si) {
                const int32_t seed_c = seed_cells[si];
                ++burst_id;
                frontier.clear();
                flip_stack.clear();
                step_end[0] = 0;

                front_stamp[seed_c] = burst_id;
                frontier.push_back(seed_c);

                double cum_obj = 0.0;
                double best_cum_obj = -1e-5;
                int best_step = 0;

                for (int step = 1; step <= params.burst_depth; ++step) {
                    int32_t best_w = -1, best_comp = -1;
                    int32_t best_fi = -1;
                    double best_step_obj = std::numeric_limits<double>::infinity();
                    double best_dh1 = 0.0;
                    int32_t best_dc1 = 0;

                    for (int32_t fi = 0; fi < static_cast<int32_t>(frontier.size()); ++fi) {
                        const int32_t w = frontier[fi];
                        if (lock_stamp[w] == burst_id) continue;

                        const Die new_d = otherDie(inst_die[w]);
                        const Area atw = design.cellArea(w, Die::Top);
                        const Area abw = design.cellArea(w, Die::Bottom);
                        const Area ntop = (new_d == Die::Top) ? (top_area + atw) : (top_area - atw);
                        const Area nbot = (new_d == Die::Bottom) ? (bot_area + abw) : (bot_area - abw);

                        double dh = 0.0, db = 0.0;
                        int32_t dc = 0;
                        const double w_obj = evalSingleFlip(w, cw, dh, dc, db);

                        if (ntop <= max_top && nbot <= max_bot) {
                            if (w_obj < best_step_obj) {
                                best_step_obj = w_obj;
                                best_w = w;
                                best_comp = -1;
                                best_fi = fi;
                                best_dh1 = dh;
                                best_dc1 = dc;
                            }
                        } else if (new_d == Die::Top && ntop > max_top) {
                            // Need to evict a Top cell `c` to Bottom: search 3x3 local bins around `w` first!
                            const int wbx = inst_bx[w], wby = inst_by[w];
                            int tried = 0;
                            for (int dy = -1; dy <= 1; ++dy) {
                                const int nby = wby + dy;
                                if (nby < 0 || nby >= B) continue;
                                for (int dx = -1; dx <= 1; ++dx) {
                                    const int nbx = wbx + dx;
                                    if (nbx < 0 || nbx >= B) continue;
                                    const auto& pool = b_evict_top[nby * B + nbx];
                                    int loc_t = 0;
                                    for (int32_t c : pool) {
                                        if (loc_t >= 2 || tried >= 10) break;
                                        if (best_step_obj < 1e30 && w_obj + solo_gain[c] > best_step_obj + 600.0) break;
                                        if (c == w || inst_die[c] != Die::Top || lock_stamp[c] == burst_id) continue;
                                        if (ntop - design.cellArea(c, Die::Top) > max_top) continue;
                                        if (nbot + design.cellArea(c, Die::Bottom) > max_bot) continue;
                                        ++loc_t; ++tried;
                                        double dh_p = 0.0;
                                        int32_t dc_p = 0;
                                        const double pair_obj = evalPairSwap(c, w, cw, dh_p, dc_p);
                                        if (pair_obj < best_step_obj) {
                                            best_step_obj = pair_obj;
                                            best_w = w; best_comp = c; best_fi = fi;
                                        }
                                    }
                                }
                            }
                            if (tried == 0) {
                                // Ultra-tight utilization fallback: global pool with spatial distance penalty
                                while (cur_et < evict_top.size() && inst_die[evict_top[cur_et]] != Die::Top) ++cur_et;
                                for (size_t k = cur_et; k < evict_top.size() && tried < 6; ++k) {
                                    const int32_t c = evict_top[k];
                                    if (best_step_obj < 1e30 && w_obj + solo_gain[c] > best_step_obj + 600.0) break;
                                    if (c == w || inst_die[c] != Die::Top || lock_stamp[c] == burst_id) continue;
                                    if (ntop - design.cellArea(c, Die::Top) > max_top) continue;
                                    if (nbot + design.cellArea(c, Die::Bottom) > max_bot) continue;
                                    ++tried;
                                    double dh_p = 0.0;
                                    int32_t dc_p = 0;
                                    const double dist_pen = 0.20 * (std::abs(state.x[c] - state.x[w]) + std::abs(state.y[c] - state.y[w]));
                                    const double pair_obj = evalPairSwap(c, w, cw, dh_p, dc_p) + dist_pen;
                                    if (pair_obj < best_step_obj) {
                                        best_step_obj = pair_obj;
                                        best_w = w; best_comp = c; best_fi = fi;
                                    }
                                }
                            }
                        } else if (new_d == Die::Bottom && nbot > max_bot) {
                            // Need to evict a Bottom cell `c` to Top: search 3x3 local bins around `w` first!
                            const int wbx = inst_bx[w], wby = inst_by[w];
                            int tried = 0;
                            for (int dy = -1; dy <= 1; ++dy) {
                                const int nby = wby + dy;
                                if (nby < 0 || nby >= B) continue;
                                for (int dx = -1; dx <= 1; ++dx) {
                                    const int nbx = wbx + dx;
                                    if (nbx < 0 || nbx >= B) continue;
                                    const auto& pool = b_evict_bot[nby * B + nbx];
                                    int loc_t = 0;
                                    for (int32_t c : pool) {
                                        if (loc_t >= 2 || tried >= 10) break;
                                        if (best_step_obj < 1e30 && w_obj + solo_gain[c] > best_step_obj + 600.0) break;
                                        if (c == w || inst_die[c] != Die::Bottom || lock_stamp[c] == burst_id) continue;
                                        if (ntop + design.cellArea(c, Die::Top) > max_top) continue;
                                        if (nbot - design.cellArea(c, Die::Bottom) > max_bot) continue;
                                        ++loc_t; ++tried;
                                        double dh_p = 0.0;
                                        int32_t dc_p = 0;
                                        const double pair_obj = evalPairSwap(w, c, cw, dh_p, dc_p);
                                        if (pair_obj < best_step_obj) {
                                            best_step_obj = pair_obj;
                                            best_w = w; best_comp = c; best_fi = fi;
                                        }
                                    }
                                }
                            }
                            if (tried == 0) {
                                while (cur_eb < evict_bot.size() && inst_die[evict_bot[cur_eb]] != Die::Bottom) ++cur_eb;
                                for (size_t k = cur_eb; k < evict_bot.size() && tried < 6; ++k) {
                                    const int32_t c = evict_bot[k];
                                    if (best_step_obj < 1e30 && w_obj + solo_gain[c] > best_step_obj + 600.0) break;
                                    if (c == w || inst_die[c] != Die::Bottom || lock_stamp[c] == burst_id) continue;
                                    if (ntop + design.cellArea(c, Die::Top) > max_top) continue;
                                    if (nbot - design.cellArea(c, Die::Bottom) > max_bot) continue;
                                    ++tried;
                                    double dh_p = 0.0;
                                    int32_t dc_p = 0;
                                    const double dist_pen = 0.20 * (std::abs(state.x[c] - state.x[w]) + std::abs(state.y[c] - state.y[w]));
                                    const double pair_obj = evalPairSwap(w, c, cw, dh_p, dc_p) + dist_pen;
                                    if (pair_obj < best_step_obj) {
                                        best_step_obj = pair_obj;
                                        best_w = w; best_comp = c; best_fi = fi;
                                    }
                                }
                            }
                        }
                    }

                    // Stop burst if no legal move or uphill penalty is excessive
                    if (best_w < 0 || best_step_obj > 2500.0) break;

                    // Remove best_w from frontier
                    frontier[best_fi] = frontier.back();
                    frontier.pop_back();
                    lock_stamp[best_w] = burst_id;

                    if (best_comp < 0) {
                        applySingleFlip(best_w, best_dh1, best_dc1);
                        flip_stack.push_back(FlipRecord{best_w, best_dh1, best_dc1});
                    } else {
                        lock_stamp[best_comp] = burst_id;
                        double dh1 = 0.0, db1 = 0.0;
                        int32_t dc1 = 0;
                        evalSingleFlip(best_w, cw, dh1, dc1, db1);
                        applySingleFlip(best_w, dh1, dc1);
                        flip_stack.push_back(FlipRecord{best_w, dh1, dc1});

                        double dh2 = 0.0, db2 = 0.0;
                        int32_t dc2 = 0;
                        evalSingleFlip(best_comp, cw, dh2, dc2, db2);
                        applySingleFlip(best_comp, dh2, dc2);
                        flip_stack.push_back(FlipRecord{best_comp, dh2, dc2});
                    }

                    addNeighborsToFrontier(best_w, burst_id);
                    cum_obj += best_step_obj;
                    step_end[step] = flip_stack.size();

                    if (cum_obj < best_cum_obj) {
                        best_cum_obj = cum_obj;
                        best_step = step;
                    }
                    // Early stop if cumulative deficit is too deep to recover
                    if (cum_obj - best_cum_obj > 4000.0) break;
                }

                // Roll back trailing non-improving steps [best_step + 1 .. actual_steps]
                const size_t target_sz = step_end[best_step];
                while (flip_stack.size() > target_sz) {
                    const int32_t cid = flip_stack.back().cid;
                    flip_stack.pop_back();
                    double dh = 0.0, db = 0.0;
                    int32_t dc = 0;
                    evalSingleFlip(cid, cw, dh, dc, db);
                    applySingleFlip(cid, dh, dc);
                }
                if (best_step > 0) {
                    for (const auto& fr : flip_stack) {
                        gain_dirty[fr.cid] = 1;
                        for (int32_t idx = design.inst_net_start[fr.cid]; idx < design.inst_net_start[fr.cid + 1]; ++idx) {
                            const int32_t n = design.inst_nets[idx];
                            if (design.netDegree(n) > 64) continue;
                            for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
                                gain_dirty[design.net_pins[p].inst_id] = 1;
                            }
                        }
                        for (int32_t cid : bin_insts[inst_bin[fr.cid]]) gain_dirty[cid] = 1;
                    }
                    ++committed_bursts;
                }
            }
            if (committed_bursts == 0 || (N > 60000 && committed_bursts < 10)) break;
        }
    }

    if (params.verbose) {
        const double die_a = static_cast<double>(design.dieArea());
        std::printf("  [PartRefine] final: est_HPWL=%.0f cuts=%d/%d TopUtil=%.2f%% BotUtil=%.2f%%\n",
                    total_hpwl, num_cuts, max_terms,
                    100.0 * top_area / die_a, 100.0 * bot_area / die_a);
    }
    return (init_hpwl - total_hpwl) / std::max(1.0, init_hpwl);
}

}  // namespace placer3d
