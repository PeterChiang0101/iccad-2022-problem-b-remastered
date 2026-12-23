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

struct NetBoxCache {
    int32_t top_cnt = 0;
    int32_t bot_cnt = 0;
    double t_minx = 0, t_maxx = 0, t_miny = 0, t_maxy = 0;
    double b_minx = 0, b_maxx = 0, b_miny = 0, b_maxy = 0;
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

void refinePartitionGeometryAware(const Design& design,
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
    const int B = std::max(2, std::min(params.bin_dim, static_cast<int>(std::sqrt(std::max(1, N)) / 2)));
    const int n_bins = B * B;
    const double box_lx = state.core.active ? static_cast<double>(state.core.lx) : static_cast<double>(design.die_lx);
    const double box_ly = state.core.active ? static_cast<double>(state.core.ly) : static_cast<double>(design.die_ly);
    const double box_w  = state.core.active ? static_cast<double>(state.core.ux - state.core.lx) : static_cast<double>(design.dieW());
    const double box_h  = state.core.active ? static_cast<double>(state.core.uy - state.core.ly) : static_cast<double>(design.dieH());
    const double bw = std::max(1.0, box_w / B);
    const double bh = std::max(1.0, box_h / B);
    const double bin_area = bw * bh;

    std::vector<int32_t> inst_bin(N);
    std::vector<double> bin_area_top(n_bins, 0.0), bin_area_bot(n_bins, 0.0);
    std::vector<std::vector<int32_t>> bin_insts(n_bins);

    Area top_area = 0, bot_area = 0;
    for (int32_t i = 0; i < N; ++i) {
        int bx = std::clamp(static_cast<int>((state.x[i] - box_lx) / bw), 0, B - 1);
        int by = std::clamp(static_cast<int>((state.y[i] - box_ly) / bh), 0, B - 1);
        int b = by * B + bx;
        inst_bin[i] = b;
        bin_insts[b].push_back(i);
        if (inst_die[i] == Die::Top) {
            top_area += design.cellArea(i, Die::Top);
            bin_area_top[b] += static_cast<double>(design.cellArea(i, Die::Top));
        } else {
            bot_area += design.cellArea(i, Die::Bottom);
            bin_area_bot[b] += static_cast<double>(design.cellArea(i, Die::Bottom));
        }
    }

    // Helper: compute exact net cache entry
    auto computeNetBox = [&](int32_t n) -> NetBoxCache {
        NetBoxCache c;
        constexpr double INF  = std::numeric_limits<double>::infinity();
        constexpr double NINF = -std::numeric_limits<double>::infinity();
        c.t_minx = c.t_miny = c.b_minx = c.b_miny = INF;
        c.t_maxx = c.t_maxy = c.b_maxx = c.b_maxy = NINF;
        for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
            const int32_t inst = design.net_pins[p].inst_id;
            if (inst_die[inst] == Die::Top) {
                ++c.top_cnt;
                c.t_minx = std::min(c.t_minx, px_top[p]);
                c.t_maxx = std::max(c.t_maxx, px_top[p]);
                c.t_miny = std::min(c.t_miny, py_top[p]);
                c.t_maxy = std::max(c.t_maxy, py_top[p]);
            } else {
                ++c.bot_cnt;
                c.b_minx = std::min(c.b_minx, px_bot[p]);
                c.b_maxx = std::max(c.b_maxx, px_bot[p]);
                c.b_miny = std::min(c.b_miny, py_bot[p]);
                c.b_maxy = std::max(c.b_maxy, py_bot[p]);
            }
        }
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

    // Fast exact net HPWL evaluation when a single instance `flip_i` is hypothetically flipped
    // (or two instances `flip_i, flip_j` are hypothetically swapped).
    auto evalNetIfFlipped = [&](int32_t n, int32_t flip_a, int32_t flip_b, int32_t& out_cross) -> double {
        const int32_t deg = design.netDegree(n);
        const NetBoxCache& c = net_cache[n];

        // Fast O(1) path for large-degree nets (> 48 pins) when flipped pins are strictly interior
        if (deg > 48 && flip_b < 0) {
            bool need_rescan = false;
            int32_t tc = c.top_cnt, bc = c.bot_cnt;
            double tmnx = c.t_minx, tmxx = c.t_maxx, tmny = c.t_miny, tmxy = c.t_maxy;
            double bmnx = c.b_minx, bmxx = c.b_maxx, bmny = c.b_miny, bmxy = c.b_maxy;

            const Die old_d = inst_die[flip_a];
            for (int32_t ip = design.inst_pin_start[flip_a]; ip < design.inst_pin_start[flip_a + 1]; ++ip) {
                if (design.inst_pins[ip].net_id != n) continue;
                const auto ot = design.pinOffset(flip_a, design.inst_pins[ip].pin_id, Die::Top);
                const auto ob = design.pinOffset(flip_a, design.inst_pins[ip].pin_id, Die::Bottom);
                const double xt = state.x[flip_a] - 0.5 * design.cellW(flip_a, Die::Top) + ot.dx;
                const double yt = state.y[flip_a] - 0.5 * design.cellH(flip_a, Die::Top) + ot.dy;
                const double xb = state.x[flip_a] - 0.5 * design.cellW(flip_a, Die::Bottom) + ob.dx;
                const double yb = state.y[flip_a] - 0.5 * design.cellH(flip_a, Die::Bottom) + ob.dy;
                if (old_d == Die::Top) {
                    --tc;
                    if (tc == 0 || xt <= c.t_minx + 1e-6 || xt >= c.t_maxx - 1e-6 ||
                        yt <= c.t_miny + 1e-6 || yt >= c.t_maxy - 1e-6) {
                        need_rescan = true;
                        break;
                    }
                    ++bc;
                    if (bc == 1) { bmnx = bmxx = xb; bmny = bmxy = yb; }
                    else {
                        bmnx = std::min(bmnx, xb); bmxx = std::max(bmxx, xb);
                        bmny = std::min(bmny, yb); bmxy = std::max(bmxy, yb);
                    }
                } else {
                    --bc;
                    if (bc == 0 || xb <= c.b_minx + 1e-6 || xb >= c.b_maxx - 1e-6 ||
                        yb <= c.b_miny + 1e-6 || yb >= c.b_maxy - 1e-6) {
                        need_rescan = true;
                        break;
                    }
                    ++tc;
                    if (tc == 1) { tmnx = tmxx = xt; tmny = tmxy = yt; }
                    else {
                        tmnx = std::min(tmnx, xt); tmxx = std::max(tmxx, xt);
                        tmny = std::min(tmny, yt); tmxy = std::max(tmxy, yt);
                    }
                }
            }
            if (!need_rescan) {
                out_cross = (tc > 0 && bc > 0) ? 1 : 0;
                if (tc > 0 && bc > 0) {
                    return minCrossSpan1D(tmnx, tmxx, bmnx, bmxx, tmin_x, tmax_x) +
                           minCrossSpan1D(tmny, tmxy, bmny, bmxy, tmin_y, tmax_y);
                } else if (tc > 0) {
                    return (tmxx - tmnx) + (tmxy - tmny);
                } else {
                    return (bmxx - bmnx) + (bmxy - bmny);
                }
            }
        }

        // Exact scan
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

    // Penalty weights calibrated to physical wirelength scale
    const double term_pitch = 0.5 * (design.termPitchX() + design.termPitchY());
    const double base_cut_w = (params.cut_penalty_w >= 0.0) ? params.cut_penalty_w : (0.15 * term_pitch);
    const double avg_cell_w = std::sqrt(static_cast<double>(design.dieArea()) / std::max(1, N));
    const double den_w = (params.local_den_w > 0.0) ? params.local_den_w : (2.0 * avg_cell_w * B);
    const double bin_cap_ratio = 0.96;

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

    // Phase 1: Single-cell FM / greedy coordinate descent passes
    for (int pass = 0; pass < params.fm_passes; ++pass) {
        std::shuffle(order.begin(), order.end(), rng);
        int32_t moves = 0;
        const double cw = curCutWeight();

        for (int32_t i : order) {
            const Die old_d = inst_die[i];
            const Die new_d = otherDie(old_d);
            const Area at = design.cellArea(i, Die::Top);
            const Area ab = design.cellArea(i, Die::Bottom);
            const Area next_top = (new_d == Die::Top) ? (top_area + at) : (top_area - at);
            const Area next_bot = (new_d == Die::Bottom) ? (bot_area + ab) : (bot_area - ab);
            if (next_top > max_top || next_bot > max_bot) continue;

            // Local density change
            const int b = inst_bin[i];
            const double old_bpen = binOverPenalty(bin_area_top[b]) + binOverPenalty(bin_area_bot[b]);
            const double new_bt = bin_area_top[b] + ((new_d == Die::Top) ? static_cast<double>(at) : -static_cast<double>(at));
            const double new_bb = bin_area_bot[b] + ((new_d == Die::Bottom) ? static_cast<double>(ab) : -static_cast<double>(ab));
            const double new_bpen = binOverPenalty(new_bt) + binOverPenalty(new_bb);

            double d_hpwl = 0.0;
            int32_t d_cuts = 0;
            for (int32_t idx = design.inst_net_start[i]; idx < design.inst_net_start[i + 1]; ++idx) {
                const int32_t n = design.inst_nets[idx];
                const int32_t old_cross = (net_cache[n].top_cnt > 0 && net_cache[n].bot_cnt > 0) ? 1 : 0;
                int32_t new_cross = 0;
                const double nh = evalNetIfFlipped(n, i, -1, new_cross);
                d_hpwl += (nh - net_cache[n].hpwl);
                d_cuts += (new_cross - old_cross);
            }

            const double delta = d_hpwl + cw * d_cuts + (new_bpen - old_bpen);
            if (delta < -1e-6) {
                inst_die[i] = new_d;
                top_area = next_top;
                bot_area = next_bot;
                bin_area_top[b] = new_bt;
                bin_area_bot[b] = new_bb;
                total_hpwl += d_hpwl;
                num_cuts += d_cuts;
                for (int32_t idx = design.inst_net_start[i]; idx < design.inst_net_start[i + 1]; ++idx) {
                    const int32_t n = design.inst_nets[idx];
                    net_cache[n] = computeNetBox(n);
                }
                ++moves;
            }
        }
        if (moves == 0) break;
    }

    // Phase 2: Gain-Ordered Local 2-Cell Top<->Bottom Swaps within the same spatial bin
    // Sorts Top and Bottom cells by their exact solo flip gain so the most-improving pairs
    // are matched immediately even on ultra-tight utilization windows (e.g. case3_hidden 0.33%).
    std::vector<int32_t> net_mark(M, 0);
    int32_t mark_stamp = 0;
    std::vector<int32_t> affected_nets;
    affected_nets.reserve(64);
    std::vector<double> solo_gain(N, 0.0);

    for (int pass = 0; pass < params.swap_passes; ++pass) {
        int32_t swaps = 0;
        const double cw = curCutWeight();

        // Compute exact solo flip delta for all cells once per pass
        for (int32_t i = 0; i < N; ++i) {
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
            solo_gain[i] = dh + cw * dc;
        }

        for (int b = 0; b < n_bins; ++b) {
            auto& members = bin_insts[b];
            if (members.size() < 2) continue;

            std::vector<int32_t> tops, bots;
            for (int32_t i : members) {
                if (inst_die[i] == Die::Top) tops.push_back(i);
                else bots.push_back(i);
            }
            if (tops.empty() || bots.empty()) continue;

            // Sort ascending (most negative = biggest improvement!)
            std::sort(tops.begin(), tops.end(), [&](int32_t a, int32_t c) { return solo_gain[a] < solo_gain[c]; });
            std::sort(bots.begin(), bots.end(), [&](int32_t a, int32_t c) { return solo_gain[a] < solo_gain[c]; });

            const size_t top_limit = std::min(tops.size(), bots.size() * 2 + 16);
            const int k_try = std::min<int>(12, static_cast<int>(bots.size()));

            for (size_t ti = 0; ti < top_limit; ++ti) {
                const int32_t u = tops[ti];
                if (inst_die[u] != Die::Top) continue;
                // Early skip if even the best bottom partner cannot make combined solo gain negative
                if (solo_gain[u] + solo_gain[bots[0]] > 500.0) break;

                int32_t best_v = -1;
                double best_delta = -1e-6;
                double best_dhpwl = 0.0;
                int32_t best_dcuts = 0;

                const Area atu = design.cellArea(u, Die::Top);
                const Area abu = design.cellArea(u, Die::Bottom);

                int tried = 0;
                for (size_t bi = 0; bi < bots.size() && tried < k_try; ++bi) {
                    const int32_t v = bots[bi];
                    if (inst_die[v] != Die::Bottom) continue;

                    const Area atv = design.cellArea(v, Die::Top);
                    const Area abv = design.cellArea(v, Die::Bottom);
                    const Area next_top = top_area - atu + atv;
                    const Area next_bot = bot_area + abu - abv;
                    if (next_top > max_top || next_bot > max_bot) continue;
                    ++tried;

                    ++mark_stamp;
                    affected_nets.clear();
                    for (int32_t idx = design.inst_net_start[u]; idx < design.inst_net_start[u + 1]; ++idx) {
                        int32_t n = design.inst_nets[idx];
                        if (net_mark[n] != mark_stamp) {
                            net_mark[n] = mark_stamp;
                            affected_nets.push_back(n);
                        }
                    }
                    for (int32_t idx = design.inst_net_start[v]; idx < design.inst_net_start[v + 1]; ++idx) {
                        int32_t n = design.inst_nets[idx];
                        if (net_mark[n] != mark_stamp) {
                            net_mark[n] = mark_stamp;
                            affected_nets.push_back(n);
                        }
                    }

                    double d_hpwl = 0.0;
                    int32_t d_cuts = 0;
                    for (int32_t n : affected_nets) {
                        const int32_t old_cross = (net_cache[n].top_cnt > 0 && net_cache[n].bot_cnt > 0) ? 1 : 0;
                        int32_t new_cross = 0;
                        const double nh = evalNetIfFlipped(n, u, v, new_cross);
                        d_hpwl += (nh - net_cache[n].hpwl);
                        d_cuts += (new_cross - old_cross);
                    }

                    const double delta = d_hpwl + cw * d_cuts;
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_v = v;
                        best_dhpwl = d_hpwl;
                        best_dcuts = d_cuts;
                    }
                }

                if (best_v >= 0) {
                    const int32_t v = best_v;
                    const Area atv = design.cellArea(v, Die::Top);
                    const Area abv = design.cellArea(v, Die::Bottom);
                    inst_die[u] = Die::Bottom;
                    inst_die[v] = Die::Top;
                    top_area = top_area - atu + atv;
                    bot_area = bot_area + abu - abv;
                    bin_area_top[b] += static_cast<double>(atv - atu);
                    bin_area_bot[b] += static_cast<double>(abu - abv);
                    total_hpwl += best_dhpwl;
                    num_cuts += best_dcuts;

                    ++mark_stamp;
                    for (int32_t idx = design.inst_net_start[u]; idx < design.inst_net_start[u + 1]; ++idx) {
                        int32_t n = design.inst_nets[idx];
                        if (net_mark[n] != mark_stamp) {
                            net_mark[n] = mark_stamp;
                            net_cache[n] = computeNetBox(n);
                        }
                    }
                    for (int32_t idx = design.inst_net_start[v]; idx < design.inst_net_start[v + 1]; ++idx) {
                        int32_t n = design.inst_nets[idx];
                        if (net_mark[n] != mark_stamp) {
                            net_mark[n] = mark_stamp;
                            net_cache[n] = computeNetBox(n);
                        }
                    }
                    ++swaps;
                }
            }
        }
        if (swaps == 0) break;
    }

    if (params.verbose) {
        const double die_a = static_cast<double>(design.dieArea());
        std::printf("  [PartRefine] final: est_HPWL=%.0f cuts=%d/%d TopUtil=%.2f%% BotUtil=%.2f%%\n",
                    total_hpwl, num_cuts, max_terms,
                    100.0 * top_area / die_a, 100.0 * bot_area / die_a);
    }
}

}  // namespace placer3d
