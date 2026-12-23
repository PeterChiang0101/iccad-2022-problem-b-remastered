#include "placer3d/small_solver.hpp"
#include "placer3d/evaluator.hpp"
#include "placer3d/terminal_placer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <omp.h>
#include <random>
#include <vector>

namespace placer3d {

namespace {

// Fast legality check & exact HPWL for a small placement (N <= 32)
bool isRowPlacementLegal(const Design& d, const Placement& pl, Die die) {
    const int di = dieIdx(die);
    const auto& dr = d.rows[di];
    const int32_t N = d.numInsts();

    for (int32_t i = 0; i < N; ++i) {
        if (pl.inst_die[i] != die) continue;
        const Coord xi = pl.inst_x[i];
        const Coord yi = pl.inst_y[i];
        const Coord wi = d.cellW(i, die);
        if (xi < dr.start_x || xi + wi > dr.endX()) return false;
        if (yi < dr.start_y || (yi - dr.start_y) % dr.row_height != 0) return false;
        const int32_t ri = (yi - dr.start_y) / dr.row_height;
        if (ri < 0 || ri >= dr.repeat_cnt) return false;

        for (int32_t j = i + 1; j < N; ++j) {
            if (pl.inst_die[j] != die) continue;
            if (pl.inst_y[j] != yi) continue;
            const Coord xj = pl.inst_x[j];
            const Coord wj = d.cellW(j, die);
            if (!(xi + wi <= xj || xj + wj <= xi)) return false;
        }
    }
    return true;
}

// Greedy initial legal packing for a given die assignment
bool buildInitialSmallPlacement(const Design& d, const std::vector<Die>& die_assign, Placement& pl) {
    pl.init(d);
    pl.inst_die = die_assign;

    for (int di = 0; di < 2; ++di) {
        const Die die = (di == 1) ? Die::Top : Die::Bottom;
        const auto& dr = d.rows[di];
        std::vector<int32_t> cells;
        for (int32_t i = 0; i < d.numInsts(); ++i) {
            if (pl.inst_die[i] == die) cells.push_back(i);
        }
        // Sort widest first for guaranteed packing
        std::sort(cells.begin(), cells.end(), [&](int32_t a, int32_t b) {
            return d.cellW(a, die) > d.cellW(b, die);
        });
        std::vector<Coord> row_cur(dr.repeat_cnt, dr.start_x);
        for (int32_t id : cells) {
            Coord cw = d.cellW(id, die);
            int32_t best_r = -1;
            for (int32_t r = 0; r < dr.repeat_cnt; ++r) {
                if (row_cur[r] + cw <= dr.endX()) {
                    if (best_r < 0 || row_cur[r] < row_cur[best_r]) best_r = r;
                }
            }
            if (best_r < 0) return false;
            pl.inst_x[id] = row_cur[best_r];
            pl.inst_y[id] = dr.start_y + best_r * dr.row_height;
            row_cur[best_r] += cw;
        }
    }
    pl.updateCrossingFlags(d);
    return true;
}

// Exact optimal terminal placement for tiny number of terminals (<= 6) by coordinate descent + multi-order
void placeSmallTerminals(const Design& d, Placement& pl) {
    TerminalPlacerParams tp;
    tp.swap_passes = 4;
    tp.search_radius = 4;
    tp.offgrid_passes = 4;
    tp.verbose = false;
    placeTerminals(d, pl, tp);
}

// Optimize continuous integer coordinates for a fixed die assignment via Simulated Annealing
Placement optimizeFixedPartitionSA(const Design& d,
                                   const std::vector<Die>& die_assign,
                                   uint32_t seed,
                                   int sa_iters) {
    Placement cur;
    if (!buildInitialSmallPlacement(d, die_assign, cur)) {
        cur.init(d);
        return cur;
    }
    placeSmallTerminals(d, cur);
    HPWL cur_cost = computeHPWL(d, cur);
    Placement best = cur;
    HPWL best_cost = cur_cost;

    const int32_t N = d.numInsts();
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<int32_t> pick_cell(0, N - 1);

    const double T0 = std::max(10.0, 0.4 * (d.dieW() + d.dieH()));
    const double T1 = 0.2;

    for (int it = 0; it < sa_iters; ++it) {
        const double progress = static_cast<double>(it) / std::max(1, sa_iters - 1);
        const double T = T0 * std::pow(T1 / T0, progress);

        Placement cand = cur;
        int move_type = rng() % 3;

        if (move_type == 0) {
            // Shift a single cell in x (and optionally change row)
            int32_t i = pick_cell(rng);
            const Die die = cand.inst_die[i];
            const auto& dr = d.rows[dieIdx(die)];
            const Coord cw = d.cellW(i, die);
            const Coord max_x = dr.endX() - cw;
            if (max_x < dr.start_x) continue;

            if ((rng() & 3) == 0) {
                int32_t r = rng() % dr.repeat_cnt;
                cand.inst_y[i] = dr.start_y + r * dr.row_height;
            }
            const int32_t span = std::max<int32_t>(1, static_cast<int32_t>(std::ceil((1.0 - 0.8 * progress) * (max_x - dr.start_x))));
            std::uniform_int_distribution<int32_t> dx_dist(-span, span);
            cand.inst_x[i] = std::clamp(cand.inst_x[i] + dx_dist(rng), dr.start_x, max_x);
            if (!isRowPlacementLegal(d, cand, die)) continue;
        } else if (move_type == 1) {
            // Swap two cells on the same die (with local x adjustment if widths differ)
            int32_t i = pick_cell(rng);
            int32_t j = pick_cell(rng);
            if (i == j || cand.inst_die[i] != cand.inst_die[j]) continue;
            const Die die = cand.inst_die[i];
            const auto& dr = d.rows[dieIdx(die)];
            std::swap(cand.inst_x[i], cand.inst_x[j]);
            std::swap(cand.inst_y[i], cand.inst_y[j]);
            cand.inst_x[i] = std::clamp(cand.inst_x[i], dr.start_x, dr.endX() - d.cellW(i, die));
            cand.inst_x[j] = std::clamp(cand.inst_x[j], dr.start_x, dr.endX() - d.cellW(j, die));
            if (!isRowPlacementLegal(d, cand, die)) continue;
        } else {
            // Re-pack a random row with random permutation and slight random spacing
            const Die die = (rng() & 1) ? Die::Top : Die::Bottom;
            const auto& dr = d.rows[dieIdx(die)];
            int32_t r = rng() % dr.repeat_cnt;
            Coord ry = dr.start_y + r * dr.row_height;
            std::vector<int32_t> rc;
            for (int32_t i = 0; i < N; ++i) {
                if (cand.inst_die[i] == die && cand.inst_y[i] == ry) rc.push_back(i);
            }
            if (rc.empty()) continue;
            std::shuffle(rc.begin(), rc.end(), rng);
            Coord sum_w = 0;
            for (int32_t id : rc) sum_w += d.cellW(id, die);
            Coord slack = dr.row_length - sum_w;
            if (slack < 0) continue;
            Coord x_cur = dr.start_x;
            for (int32_t id : rc) {
                Coord gap = (slack > 0) ? (rng() % (slack + 1)) : 0;
                x_cur += gap;
                slack -= gap;
                cand.inst_x[id] = x_cur;
                x_cur += d.cellW(id, die);
            }
        }

        // Fast terminal update: only re-solve terminals periodically or when exact check needed
        placeSmallTerminals(d, cand);
        HPWL cand_cost = computeHPWL(d, cand);
        const double delta = static_cast<double>(cand_cost - cur_cost);
        if (delta <= 0.0 || u01(rng) < std::exp(-delta / T)) {
            cur = std::move(cand);
            cur_cost = cand_cost;
            if (cur_cost < best_cost) {
                best = cur;
                best_cost = cur_cost;
            }
        }
    }

    // Final exact coordinate polish on best
    for (int pass = 0; pass < 5; ++pass) {
        bool improved = false;
        for (int32_t i = 0; i < N; ++i) {
            const Die die = best.inst_die[i];
            const auto& dr = d.rows[dieIdx(die)];
            const Coord cw = d.cellW(i, die);
            const Coord orig_x = best.inst_x[i];
            const Coord orig_y = best.inst_y[i];
            for (int32_t r = 0; r < dr.repeat_cnt; ++r) {
                Coord ry = dr.start_y + r * dr.row_height;
                for (Coord x = dr.start_x; x <= dr.endX() - cw; ++x) {
                    Placement cand = best;
                    cand.inst_x[i] = x;
                    cand.inst_y[i] = ry;
                    if (!isRowPlacementLegal(d, cand, die)) continue;
                    placeSmallTerminals(d, cand);
                    HPWL c = computeHPWL(d, cand);
                    if (c < best_cost) {
                        best = std::move(cand);
                        best_cost = c;
                        improved = true;
                    }
                }
            }
            (void)orig_x; (void)orig_y;
        }
        if (!improved) break;
    }

    return best;
}

}  // namespace

Placement solveSmallDesign(const Design& design, uint32_t seed, bool verbose) {
    const int32_t N = design.numInsts();
    const Area max_top = design.maxArea(Die::Top);
    const Area max_bot = design.maxArea(Die::Bottom);
    const int32_t max_terms = design.maxGridTerminals();

    struct CandPart {
        std::vector<Die> die;
        int32_t cuts = 0;
        Area total_area = 0;
    };
    std::vector<CandPart> parts;

    if (N <= 16) {
        const uint32_t total_masks = 1u << N;
        for (uint32_t mask = 0; mask < total_masks; ++mask) {
            Area ta = 0, ba = 0;
            for (int32_t i = 0; i < N; ++i) {
                if (mask & (1u << i)) ta += design.cellArea(i, Die::Top);
                else ba += design.cellArea(i, Die::Bottom);
            }
            if (ta > max_top || ba > max_bot) continue;

            // Count crossing nets
            int32_t cuts = 0;
            for (int32_t n = 0; n < design.numNets(); ++n) {
                bool ht = false, hb = false;
                for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
                    if (mask & (1u << design.net_pins[p].inst_id)) ht = true;
                    else hb = true;
                }
                if (ht && hb) ++cuts;
            }
            if (cuts > max_terms) continue;

            CandPart cp;
            cp.die.resize(N);
            for (int32_t i = 0; i < N; ++i) {
                cp.die[i] = (mask & (1u << i)) ? Die::Top : Die::Bottom;
            }
            cp.cuts = cuts;
            cp.total_area = ta + ba;
            parts.push_back(std::move(cp));
        }
    }

    std::sort(parts.begin(), parts.end(), [](const CandPart& a, const CandPart& b) {
        if (a.cuts != b.cuts) return a.cuts < b.cuts;
        return a.total_area < b.total_area;
    });
    if (parts.size() > 64) parts.resize(64);

    if (verbose) {
        std::printf("  [SmallSolver] Evaluating %zu feasible partitions in parallel...\n", parts.size());
    }

    Placement global_best;
    HPWL global_best_hpwl = std::numeric_limits<HPWL>::max();

    const int n_parts = static_cast<int>(parts.size());
#pragma omp parallel
    {
        Placement local_best;
        HPWL local_hpwl = std::numeric_limits<HPWL>::max();

#pragma omp for schedule(dynamic, 1)
        for (int idx = 0; idx < n_parts; ++idx) {
            for (int rep = 0; rep < 3; ++rep) {
                Placement cand = optimizeFixedPartitionSA(
                    design, parts[idx].die, seed + static_cast<uint32_t>(idx * 97 + rep * 13), 4000);
                EvalResult ev = evaluate(design, cand);
                if (ev.legal && ev.total_hpwl < local_hpwl) {
                    local_hpwl = ev.total_hpwl;
                    local_best = std::move(cand);
                }
            }
        }

#pragma omp critical
        {
            if (local_hpwl < global_best_hpwl) {
                global_best_hpwl = local_hpwl;
                global_best = std::move(local_best);
            }
        }
    }

    if (verbose) {
        std::printf("  [SmallSolver] Best HPWL = %lld\n", static_cast<long long>(global_best_hpwl));
    }
    return global_best;
}

}  // namespace placer3d
