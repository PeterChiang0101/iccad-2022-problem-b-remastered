#include "placer3d/legalizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace placer3d {

namespace {

struct AbacusCluster {
    double x = 0.0;  // left x (integer-rounded)
    double e = 0.0;  // total weight
    double q = 0.0;  // weighted desired x
    Coord w  = 0;    // total width of cells in cluster
    int32_t first_idx = 0;  // index into row.cells
    int32_t last_idx  = 0;  // inclusive
};

struct AbacusRow {
    Coord y = 0;
    Coord used_w = 0;
    std::vector<int32_t> cells;
    std::vector<AbacusCluster> clusters;
};

// Trial-place cell of width `cw` and desired left-x `x_des` at the end of `row`,
// returning the placed x-coordinate without mutating `row`.
inline Coord trialPlaceOnRow(const AbacusRow& row, Coord cw, double x_des,
                             Coord start_x, Coord end_x) {
    double cur_e = 1.0;
    double cur_q = x_des;
    Coord  cur_w = cw;
    Coord  cur_x = static_cast<Coord>(std::llround(cur_q / cur_e));
    if (cur_x < start_x) cur_x = start_x;
    if (cur_x + cur_w > end_x) cur_x = end_x - cur_w;

    int idx = static_cast<int>(row.clusters.size()) - 1;
    while (idx >= 0) {
        const auto& prev = row.clusters[idx];
        const Coord prev_x = static_cast<Coord>(prev.x);
        if (prev_x + prev.w <= cur_x) break;
        // Merge prev on left of cur
        cur_q = prev.q + (cur_q - cur_e * static_cast<double>(prev.w));
        cur_e = prev.e + cur_e;
        cur_w = prev.w + cur_w;
        cur_x = static_cast<Coord>(std::llround(cur_q / cur_e));
        if (cur_x < start_x) cur_x = start_x;
        if (cur_x + cur_w > end_x) cur_x = end_x - cur_w;
        --idx;
    }
    return cur_x + cur_w - cw;
}

// Commit cell `inst_id` at the end of `row` and collapse overlapping clusters.
void commitPlaceOnRow(AbacusRow& row, int32_t inst_id, Coord cw, double x_des,
                      Coord start_x, Coord end_x) {
    const int32_t cidx = static_cast<int32_t>(row.cells.size());
    row.cells.push_back(inst_id);
    row.used_w += cw;

    AbacusCluster cur;
    cur.e = 1.0;
    cur.q = x_des;
    cur.w = cw;
    cur.first_idx = cidx;
    cur.last_idx  = cidx;

    Coord cx = static_cast<Coord>(std::llround(cur.q / cur.e));
    if (cx < start_x) cx = start_x;
    if (cx + cur.w > end_x) cx = end_x - cur.w;
    cur.x = static_cast<double>(cx);

    while (!row.clusters.empty()) {
        auto& prev = row.clusters.back();
        const Coord prev_x = static_cast<Coord>(prev.x);
        if (prev_x + prev.w <= cx) break;
        prev.q = prev.q + (cur.q - cur.e * static_cast<double>(prev.w));
        prev.e = prev.e + cur.e;
        prev.w = prev.w + cur.w;
        prev.last_idx = cur.last_idx;
        cx = static_cast<Coord>(std::llround(prev.q / prev.e));
        if (cx < start_x) cx = start_x;
        if (cx + prev.w > end_x) cx = end_x - prev.w;
        prev.x = static_cast<double>(cx);
        cur = prev;
        row.clusters.pop_back();
    }
    row.clusters.push_back(cur);
}

// Re-solve Abacus clusters for a row from scratch (used only after fallback rebalancing).
void rebuildRowClusters(AbacusRow& row, const Design& design, Die die,
                        const std::vector<double>& target_cx,
                        Coord start_x, Coord end_x) {
    std::vector<int32_t> cells = std::move(row.cells);
    std::sort(cells.begin(), cells.end(), [&](int32_t a, int32_t b) {
        double xa = target_cx[a] - 0.5 * design.cellW(a, die);
        double xb = target_cx[b] - 0.5 * design.cellW(b, die);
        return xa < xb;
    });
    row.cells.clear();
    row.clusters.clear();
    row.used_w = 0;
    for (int32_t id : cells) {
        Coord cw = design.cellW(id, die);
        double x_des = std::clamp(target_cx[id] - 0.5 * cw,
                                  static_cast<double>(start_x),
                                  static_cast<double>(end_x - cw));
        commitPlaceOnRow(row, id, cw, x_des, start_x, end_x);
    }
}

}  // namespace

void legalizeSingleDie(const Design& design,
                       Die die,
                       const std::vector<double>& target_cx,
                       const std::vector<double>& target_cy,
                       Placement& pl,
                       bool verbose) {
    const int d_idx = dieIdx(die);
    const DieRows& dr = design.rows[d_idx];
    const int32_t R = dr.repeat_cnt;
    const Coord start_x = dr.start_x;
    const Coord end_x   = dr.endX();
    const Coord row_len = dr.row_length;
    const Coord start_y = dr.start_y;
    const Coord row_h   = dr.row_height;

    std::vector<int32_t> die_cells;
    die_cells.reserve(design.numInsts());
    for (int32_t i = 0; i < design.numInsts(); ++i) {
        if (pl.inst_die[i] == die) die_cells.push_back(i);
    }

    // Desired lower-left coordinates
    std::vector<double> x_des(design.numInsts(), 0.0);
    std::vector<double> y_des(design.numInsts(), 0.0);
    for (int32_t i : die_cells) {
        const Coord cw = design.cellW(i, die);
        const Coord ch = design.cellH(i, die);
        x_des[i] = std::clamp(target_cx[i] - 0.5 * cw,
                              static_cast<double>(start_x),
                              static_cast<double>(end_x - cw));
        y_des[i] = std::clamp(target_cy[i] - 0.5 * ch,
                              static_cast<double>(start_y),
                              static_cast<double>(start_y + (R - 1) * row_h));
    }

    // Sort by desired left-x ascending (classic Abacus order)
    std::sort(die_cells.begin(), die_cells.end(), [&](int32_t a, int32_t b) {
        if (x_des[a] != x_des[b]) return x_des[a] < x_des[b];
        return a < b;
    });

    std::vector<AbacusRow> rows(R);
    for (int32_t r = 0; r < R; ++r) {
        rows[r].y = start_y + r * row_h;
    }

    for (int32_t id : die_cells) {
        const Coord cw = design.cellW(id, die);
        const double xd = x_des[id];
        const double yd = y_des[id];

        int32_t r0 = static_cast<int32_t>(std::llround((yd - start_y) / static_cast<double>(row_h)));
        r0 = std::clamp(r0, 0, R - 1);

        int32_t best_r = -1;
        double best_cost = std::numeric_limits<double>::infinity();

        // Spiral outward from r0; stop early once vertical distance alone >= best_cost
        for (int32_t dist = 0; dist < R; ++dist) {
            if (dist > 0) {
                const double min_dy = std::max(0.0, static_cast<double>(dist * row_h) - static_cast<double>(row_h));
                if (min_dy >= best_cost) break;
            }
            int32_t cand[2] = {r0 - dist, r0 + dist};
            int ncand = (dist == 0) ? 1 : 2;
            for (int k = 0; k < ncand; ++k) {
                int32_t r = cand[k];
                if (r < 0 || r >= R) continue;
                if (rows[r].used_w + cw > row_len) continue;
                const double dy = std::abs(static_cast<double>(rows[r].y) - yd);
                if (dy >= best_cost) continue;
                const Coord px = trialPlaceOnRow(rows[r], cw, xd, start_x, end_x);
                // L1 displacement directly tracks HPWL perturbation
                const double cost = std::abs(static_cast<double>(px) - xd) + dy;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_r = r;
                }
            }
        }

        if (best_r < 0) {
            // Fallback: free space on the sparsest row by migrating small cells to other rows
            int32_t sparse_r = 0;
            for (int32_t r = 1; r < R; ++r) {
                if (rows[r].used_w < rows[sparse_r].used_w) sparse_r = r;
            }
            while (rows[sparse_r].used_w + cw > row_len && !rows[sparse_r].cells.empty()) {
                bool moved = false;
                for (size_t ci = 0; ci < rows[sparse_r].cells.size(); ++ci) {
                    int32_t mv = rows[sparse_r].cells[ci];
                    Coord mvw = design.cellW(mv, die);
                    for (int32_t tr = 0; tr < R; ++tr) {
                        if (tr == sparse_r) continue;
                        if (rows[tr].used_w + mvw <= row_len) {
                            rows[sparse_r].cells.erase(rows[sparse_r].cells.begin() + static_cast<ptrdiff_t>(ci));
                            rows[sparse_r].used_w -= mvw;
                            rows[tr].cells.push_back(mv);
                            rows[tr].used_w += mvw;
                            rebuildRowClusters(rows[tr], design, die, target_cx, start_x, end_x);
                            moved = true;
                            break;
                        }
                    }
                    if (moved) break;
                }
                if (!moved) {
                    throw std::runtime_error("Abacus legalization failed: no row capacity available");
                }
            }
            rebuildRowClusters(rows[sparse_r], design, die, target_cx, start_x, end_x);
            best_r = sparse_r;
        }

        commitPlaceOnRow(rows[best_r], id, cw, xd, start_x, end_x);
    }

    // Unpack exact integer coordinates from clusters and enforce strict non-overlap
    double total_disp = 0.0;
    double max_disp = 0.0;
    for (int32_t r = 0; r < R; ++r) {
        Coord prev_end = start_x;
        for (const auto& cl : rows[r].clusters) {
            Coord x_cur = static_cast<Coord>(cl.x);
            if (x_cur < prev_end) x_cur = prev_end;
            if (x_cur + cl.w > end_x) x_cur = end_x - cl.w;
            for (int32_t idx = cl.first_idx; idx <= cl.last_idx; ++idx) {
                const int32_t id = rows[r].cells[idx];
                const Coord cw = design.cellW(id, die);
                pl.inst_x[id] = x_cur;
                pl.inst_y[id] = rows[r].y;
                const double d = std::abs(static_cast<double>(x_cur) - x_des[id]) +
                                 std::abs(static_cast<double>(rows[r].y) - y_des[id]);
                total_disp += d;
                if (d > max_disp) max_disp = d;
                x_cur += cw;
            }
            prev_end = x_cur;
        }
        // Final right-to-left pushback guarantee in case rounding ever touched end_x
        if (!rows[r].cells.empty()) {
            const int32_t last_id = rows[r].cells.back();
            if (pl.inst_x[last_id] + design.cellW(last_id, die) > end_x) {
                Coord limit = end_x;
                for (int32_t k = static_cast<int32_t>(rows[r].cells.size()) - 1; k >= 0; --k) {
                    int32_t id = rows[r].cells[k];
                    Coord cw = design.cellW(id, die);
                    if (pl.inst_x[id] + cw > limit) pl.inst_x[id] = limit - cw;
                    limit = pl.inst_x[id];
                }
            }
        }
    }

    if (verbose) {
        std::printf("  [Legalize-%s] cells=%zu avg_disp=%.1f max_disp=%.1f\n",
                    die == Die::Top ? "Top" : "Bot",
                    die_cells.size(),
                    total_disp / std::max<size_t>(1, die_cells.size()),
                    max_disp);
    }
}

void legalizePlacement(const Design& design,
                       const GlobalPlacementState& state,
                       Placement& pl,
                       bool verbose) {
    legalizeSingleDie(design, Die::Top,    state.x, state.y, pl, verbose);
    legalizeSingleDie(design, Die::Bottom, state.x, state.y, pl, verbose);
}

}  // namespace placer3d
