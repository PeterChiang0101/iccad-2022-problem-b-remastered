#include "placer3d/legalizer.hpp"
#include "placer3d/evaluator.hpp"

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
    Coord start_x = 0;
    Coord end_x   = 0;
    std::vector<int32_t> cells;
    std::vector<AbacusCluster> clusters;
};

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

void rebuildRowClusters(AbacusRow& row, const Design& design, Die die,
                        const std::vector<double>& target_cx) {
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
                                  static_cast<double>(row.start_x),
                                  static_cast<double>(row.end_x - cw));
        commitPlaceOnRow(row, id, cw, x_des, row.start_x, row.end_x);
    }
}

void runAbacusDirection(const Design& design,
                        Die die,
                        const std::vector<double>& target_cx,
                        const std::vector<double>& target_cy,
                        Placement& pl,
                        const CoreRegion* core,
                        double& out_avg_disp,
                        double& out_max_disp) {
    const int d_idx = dieIdx(die);
    const DieRows& dr = design.rows[d_idx];
    const int32_t R = dr.repeat_cnt;
    const Coord full_start_x = dr.start_x;
    const Coord full_end_x   = dr.endX();
    const Coord full_len     = dr.row_length;
    const Coord start_y      = dr.start_y;
    const Coord row_h        = dr.row_height;

    const bool use_core = (core != nullptr && core->active);
    const Coord core_lx = use_core ? std::max(full_start_x, core->lx) : full_start_x;
    const Coord core_ux = use_core ? std::min(full_end_x,   core->ux) : full_end_x;
    const Coord core_len = core_ux - core_lx;
    const int32_t r_lo = use_core ? std::clamp(core->row_lo[d_idx], 0, R - 1) : 0;
    const int32_t r_hi = use_core ? std::clamp(core->row_hi[d_idx], r_lo + 1, R) : R;

    std::vector<int32_t> die_cells;
    die_cells.reserve(design.numInsts());
    for (int32_t i = 0; i < design.numInsts(); ++i) {
        if (pl.inst_die[i] == die) die_cells.push_back(i);
    }

    std::vector<double> x_des(design.numInsts(), 0.0);
    std::vector<double> y_des(design.numInsts(), 0.0);
    for (int32_t i : die_cells) {
        const Coord cw = design.cellW(i, die);
        const Coord ch = design.cellH(i, die);
        const Coord eff_lx = (cw <= core_len) ? core_lx : full_start_x;
        const Coord eff_ux = (cw <= core_len) ? core_ux : full_end_x;
        x_des[i] = std::clamp(target_cx[i] - 0.5 * cw,
                              static_cast<double>(eff_lx),
                              static_cast<double>(eff_ux - cw));
        y_des[i] = std::clamp(target_cy[i] - 0.5 * ch,
                              static_cast<double>(start_y + r_lo * row_h),
                              static_cast<double>(start_y + (r_hi - 1) * row_h));
    }

    std::sort(die_cells.begin(), die_cells.end(), [&](int32_t a, int32_t b) {
        if (x_des[a] != x_des[b]) return x_des[a] < x_des[b];
        return a < b;
    });

    std::vector<AbacusRow> rows(R);
    for (int32_t r = 0; r < R; ++r) {
        rows[r].y = start_y + r * row_h;
        if (use_core && r >= r_lo && r < r_hi) {
            rows[r].start_x = core_lx;
            rows[r].end_x   = core_ux;
        } else {
            rows[r].start_x = full_start_x;
            rows[r].end_x   = full_end_x;
        }
    }

    for (int32_t id : die_cells) {
        const Coord cw = design.cellW(id, die);
        const double xd = x_des[id];
        const double yd = y_des[id];

        int32_t r0 = static_cast<int32_t>(std::llround((yd - start_y) / static_cast<double>(row_h)));
        r0 = std::clamp(r0, r_lo, r_hi - 1);

        int32_t best_r = -1;
        double best_cost = std::numeric_limits<double>::infinity();

        // Phase 1: Search inside compact core rows [r_lo, r_hi) with core row capacity
        for (int32_t dist = 0; dist < (r_hi - r_lo); ++dist) {
            if (dist > 0) {
                const double min_dy = std::max(0.0, static_cast<double>(dist * row_h) - static_cast<double>(row_h));
                if (min_dy >= best_cost) break;
            }
            int32_t cand[2] = {r0 - dist, r0 + dist};
            int ncand = (dist == 0) ? 1 : 2;
            for (int k = 0; k < ncand; ++k) {
                int32_t r = cand[k];
                if (r < r_lo || r >= r_hi) continue;
                const Coord rlen = rows[r].end_x - rows[r].start_x;
                if (rows[r].used_w + cw > rlen) continue;
                const double dy = std::abs(static_cast<double>(rows[r].y) - yd);
                if (dy >= best_cost) continue;
                const Coord px = trialPlaceOnRow(rows[r], cw, xd, rows[r].start_x, rows[r].end_x);
                const double cost = std::abs(static_cast<double>(px) - xd) + dy;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_r = r;
                }
            }
        }

        // Phase 2: If core rows are saturated for this cell, allow full-die span on best row
        if (best_r < 0 && use_core) {
            for (int32_t dist = 0; dist < R; ++dist) {
                int32_t cand[2] = {r0 - dist, r0 + dist};
                int ncand = (dist == 0) ? 1 : 2;
                for (int k = 0; k < ncand; ++k) {
                    int32_t r = cand[k];
                    if (r < 0 || r >= R) continue;
                    if (rows[r].used_w + cw > full_len) continue;
                    // Expand this row's horizontal bounds to full die
                    if (rows[r].start_x != full_start_x || rows[r].end_x != full_end_x) {
                        rows[r].start_x = full_start_x;
                        rows[r].end_x   = full_end_x;
                        rebuildRowClusters(rows[r], design, die, target_cx);
                    }
                    const double dy = std::abs(static_cast<double>(rows[r].y) - yd);
                    const Coord px = trialPlaceOnRow(rows[r], cw, xd, full_start_x, full_end_x);
                    const double cost = std::abs(static_cast<double>(px) - xd) + dy;
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_r = r;
                    }
                }
                if (best_r >= 0) break;
            }
        }

        // Phase 3: Guaranteed emergency rebalance across all full-die rows
        if (best_r < 0) {
            for (int32_t r = 0; r < R; ++r) {
                if (rows[r].start_x != full_start_x || rows[r].end_x != full_end_x) {
                    rows[r].start_x = full_start_x;
                    rows[r].end_x   = full_end_x;
                    rebuildRowClusters(rows[r], design, die, target_cx);
                }
            }
            int32_t sparse_r = 0;
            for (int32_t r = 1; r < R; ++r) {
                if (rows[r].used_w < rows[sparse_r].used_w) sparse_r = r;
            }
            while (rows[sparse_r].used_w + cw > full_len && !rows[sparse_r].cells.empty()) {
                bool moved = false;
                for (size_t ci = 0; ci < rows[sparse_r].cells.size(); ++ci) {
                    int32_t mv = rows[sparse_r].cells[ci];
                    Coord mvw = design.cellW(mv, die);
                    for (int32_t tr = 0; tr < R; ++tr) {
                        if (tr == sparse_r) continue;
                        if (rows[tr].used_w + mvw <= full_len) {
                            rows[sparse_r].cells.erase(rows[sparse_r].cells.begin() + static_cast<ptrdiff_t>(ci));
                            rows[sparse_r].used_w -= mvw;
                            rows[tr].cells.push_back(mv);
                            rows[tr].used_w += mvw;
                            rebuildRowClusters(rows[tr], design, die, target_cx);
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
            rebuildRowClusters(rows[sparse_r], design, die, target_cx);
            best_r = sparse_r;
        }

        const double xd_clamped = std::clamp(xd,
                                             static_cast<double>(rows[best_r].start_x),
                                             static_cast<double>(rows[best_r].end_x - cw));
        commitPlaceOnRow(rows[best_r], id, cw, xd_clamped, rows[best_r].start_x, rows[best_r].end_x);
    }

    double total_disp = 0.0;
    double max_disp = 0.0;
    for (int32_t r = 0; r < R; ++r) {
        const Coord r_sx = rows[r].start_x;
        const Coord r_ex = rows[r].end_x;
        Coord prev_end = r_sx;
        for (const auto& cl : rows[r].clusters) {
            Coord x_cur = static_cast<Coord>(cl.x);
            if (x_cur < prev_end) x_cur = prev_end;
            if (x_cur + cl.w > r_ex) x_cur = r_ex - cl.w;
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
        if (!rows[r].cells.empty()) {
            const int32_t last_id = rows[r].cells.back();
            if (pl.inst_x[last_id] + design.cellW(last_id, die) > r_ex) {
                Coord limit = r_ex;
                for (int32_t k = static_cast<int32_t>(rows[r].cells.size()) - 1; k >= 0; --k) {
                    int32_t id = rows[r].cells[k];
                    Coord cw = design.cellW(id, die);
                    if (pl.inst_x[id] + cw > limit) pl.inst_x[id] = limit - cw;
                    limit = pl.inst_x[id];
                }
            }
        }
    }
    out_avg_disp = total_disp / std::max<size_t>(1, die_cells.size());
    out_max_disp = max_disp;
}

}  // namespace

void legalizeSingleDie(const Design& design,
                       Die die,
                       const std::vector<double>& target_cx,
                       const std::vector<double>& target_cy,
                       Placement& pl,
                       bool verbose,
                       const CoreRegion* core) {
    // 1. Standard Left-to-Right Abacus
    double avg_ltr = 0.0, max_ltr = 0.0;
    runAbacusDirection(design, die, target_cx, target_cy, pl, core, avg_ltr, max_ltr);

    // 2. Mirrored Right-to-Left Abacus; keep whichever produces lower displacement
    const int d_idx = dieIdx(die);
    const Coord sx = design.rows[d_idx].start_x;
    const Coord ex = design.rows[d_idx].endX();
    const double mirror_sum = static_cast<double>(sx + ex);

    std::vector<double> mir_cx(target_cx.size());
    for (size_t i = 0; i < target_cx.size(); ++i) {
        mir_cx[i] = mirror_sum - target_cx[i];
    }
    CoreRegion mir_core;
    const CoreRegion* mir_core_ptr = nullptr;
    if (core != nullptr && core->active) {
        mir_core = *core;
        mir_core.lx = (sx + ex) - core->ux;
        mir_core.ux = (sx + ex) - core->lx;
        mir_core_ptr = &mir_core;
    }

    Placement pl_rtl = pl;
    double avg_rtl = 0.0, max_rtl = 0.0;
    runAbacusDirection(design, die, mir_cx, target_cy, pl_rtl, mir_core_ptr, avg_rtl, max_rtl);
    for (int32_t i = 0; i < design.numInsts(); ++i) {
        if (pl_rtl.inst_die[i] == die) {
            pl_rtl.inst_x[i] = (sx + ex) - pl_rtl.inst_x[i] - design.cellW(i, die);
        }
    }

    bool took_rtl = false;
    if (avg_rtl < avg_ltr) {
        for (int32_t i = 0; i < design.numInsts(); ++i) {
            if (pl.inst_die[i] == die) {
                pl.inst_x[i] = pl_rtl.inst_x[i];
                pl.inst_y[i] = pl_rtl.inst_y[i];
            }
        }
        took_rtl = true;
    }

    if (verbose) {
        size_t cnt = 0;
        for (int32_t i = 0; i < design.numInsts(); ++i) if (pl.inst_die[i] == die) ++cnt;
        std::printf("  [Legalize-%s] cells=%zu dir=%s avg_disp=%.1f max_disp=%.1f\n",
                    die == Die::Top ? "Top" : "Bot",
                    cnt,
                    took_rtl ? "RTL" : "LTR",
                    took_rtl ? avg_rtl : avg_ltr,
                    took_rtl ? max_rtl : max_ltr);
    }
}

void legalizePlacement(const Design& design,
                       const GlobalPlacementState& state,
                       Placement& pl,
                       bool verbose) {
    const CoreRegion* cptr = state.core.active ? &state.core : nullptr;
    legalizeSingleDie(design, Die::Top,    state.x, state.y, pl, verbose, cptr);
    legalizeSingleDie(design, Die::Bottom, state.x, state.y, pl, verbose, cptr);
}

}  // namespace placer3d
