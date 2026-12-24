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

inline Coord trialPlaceOnRow(const AbacusRow& row, Coord cw, double x_des, double weight,
                             Coord start_x, Coord end_x, double& out_push_cost) {
    double cur_e = weight;
    double cur_q = weight * x_des;
    Coord  cur_w = cw;
    Coord  cur_x = static_cast<Coord>(std::llround(cur_q / cur_e));
    if (cur_x < start_x) cur_x = start_x;
    if (cur_x + cur_w > end_x) cur_x = end_x - cur_w;

    out_push_cost = 0.0;
    int idx = static_cast<int>(row.clusters.size()) - 1;
    while (idx >= 0) {
        const auto& prev = row.clusters[idx];
        const Coord prev_x = static_cast<Coord>(prev.x);
        if (prev_x + prev.w <= cur_x) break;
        cur_q = prev.q + (cur_q - cur_e * static_cast<double>(prev.w));
        cur_e = prev.e + cur_e;
        cur_w = prev.w + cur_w;
        Coord next_x = static_cast<Coord>(std::llround(cur_q / cur_e));
        if (next_x < start_x) next_x = start_x;
        if (next_x + cur_w > end_x) next_x = end_x - cur_w;
        out_push_cost += prev.e * std::abs(static_cast<double>(next_x - prev_x));
        cur_x = next_x;
        --idx;
    }
    return cur_x + cur_w - cw;
}

void commitPlaceOnRow(AbacusRow& row, int32_t inst_id, Coord cw, double x_des, double weight,
                      Coord start_x, Coord end_x) {
    const int32_t cidx = static_cast<int32_t>(row.cells.size());
    row.cells.push_back(inst_id);
    row.used_w += cw;

    AbacusCluster cur;
    cur.e = weight;
    cur.q = weight * x_des;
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
                        const std::vector<double>& target_cx,
                        const std::vector<double>& weights) {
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
        commitPlaceOnRow(row, id, cw, x_des, weights[id], row.start_x, row.end_x);
    }
}

double evalSingleDieEstHPWL(const Design& design, Die die, const Placement& pl,
                            const std::vector<double>* cont_tx,
                            const std::vector<double>* cont_ty) {
    const int32_t M = design.numNets();
    double total = 0.0;
    for (int32_t n = 0; n < M; ++n) {
        double mnx = std::numeric_limits<double>::infinity();
        double mxx = -std::numeric_limits<double>::infinity();
        double mny = std::numeric_limits<double>::infinity();
        double mxy = -std::numeric_limits<double>::infinity();
        bool has_die = false, has_other = false;
        for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
            const auto& np = design.net_pins[p];
            if (pl.inst_die[np.inst_id] == die) {
                has_die = true;
                const auto off = design.pinOffset(np.inst_id, np.pin_id, die);
                const double px = static_cast<double>(pl.inst_x[np.inst_id] + off.dx);
                const double py = static_cast<double>(pl.inst_y[np.inst_id] + off.dy);
                if (px < mnx) mnx = px;
                if (px > mxx) mxx = px;
                if (py < mny) mny = py;
                if (py > mxy) mxy = py;
            } else {
                has_other = true;
            }
        }
        if (!has_die) continue;
        if (has_other && cont_tx != nullptr && cont_ty != nullptr &&
            n < static_cast<int32_t>(cont_tx->size())) {
            const double tx = (*cont_tx)[n];
            const double ty = (*cont_ty)[n];
            if (tx < mnx) mnx = tx;
            if (tx > mxx) mxx = tx;
            if (ty < mny) mny = ty;
            if (ty > mxy) mxy = ty;
        }
        total += (mxx - mnx) + (mxy - mny);
    }
    return total;
}

void runAbacusDirection(const Design& design,
                        Die die,
                        const std::vector<double>& target_cx,
                        const std::vector<double>& target_cy,
                        const std::vector<double>& weights,
                        double push_weight,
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
        const double w_id = weights[id];
        const double xd = x_des[id];
        const double yd = y_des[id];

        int32_t r0 = static_cast<int32_t>(std::llround((yd - start_y) / static_cast<double>(row_h)));
        r0 = std::clamp(r0, r_lo, r_hi - 1);

        int32_t best_r = -1;
        double best_cost = std::numeric_limits<double>::infinity();

        // Phase 1: Search inside compact core rows [r_lo, r_hi) with core row capacity
        for (int32_t dist = 0; dist < (r_hi - r_lo); ++dist) {
            if (dist > 0) {
                const double min_dy = w_id * std::max(0.0, static_cast<double>(dist * row_h) - static_cast<double>(row_h));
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
                if (w_id * dy >= best_cost) continue;
                double push_cost = 0.0;
                const Coord px = trialPlaceOnRow(rows[r], cw, xd, w_id, rows[r].start_x, rows[r].end_x, push_cost);
                const double cost = w_id * (std::abs(static_cast<double>(px) - xd) + dy) + push_weight * push_cost;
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
                        rebuildRowClusters(rows[r], design, die, target_cx, weights);
                    }
                    const double dy = std::abs(static_cast<double>(rows[r].y) - yd);
                    double push_cost = 0.0;
                    const Coord px = trialPlaceOnRow(rows[r], cw, xd, w_id, full_start_x, full_end_x, push_cost);
                    const double cost = w_id * (std::abs(static_cast<double>(px) - xd) + dy) + push_weight * push_cost;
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
                    rebuildRowClusters(rows[r], design, die, target_cx, weights);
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
                            rebuildRowClusters(rows[tr], design, die, target_cx, weights);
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
            rebuildRowClusters(rows[sparse_r], design, die, target_cx, weights);
            best_r = sparse_r;
        }

        const double xd_clamped = std::clamp(xd,
                                             static_cast<double>(rows[best_r].start_x),
                                             static_cast<double>(rows[best_r].end_x - cw));
        commitPlaceOnRow(rows[best_r], id, cw, xd_clamped, w_id, rows[best_r].start_x, rows[best_r].end_x);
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
                       const CoreRegion* core,
                       const std::vector<double>* cont_tx,
                       const std::vector<double>* cont_ty) {
    const int32_t N = design.numInsts();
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

    // Build unweighted (1.0) and pin+width-weighted spring weights
    std::vector<double> unit_w(N, 1.0);
    std::vector<double> pw_w(N, 1.0);
    double sum_w = 0.0;
    size_t die_cnt = 0;
    for (int32_t i = 0; i < N; ++i) {
        if (pl.inst_die[i] == die) {
            sum_w += design.cellW(i, die);
            ++die_cnt;
        }
    }
    const double avg_w = sum_w / std::max<size_t>(1, die_cnt);
    for (int32_t i = 0; i < N; ++i) {
        if (pl.inst_die[i] != die) continue;
        const int32_t deg = design.inst_net_start[i + 1] - design.inst_net_start[i];
        const double w_ratio = design.cellW(i, die) / std::max(1.0, avg_w);
        pw_w[i] = 1.0 + 0.35 * deg + 0.25 * w_ratio;
    }

    struct CandSpec {
        const char* label;
        bool rtl;
        bool weighted;
        double push_w;
    };
    const CandSpec cands[4] = {
        {"LTR",   false, false, 0.0},
        {"RTL",   true,  false, 0.0},
        {"W-LTR", false, true,  0.35},
        {"W-RTL", true,  true,  0.35},
    };

    double best_hpwl = std::numeric_limits<double>::infinity();
    double best_avg = 0.0, best_max = 0.0;
    const char* best_label = "LTR";
    std::vector<Coord> best_x(N, 0), best_y(N, 0);

    for (const auto& c : cands) {
        Placement cand_pl = pl;
        double avg_d = 0.0, max_d = 0.0;
        const auto& w_vec = c.weighted ? pw_w : unit_w;
        if (!c.rtl) {
            runAbacusDirection(design, die, target_cx, target_cy, w_vec, c.push_w,
                               cand_pl, core, avg_d, max_d);
        } else {
            runAbacusDirection(design, die, mir_cx, target_cy, w_vec, c.push_w,
                               cand_pl, mir_core_ptr, avg_d, max_d);
            for (int32_t i = 0; i < N; ++i) {
                if (cand_pl.inst_die[i] == die) {
                    cand_pl.inst_x[i] = (sx + ex) - cand_pl.inst_x[i] - design.cellW(i, die);
                }
            }
        }
        const double hpwl = evalSingleDieEstHPWL(design, die, cand_pl, cont_tx, cont_ty);
        if (hpwl < best_hpwl) {
            best_hpwl = hpwl;
            best_avg = avg_d;
            best_max = max_d;
            best_label = c.label;
            best_x = cand_pl.inst_x;
            best_y = cand_pl.inst_y;
        }
    }

    for (int32_t i = 0; i < N; ++i) {
        if (pl.inst_die[i] == die) {
            pl.inst_x[i] = best_x[i];
            pl.inst_y[i] = best_y[i];
        }
    }

    if (verbose) {
        std::printf("  [Legalize-%s] cells=%zu dir=%s avg_disp=%.1f max_disp=%.1f\n",
                    die == Die::Top ? "Top" : "Bot",
                    die_cnt, best_label, best_avg, best_max);
    }
}

void legalizePlacement(const Design& design,
                       const GlobalPlacementState& state,
                       Placement& pl,
                       bool verbose) {
    const CoreRegion* cptr = state.core.active ? &state.core : nullptr;
    const auto* tx_ptr = state.tx.empty() ? nullptr : &state.tx;
    const auto* ty_ptr = state.ty.empty() ? nullptr : &state.ty;
    legalizeSingleDie(design, Die::Top,    state.x, state.y, pl, verbose, cptr, tx_ptr, ty_ptr);
    legalizeSingleDie(design, Die::Bottom, state.x, state.y, pl, verbose, cptr, tx_ptr, ty_ptr);
}

}  // namespace placer3d
