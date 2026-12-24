#include "detailed/common.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace placer3d::detailed_detail {

void runOptimalRegionPass(const Design& design, Die die, Placement& pl,
                          DieRowIndex& ridx, std::mt19937& rng) {
    const int32_t N = design.numInsts();
    std::vector<int32_t> cells;
    cells.reserve(N);
    for (int32_t i = 0; i < N; ++i) {
        if (pl.inst_die[i] == die) cells.push_back(i);
    }
    std::shuffle(cells.begin(), cells.end(), rng);

    std::vector<Coord> row_used(ridx.R, 0);
    for (int32_t r = 0; r < ridx.R; ++r) {
        Coord s = 0;
        for (int32_t cid : ridx.rows[r]) s += design.cellW(cid, die);
        row_used[r] = s;
    }
    const Coord row_len = ridx.end_x - ridx.start_x;

    std::vector<ExtNetBox> ext_boxes;
    std::vector<Coord> xs, ys;
    std::vector<int32_t> net_stamp(design.numNets(), 0);
    int32_t stamp = 0;
    std::vector<int32_t> union_nets;
    union_nets.reserve(64);
    std::vector<RowShift> shifts_i, shifts_j, best_shifts;
    shifts_i.reserve(12);
    shifts_j.reserve(12);
    best_shifts.reserve(24);

    for (int32_t i : cells) {
        buildExtNetBoxes(design, pl, die, i, ext_boxes);
        if (ext_boxes.empty()) continue;

        xs.clear();
        ys.clear();
        HPWL cur_i_hpwl = 0;
        for (const auto& eb : ext_boxes) {
            xs.push_back(eb.ext_lx - eb.pin_min_dx);
            xs.push_back(eb.ext_ux - eb.pin_max_dx);
            ys.push_back(eb.ext_ly - eb.pin_min_dy);
            ys.push_back(eb.ext_uy - eb.pin_max_dy);
            cur_i_hpwl += eb.hpwlAt(pl.inst_x[i], pl.inst_y[i]);
        }
        std::sort(xs.begin(), xs.end());
        std::sort(ys.begin(), ys.end());

        const size_t m = xs.size();
        const Coord opt_lx = xs[m / 2 - 1], opt_ux = xs[m / 2];
        const Coord opt_ly = ys[m / 2 - 1], opt_uy = ys[m / 2];

        const Coord wi = design.cellW(i, die);
        const Coord opt_cx = std::clamp((opt_lx + opt_ux) / 2, ridx.start_x, ridx.end_x - wi);
        const Coord opt_cy = std::clamp((opt_ly + opt_uy) / 2, ridx.start_y,
                                        ridx.start_y + (ridx.R - 1) * ridx.row_h);

        const int32_t r_cur = ridx.inst_row[i];
        const int32_t r_lo = std::clamp((opt_ly - ridx.start_y) / ridx.row_h - 1, 0, ridx.R - 1);
        const int32_t r_hi = std::clamp((opt_uy - ridx.start_y + ridx.row_h - 1) / ridx.row_h + 1,
                                        0, ridx.R - 1);
        const int32_t r_mid = std::clamp(static_cast<int32_t>(std::llround(
                                             static_cast<double>(opt_cy - ridx.start_y) / ridx.row_h)),
                                         0, ridx.R - 1);

        const bool outside_opt = (pl.inst_x[i] < opt_lx || pl.inst_x[i] > opt_ux ||
                                  pl.inst_y[i] < opt_ly || pl.inst_y[i] > opt_uy);
        const int32_t r_rad = outside_opt ? 6 : 4;
        const int32_t p_rad = outside_opt ? 6 : 4;
        int32_t r_begin = std::max(r_lo, r_mid - r_rad);
        int32_t r_end   = std::min(r_hi, r_mid + r_rad);

        Coord i_lo = 0, i_hi = 0;
        ridx.slotBounds(design, pl, i, i_lo, i_hi);

        enum class MoveKind { None, Space, Swap };
        MoveKind best_kind = MoveKind::None;
        HPWL best_gain = 0;
        int32_t best_r = -1, best_ins_pos = -1, best_j = -1;
        Coord best_xi = 0, best_xj = 0;
        best_shifts.clear();

        auto evalIAt = [&](Coord nx, Coord ny) -> HPWL {
            HPWL s = 0;
            for (const auto& eb : ext_boxes) s += eb.hpwlAt(nx, ny);
            return s;
        };

        for (int32_t r = r_begin; r <= r_end; ++r) {
            const auto& rc = ridx.rows[r];
            const Coord ry = ridx.start_y + r * ridx.row_h;
            const int32_t rsz = static_cast<int32_t>(rc.size());

            auto it = std::lower_bound(rc.begin(), rc.end(), opt_cx, [&](int32_t cid, Coord val) {
                return pl.inst_x[cid] < val;
            });
            const int32_t pos = static_cast<int32_t>(it - rc.begin());

            for (int32_t g = std::max(0, pos - 2); g <= std::min(rsz, pos + 2); ++g) {
                if (r == r_cur && (g == ridx.inst_pos[i] || g == ridx.inst_pos[i] + 1)) {
                    Coord nx = std::clamp(opt_cx, i_lo, i_hi - wi);
                    if (nx != pl.inst_x[i]) {
                        HPWL gain = cur_i_hpwl - evalIAt(nx, ry);
                        if (gain > best_gain) {
                            best_gain = gain;
                            best_kind = MoveKind::Space;
                            best_r = r;
                            best_ins_pos = ridx.inst_pos[i];
                            best_xi = nx;
                        }
                    }
                    continue;
                }
                const Coord gap_lo = (g == 0) ? ridx.start_x : (pl.inst_x[rc[g - 1]] + design.cellW(rc[g - 1], die));
                const Coord gap_hi = (g == rsz) ? ridx.end_x : pl.inst_x[rc[g]];
                if (gap_hi - gap_lo >= wi) {
                    const Coord nx = std::clamp(opt_cx, gap_lo, gap_hi - wi);
                    const HPWL gain = cur_i_hpwl - evalIAt(nx, ry);
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_kind = MoveKind::Space;
                        best_r = r;
                        best_ins_pos = g;
                        best_xi = nx;
                    }
                }
            }

            for (int32_t idx_j = std::max(0, pos - p_rad); idx_j < std::min(rsz, pos + p_rad + 1); ++idx_j) {
                const int32_t j = rc[idx_j];
                if (j == i) continue;
                const Coord wj = design.cellW(j, die);
                Coord j_lo = 0, j_hi = 0;
                ridx.slotBounds(design, pl, j, j_lo, j_hi);

                const int32_t pi = ridx.inst_pos[i];
                const bool same_row = (r == r_cur);
                const bool adj_ij = same_row && (std::abs(pi - idx_j) == 1);
                Coord cand_xi = 0, cand_xj = 0;
                shifts_i.clear();
                shifts_j.clear();

                if (adj_ij) {
                    const int32_t left_id  = (pi < idx_j) ? i : j;
                    const int32_t right_id = (pi < idx_j) ? j : i;
                    const Coord span_lo = (left_id == i) ? i_lo : j_lo;
                    const Coord span_hi = (right_id == i) ? i_hi : j_hi;
                    if (span_hi - span_lo < wi + wj) continue;
                    const Coord orig_l = pl.inst_x[left_id];
                    const Coord base_l = std::clamp(orig_l, span_lo, span_hi - (wi + wj));
                    if (left_id == i) {
                        cand_xj = base_l;
                        cand_xi = base_l + wj;
                    } else {
                        cand_xi = base_l;
                        cand_xj = base_l + wi;
                    }
                } else if (wj <= i_hi - i_lo && wi <= j_hi - j_lo) {
                    cand_xi = std::clamp(opt_cx, j_lo, j_hi - wi);
                    cand_xj = std::clamp(pl.inst_x[i], i_lo, i_hi - wj);
                } else {
                    if (!outside_opt || idx_j < pos - 3 || idx_j > pos + 3) continue;
                    if (same_row) {
                        if (std::abs(pi - idx_j) > 5) continue;
                        const int32_t a = std::min(pi, idx_j);
                        const int32_t b = std::max(pi, idx_j);
                        const Coord span_lo = (a == 0) ? ridx.start_x : (pl.inst_x[rc[a - 1]] + design.cellW(rc[a - 1], die));
                        const Coord span_hi = (b + 1 == rsz) ? ridx.end_x : pl.inst_x[rc[b + 1]];
                        Coord sum_ab = 0;
                        for (int32_t k = a; k <= b; ++k) sum_ab += design.cellW(rc[k], die);
                        if (span_hi - span_lo < sum_ab) continue;
                        Coord cur_x = std::clamp(pl.inst_x[rc[a]], span_lo, span_hi - sum_ab);
                        for (int32_t k = a; k <= b; ++k) {
                            if (k == pi) {
                                cand_xj = cur_x;
                                cur_x += wj;
                            } else if (k == idx_j) {
                                cand_xi = cur_x;
                                cur_x += wi;
                            } else {
                                const int32_t mid_c = rc[k];
                                if (cur_x != pl.inst_x[mid_c]) {
                                    shifts_i.push_back(RowShift{mid_c, pl.inst_x[mid_c], cur_x});
                                }
                                cur_x += design.cellW(mid_c, die);
                            }
                        }
                    } else {
                        if (row_used[r_cur] - wi + wj > row_len) continue;
                        if (row_used[r] - wj + wi > row_len) continue;
                        const Coord des_xj = pl.inst_x[i] + (wi - wj) / 2;
                        if (!tryRippleReplace(design, pl, ridx, r, idx_j, wi, opt_cx, 4, cand_xi, shifts_j)) continue;
                        if (!tryRippleReplace(design, pl, ridx, r_cur, pi, wj, des_xj, 4, cand_xj, shifts_i)) continue;
                    }
                }

                ++stamp;
                union_nets.clear();
                auto addCellNets = [&](int32_t cid) {
                    for (int32_t k = design.inst_net_start[cid]; k < design.inst_net_start[cid + 1]; ++k) {
                        int32_t n = design.inst_nets[k];
                        if (net_stamp[n] != stamp) { net_stamp[n] = stamp; union_nets.push_back(n); }
                    }
                };
                addCellNets(i);
                addCellNets(j);
                for (const auto& rs : shifts_i) addCellNets(rs.cid);
                for (const auto& rs : shifts_j) addCellNets(rs.cid);

                HPWL old_h = 0, new_h = 0;
                for (int32_t n : union_nets) old_h += evalNetOnDie(design, pl, die, n);

                const Coord oi_x = pl.inst_x[i], oi_y = pl.inst_y[i];
                const Coord oj_x = pl.inst_x[j], oj_y = pl.inst_y[j];
                pl.inst_x[i] = cand_xi; pl.inst_y[i] = oj_y;
                pl.inst_x[j] = cand_xj; pl.inst_y[j] = oi_y;
                for (const auto& rs : shifts_i) pl.inst_x[rs.cid] = rs.new_x;
                for (const auto& rs : shifts_j) pl.inst_x[rs.cid] = rs.new_x;

                for (int32_t n : union_nets) new_h += evalNetOnDie(design, pl, die, n);

                pl.inst_x[i] = oi_x; pl.inst_y[i] = oi_y;
                pl.inst_x[j] = oj_x; pl.inst_y[j] = oj_y;
                for (const auto& rs : shifts_i) pl.inst_x[rs.cid] = rs.old_x;
                for (const auto& rs : shifts_j) pl.inst_x[rs.cid] = rs.old_x;

                const HPWL gain = old_h - new_h;
                if (gain > best_gain) {
                    best_gain = gain;
                    best_kind = MoveKind::Swap;
                    best_j = j;
                    best_xi = cand_xi;
                    best_xj = cand_xj;
                    best_shifts.clear();
                    best_shifts.insert(best_shifts.end(), shifts_i.begin(), shifts_i.end());
                    best_shifts.insert(best_shifts.end(), shifts_j.begin(), shifts_j.end());
                }
            }
        }

        if (best_kind == MoveKind::Space) {
            if (best_r == r_cur && best_ins_pos == ridx.inst_pos[i]) {
                pl.inst_x[i] = best_xi;
            } else {
                row_used[r_cur] -= wi;
                row_used[best_r] += wi;
                int32_t adj_pos = best_ins_pos;
                if (best_r == r_cur && ridx.inst_pos[i] < best_ins_pos) --adj_pos;
                ridx.removeCell(i);
                pl.inst_x[i] = best_xi;
                pl.inst_y[i] = ridx.start_y + best_r * ridx.row_h;
                ridx.insertCell(i, best_r, adj_pos);
            }
        } else if (best_kind == MoveKind::Swap) {
            const int32_t j = best_j;
            const Coord wj = design.cellW(j, die);
            const int32_t ri = ridx.inst_row[i], pi = ridx.inst_pos[i];
            const int32_t rj = ridx.inst_row[j], pj = ridx.inst_pos[j];
            for (const auto& rs : best_shifts) pl.inst_x[rs.cid] = rs.new_x;
            pl.inst_x[i] = best_xi;
            pl.inst_y[i] = ridx.start_y + rj * ridx.row_h;
            pl.inst_x[j] = best_xj;
            pl.inst_y[j] = ridx.start_y + ri * ridx.row_h;
            ridx.rows[ri][pi] = j;
            ridx.rows[rj][pj] = i;
            ridx.inst_row[i] = rj; ridx.inst_pos[i] = pj;
            ridx.inst_row[j] = ri; ridx.inst_pos[j] = pi;
            if (ri != rj) {
                row_used[ri] += (wj - wi);
                row_used[rj] += (wi - wj);
            }
        }
    }
}

void runRowReinsertPass(const Design& design, Die die, Placement& pl,
                        DieRowIndex& ridx, std::mt19937& rng) {
    const int32_t N = design.numInsts();
    std::vector<int32_t> cells;
    cells.reserve(N);
    for (int32_t i = 0; i < N; ++i) {
        if (pl.inst_die[i] == die) cells.push_back(i);
    }
    std::shuffle(cells.begin(), cells.end(), rng);

    std::vector<Coord> row_used(ridx.R, 0);
    for (int32_t r = 0; r < ridx.R; ++r) {
        Coord s = 0;
        for (int32_t cid : ridx.rows[r]) s += design.cellW(cid, die);
        row_used[r] = s;
    }
    const Coord row_len = ridx.end_x - ridx.start_x;

    std::vector<ExtNetBox> ext_boxes;
    std::vector<Coord> xs, ys;
    std::vector<int32_t> net_stamp(design.numNets(), 0);
    int32_t stamp = 0;
    std::vector<int32_t> aff_nets;
    aff_nets.reserve(64);

    struct ShiftEntry {
        int32_t cid;
        Coord old_x;
        Coord new_x;
    };
    std::vector<ShiftEntry> shifts;
    shifts.reserve(16);

    constexpr int kMaxRipple = 8;

    for (int32_t i : cells) {
        buildExtNetBoxes(design, pl, die, i, ext_boxes);
        if (ext_boxes.empty()) continue;

        xs.clear();
        ys.clear();
        for (const auto& eb : ext_boxes) {
            xs.push_back(eb.ext_lx - eb.pin_min_dx);
            xs.push_back(eb.ext_ux - eb.pin_max_dx);
            ys.push_back(eb.ext_ly - eb.pin_min_dy);
            ys.push_back(eb.ext_uy - eb.pin_max_dy);
        }
        std::sort(xs.begin(), xs.end());
        std::sort(ys.begin(), ys.end());

        const size_t m = xs.size();
        const Coord opt_lx = xs[m / 2 - 1], opt_ux = xs[m / 2];
        const Coord opt_ly = ys[m / 2 - 1], opt_uy = ys[m / 2];
        const Coord wi = design.cellW(i, die);

        if (pl.inst_x[i] >= opt_lx && pl.inst_x[i] <= opt_ux &&
            pl.inst_y[i] >= opt_ly && pl.inst_y[i] <= opt_uy) {
            continue;
        }

        const Coord opt_cx = std::clamp((opt_lx + opt_ux) / 2, ridx.start_x, ridx.end_x - wi);
        const Coord opt_cy = std::clamp((opt_ly + opt_uy) / 2, ridx.start_y,
                                        ridx.start_y + (ridx.R - 1) * ridx.row_h);
        const int32_t r_cur = ridx.inst_row[i];
        const int32_t r_mid = std::clamp(static_cast<int32_t>(std::llround(
                                             static_cast<double>(opt_cy - ridx.start_y) / ridx.row_h)),
                                         0, ridx.R - 1);
        const int32_t r_begin = std::max(0, r_mid - 3);
        const int32_t r_end   = std::min(ridx.R - 1, r_mid + 3);

        HPWL best_gain = 0;
        int32_t best_r = -1;
        int32_t best_ins_pos = -1;
        Coord best_xi = 0;
        std::vector<ShiftEntry> best_shifts;

        for (int32_t r = r_begin; r <= r_end; ++r) {
            if (r == r_cur) continue;
            if (row_used[r] + wi > row_len) continue;

            const auto& rc = ridx.rows[r];
            const int32_t rsz = static_cast<int32_t>(rc.size());
            const Coord ry = ridx.start_y + r * ridx.row_h;

            const Coord target_mid = opt_cx + wi / 2;
            auto it = std::lower_bound(rc.begin(), rc.end(), target_mid, [&](int32_t cid, Coord val) {
                return pl.inst_x[cid] + design.cellW(cid, die) / 2 < val;
            });
            const int32_t pos = static_cast<int32_t>(it - rc.begin());

            Coord xi = opt_cx;
            shifts.clear();
            bool feasible = true;

            Coord left_lim = xi;
            for (int32_t k = pos - 1; k >= 0; --k) {
                const int32_t cid = rc[k];
                const Coord cw = design.cellW(cid, die);
                if (pl.inst_x[cid] + cw <= left_lim) break;
                if (pos - 1 - k >= kMaxRipple) { feasible = false; break; }
                const Coord nx = left_lim - cw;
                if (nx < ridx.start_x) { feasible = false; break; }
                shifts.push_back(ShiftEntry{cid, pl.inst_x[cid], nx});
                left_lim = nx;
            }
            if (!feasible) continue;

            Coord right_lim = xi + wi;
            for (int32_t k = pos; k < rsz; ++k) {
                const int32_t cid = rc[k];
                const Coord cw = design.cellW(cid, die);
                if (pl.inst_x[cid] >= right_lim) break;
                if (k - pos >= kMaxRipple) { feasible = false; break; }
                const Coord nx = right_lim;
                if (nx + cw > ridx.end_x) { feasible = false; break; }
                shifts.push_back(ShiftEntry{cid, pl.inst_x[cid], nx});
                right_lim = nx + cw;
            }
            if (!feasible) continue;

            ++stamp;
            aff_nets.clear();
            auto addNets = [&](int32_t cid) {
                for (int32_t k = design.inst_net_start[cid]; k < design.inst_net_start[cid + 1]; ++k) {
                    int32_t n = design.inst_nets[k];
                    if (net_stamp[n] != stamp) {
                        net_stamp[n] = stamp;
                        aff_nets.push_back(n);
                    }
                }
            };
            addNets(i);
            for (const auto& se : shifts) addNets(se.cid);

            HPWL old_h = 0, new_h = 0;
            for (int32_t n : aff_nets) old_h += evalNetOnDie(design, pl, die, n);

            const Coord oi_x = pl.inst_x[i], oi_y = pl.inst_y[i];
            pl.inst_x[i] = xi;
            pl.inst_y[i] = ry;
            for (const auto& se : shifts) pl.inst_x[se.cid] = se.new_x;

            for (int32_t n : aff_nets) new_h += evalNetOnDie(design, pl, die, n);

            pl.inst_x[i] = oi_x;
            pl.inst_y[i] = oi_y;
            for (const auto& se : shifts) pl.inst_x[se.cid] = se.old_x;

            const HPWL gain = old_h - new_h;
            if (gain > best_gain) {
                best_gain = gain;
                best_r = r;
                best_ins_pos = pos;
                best_xi = xi;
                best_shifts = shifts;
            }
        }

        if (best_r >= 0) {
            row_used[r_cur] -= wi;
            row_used[best_r] += wi;
            ridx.removeCell(i);
            for (const auto& se : best_shifts) pl.inst_x[se.cid] = se.new_x;
            pl.inst_x[i] = best_xi;
            pl.inst_y[i] = ridx.start_y + best_r * ridx.row_h;
            ridx.insertCell(i, best_r, best_ins_pos);
        }
    }
}

}  // namespace placer3d::detailed_detail
