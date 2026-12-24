#include "placer3d/detailed_placer.hpp"
#include "placer3d/evaluator.hpp"
#include "placer3d/terminal_placer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

namespace placer3d {

namespace {

constexpr Coord kInf  = std::numeric_limits<Coord>::max();
constexpr Coord kNInf = std::numeric_limits<Coord>::min();

// Exact HPWL of net `n` on a single die `d` (including terminal if crossing).
inline HPWL evalNetOnDie(const Design& design, const Placement& pl, Die d, int32_t n) {
    Coord mnx = kInf, mxx = kNInf, mny = kInf, mxy = kNInf;
    bool has_any = false;
    for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
        const auto& np = design.net_pins[p];
        if (pl.inst_die[np.inst_id] != d) continue;
        const auto off = design.pinOffset(np.inst_id, np.pin_id, d);
        const Coord px = pl.inst_x[np.inst_id] + off.dx;
        const Coord py = pl.inst_y[np.inst_id] + off.dy;
        has_any = true;
        if (px < mnx) mnx = px;
        if (px > mxx) mxx = px;
        if (py < mny) mny = py;
        if (py > mxy) mxy = py;
    }
    if (!has_any) return 0;
    if (pl.net_has_term[n]) {
        const Coord tx = pl.term_x[n];
        const Coord ty = pl.term_y[n];
        if (tx < mnx) mnx = tx;
        if (tx > mxx) mxx = tx;
        if (ty < mny) mny = ty;
        if (ty > mxy) mxy = ty;
    }
    return static_cast<HPWL>(mxx - mnx) + static_cast<HPWL>(mxy - mny);
}

// External bounding box of net `n` on die `d` EXCLUDING instance `excl_inst` (plus terminal if crossing).
// Also outputs min/max pin offset of `excl_inst` on net `n`.
struct ExtNetBox {
    int32_t net_id = -1;
    bool has_ext   = false;
    Coord ext_lx = kInf, ext_ux = kNInf, ext_ly = kInf, ext_uy = kNInf;
    Coord pin_min_dx = kInf, pin_max_dx = kNInf;
    Coord pin_min_dy = kInf, pin_max_dy = kNInf;

    HPWL hpwlAt(Coord x, Coord y) const noexcept {
        Coord lx = x + pin_min_dx;
        Coord ux = x + pin_max_dx;
        Coord ly = y + pin_min_dy;
        Coord uy = y + pin_max_dy;
        if (has_ext) {
            if (ext_lx < lx) lx = ext_lx;
            if (ext_ux > ux) ux = ext_ux;
            if (ext_ly < ly) ly = ext_ly;
            if (ext_uy > uy) uy = ext_uy;
        }
        return static_cast<HPWL>(ux - lx) + static_cast<HPWL>(uy - ly);
    }
};

void buildExtNetBoxes(const Design& design, const Placement& pl, Die d, int32_t inst,
                      std::vector<ExtNetBox>& out) {
    out.clear();
    for (int32_t idx = design.inst_net_start[inst]; idx < design.inst_net_start[inst + 1]; ++idx) {
        const int32_t n = design.inst_nets[idx];
        ExtNetBox eb;
        eb.net_id = n;
        for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
            const auto& np = design.net_pins[p];
            if (pl.inst_die[np.inst_id] != d) continue;
            const auto off = design.pinOffset(np.inst_id, np.pin_id, d);
            if (np.inst_id == inst) {
                if (off.dx < eb.pin_min_dx) eb.pin_min_dx = off.dx;
                if (off.dx > eb.pin_max_dx) eb.pin_max_dx = off.dx;
                if (off.dy < eb.pin_min_dy) eb.pin_min_dy = off.dy;
                if (off.dy > eb.pin_max_dy) eb.pin_max_dy = off.dy;
            } else {
                const Coord px = pl.inst_x[np.inst_id] + off.dx;
                const Coord py = pl.inst_y[np.inst_id] + off.dy;
                eb.has_ext = true;
                if (px < eb.ext_lx) eb.ext_lx = px;
                if (px > eb.ext_ux) eb.ext_ux = px;
                if (py < eb.ext_ly) eb.ext_ly = py;
                if (py > eb.ext_uy) eb.ext_uy = py;
            }
        }
        if (pl.net_has_term[n]) {
            const Coord tx = pl.term_x[n];
            const Coord ty = pl.term_y[n];
            eb.has_ext = true;
            if (tx < eb.ext_lx) eb.ext_lx = tx;
            if (tx > eb.ext_ux) eb.ext_ux = tx;
            if (ty < eb.ext_ly) eb.ext_ly = ty;
            if (ty > eb.ext_uy) eb.ext_uy = ty;
        }
        if (eb.has_ext) {
            out.push_back(eb);
        }
    }
}

struct DieRowIndex {
    Die die = Die::Bottom;
    int32_t R = 0;
    Coord start_x = 0, end_x = 0, start_y = 0, row_h = 0;
    std::vector<std::vector<int32_t>> rows;
    std::vector<int32_t> inst_row;  // -1 if on other die
    std::vector<int32_t> inst_pos;

    void build(const Design& design, const Placement& pl, Die d) {
        die = d;
        const auto& dr = design.rows[dieIdx(d)];
        R = dr.repeat_cnt;
        start_x = dr.start_x;
        end_x   = dr.endX();
        start_y = dr.start_y;
        row_h   = dr.row_height;

        rows.assign(R, {});
        inst_row.assign(design.numInsts(), -1);
        inst_pos.assign(design.numInsts(), -1);

        for (int32_t i = 0; i < design.numInsts(); ++i) {
            if (pl.inst_die[i] != d) continue;
            int32_t r = (pl.inst_y[i] - start_y) / row_h;
            rows[r].push_back(i);
            inst_row[i] = r;
        }
        for (int32_t r = 0; r < R; ++r) {
            auto& rc = rows[r];
            std::sort(rc.begin(), rc.end(), [&](int32_t a, int32_t b) {
                return pl.inst_x[a] < pl.inst_x[b];
            });
            for (int32_t p = 0; p < static_cast<int32_t>(rc.size()); ++p) {
                inst_pos[rc[p]] = p;
            }
        }
    }

    // Available [lo, hi] x-span around cell `i` on its current row (excluding cell `i`).
    void slotBounds(const Design& design, const Placement& pl, int32_t i,
                    Coord& lo, Coord& hi) const {
        const int32_t r = inst_row[i];
        const int32_t p = inst_pos[i];
        const auto& rc = rows[r];
        lo = (p == 0) ? start_x : (pl.inst_x[rc[p - 1]] + design.cellW(rc[p - 1], die));
        hi = (p + 1 == static_cast<int32_t>(rc.size())) ? end_x : pl.inst_x[rc[p + 1]];
    }

    // Remove cell `i` from its current row
    void removeCell(int32_t i) {
        const int32_t r = inst_row[i];
        const int32_t p = inst_pos[i];
        auto& rc = rows[r];
        rc.erase(rc.begin() + p);
        for (int32_t k = p; k < static_cast<int32_t>(rc.size()); ++k) {
            inst_pos[rc[k]] = k;
        }
        inst_row[i] = -1;
        inst_pos[i] = -1;
    }

    // Insert cell `i` into row `r` at position `pos` (maintaining sorted order)
    void insertCell(int32_t i, int32_t r, int32_t pos) {
        auto& rc = rows[r];
        rc.insert(rc.begin() + pos, i);
        inst_row[i] = r;
        for (int32_t k = pos; k < static_cast<int32_t>(rc.size()); ++k) {
            inst_pos[rc[k]] = k;
        }
    }
};

// Exact O(K^3) Hungarian / Jonker-Volgenant linear assignment solver.
// Minimizes sum_i cost[i][assign[i]] for a K x K matrix.
HPWL solveLinearAssignment(const std::vector<std::vector<HPWL>>& cost,
                           std::vector<int32_t>& assign) {
    const int n = static_cast<int>(cost.size());
    constexpr HPWL INF = std::numeric_limits<HPWL>::max() / 4;

    std::vector<HPWL> u(n + 1, 0), v(n + 1, 0);
    std::vector<int> p(n + 1, 0), way(n + 1, 0);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<HPWL> minv(n + 1, INF);
        std::vector<uint8_t> used(n + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = p[j0];
            HPWL delta = INF;
            int j1 = 0;
            for (int j = 1; j <= n; ++j) {
                if (!used[j]) {
                    const HPWL cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    assign.assign(n, -1);
    HPWL total = 0;
    for (int j = 1; j <= n; ++j) {
        assign[p[j] - 1] = j - 1;
        total += cost[p[j] - 1][j - 1];
    }
    return total;
}

// ---------------------------------------------------------------------------
// Minimal Ripple Shift Helpers for Unequal-Width Swaps & Insertions
// ---------------------------------------------------------------------------
struct RowShift {
    int32_t cid;
    Coord old_x;
    Coord new_x;
};

// Try inserting a cell of width `w_new` at position `pos` [0..rsz] on row `r`,
// shifting at most `max_ripple` cells on each side within [start_x, end_x].
bool tryRippleInsert(const Design& design, const Placement& pl, const DieRowIndex& ridx,
                     int32_t r, int32_t pos, Coord w_new, Coord des_x, int max_ripple,
                     Coord& out_x, std::vector<RowShift>& out_shifts) {
    const auto& rc = ridx.rows[r];
    const int32_t rsz = static_cast<int32_t>(rc.size());
    const int32_t L_idx = std::max(0, pos - max_ripple);
    const int32_t R_idx = std::min(rsz, pos + max_ripple);

    const Coord wall_L = (L_idx == 0) ? ridx.start_x
                                      : (pl.inst_x[rc[L_idx - 1]] + design.cellW(rc[L_idx - 1], ridx.die));
    const Coord wall_R = (R_idx == rsz) ? ridx.end_x : pl.inst_x[rc[R_idx]];

    Coord sum_L = 0;
    for (int32_t k = L_idx; k < pos; ++k) sum_L += design.cellW(rc[k], ridx.die);
    Coord sum_R = 0;
    for (int32_t k = pos; k < R_idx; ++k) sum_R += design.cellW(rc[k], ridx.die);

    const Coord min_x = wall_L + sum_L;
    const Coord max_x = wall_R - sum_R - w_new;
    if (min_x > max_x) return false;

    out_x = std::clamp(des_x, min_x, max_x);
    out_shifts.clear();

    Coord left_lim = out_x;
    for (int32_t k = pos - 1; k >= L_idx; --k) {
        const int32_t cid = rc[k];
        const Coord cw = design.cellW(cid, ridx.die);
        if (pl.inst_x[cid] + cw <= left_lim) break;
        const Coord nx = left_lim - cw;
        out_shifts.push_back(RowShift{cid, pl.inst_x[cid], nx});
        left_lim = nx;
    }

    Coord right_lim = out_x + w_new;
    for (int32_t k = pos; k < R_idx; ++k) {
        const int32_t cid = rc[k];
        const Coord cw = design.cellW(cid, ridx.die);
        if (pl.inst_x[cid] >= right_lim) break;
        const Coord nx = right_lim;
        out_shifts.push_back(RowShift{cid, pl.inst_x[cid], nx});
        right_lim = nx + cw;
    }
    return true;
}

// Try replacing cell at index `p` [0..rsz-1] on row `r` with a cell of width `w_new`,
// shifting at most `max_ripple` neighbors on each side within [start_x, end_x].
bool tryRippleReplace(const Design& design, const Placement& pl, const DieRowIndex& ridx,
                      int32_t r, int32_t p, Coord w_new, Coord des_x, int max_ripple,
                      Coord& out_x, std::vector<RowShift>& out_shifts) {
    const auto& rc = ridx.rows[r];
    const int32_t rsz = static_cast<int32_t>(rc.size());
    const int32_t L_idx = std::max(0, p - max_ripple);
    const int32_t R_idx = std::min(rsz - 1, p + max_ripple);

    const Coord wall_L = (L_idx == 0) ? ridx.start_x
                                      : (pl.inst_x[rc[L_idx - 1]] + design.cellW(rc[L_idx - 1], ridx.die));
    const Coord wall_R = (R_idx + 1 == rsz) ? ridx.end_x : pl.inst_x[rc[R_idx + 1]];

    Coord sum_L = 0;
    for (int32_t k = L_idx; k < p; ++k) sum_L += design.cellW(rc[k], ridx.die);
    Coord sum_R = 0;
    for (int32_t k = p + 1; k <= R_idx; ++k) sum_R += design.cellW(rc[k], ridx.die);

    const Coord min_x = wall_L + sum_L;
    const Coord max_x = wall_R - sum_R - w_new;
    if (min_x > max_x) return false;

    out_x = std::clamp(des_x, min_x, max_x);
    out_shifts.clear();

    Coord left_lim = out_x;
    for (int32_t k = p - 1; k >= L_idx; --k) {
        const int32_t cid = rc[k];
        const Coord cw = design.cellW(cid, ridx.die);
        if (pl.inst_x[cid] + cw <= left_lim) break;
        const Coord nx = left_lim - cw;
        out_shifts.push_back(RowShift{cid, pl.inst_x[cid], nx});
        left_lim = nx;
    }

    Coord right_lim = out_x + w_new;
    for (int32_t k = p + 1; k <= R_idx; ++k) {
        const int32_t cid = rc[k];
        const Coord cw = design.cellW(cid, ridx.die);
        if (pl.inst_x[cid] >= right_lim) break;
        const Coord nx = right_lim;
        out_shifts.push_back(RowShift{cid, pl.inst_x[cid], nx});
        right_lim = nx + cw;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Component 2: Optimal Region Moves into Whitespace & Ripple-Assisted Swaps
// ---------------------------------------------------------------------------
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

        // Candidate rows (up to 9 rows around optimal y)
        int32_t r_begin = std::max(r_lo, r_mid - 4);
        int32_t r_end   = std::min(r_hi, r_mid + 4);

        Coord i_lo = 0, i_hi = 0;
        ridx.slotBounds(design, pl, i, i_lo, i_hi);

        enum class MoveKind { None, Space, Swap };
        MoveKind best_kind = MoveKind::None;
        HPWL best_gain = 0;
        int32_t best_r = -1, best_ins_pos = -1, best_j = -1;
        Coord best_xi = 0, best_xj = 0;
        best_shifts.clear();
        const bool outside_opt = (pl.inst_x[i] < opt_lx || pl.inst_x[i] > opt_ux ||
                                  pl.inst_y[i] < opt_ly || pl.inst_y[i] > opt_uy);

        auto evalIAt = [&](Coord nx, Coord ny) -> HPWL {
            HPWL s = 0;
            for (const auto& eb : ext_boxes) s += eb.hpwlAt(nx, ny);
            return s;
        };

        for (int32_t r = r_begin; r <= r_end; ++r) {
            const auto& rc = ridx.rows[r];
            const Coord ry = ridx.start_y + r * ridx.row_h;
            const int32_t rsz = static_cast<int32_t>(rc.size());

            // Binary search first cell in row `r` with x >= opt_cx
            auto it = std::lower_bound(rc.begin(), rc.end(), opt_cx, [&](int32_t cid, Coord val) {
                return pl.inst_x[cid] < val;
            });
            const int32_t pos = static_cast<int32_t>(it - rc.begin());

            // 1. Check nearby whitespace gaps (positions pos-2 .. pos+2)
            for (int32_t g = std::max(0, pos - 2); g <= std::min(rsz, pos + 2); ++g) {
                // Skip inserting right next to itself on same row (handled by current slot)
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

            // 2. Check compatible-width & ripple-assisted unequal-width swaps with nearby cells (pos-4 .. pos+4)
            for (int32_t idx_j = std::max(0, pos - 4); idx_j < std::min(rsz, pos + 5); ++idx_j) {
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
                    // Unequal-width swap requiring local neighbor ripple!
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

                // Exact delta-HPWL over union of nets of i, j, and any rippled neighbors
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

// ---------------------------------------------------------------------------
// Component 2B: Heterogeneous-Width Local Row Re-Insertion (with minimal ripple shift)
// ---------------------------------------------------------------------------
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

    constexpr int kMaxRipple = 6;  // Shift at most 6 neighbors on each side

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

        // Skip if already comfortably inside optimal region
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
        const int32_t r_begin = std::max(0, r_mid - 2);
        const int32_t r_end   = std::min(ridx.R - 1, r_mid + 2);

        HPWL best_gain = 0;
        int32_t best_r = -1;
        int32_t best_ins_pos = -1;
        Coord best_xi = 0;
        std::vector<ShiftEntry> best_shifts;

        for (int32_t r = r_begin; r <= r_end; ++r) {
            if (r == r_cur) continue;  // Same-row moves handled by OptimalRegion & PAV
            if (row_used[r] + wi > row_len) continue;

            const auto& rc = ridx.rows[r];
            const int32_t rsz = static_cast<int32_t>(rc.size());
            const Coord ry = ridx.start_y + r * ridx.row_h;

            // Find insertion index by cell center
            const Coord target_mid = opt_cx + wi / 2;
            auto it = std::lower_bound(rc.begin(), rc.end(), target_mid, [&](int32_t cid, Coord val) {
                return pl.inst_x[cid] + design.cellW(cid, die) / 2 < val;
            });
            const int32_t pos = static_cast<int32_t>(it - rc.begin());

            // Try placing i at opt_cx and minimally rippling neighbors [pos-1..0] left and [pos..rsz-1] right
            Coord xi = opt_cx;
            shifts.clear();
            bool feasible = true;

            // Ripple left from pos-1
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

            // Ripple right from pos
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

            // Exact delta-HPWL across union of nets of i and all shifted neighbors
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

            // Restore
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

// ---------------------------------------------------------------------------
// Component 3: Local Window Permutation Reordering (exact k=3,4)
// ---------------------------------------------------------------------------
void runWindowReorderPass(const Design& design, Die die, Placement& pl,
                          DieRowIndex& ridx, int win_k) {
    std::vector<int32_t> net_stamp(design.numNets(), 0);
    int32_t stamp = 0;

    struct WinNet {
        int32_t net_id = -1;
        bool has_ext   = false;
        Coord ext_lx = kInf, ext_ux = kNInf;
        // Pins belonging to window cells: (local slot index 0..k-1, pin_dx)
        std::vector<std::pair<int, Coord>> local_pins;
    };
    std::vector<WinNet> wnets;
    wnets.reserve(32);

    std::vector<int> perm(win_k);
    std::vector<int> best_perm(win_k);
    std::vector<Coord> cell_w(win_k);
    std::vector<Coord> cand_x(win_k);

    for (int32_t r = 0; r < ridx.R; ++r) {
        auto& rc = ridx.rows[r];
        const int32_t sz = static_cast<int32_t>(rc.size());
        if (sz < win_k) continue;

        for (int32_t start = 0; start + win_k <= sz; ++start) {
            const Coord left_bound  = (start == 0) ? ridx.start_x
                                                   : (pl.inst_x[rc[start - 1]] + design.cellW(rc[start - 1], die));
            const Coord right_bound = (start + win_k == sz) ? ridx.end_x : pl.inst_x[rc[start + win_k]];

            Coord sum_w = 0;
            for (int t = 0; t < win_k; ++t) {
                cell_w[t] = design.cellW(rc[start + t], die);
                sum_w += cell_w[t];
            }
            // Anchor window at its original left edge (clamped to bounds)
            const Coord base_x = std::clamp(pl.inst_x[rc[start]], left_bound, right_bound - sum_w);

            // Collect affected nets & precompute external X boxes
            ++stamp;
            wnets.clear();
            for (int t = 0; t < win_k; ++t) {
                const int32_t cid = rc[start + t];
                for (int32_t k = design.inst_net_start[cid]; k < design.inst_net_start[cid + 1]; ++k) {
                    const int32_t n = design.inst_nets[k];
                    if (net_stamp[n] == stamp) continue;
                    net_stamp[n] = stamp;

                    WinNet wn;
                    wn.net_id = n;
                    for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
                        const auto& np = design.net_pins[p];
                        if (pl.inst_die[np.inst_id] != die) continue;
                        const auto off = design.pinOffset(np.inst_id, np.pin_id, die);
                        int local_idx = -1;
                        for (int u = 0; u < win_k; ++u) {
                            if (rc[start + u] == np.inst_id) { local_idx = u; break; }
                        }
                        if (local_idx >= 0) {
                            wn.local_pins.emplace_back(local_idx, off.dx);
                        } else {
                            wn.has_ext = true;
                            const Coord px = pl.inst_x[np.inst_id] + off.dx;
                            if (px < wn.ext_lx) wn.ext_lx = px;
                            if (px > wn.ext_ux) wn.ext_ux = px;
                        }
                    }
                    if (pl.net_has_term[n]) {
                        wn.has_ext = true;
                        const Coord tx = pl.term_x[n];
                        if (tx < wn.ext_lx) wn.ext_lx = tx;
                        if (tx > wn.ext_ux) wn.ext_ux = tx;
                    }
                    wnets.push_back(std::move(wn));
                }
            }

            // Current exact X-HPWL of affected nets
            HPWL cur_cost = 0;
            for (const auto& wn : wnets) {
                Coord lx = wn.has_ext ? wn.ext_lx : kInf;
                Coord ux = wn.has_ext ? wn.ext_ux : kNInf;
                for (const auto& [u, dx] : wn.local_pins) {
                    const Coord px = pl.inst_x[rc[start + u]] + dx;
                    if (px < lx) lx = px;
                    if (px > ux) ux = px;
                }
                if (ux >= lx) cur_cost += static_cast<HPWL>(ux - lx);
            }

            HPWL best_cost = cur_cost;
            Coord best_anchor = base_x;
            std::iota(perm.begin(), perm.end(), 0);
            bool improved = false;

            Coord anchors[3] = {base_x, left_bound, right_bound - sum_w};
            int n_anchors = 1;
            if (anchors[1] != anchors[0]) anchors[n_anchors++] = anchors[1];
            if ((right_bound - sum_w) != anchors[0] && (right_bound - sum_w) != left_bound) {
                anchors[n_anchors++] = right_bound - sum_w;
            }

            do {
                for (int ai = 0; ai < n_anchors; ++ai) {
                    Coord x_cur = anchors[ai];
                    for (int pos = 0; pos < win_k; ++pos) {
                        const int u = perm[pos];
                        cand_x[u] = x_cur;
                        x_cur += cell_w[u];
                    }
                    HPWL c = 0;
                    for (const auto& wn : wnets) {
                        Coord lx = wn.has_ext ? wn.ext_lx : kInf;
                        Coord ux = wn.has_ext ? wn.ext_ux : kNInf;
                        for (const auto& [u, dx] : wn.local_pins) {
                            const Coord px = cand_x[u] + dx;
                            if (px < lx) lx = px;
                            if (px > ux) ux = px;
                        }
                        if (ux >= lx) c += static_cast<HPWL>(ux - lx);
                    }
                    if (c < best_cost) {
                        best_cost = c;
                        best_perm = perm;
                        best_anchor = anchors[ai];
                        improved = true;
                    }
                }
            } while (std::next_permutation(perm.begin(), perm.end()));

            if (improved) {
                int32_t orig_ids[8];
                for (int t = 0; t < win_k; ++t) orig_ids[t] = rc[start + t];
                Coord x_cur = best_anchor;
                for (int pos = 0; pos < win_k; ++pos) {
                    const int32_t cid = orig_ids[best_perm[pos]];
                    rc[start + pos] = cid;
                    ridx.inst_pos[cid] = start + pos;
                    pl.inst_x[cid] = x_cur;
                    x_cur += design.cellW(cid, die);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Component 4: Independent Set Matching (Exact Hungarian Assignment)
// ---------------------------------------------------------------------------
void runIndependentSetMatching(const Design& design, Die die, Placement& pl,
                               DieRowIndex& ridx, std::mt19937& rng) {
    const int32_t N = design.numInsts();
    std::vector<int32_t> cells;
    cells.reserve(N);
    double avg_w = 0.0;
    for (int32_t i = 0; i < N; ++i) {
        if (pl.inst_die[i] == die) {
            cells.push_back(i);
            avg_w += design.cellW(i, die);
        }
    }
    if (cells.size() < 2) return;
    avg_w /= static_cast<double>(cells.size());
    std::shuffle(cells.begin(), cells.end(), rng);

    std::vector<uint8_t> used_cell(N, 0);
    std::vector<int32_t> net_mark(design.numNets(), 0);
    int32_t mark_id = 0;

    constexpr int kMaxSetSize = 24;
    const Coord max_dx = static_cast<Coord>(std::max(8.0 * avg_w, 400.0));

    std::vector<int32_t> iset;
    iset.reserve(kMaxSetSize);
    std::vector<Coord> slot_lo, slot_hi, slot_y;
    std::vector<int32_t> slot_row, slot_pos;
    std::vector<std::vector<ExtNetBox>> cell_boxes;

    for (int32_t seed_c : cells) {
        if (used_cell[seed_c]) continue;
        const int32_t r0 = ridx.inst_row[seed_c];
        const Coord x0 = pl.inst_x[seed_c];
        const Coord w0 = design.cellW(seed_c, die);

        ++mark_id;
        iset.clear();
        slot_lo.clear(); slot_hi.clear(); slot_y.clear();
        slot_row.clear(); slot_pos.clear();

        auto addCellToSet = [&](int32_t c) {
            iset.push_back(c);
            used_cell[c] = 1;
            Coord lo = 0, hi = 0;
            ridx.slotBounds(design, pl, c, lo, hi);
            slot_lo.push_back(lo);
            slot_hi.push_back(hi);
            slot_y.push_back(pl.inst_y[c]);
            slot_row.push_back(ridx.inst_row[c]);
            slot_pos.push_back(ridx.inst_pos[c]);
            for (int32_t k = design.inst_net_start[c]; k < design.inst_net_start[c + 1]; ++k) {
                net_mark[design.inst_nets[k]] = mark_id;
            }
        };

        addCellToSet(seed_c);
        Coord min_avail = slot_hi[0] - slot_lo[0];
        Coord max_w = w0;

        const int32_t r_lo = std::max(0, r0 - 3);
        const int32_t r_hi = std::min(ridx.R - 1, r0 + 3);

        for (int32_t r = r_lo; r <= r_hi && static_cast<int>(iset.size()) < kMaxSetSize; ++r) {
            const auto& rc = ridx.rows[r];
            auto it = std::lower_bound(rc.begin(), rc.end(), x0 - max_dx, [&](int32_t cid, Coord val) {
                return pl.inst_x[cid] < val;
            });
            for (; it != rc.end() && static_cast<int>(iset.size()) < kMaxSetSize; ++it) {
                const int32_t c = *it;
                if (pl.inst_x[c] > x0 + max_dx) break;
                if (used_cell[c]) continue;

                // Ensure non-adjacent in same row to keep slot intervals strictly disjoint
                bool adjacent = false;
                for (size_t k = 0; k < iset.size(); ++k) {
                    if (slot_row[k] == r && std::abs(slot_pos[k] - ridx.inst_pos[c]) <= 1) {
                        adjacent = true;
                        break;
                    }
                }
                if (adjacent) continue;

                // Width compatibility check: every cell in set must fit every slot in set
                const Coord wc = design.cellW(c, die);
                Coord clo = 0, chi = 0;
                ridx.slotBounds(design, pl, c, clo, chi);
                const Coord avail_c = chi - clo;
                const Coord new_max_w = std::max(max_w, wc);
                const Coord new_min_avail = std::min(min_avail, avail_c);
                if (new_max_w > new_min_avail) continue;

                // Strict independence check (no shared net with any cell already in iset)
                bool shares_net = false;
                for (int32_t k = design.inst_net_start[c]; k < design.inst_net_start[c + 1]; ++k) {
                    if (net_mark[design.inst_nets[k]] == mark_id) {
                        shares_net = true;
                        break;
                    }
                }
                if (shares_net) continue;

                max_w = new_max_w;
                min_avail = new_min_avail;
                addCellToSet(c);
            }
        }

        const int K = static_cast<int>(iset.size());
        if (K < 2) continue;

        // Build exact K x K assignment cost matrix
        cell_boxes.resize(K);
        std::vector<std::vector<HPWL>> cost(K, std::vector<HPWL>(K, 0));
        std::vector<std::vector<Coord>> best_x(K, std::vector<Coord>(K, 0));
        HPWL orig_total = 0;

        for (int a = 0; a < K; ++a) {
            const int32_t cid = iset[a];
            const Coord wa = design.cellW(cid, die);
            buildExtNetBoxes(design, pl, die, cid, cell_boxes[a]);
            const auto& boxes = cell_boxes[a];

            // Compute optimal x for cell `a`
            std::vector<Coord> xs;
            xs.reserve(boxes.size() * 2);
            for (const auto& eb : boxes) {
                xs.push_back(eb.ext_lx - eb.pin_min_dx);
                xs.push_back(eb.ext_ux - eb.pin_max_dx);
            }
            Coord opt_x = pl.inst_x[cid];
            if (!xs.empty()) {
                std::sort(xs.begin(), xs.end());
                opt_x = (xs[xs.size() / 2 - 1] + xs[xs.size() / 2]) / 2;
            }

            for (int b = 0; b < K; ++b) {
                const Coord x_place = std::clamp(opt_x, slot_lo[b], slot_hi[b] - wa);
                best_x[a][b] = x_place;
                HPWL c = 0;
                for (const auto& eb : boxes) c += eb.hpwlAt(x_place, slot_y[b]);
                cost[a][b] = c;
            }
            HPWL orig_c = 0;
            for (const auto& eb : boxes) orig_c += eb.hpwlAt(pl.inst_x[cid], pl.inst_y[cid]);
            orig_total += orig_c;
        }

        std::vector<int32_t> assign;
        const HPWL new_total = solveLinearAssignment(cost, assign);
        if (new_total < orig_total) {
            for (int a = 0; a < K; ++a) {
                const int b = assign[a];
                const int32_t cid = iset[a];
                pl.inst_x[cid] = best_x[a][b];
                pl.inst_y[cid] = slot_y[b];
                ridx.rows[slot_row[b]][slot_pos[b]] = cid;
                ridx.inst_row[cid] = slot_row[b];
                ridx.inst_pos[cid] = slot_pos[b];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Component 5: True-3D Cross-Die Cell Migration & Cross-Die Swaps
// ---------------------------------------------------------------------------
inline uint64_t termBucketKey(int32_t gx, int32_t gy) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(gx)) << 32) |
           static_cast<uint32_t>(gy);
}

class TerminalSpatialIndex {
public:
    void build(const Design& d, const Placement& pl) {
        d_ = &d;
        pitch_x_ = d.termPitchX();
        pitch_y_ = d.termPitchY();
        tmin_x_ = d.termMinX(); tmax_x_ = d.termMaxX();
        tmin_y_ = d.termMinY(); tmax_y_ = d.termMaxY();
        buckets_.clear();
        buckets_.reserve(static_cast<size_t>(d.numNets()));
        for (int32_t n = 0; n < d.numNets(); ++n) {
            if (pl.net_has_term[n]) insert(n, pl.term_x[n], pl.term_y[n]);
        }
    }

    void insert(int32_t n, Coord tx, Coord ty) {
        const int32_t bx = (tx - d_->die_lx) / pitch_x_;
        const int32_t by = (ty - d_->die_ly) / pitch_y_;
        buckets_[termBucketKey(bx, by)].push_back(n);
    }

    void erase(int32_t n, Coord tx, Coord ty) {
        const int32_t bx = (tx - d_->die_lx) / pitch_x_;
        const int32_t by = (ty - d_->die_ly) / pitch_y_;
        auto it = buckets_.find(termBucketKey(bx, by));
        if (it == buckets_.end()) return;
        auto& v = it->second;
        for (size_t k = 0; k < v.size(); ++k) {
            if (v[k] == n) { v[k] = v.back(); v.pop_back(); return; }
        }
    }

    // Check if `(tx, ty)` is legal ignoring nets in `ignore_nets`
    bool isLegal(const Placement& pl, Coord tx, Coord ty,
                 const std::vector<int32_t>& ignore_nets,
                 const std::vector<std::pair<Coord, Coord>>& extra_placed) const {
        if (tx < tmin_x_ || tx > tmax_x_ || ty < tmin_y_ || ty > tmax_y_) return false;
        for (const auto& [ex, ey] : extra_placed) {
            if (std::abs(tx - ex) < pitch_x_ && std::abs(ty - ey) < pitch_y_) return false;
        }
        const int32_t bx = (tx - d_->die_lx) / pitch_x_;
        const int32_t by = (ty - d_->die_ly) / pitch_y_;
        for (int32_t dy = -1; dy <= 1; ++dy) {
            for (int32_t dx = -1; dx <= 1; ++dx) {
                auto it = buckets_.find(termBucketKey(bx + dx, by + dy));
                if (it == buckets_.end()) continue;
                for (int32_t other : it->second) {
                    bool ignored = false;
                    for (int32_t ig : ignore_nets) {
                        if (ig == other) { ignored = true; break; }
                    }
                    if (ignored) continue;
                    if (std::abs(tx - pl.term_x[other]) < pitch_x_ &&
                        std::abs(ty - pl.term_y[other]) < pitch_y_) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Find a nearby legal terminal position close to `(cx, cy)`
    bool findNearbyLegal(const Placement& pl, Coord cx, Coord cy,
                         const std::vector<int32_t>& ignore_nets,
                         const std::vector<std::pair<Coord, Coord>>& extra_placed,
                         Coord& out_x, Coord& out_y) const {
        cx = std::clamp(cx, tmin_x_, tmax_x_);
        cy = std::clamp(cy, tmin_y_, tmax_y_);
        if (isLegal(pl, cx, cy, ignore_nets, extra_placed)) {
            out_x = cx; out_y = cy;
            return true;
        }
        for (int r = 1; r <= 2; ++r) {
            for (int dy = -r; dy <= r; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    if (std::abs(dx) != r && std::abs(dy) != r) continue;
                    Coord tx = std::clamp(cx + dx * pitch_x_, tmin_x_, tmax_x_);
                    Coord ty = std::clamp(cy + dy * pitch_y_, tmin_y_, tmax_y_);
                    if (isLegal(pl, tx, ty, ignore_nets, extra_placed)) {
                        out_x = tx; out_y = ty;
                        return true;
                    }
                }
            }
        }
        return false;
    }

private:
    const Design* d_ = nullptr;
    Coord pitch_x_ = 1, pitch_y_ = 1;
    Coord tmin_x_ = 0, tmax_x_ = 0, tmin_y_ = 0, tmax_y_ = 0;
    std::unordered_map<uint64_t, std::vector<int32_t>> buckets_;
};

void runCrossDieDetailedPass(const Design& design, Placement& pl,
                             DieRowIndex ridx[2], std::mt19937& rng) {
    const int32_t N = design.numInsts();
    const Area max_top = design.maxArea(Die::Top);
    const Area max_bot = design.maxArea(Die::Bottom);

    Area top_area = 0, bot_area = 0;
    for (int32_t i = 0; i < N; ++i) {
        if (pl.inst_die[i] == Die::Top) top_area += design.cellArea(i, Die::Top);
        else bot_area += design.cellArea(i, Die::Bottom);
    }

    TerminalSpatialIndex tindex;
    tindex.build(design, pl);

    std::vector<int32_t> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);

    std::vector<int32_t> net_stamp(design.numNets(), 0);
    int32_t stamp = 0;
    std::vector<int32_t> aff_nets;
    aff_nets.reserve(32);

    struct TermChange {
        int32_t net_id;
        uint8_t old_has, new_has;
        Coord old_x, old_y, new_x, new_y;
    };
    std::vector<TermChange> tchanges;
    std::vector<int32_t> freed_nets;
    std::vector<std::pair<Coord, Coord>> extra_placed;

    // Evaluate exact total HPWL change for a candidate set of cell state changes
    // (assuming pl.inst_die/inst_x/inst_y have been temporarily set to the candidate values).
    // Populates `tchanges` and returns false if any newly-crossing net cannot legally place a terminal.
    auto evalCrossNets = [&](HPWL& out_new_hpwl) -> bool {
        tchanges.clear();
        freed_nets.clear();
        extra_placed.clear();

        // First identify nets that stop crossing or whose existing terminal is outside new overlap box
        struct NetInfo {
            int32_t n;
            bool ht, hb, try_move_term;
            Coord tlx, tux, tly, tuy, blx, bux, bly, buy;
            Coord opt_lx, opt_ux, opt_ly, opt_uy;
        };
        std::vector<NetInfo> ninfos;
        ninfos.reserve(aff_nets.size());

        for (int32_t n : aff_nets) {
            NetInfo ni{n, false, false, false, kInf, kNInf, kInf, kNInf, kInf, kNInf, kInf, kNInf, 0, 0, 0, 0};
            for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
                const auto& np = design.net_pins[p];
                const Die d = pl.inst_die[np.inst_id];
                const auto off = design.pinOffset(np.inst_id, np.pin_id, d);
                const Coord px = pl.inst_x[np.inst_id] + off.dx;
                const Coord py = pl.inst_y[np.inst_id] + off.dy;
                if (d == Die::Top) {
                    ni.ht = true;
                    ni.tlx = std::min(ni.tlx, px);
                    ni.tux = std::max(ni.tux, px);
                    ni.tly = std::min(ni.tly, py);
                    ni.tuy = std::max(ni.tuy, py);
                } else {
                    ni.hb = true;
                    ni.blx = std::min(ni.blx, px);
                    ni.bux = std::max(ni.bux, px);
                    ni.bly = std::min(ni.bly, py);
                    ni.buy = std::max(ni.buy, py);
                }
            }
            const bool new_cross = (ni.ht && ni.hb);
            if (new_cross) {
                ni.opt_lx = std::min(std::max(ni.tlx, ni.blx), std::min(ni.tux, ni.bux));
                ni.opt_ux = std::max(std::max(ni.tlx, ni.blx), std::min(ni.tux, ni.bux));
                ni.opt_ly = std::min(std::max(ni.tly, ni.bly), std::min(ni.tuy, ni.buy));
                ni.opt_uy = std::max(std::max(ni.tly, ni.bly), std::min(ni.tuy, ni.buy));
            }
            if (pl.net_has_term[n] && !new_cross) {
                freed_nets.push_back(n);
            } else if (pl.net_has_term[n] && new_cross) {
                const Coord otx = pl.term_x[n], oty = pl.term_y[n];
                if (otx < ni.opt_lx || otx > ni.opt_ux || oty < ni.opt_ly || oty > ni.opt_uy) {
                    ni.try_move_term = true;
                    freed_nets.push_back(n);
                }
            }
            ninfos.push_back(ni);
        }

        auto crossCostAt = [](const NetInfo& ni, Coord tx, Coord ty) -> HPWL {
            const Coord tlx = std::min(ni.tlx, tx), tux = std::max(ni.tux, tx);
            const Coord tly = std::min(ni.tly, ty), tuy = std::max(ni.tuy, ty);
            const Coord blx = std::min(ni.blx, tx), bux = std::max(ni.bux, tx);
            const Coord bly = std::min(ni.bly, ty), buy = std::max(ni.buy, ty);
            return static_cast<HPWL>(tux - tlx) + static_cast<HPWL>(tuy - tly) +
                   static_cast<HPWL>(bux - blx) + static_cast<HPWL>(buy - bly);
        };

        out_new_hpwl = 0;
        for (const auto& ni : ninfos) {
            const int32_t n = ni.n;
            const bool old_cross = (pl.net_has_term[n] != 0);
            const bool new_cross = (ni.ht && ni.hb);
            Coord tx = pl.term_x[n], ty = pl.term_y[n];

            if (!old_cross && new_cross) {
                if (!tindex.findNearbyLegal(pl, (ni.opt_lx + ni.opt_ux) / 2, (ni.opt_ly + ni.opt_uy) / 2,
                                            freed_nets, extra_placed, tx, ty)) {
                    return false;
                }
                extra_placed.emplace_back(tx, ty);
            } else if (old_cross && new_cross && ni.try_move_term) {
                const Coord otx = pl.term_x[n], oty = pl.term_y[n];
                const bool old_ok = tindex.isLegal(pl, otx, oty, freed_nets, extra_placed);
                Coord mtx = otx, mty = oty;
                const bool mov_ok = tindex.findNearbyLegal(pl, (ni.opt_lx + ni.opt_ux) / 2,
                                                           (ni.opt_ly + ni.opt_uy) / 2,
                                                           freed_nets, extra_placed, mtx, mty);
                if (!old_ok && !mov_ok) return false;
                if (mov_ok && (!old_ok || crossCostAt(ni, mtx, mty) < crossCostAt(ni, otx, oty))) {
                    tx = mtx;
                    ty = mty;
                } else {
                    tx = otx;
                    ty = oty;
                }
                extra_placed.emplace_back(tx, ty);
            }

            if (old_cross != new_cross || (new_cross && (tx != pl.term_x[n] || ty != pl.term_y[n]))) {
                tchanges.push_back(TermChange{n, pl.net_has_term[n], static_cast<uint8_t>(new_cross ? 1 : 0),
                                              pl.term_x[n], pl.term_y[n], tx, ty});
            }

            if (new_cross) {
                out_new_hpwl += crossCostAt(ni, tx, ty);
            } else if (ni.ht) {
                out_new_hpwl += static_cast<HPWL>(ni.tux - ni.tlx) + static_cast<HPWL>(ni.tuy - ni.tly);
            } else if (ni.hb) {
                out_new_hpwl += static_cast<HPWL>(ni.bux - ni.blx) + static_cast<HPWL>(ni.buy - ni.bly);
            }
        }
        return true;
    };

    auto applyTermChanges = [&]() {
        for (const auto& tc : tchanges) {
            if (tc.old_has && !tc.new_has) {
                tindex.erase(tc.net_id, tc.old_x, tc.old_y);
                pl.net_has_term[tc.net_id] = 0;
            } else if (!tc.old_has && tc.new_has) {
                pl.net_has_term[tc.net_id] = 1;
                pl.term_x[tc.net_id] = tc.new_x;
                pl.term_y[tc.net_id] = tc.new_y;
                tindex.insert(tc.net_id, tc.new_x, tc.new_y);
            } else if (tc.old_has && tc.new_has && (tc.old_x != tc.new_x || tc.old_y != tc.new_y)) {
                tindex.erase(tc.net_id, tc.old_x, tc.old_y);
                pl.term_x[tc.net_id] = tc.new_x;
                pl.term_y[tc.net_id] = tc.new_y;
                tindex.insert(tc.net_id, tc.new_x, tc.new_y);
            }
        }
    };

    // Track per-row used widths on both dies for ripple-assisted cross-die migration & swaps
    std::vector<Coord> row_used[2];
    Coord row_len[2];
    for (int d = 0; d < 2; ++d) {
        const Die die_d = (d == 1) ? Die::Top : Die::Bottom;
        row_used[d].assign(ridx[d].R, 0);
        row_len[d] = ridx[d].end_x - ridx[d].start_x;
        for (int32_t r = 0; r < ridx[d].R; ++r) {
            Coord s = 0;
            for (int32_t cid : ridx[d].rows[r]) s += design.cellW(cid, die_d);
            row_used[d][r] = s;
        }
    }

    std::vector<RowShift> mig_shifts, best_mig_shifts;
    mig_shifts.reserve(12);
    best_mig_shifts.reserve(12);

    // Part A: Single-cell Cross-Die Migration (into Whitespace OR with 4-Neighbor Ripple)
    for (int32_t i : order) {
        const Die old_d = pl.inst_die[i];
        const Die new_d = otherDie(old_d);
        const Area at = design.cellArea(i, Die::Top);
        const Area ab = design.cellArea(i, Die::Bottom);
        const Area next_top = (new_d == Die::Top) ? (top_area + at) : (top_area - at);
        const Area next_bot = (new_d == Die::Bottom) ? (bot_area + ab) : (bot_area - ab);
        if (next_top > max_top || next_bot > max_bot) continue;

        auto& src_ridx = ridx[dieIdx(old_d)];
        auto& dst_ridx = ridx[dieIdx(new_d)];
        const Coord wi_old = design.cellW(i, old_d);
        const Coord wi_new = design.cellW(i, new_d);
        const Coord cx = pl.inst_x[i] + wi_old / 2;
        const Coord cy = pl.inst_y[i] + design.cellH(i, old_d) / 2;
        const Coord target_x = std::clamp(cx - wi_new / 2, dst_ridx.start_x, dst_ridx.end_x - wi_new);
        const int32_t r0 = std::clamp(static_cast<int32_t>(std::llround(
                                          static_cast<double>(cy - dst_ridx.row_h / 2 - dst_ridx.start_y) / dst_ridx.row_h)),
                                      0, dst_ridx.R - 1);

        // 1. Check direct whitespace gap on dst die near (cx, cy)
        int32_t cand_r = -1, cand_pos = -1;
        Coord cand_x = 0;
        Coord best_dist = kInf;
        best_mig_shifts.clear();

        for (int32_t r = std::max(0, r0 - 2); r <= std::min(dst_ridx.R - 1, r0 + 2); ++r) {
            const auto& rc = dst_ridx.rows[r];
            const int32_t rsz = static_cast<int32_t>(rc.size());
            auto it = std::lower_bound(rc.begin(), rc.end(), target_x, [&](int32_t cid, Coord val) {
                return pl.inst_x[cid] < val;
            });
            const int32_t pos = static_cast<int32_t>(it - rc.begin());
            for (int32_t g = std::max(0, pos - 2); g <= std::min(rsz, pos + 2); ++g) {
                const Coord gl = (g == 0) ? dst_ridx.start_x : (pl.inst_x[rc[g - 1]] + design.cellW(rc[g - 1], new_d));
                const Coord gh = (g == rsz) ? dst_ridx.end_x : pl.inst_x[rc[g]];
                if (gh - gl >= wi_new) {
                    const Coord nx = std::clamp(target_x, gl, gh - wi_new);
                    const Coord ny = dst_ridx.start_y + r * dst_ridx.row_h;
                    const Coord dist = std::abs(nx - target_x) + std::abs(ny - pl.inst_y[i]);
                    if (dist < best_dist) {
                        best_dist = dist;
                        cand_r = r;
                        cand_pos = g;
                        cand_x = nx;
                    }
                }
            }
        }

        // 2. If no contiguous gap >= wi_new exists, try ripple-insertion on nearest row with slack
        if (cand_r < 0) {
            const int d_new = dieIdx(new_d);
            for (int32_t r = std::max(0, r0 - 1); r <= std::min(dst_ridx.R - 1, r0 + 1); ++r) {
                if (row_used[d_new][r] + wi_new > row_len[d_new]) continue;
                const auto& rc = dst_ridx.rows[r];
                auto it = std::lower_bound(rc.begin(), rc.end(), cx, [&](int32_t cid, Coord val) {
                    return pl.inst_x[cid] + design.cellW(cid, new_d) / 2 < val;
                });
                const int32_t pos = static_cast<int32_t>(it - rc.begin());
                Coord nx = 0;
                if (tryRippleInsert(design, pl, dst_ridx, r, pos, wi_new, target_x, 4, nx, mig_shifts)) {
                    const Coord ny = dst_ridx.start_y + r * dst_ridx.row_h;
                    const Coord dist = std::abs(nx - target_x) + std::abs(ny - pl.inst_y[i]);
                    if (dist < best_dist) {
                        best_dist = dist;
                        cand_r = r;
                        cand_pos = pos;
                        cand_x = nx;
                        best_mig_shifts = mig_shifts;
                    }
                }
            }
        }
        if (cand_r < 0) continue;

        ++stamp;
        aff_nets.clear();
        auto addNets = [&](int32_t cid) {
            for (int32_t k = design.inst_net_start[cid]; k < design.inst_net_start[cid + 1]; ++k) {
                const int32_t n = design.inst_nets[k];
                if (net_stamp[n] != stamp) {
                    net_stamp[n] = stamp;
                    aff_nets.push_back(n);
                }
            }
        };
        addNets(i);
        for (const auto& rs : best_mig_shifts) addNets(rs.cid);

        HPWL old_h = 0;
        for (int32_t n : aff_nets) old_h += computeNetHPWL(design, pl, n);

        const int32_t old_r = src_ridx.inst_row[i];
        const Coord ox = pl.inst_x[i], oy = pl.inst_y[i];
        pl.inst_die[i] = new_d;
        pl.inst_x[i] = cand_x;
        pl.inst_y[i] = dst_ridx.start_y + cand_r * dst_ridx.row_h;
        for (const auto& rs : best_mig_shifts) pl.inst_x[rs.cid] = rs.new_x;

        HPWL new_h = 0;
        if (evalCrossNets(new_h) && new_h < old_h) {
            row_used[dieIdx(old_d)][old_r] -= wi_old;
            row_used[dieIdx(new_d)][cand_r] += wi_new;
            src_ridx.removeCell(i);
            dst_ridx.insertCell(i, cand_r, cand_pos);
            applyTermChanges();
            top_area = next_top;
            bot_area = next_bot;
        } else {
            for (const auto& rs : best_mig_shifts) pl.inst_x[rs.cid] = rs.old_x;
            pl.inst_die[i] = old_d;
            pl.inst_x[i] = ox;
            pl.inst_y[i] = oy;
        }
    }

    // Part B: Cross-Die Pairwise Swap (Top cell u <-> Bottom cell v, with 4-Neighbor Ripple)
    auto& top_ridx = ridx[dieIdx(Die::Top)];
    auto& bot_ridx = ridx[dieIdx(Die::Bottom)];
    std::vector<RowShift> shifts_top, shifts_bot, best_shifts_cd;
    shifts_top.reserve(12);
    shifts_bot.reserve(12);
    best_shifts_cd.reserve(24);

    for (int32_t u : order) {
        if (pl.inst_die[u] != Die::Top) continue;
        const Area atu = design.cellArea(u, Die::Top);
        const Area abu = design.cellArea(u, Die::Bottom);
        const Coord wu_top = design.cellW(u, Die::Top);
        const Coord wu_bot = design.cellW(u, Die::Bottom);
        const int32_t ru = top_ridx.inst_row[u];
        const int32_t pu = top_ridx.inst_pos[u];
        Coord u_lo = 0, u_hi = 0;
        top_ridx.slotBounds(design, pl, u, u_lo, u_hi);

        const Coord cx = pl.inst_x[u] + wu_top / 2;
        const Coord cy = pl.inst_y[u] + design.cellH(u, Die::Top) / 2;
        const int32_t br0 = std::clamp(static_cast<int32_t>(std::llround(
                                           static_cast<double>(cy - bot_ridx.row_h / 2 - bot_ridx.start_y) / bot_ridx.row_h)),
                                       0, bot_ridx.R - 1);

        int32_t best_v = -1;
        HPWL best_gain = 0;
        Coord best_xu = 0, best_xv = 0;
        std::vector<TermChange> best_tchanges;
        best_shifts_cd.clear();

        for (int32_t r = std::max(0, br0 - 1); r <= std::min(bot_ridx.R - 1, br0 + 1); ++r) {
            const auto& rc = bot_ridx.rows[r];
            const int32_t rsz = static_cast<int32_t>(rc.size());
            auto it = std::lower_bound(rc.begin(), rc.end(), cx, [&](int32_t cid, Coord val) {
                return pl.inst_x[cid] < val;
            });
            const int32_t pos = static_cast<int32_t>(it - rc.begin());

            for (int32_t idx = std::max(0, pos - 2); idx < std::min(rsz, pos + 2); ++idx) {
                const int32_t v = rc[idx];
                const Area atv = design.cellArea(v, Die::Top);
                const Area abv = design.cellArea(v, Die::Bottom);
                if (top_area - atu + atv > max_top || bot_area - abv + abu > max_bot) continue;

                const Coord wv_top = design.cellW(v, Die::Top);
                const Coord wv_bot = design.cellW(v, Die::Bottom);
                if (row_used[1][ru] - wu_top + wv_top > row_len[1]) continue;
                if (row_used[0][r] - wv_bot + wu_bot > row_len[0]) continue;

                Coord v_lo = 0, v_hi = 0;
                bot_ridx.slotBounds(design, pl, v, v_lo, v_hi);

                Coord nx_v = 0, nx_u = 0;
                shifts_top.clear();
                shifts_bot.clear();
                if (wv_top <= u_hi - u_lo && wu_bot <= v_hi - v_lo) {
                    nx_v = std::clamp(pl.inst_x[u] + (wu_top - wv_top) / 2, u_lo, u_hi - wv_top);
                    nx_u = std::clamp(pl.inst_x[v] + (wv_bot - wu_bot) / 2, v_lo, v_hi - wu_bot);
                } else {
                    if (!tryRippleReplace(design, pl, top_ridx, ru, pu, wv_top,
                                          pl.inst_x[u] + (wu_top - wv_top) / 2, 4, nx_v, shifts_top)) continue;
                    if (!tryRippleReplace(design, pl, bot_ridx, r, idx, wu_bot,
                                          pl.inst_x[v] + (wv_bot - wu_bot) / 2, 4, nx_u, shifts_bot)) continue;
                }

                ++stamp;
                aff_nets.clear();
                auto addNets = [&](int32_t cid) {
                    for (int32_t k = design.inst_net_start[cid]; k < design.inst_net_start[cid + 1]; ++k) {
                        int32_t n = design.inst_nets[k];
                        if (net_stamp[n] != stamp) { net_stamp[n] = stamp; aff_nets.push_back(n); }
                    }
                };
                addNets(u);
                addNets(v);
                for (const auto& rs : shifts_top) addNets(rs.cid);
                for (const auto& rs : shifts_bot) addNets(rs.cid);

                HPWL old_h = 0;
                for (int32_t n : aff_nets) old_h += computeNetHPWL(design, pl, n);

                const Coord ou_x = pl.inst_x[u], ou_y = pl.inst_y[u];
                const Coord ov_x = pl.inst_x[v], ov_y = pl.inst_y[v];
                pl.inst_die[u] = Die::Bottom; pl.inst_x[u] = nx_u; pl.inst_y[u] = ov_y;
                pl.inst_die[v] = Die::Top;    pl.inst_x[v] = nx_v; pl.inst_y[v] = ou_y;
                for (const auto& rs : shifts_top) pl.inst_x[rs.cid] = rs.new_x;
                for (const auto& rs : shifts_bot) pl.inst_x[rs.cid] = rs.new_x;

                HPWL new_h = 0;
                if (evalCrossNets(new_h) && (old_h - new_h) > best_gain) {
                    best_gain = old_h - new_h;
                    best_v = v;
                    best_xu = nx_u;
                    best_xv = nx_v;
                    best_tchanges = tchanges;
                    best_shifts_cd.clear();
                    best_shifts_cd.insert(best_shifts_cd.end(), shifts_top.begin(), shifts_top.end());
                    best_shifts_cd.insert(best_shifts_cd.end(), shifts_bot.begin(), shifts_bot.end());
                }

                for (const auto& rs : shifts_top) pl.inst_x[rs.cid] = rs.old_x;
                for (const auto& rs : shifts_bot) pl.inst_x[rs.cid] = rs.old_x;
                pl.inst_die[u] = Die::Top;    pl.inst_x[u] = ou_x; pl.inst_y[u] = ou_y;
                pl.inst_die[v] = Die::Bottom; pl.inst_x[v] = ov_x; pl.inst_y[v] = ov_y;
            }
        }

        if (best_v >= 0) {
            const int32_t v = best_v;
            const Coord wv_top = design.cellW(v, Die::Top);
            const Coord wv_bot = design.cellW(v, Die::Bottom);
            const int32_t rv = bot_ridx.inst_row[v], pv = bot_ridx.inst_pos[v];
            const Coord ou_y = pl.inst_y[u], ov_y = pl.inst_y[v];

            for (const auto& rs : best_shifts_cd) pl.inst_x[rs.cid] = rs.new_x;
            pl.inst_die[u] = Die::Bottom; pl.inst_x[u] = best_xu; pl.inst_y[u] = ov_y;
            pl.inst_die[v] = Die::Top;    pl.inst_x[v] = best_xv; pl.inst_y[v] = ou_y;

            row_used[1][ru] += (wv_top - wu_top);
            row_used[0][rv] += (wu_bot - wv_bot);

            top_ridx.rows[ru][pu] = v;
            top_ridx.inst_row[v] = ru; top_ridx.inst_pos[v] = pu;
            top_ridx.inst_row[u] = -1; top_ridx.inst_pos[u] = -1;

            bot_ridx.rows[rv][pv] = u;
            bot_ridx.inst_row[u] = rv; bot_ridx.inst_pos[u] = pv;
            bot_ridx.inst_row[v] = -1; bot_ridx.inst_pos[v] = -1;

            top_area = top_area - atu + design.cellArea(v, Die::Top);
            bot_area = bot_area - design.cellArea(v, Die::Bottom) + abu;

            tchanges = std::move(best_tchanges);
            applyTermChanges();
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Component 1: Exact Single-Row Optimal Cell Positioning (L1 Isotonic PAV)
// ---------------------------------------------------------------------------
void optimizeSingleRowPositions(const Design& design, Die die, Placement& pl) {
    DieRowIndex ridx;
    ridx.build(design, pl, die);

    struct Block {
        int32_t first = 0;
        int32_t last  = 0;
        std::vector<Coord> pts;
        Coord u_opt = 0;
    };

    std::vector<int32_t> net_stamp(design.numNets(), 0);
    int32_t stamp = 0;
    std::vector<int32_t> row_nets;
    std::vector<Coord> old_x;
    std::vector<Coord> pref_w;
    std::vector<Block> stack;

    for (int32_t r = 0; r < ridx.R; ++r) {
        const auto& rc = ridx.rows[r];
        const int32_t k = static_cast<int32_t>(rc.size());
        if (k == 0) continue;

        pref_w.resize(k + 1);
        pref_w[0] = 0;
        for (int32_t i = 0; i < k; ++i) {
            pref_w[i + 1] = pref_w[i] + design.cellW(rc[i], die);
        }
        const Coord u_min = ridx.start_x;
        const Coord u_max = ridx.end_x - pref_w[k];
        if (u_max <= u_min) continue;

        // Collect all affected nets on this row for exact rollback guard
        ++stamp;
        row_nets.clear();
        old_x.resize(k);
        for (int32_t i = 0; i < k; ++i) {
            const int32_t cid = rc[i];
            old_x[i] = pl.inst_x[cid];
            for (int32_t idx = design.inst_net_start[cid]; idx < design.inst_net_start[cid + 1]; ++idx) {
                const int32_t n = design.inst_nets[idx];
                if (net_stamp[n] != stamp) {
                    net_stamp[n] = stamp;
                    row_nets.push_back(n);
                }
            }
        }

        HPWL before_hpwl = 0;
        for (int32_t n : row_nets) before_hpwl += evalNetOnDie(design, pl, die, n);

        // Pool-Adjacent-Violators (exact L1 isotonic regression in shifted coordinate u_i = x_i - pref_w[i])
        stack.clear();
        std::vector<ExtNetBox> boxes;
        for (int32_t i = 0; i < k; ++i) {
            const int32_t cid = rc[i];
            buildExtNetBoxes(design, pl, die, cid, boxes);

            Block blk;
            blk.first = i;
            blk.last  = i;
            blk.pts.reserve(boxes.size() * 2 + 2);
            for (const auto& eb : boxes) {
                blk.pts.push_back(eb.ext_lx - eb.pin_min_dx - pref_w[i]);
                blk.pts.push_back(eb.ext_ux - eb.pin_max_dx - pref_w[i]);
            }
            if (blk.pts.empty()) {
                blk.pts.push_back(pl.inst_x[cid] - pref_w[i]);
            }
            std::sort(blk.pts.begin(), blk.pts.end());
            blk.u_opt = std::clamp(blk.pts[blk.pts.size() / 2], u_min, u_max);
            stack.push_back(std::move(blk));

            while (stack.size() >= 2 && stack[stack.size() - 2].u_opt > stack.back().u_opt) {
                Block cur = std::move(stack.back());
                stack.pop_back();
                Block& prev = stack.back();
                prev.last = cur.last;
                // Merge two sorted vectors
                std::vector<Coord> merged;
                merged.reserve(prev.pts.size() + cur.pts.size());
                std::merge(prev.pts.begin(), prev.pts.end(),
                           cur.pts.begin(), cur.pts.end(),
                           std::back_inserter(merged));
                prev.pts.swap(merged);
                prev.u_opt = std::clamp(prev.pts[prev.pts.size() / 2], u_min, u_max);
            }
        }

        // Apply candidate row positions
        for (const auto& blk : stack) {
            for (int32_t i = blk.first; i <= blk.last; ++i) {
                pl.inst_x[rc[i]] = blk.u_opt + pref_w[i];
            }
        }

        // Verify strict monotone HPWL improvement (handles multi-cell same-row nets cleanly)
        HPWL after_hpwl = 0;
        for (int32_t n : row_nets) after_hpwl += evalNetOnDie(design, pl, die, n);
        if (after_hpwl > before_hpwl) {
            for (int32_t i = 0; i < k; ++i) pl.inst_x[rc[i]] = old_x[i];
        }
    }
}

void runDetailedPlacement(const Design& design,
                          Placement& pl,
                          const DetailedPlacerParams& params) {
    HPWL cur_hpwl = computeHPWL(design, pl);
    if (params.verbose) {
        std::printf("  [Detailed] start HPWL=%lld\n", static_cast<long long>(cur_hpwl));
    }

    std::mt19937 rng(20220905);
    DieRowIndex ridx[2];

    for (int outer = 0; outer < params.outer_iters; ++outer) {
        const HPWL outer_start = cur_hpwl;

        // 1. Exact single-row optimal positioning on both dies
        optimizeSingleRowPositions(design, Die::Top, pl);
        optimizeSingleRowPositions(design, Die::Bottom, pl);

        // 2. Optimal region moves & swaps on both dies
        ridx[0].build(design, pl, Die::Bottom);
        ridx[1].build(design, pl, Die::Top);
        for (int p = 0; p < params.optimal_region_passes; ++p) {
            runOptimalRegionPass(design, Die::Top, pl, ridx[1], rng);
            runOptimalRegionPass(design, Die::Bottom, pl, ridx[0], rng);
        }

        // 2B. Heterogeneous-width local row re-insertion with minimal ripple shift
        for (int p = 0; p < params.reinsert_passes; ++p) {
            runRowReinsertPass(design, Die::Top, pl, ridx[1], rng);
            runRowReinsertPass(design, Die::Bottom, pl, ridx[0], rng);
        }

        // Mid-pass terminal re-optimization to break cell-terminal anchor locks
        {
            TerminalPlacerParams tp_mid;
            tp_mid.swap_passes = 4;
            tp_mid.search_radius = 4;
            tp_mid.offgrid_passes = 2;
            tp_mid.verbose = false;
            placeTerminals(design, pl, tp_mid);
        }

        // 3. Local window permutation reordering (k=3, then k=4)
        for (int p = 0; p < params.window_passes; ++p) {
            runWindowReorderPass(design, Die::Top, pl, ridx[1], 3);
            runWindowReorderPass(design, Die::Bottom, pl, ridx[0], 3);
            runWindowReorderPass(design, Die::Top, pl, ridx[1], 4);
            runWindowReorderPass(design, Die::Bottom, pl, ridx[0], 4);
        }

        // 4. Independent Set Matching (exact Hungarian assignment)
        for (int p = 0; p < params.ism_passes; ++p) {
            runIndependentSetMatching(design, Die::Top, pl, ridx[1], rng);
            runIndependentSetMatching(design, Die::Bottom, pl, ridx[0], rng);
        }

        // 5. Exact single-row polish again
        optimizeSingleRowPositions(design, Die::Top, pl);
        optimizeSingleRowPositions(design, Die::Bottom, pl);

        // 6. True-3D Cross-Die cell migration & swaps
        ridx[0].build(design, pl, Die::Bottom);
        ridx[1].build(design, pl, Die::Top);
        for (int p = 0; p < params.cross_die_passes; ++p) {
            runCrossDieDetailedPass(design, pl, ridx, rng);
        }

        // 7. Re-optimize all hybrid bonding terminals globally
        TerminalPlacerParams tp;
        tp.swap_passes = 8;
        tp.search_radius = 6;
        tp.offgrid_passes = 4;
        tp.verbose = false;
        placeTerminals(design, pl, tp);

        cur_hpwl = computeHPWL(design, pl);
        const double gain_pct = 100.0 * static_cast<double>(outer_start - cur_hpwl) /
                                std::max<double>(1.0, static_cast<double>(outer_start));
        if (params.verbose) {
            std::printf("  [Detailed] outer=%d HPWL=%lld (delta=-%.2f%%)\n",
                        outer + 1, static_cast<long long>(cur_hpwl), gain_pct);
        }
        if (gain_pct < 0.015) break;
    }
}

}  // namespace placer3d
