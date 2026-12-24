#pragma once

#include "placer3d/design.hpp"
#include "placer3d/placement.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace placer3d::detailed_detail {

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

inline void buildExtNetBoxes(const Design& design, const Placement& pl, Die d, int32_t inst,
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
    std::vector<int32_t> inst_row;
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

    void slotBounds(const Design& design, const Placement& pl, int32_t i,
                    Coord& lo, Coord& hi) const {
        const int32_t r = inst_row[i];
        const int32_t p = inst_pos[i];
        const auto& rc = rows[r];
        lo = (p == 0) ? start_x : (pl.inst_x[rc[p - 1]] + design.cellW(rc[p - 1], die));
        hi = (p + 1 == static_cast<int32_t>(rc.size())) ? end_x : pl.inst_x[rc[p + 1]];
    }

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

    void insertCell(int32_t i, int32_t r, int32_t pos) {
        auto& rc = rows[r];
        rc.insert(rc.begin() + pos, i);
        inst_row[i] = r;
        for (int32_t k = pos; k < static_cast<int32_t>(rc.size()); ++k) {
            inst_pos[rc[k]] = k;
        }
    }
};

struct RowShift {
    int32_t cid;
    Coord old_x;
    Coord new_x;
};

inline bool tryRippleInsert(const Design& design, const Placement& pl, const DieRowIndex& ridx,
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

inline bool tryRippleReplace(const Design& design, const Placement& pl, const DieRowIndex& ridx,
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

void runOptimalRegionPass(const Design& design, Die die, Placement& pl,
                          DieRowIndex& ridx, std::mt19937& rng);

void runRowReinsertPass(const Design& design, Die die, Placement& pl,
                        DieRowIndex& ridx, std::mt19937& rng);

void runWindowReorderPass(const Design& design, Die die, Placement& pl,
                          DieRowIndex& ridx, int win_k);

void runIndependentSetMatching(const Design& design, Die die, Placement& pl,
                               DieRowIndex& ridx, std::mt19937& rng);

void runCrossDieDetailedPass(const Design& design, Placement& pl,
                             DieRowIndex ridx[2], std::mt19937& rng);

}  // namespace placer3d::detailed_detail
