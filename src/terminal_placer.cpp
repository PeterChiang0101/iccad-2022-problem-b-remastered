#include "placer3d/terminal_placer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace placer3d {

namespace {

inline HPWL dist1D(Coord v, Coord lo, Coord hi) noexcept {
    if (v < lo) return static_cast<HPWL>(lo - v);
    if (v > hi) return static_cast<HPWL>(v - hi);
    return 0;
}

struct TermNetInfo {
    int32_t net_id = -1;
    Coord t_lx = 0, t_ux = 0, t_ly = 0, t_uy = 0;
    Coord b_lx = 0, b_ux = 0, b_ly = 0, b_uy = 0;
    Coord opt_lx = 0, opt_ux = 0, opt_ly = 0, opt_uy = 0;

    HPWL cost(Coord tx, Coord ty) const noexcept {
        return dist1D(tx, t_lx, t_ux) + dist1D(tx, b_lx, b_ux) +
               dist1D(ty, t_ly, t_uy) + dist1D(ty, b_ly, b_uy);
    }

    HPWL minUnconstrainedCost() const noexcept {
        return std::max<HPWL>(0, std::max(t_lx, b_lx) - std::min(t_ux, b_ux)) +
               std::max<HPWL>(0, std::max(t_ly, b_ly) - std::min(t_uy, b_uy));
    }
};

inline uint64_t hashKey(int32_t gx, int32_t gy) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(gx)) << 32) |
           static_cast<uint32_t>(gy);
}

}  // namespace

void placeTerminals(const Design& design,
                    Placement& pl,
                    const TerminalPlacerParams& params) {
    const int32_t M = design.numNets();
    pl.updateCrossingFlags(design);

    const Coord tmin_x  = design.termMinX();
    const Coord tmax_x  = design.termMaxX();
    const Coord tmin_y  = design.termMinY();
    const Coord tmax_y  = design.termMaxY();
    const Coord pitch_x = design.termPitchX();
    const Coord pitch_y = design.termPitchY();

    const int32_t gx_cnt = design.termGridCols();
    const int32_t gy_cnt = design.termGridRows();
    const int32_t total_slots = gx_cnt * gy_cnt;

    // Center uniform grid inside [tmin, tmax]
    const Coord off_x = tmin_x + ((tmax_x - tmin_x) - (gx_cnt - 1) * pitch_x) / 2;
    const Coord off_y = tmin_y + ((tmax_y - tmin_y) - (gy_cnt - 1) * pitch_y) / 2;

    auto slotX = [&](int32_t gx) noexcept -> Coord { return off_x + gx * pitch_x; };
    auto slotY = [&](int32_t gy) noexcept -> Coord { return off_y + gy * pitch_y; };

    // Collect crossing net info
    std::vector<TermNetInfo> nets;
    nets.reserve(M / 2);
    constexpr Coord INF  = std::numeric_limits<Coord>::max();
    constexpr Coord NINF = std::numeric_limits<Coord>::min();

    for (int32_t n = 0; n < M; ++n) {
        if (!pl.net_has_term[n]) continue;
        TermNetInfo info;
        info.net_id = n;
        info.t_lx = info.t_ly = info.b_lx = info.b_ly = INF;
        info.t_ux = info.t_uy = info.b_ux = info.b_uy = NINF;
        for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
            const auto& np = design.net_pins[p];
            const Die d = pl.inst_die[np.inst_id];
            const auto off = design.pinOffset(np.inst_id, np.pin_id, d);
            const Coord px = pl.inst_x[np.inst_id] + off.dx;
            const Coord py = pl.inst_y[np.inst_id] + off.dy;
            if (d == Die::Top) {
                info.t_lx = std::min(info.t_lx, px); info.t_ux = std::max(info.t_ux, px);
                info.t_ly = std::min(info.t_ly, py); info.t_uy = std::max(info.t_uy, py);
            } else {
                info.b_lx = std::min(info.b_lx, px); info.b_ux = std::max(info.b_ux, px);
                info.b_ly = std::min(info.b_ly, py); info.b_uy = std::max(info.b_uy, py);
            }
        }
        info.opt_lx = std::min(std::max(info.t_lx, info.b_lx), std::min(info.t_ux, info.b_ux));
        info.opt_ux = std::max(std::max(info.t_lx, info.b_lx), std::min(info.t_ux, info.b_ux));
        info.opt_ly = std::min(std::max(info.t_ly, info.b_ly), std::min(info.t_uy, info.b_uy));
        info.opt_uy = std::max(std::max(info.t_ly, info.b_ly), std::min(info.t_uy, info.b_uy));
        nets.push_back(info);
    }

    const int32_t C = static_cast<int32_t>(nets.size());
    if (C == 0) return;
    if (C > total_slots) {
        throw std::runtime_error("More crossing nets (" + std::to_string(C) +
                                 ") than available terminal grid slots (" + std::to_string(total_slots) + ")");
    }

    // Phase 1: Priority greedy grid placement (smallest optimal-box area first)
    std::vector<int32_t> order(C);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const int64_t aa = static_cast<int64_t>(nets[a].opt_ux - nets[a].opt_lx + 1) *
                           static_cast<int64_t>(nets[a].opt_uy - nets[a].opt_ly + 1);
        const int64_t ab = static_cast<int64_t>(nets[b].opt_ux - nets[b].opt_lx + 1) *
                           static_cast<int64_t>(nets[b].opt_uy - nets[b].opt_ly + 1);
        if (aa != ab) return aa < ab;
        return a < b;
    });

    std::vector<int32_t> slot_occ(total_slots, -1);  // index into `nets`
    std::vector<int32_t> net_gx(C, 0), net_gy(C, 0);

    auto coordToGx = [&](Coord x) -> int32_t {
        return std::clamp(static_cast<int32_t>(std::llround(static_cast<double>(x - off_x) / pitch_x)),
                          0, gx_cnt - 1);
    };
    auto coordToGy = [&](Coord y) -> int32_t {
        return std::clamp(static_cast<int32_t>(std::llround(static_cast<double>(y - off_y) / pitch_y)),
                          0, gy_cnt - 1);
    };

    for (int32_t idx : order) {
        const auto& info = nets[idx];
        const int32_t gx0 = coordToGx(info.opt_lx);
        const int32_t gx1 = coordToGx(info.opt_ux);
        const int32_t gy0 = coordToGy(info.opt_ly);
        const int32_t gy1 = coordToGy(info.opt_uy);

        int32_t best_gx = -1, best_gy = -1;
        HPWL best_cost = std::numeric_limits<HPWL>::max();

        // First scan inside optimal grid rectangle
        for (int32_t gy = gy0; gy <= gy1; ++gy) {
            const int32_t row_off = gy * gx_cnt;
            for (int32_t gx = gx0; gx <= gx1; ++gx) {
                if (slot_occ[row_off + gx] != -1) continue;
                HPWL c = info.cost(slotX(gx), slotY(gy));
                if (c < best_cost) {
                    best_cost = c;
                    best_gx = gx;
                    best_gy = gy;
                    if (c == info.minUnconstrainedCost()) goto found_slot;
                }
            }
        }

        // Expand Chebyshev rings around [gx0..gx1] x [gy0..gy1]
        {
            const int32_t max_r = std::max(gx_cnt, gy_cnt);
            for (int32_t r = 1; r <= max_r; ++r) {
                const int32_t x_lo = std::max(0, gx0 - r);
                const int32_t x_hi = std::min(gx_cnt - 1, gx1 + r);
                const int32_t y_lo = std::max(0, gy0 - r);
                const int32_t y_hi = std::min(gy_cnt - 1, gy1 + r);

                auto trySlot = [&](int32_t gx, int32_t gy) {
                    if (slot_occ[gy * gx_cnt + gx] != -1) return;
                    HPWL c = info.cost(slotX(gx), slotY(gy));
                    if (c < best_cost) {
                        best_cost = c;
                        best_gx = gx;
                        best_gy = gy;
                    }
                };

                if (gy0 - r >= 0) {
                    for (int32_t gx = x_lo; gx <= x_hi; ++gx) trySlot(gx, gy0 - r);
                }
                if (gy1 + r < gy_cnt) {
                    for (int32_t gx = x_lo; gx <= x_hi; ++gx) trySlot(gx, gy1 + r);
                }
                if (gx0 - r >= 0) {
                    for (int32_t gy = y_lo; gy <= y_hi; ++gy) trySlot(gx0 - r, gy);
                }
                if (gx1 + r < gx_cnt) {
                    for (int32_t gy = y_lo; gy <= y_hi; ++gy) trySlot(gx1 + r, gy);
                }

                // Stop once we found a slot and further rings cannot beat best_cost
                if (best_gx >= 0) {
                    const HPWL min_ring_extra = 2 * static_cast<HPWL>(std::max(0, r - 1)) *
                                                static_cast<HPWL>(std::min(pitch_x, pitch_y));
                    if (info.minUnconstrainedCost() + min_ring_extra >= best_cost) break;
                }
            }
        }

    found_slot:
        slot_occ[best_gy * gx_cnt + best_gx] = idx;
        net_gx[idx] = best_gx;
        net_gy[idx] = best_gy;
    }

    auto totalGridExtraCost = [&]() -> HPWL {
        HPWL s = 0;
        for (int32_t i = 0; i < C; ++i) {
            s += nets[i].cost(slotX(net_gx[i]), slotY(net_gy[i])) - nets[i].minUnconstrainedCost();
        }
        return s;
    };

    const HPWL init_extra = totalGridExtraCost();

    // Phase 2: Local Swap, Move & 2-Step Augmenting-Path Refinement on Grid (with adaptive radius)
    const int32_t base_rad = params.search_radius;
    const HPWL high_detour_thresh = 2 * static_cast<HPWL>(std::max<Coord>(1, std::min(pitch_x, pitch_y)));
    for (int pass = 0; pass < params.swap_passes; ++pass) {
        int32_t improved = 0;
        for (int32_t i = 0; i < C; ++i) {
            const auto& info = nets[i];
            const int32_t gx_i = net_gx[i];
            const int32_t gy_i = net_gy[i];
            const Coord sx_i = slotX(gx_i);
            const Coord sy_i = slotY(gy_i);
            const HPWL cur_c = info.cost(sx_i, sy_i);
            const HPWL min_c = info.minUnconstrainedCost();
            if (cur_c <= min_c) continue;

            // Adaptive search radius for high-detour terminals
            const int32_t rad = (cur_c - min_c > high_detour_thresh)
                ? std::min(12, base_rad * 2)
                : base_rad;

            // Search window around optimal center
            const int32_t cx = coordToGx((info.opt_lx + info.opt_ux) / 2);
            const int32_t cy = coordToGy((info.opt_ly + info.opt_uy) / 2);
            const int32_t x0 = std::max(0, cx - rad);
            const int32_t x1 = std::min(gx_cnt - 1, cx + rad);
            const int32_t y0 = std::max(0, cy - rad);
            const int32_t y1 = std::min(gy_cnt - 1, cy + rad);

            HPWL best_gain = 0;
            int32_t best_gx = -1, best_gy = -1;
            int32_t best_chain_gx = -1, best_chain_gy = -1;

            for (int32_t gy = y0; gy <= y1; ++gy) {
                const Coord sy = slotY(gy);
                const int32_t row_off = gy * gx_cnt;
                for (int32_t gx = x0; gx <= x1; ++gx) {
                    if (gx == gx_i && gy == gy_i) continue;
                    const Coord sx = slotX(gx);
                    const int32_t j = slot_occ[row_off + gx];
                    const HPWL new_ci = info.cost(sx, sy);
                    if (j < 0) {
                        const HPWL gain = cur_c - new_ci;
                        if (gain > best_gain) {
                            best_gain = gain;
                            best_gx = gx;
                            best_gy = gy;
                            best_chain_gx = -1;
                        }
                    } else {
                        const HPWL old_cj = nets[j].cost(sx, sy);
                        const HPWL new_cj = nets[j].cost(sx_i, sy_i);
                        const HPWL gain = (cur_c + old_cj) - (new_ci + new_cj);
                        if (gain > best_gain) {
                            best_gain = gain;
                            best_gx = gx;
                            best_gy = gy;
                            best_chain_gx = -1;
                        } else if (cur_c - new_ci > best_gain) {
                            // 2-step augmenting-path chain: i -> slot(j), j -> nearby empty slot near j's optimal center
                            const auto& info_j = nets[j];
                            const int32_t jcx = coordToGx((info_j.opt_lx + info_j.opt_ux) / 2);
                            const int32_t jcy = coordToGy((info_j.opt_ly + info_j.opt_uy) / 2);
                            const int32_t jx0 = std::max(0, jcx - 3);
                            const int32_t jx1 = std::min(gx_cnt - 1, jcx + 3);
                            const int32_t jy0 = std::max(0, jcy - 3);
                            const int32_t jy1 = std::min(gy_cnt - 1, jcy + 3);
                            for (int32_t egy = jy0; egy <= jy1; ++egy) {
                                const int32_t erow = egy * gx_cnt;
                                for (int32_t egx = jx0; egx <= jx1; ++egx) {
                                    if (slot_occ[erow + egx] >= 0) continue;
                                    const HPWL chain_cj = info_j.cost(slotX(egx), slotY(egy));
                                    const HPWL chain_gain = (cur_c + old_cj) - (new_ci + chain_cj);
                                    if (chain_gain > best_gain) {
                                        best_gain = chain_gain;
                                        best_gx = gx;
                                        best_gy = gy;
                                        best_chain_gx = egx;
                                        best_chain_gy = egy;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (best_gain > 0) {
                const int32_t j = slot_occ[best_gy * gx_cnt + best_gx];
                if (best_chain_gx >= 0 && j >= 0) {
                    // Chain move: j -> empty(best_chain_gx, best_chain_gy), i -> (best_gx, best_gy), vacate i's old slot
                    slot_occ[gy_i * gx_cnt + gx_i] = -1;
                    slot_occ[best_chain_gy * gx_cnt + best_chain_gx] = j;
                    slot_occ[best_gy * gx_cnt + best_gx] = i;
                    net_gx[j] = best_chain_gx;
                    net_gy[j] = best_chain_gy;
                    net_gx[i] = best_gx;
                    net_gy[i] = best_gy;
                } else {
                    slot_occ[best_gy * gx_cnt + best_gx] = i;
                    slot_occ[gy_i * gx_cnt + gx_i] = j;
                    net_gx[i] = best_gx;
                    net_gy[i] = best_gy;
                    if (j >= 0) {
                        net_gx[j] = gx_i;
                        net_gy[j] = gy_i;
                    }
                }
                ++improved;
            }
        }
        if (improved == 0) break;
    }

    const HPWL grid_extra = totalGridExtraCost();

    // Commit grid positions to placement
    for (int32_t i = 0; i < C; ++i) {
        const int32_t n = nets[i].net_id;
        pl.term_x[n] = slotX(net_gx[i]);
        pl.term_y[n] = slotY(net_gy[i]);
    }

    // Phase 3: Off-Grid Continuous Integer Coordinate Descent (exact Chebyshev clearance)
    if (params.offgrid_passes > 0) {
        std::unordered_map<uint64_t, std::vector<int32_t>> buckets;
        buckets.reserve(static_cast<size_t>(C) * 2);

        auto bucketCoord = [&](Coord v, Coord origin, Coord pitch) -> int32_t {
            return (v - origin) / pitch;
        };

        std::vector<int32_t> bx_of(C), by_of(C);
        for (int32_t i = 0; i < C; ++i) {
            const int32_t n = nets[i].net_id;
            bx_of[i] = bucketCoord(pl.term_x[n], design.die_lx, pitch_x);
            by_of[i] = bucketCoord(pl.term_y[n], design.die_ly, pitch_y);
            buckets[hashKey(bx_of[i], by_of[i])].push_back(i);
        }

        auto moveBucket = [&](int32_t i, int32_t nbx, int32_t nby) {
            if (nbx == bx_of[i] && nby == by_of[i]) return;
            auto& old_vec = buckets[hashKey(bx_of[i], by_of[i])];
            for (size_t k = 0; k < old_vec.size(); ++k) {
                if (old_vec[k] == i) {
                    old_vec[k] = old_vec.back();
                    old_vec.pop_back();
                    break;
                }
            }
            bx_of[i] = nbx;
            by_of[i] = nby;
            buckets[hashKey(nbx, nby)].push_back(i);
        };

        for (int pass = 0; pass < params.offgrid_passes; ++pass) {
            int32_t moved = 0;
            for (int32_t i = 0; i < C; ++i) {
                const auto& info = nets[i];
                const int32_t n = info.net_id;
                Coord cur_x = pl.term_x[n];
                Coord cur_y = pl.term_y[n];
                if (info.cost(cur_x, cur_y) <= info.minUnconstrainedCost()) continue;

                // Try moving X toward [opt_lx, opt_ux] within exact free interval [lo_x, hi_x]
                Coord lo_x = tmin_x, hi_x = tmax_x;
                const int32_t bx = bx_of[i], by = by_of[i];
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    for (int32_t dx = -2; dx <= 2; ++dx) {
                        auto it = buckets.find(hashKey(bx + dx, by + dy));
                        if (it == buckets.end()) continue;
                        for (int32_t j : it->second) {
                            if (j == i) continue;
                            const int32_t nj = nets[j].net_id;
                            if (std::abs(cur_y - pl.term_y[nj]) < pitch_y) {
                                const Coord ox = pl.term_x[nj];
                                if (ox <= cur_x) lo_x = std::max(lo_x, ox + pitch_x);
                                if (ox >= cur_x) hi_x = std::min(hi_x, ox - pitch_x);
                            }
                        }
                    }
                }
                Coord best_x = cur_x;
                if (lo_x <= hi_x) {
                    if (cur_x < info.opt_lx) best_x = std::min(hi_x, info.opt_lx);
                    else if (cur_x > info.opt_ux) best_x = std::max(lo_x, info.opt_ux);
                    best_x = std::clamp(best_x, lo_x, hi_x);
                }
                if (best_x != cur_x && info.cost(best_x, cur_y) < info.cost(cur_x, cur_y)) {
                    pl.term_x[n] = best_x;
                    cur_x = best_x;
                    moveBucket(i, bucketCoord(cur_x, design.die_lx, pitch_x), by_of[i]);
                    ++moved;
                }

                // Try moving Y toward [opt_ly, opt_uy] within exact free interval [lo_y, hi_y]
                Coord lo_y = tmin_y, hi_y = tmax_y;
                const int32_t bx2 = bx_of[i], by2 = by_of[i];
                for (int32_t dy = -2; dy <= 2; ++dy) {
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        auto it = buckets.find(hashKey(bx2 + dx, by2 + dy));
                        if (it == buckets.end()) continue;
                        for (int32_t j : it->second) {
                            if (j == i) continue;
                            const int32_t nj = nets[j].net_id;
                            if (std::abs(cur_x - pl.term_x[nj]) < pitch_x) {
                                const Coord oy = pl.term_y[nj];
                                if (oy <= cur_y) lo_y = std::max(lo_y, oy + pitch_y);
                                if (oy >= cur_y) hi_y = std::min(hi_y, oy - pitch_y);
                            }
                        }
                    }
                }
                Coord best_y = cur_y;
                if (lo_y <= hi_y) {
                    if (cur_y < info.opt_ly) best_y = std::min(hi_y, info.opt_ly);
                    else if (cur_y > info.opt_uy) best_y = std::max(lo_y, info.opt_uy);
                    best_y = std::clamp(best_y, lo_y, hi_y);
                }
                if (best_y != cur_y && info.cost(cur_x, best_y) < info.cost(cur_x, cur_y)) {
                    pl.term_y[n] = best_y;
                    cur_y = best_y;
                    moveBucket(i, bx_of[i], bucketCoord(cur_y, design.die_ly, pitch_y));
                    ++moved;
                }
            }
            if (moved == 0) break;
        }
    }

    if (params.verbose) {
        HPWL final_extra = 0;
        for (int32_t i = 0; i < C; ++i) {
            const int32_t n = nets[i].net_id;
            final_extra += nets[i].cost(pl.term_x[n], pl.term_y[n]) - nets[i].minUnconstrainedCost();
        }
        std::printf("  [Terminal] placed=%d/%d detour: init=%lld -> swap=%lld -> offgrid=%lld\n",
                    C, total_slots,
                    static_cast<long long>(init_extra),
                    static_cast<long long>(grid_extra),
                    static_cast<long long>(final_extra));
    }
}

}  // namespace placer3d
