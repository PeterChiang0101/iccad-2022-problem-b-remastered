#include "placer3d/detailed_placer.hpp"
#include "placer3d/evaluator.hpp"
#include "placer3d/terminal_placer.hpp"
#include "detailed/common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace placer3d {

using namespace detailed_detail;

namespace {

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

}  // namespace

namespace detailed_detail {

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

    auto evalCrossNets = [&](HPWL& out_new_hpwl) -> bool {
        tchanges.clear();
        freed_nets.clear();
        extra_placed.clear();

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

    // Part A: Single-cell Cross-Die Migration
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

    // Part B: Cross-Die Pairwise Swap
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

        for (int32_t r = std::max(0, br0 - 2); r <= std::min(bot_ridx.R - 1, br0 + 2); ++r) {
            const auto& rc = bot_ridx.rows[r];
            const int32_t rsz = static_cast<int32_t>(rc.size());
            auto it = std::lower_bound(rc.begin(), rc.end(), cx, [&](int32_t cid, Coord val) {
                return pl.inst_x[cid] < val;
            });
            const int32_t pos = static_cast<int32_t>(it - rc.begin());

            for (int32_t idx = std::max(0, pos - 4); idx < std::min(rsz, pos + 4); ++idx) {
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

}  // namespace detailed_detail

void runDetailedPlacement(const Design& design,
                          Placement& pl,
                          const DetailedPlacerParams& params) {
    HPWL cur_hpwl = computeHPWL(design, pl);
    if (params.verbose) {
        std::printf("  [Detailed] start HPWL=%lld\n", static_cast<long long>(cur_hpwl));
    }

    std::mt19937 rng(20220905);
    DieRowIndex ridx[2];

    // Per-component relative gain tracking for selective move scheduling
    double prev_gain_opt  = 1.0;
    double prev_gain_re   = 1.0;
    double prev_gain_win  = 1.0;
    double prev_gain_ism  = 1.0;
    double prev_gain_cd   = 1.0;

    auto relGain = [](HPWL before, HPWL after) -> double {
        return static_cast<double>(before - after) / std::max<double>(1.0, static_cast<double>(before));
    };

    for (int outer = 0; outer < params.outer_iters; ++outer) {
        const HPWL outer_start = cur_hpwl;

        optimizeSingleRowPositions(design, Die::Top, pl);
        optimizeSingleRowPositions(design, Die::Bottom, pl);

        ridx[0].build(design, pl, Die::Bottom);
        ridx[1].build(design, pl, Die::Top);

        // Selective pass counts: taper unproductive passes after outer iteration 0
        const int opt_p = (params.selective_policy && outer >= 1 && prev_gain_opt < 0.00001)
            ? std::min(1, params.optimal_region_passes)
            : params.optimal_region_passes;
        const int re_p = (params.selective_policy && outer >= 1 && prev_gain_re < 0.00002)
            ? std::min(1, params.reinsert_passes)
            : params.reinsert_passes;
        const int win_p = (params.selective_policy && outer >= 1 && prev_gain_win < 0.00002)
            ? std::min(1, params.window_passes)
            : params.window_passes;
        const bool run_win4 = !(params.selective_policy && outer >= 2 && prev_gain_win < 0.000015);
        const int ism_p = (params.selective_policy && outer >= 2 && prev_gain_ism < 0.000015)
            ? 0
            : ((params.selective_policy && outer >= 1 && prev_gain_ism < 0.00002) ? std::min(1, params.ism_passes) : params.ism_passes);
        const int cd_p = (params.selective_policy && outer >= 1 && prev_gain_cd < 0.00001)
            ? std::min(1, params.cross_die_passes)
            : params.cross_die_passes;

        HPWL h0 = computeHPWL(design, pl);
        for (int p = 0; p < opt_p; ++p) {
            runOptimalRegionPass(design, Die::Top, pl, ridx[1], rng);
            runOptimalRegionPass(design, Die::Bottom, pl, ridx[0], rng);
        }
        HPWL h1 = computeHPWL(design, pl);
        prev_gain_opt = relGain(h0, h1);

        for (int p = 0; p < re_p; ++p) {
            runRowReinsertPass(design, Die::Top, pl, ridx[1], rng);
            runRowReinsertPass(design, Die::Bottom, pl, ridx[0], rng);
        }
        HPWL h2 = computeHPWL(design, pl);
        prev_gain_re = relGain(h1, h2);

        {
            TerminalPlacerParams tp_mid;
            tp_mid.swap_passes = 4;
            tp_mid.search_radius = 4;
            tp_mid.offgrid_passes = 2;
            tp_mid.verbose = false;
            placeTerminals(design, pl, tp_mid);
        }
        HPWL h3 = computeHPWL(design, pl);

        for (int p = 0; p < win_p; ++p) {
            runWindowReorderPass(design, Die::Top, pl, ridx[1], 3);
            runWindowReorderPass(design, Die::Bottom, pl, ridx[0], 3);
            if (run_win4) {
                runWindowReorderPass(design, Die::Top, pl, ridx[1], 4);
                runWindowReorderPass(design, Die::Bottom, pl, ridx[0], 4);
            }
        }
        HPWL h4 = computeHPWL(design, pl);
        prev_gain_win = relGain(h3, h4);

        for (int p = 0; p < ism_p; ++p) {
            runIndependentSetMatching(design, Die::Top, pl, ridx[1], rng);
            runIndependentSetMatching(design, Die::Bottom, pl, ridx[0], rng);
        }
        HPWL h5 = computeHPWL(design, pl);
        prev_gain_ism = relGain(h4, h5);

        optimizeSingleRowPositions(design, Die::Top, pl);
        optimizeSingleRowPositions(design, Die::Bottom, pl);

        ridx[0].build(design, pl, Die::Bottom);
        ridx[1].build(design, pl, Die::Top);
        HPWL h6 = computeHPWL(design, pl);
        for (int p = 0; p < cd_p; ++p) {
            runCrossDieDetailedPass(design, pl, ridx, rng);
        }
        HPWL h7 = computeHPWL(design, pl);
        prev_gain_cd = relGain(h6, h7);

        const HPWL pre_tp_hpwl = computeHPWL(design, pl);
        const auto saved_tx = pl.term_x;
        const auto saved_ty = pl.term_y;
        TerminalPlacerParams tp;
        tp.swap_passes = 8;
        tp.search_radius = 6;
        tp.offgrid_passes = 4;
        tp.verbose = false;
        placeTerminals(design, pl, tp);
        HPWL after_tp_hpwl = computeHPWL(design, pl);
        if (after_tp_hpwl > pre_tp_hpwl) {
            pl.term_x = saved_tx;
            pl.term_y = saved_ty;
            after_tp_hpwl = pre_tp_hpwl;
        }

        cur_hpwl = after_tp_hpwl;
        const double gain_pct = 100.0 * static_cast<double>(outer_start - cur_hpwl) /
                                std::max<double>(1.0, static_cast<double>(outer_start));
        if (params.verbose) {
            std::printf("  [Detailed] outer=%d HPWL=%lld (delta=-%.2f%%)\n",
                        outer + 1, static_cast<long long>(cur_hpwl), gain_pct);
        }
        if (gain_pct < 0.010) break;
    }
}

}  // namespace placer3d
