#include "placer3d/detailed_placer.hpp"
#include "detailed/common.hpp"

#include <algorithm>
#include <iterator>
#include <numeric>
#include <vector>

namespace placer3d {

using namespace detailed_detail;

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
                std::vector<Coord> merged;
                merged.reserve(prev.pts.size() + cur.pts.size());
                std::merge(prev.pts.begin(), prev.pts.end(),
                           cur.pts.begin(), cur.pts.end(),
                           std::back_inserter(merged));
                prev.pts.swap(merged);
                prev.u_opt = std::clamp(prev.pts[prev.pts.size() / 2], u_min, u_max);
            }
        }

        for (const auto& blk : stack) {
            for (int32_t i = blk.first; i <= blk.last; ++i) {
                pl.inst_x[rc[i]] = blk.u_opt + pref_w[i];
            }
        }

        HPWL after_hpwl = 0;
        for (int32_t n : row_nets) after_hpwl += evalNetOnDie(design, pl, die, n);
        if (after_hpwl > before_hpwl) {
            for (int32_t i = 0; i < k; ++i) pl.inst_x[rc[i]] = old_x[i];
        }
    }
}

namespace detailed_detail {

void runWindowReorderPass(const Design& design, Die die, Placement& pl,
                          DieRowIndex& ridx, int win_k) {
    std::vector<int32_t> net_stamp(design.numNets(), 0);
    int32_t stamp = 0;

    struct WinNet {
        int32_t net_id = -1;
        bool has_ext   = false;
        Coord ext_lx = kInf, ext_ux = kNInf;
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
            const Coord base_x = std::clamp(pl.inst_x[rc[start]], left_bound, right_bound - sum_w);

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

}  // namespace detailed_detail

}  // namespace placer3d
