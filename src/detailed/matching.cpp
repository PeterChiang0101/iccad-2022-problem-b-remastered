#include "detailed/common.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace placer3d::detailed_detail {

namespace {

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

}  // namespace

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

    constexpr int kMaxSetSize = 32;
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

                bool adjacent = false;
                for (size_t k = 0; k < iset.size(); ++k) {
                    if (slot_row[k] == r && std::abs(slot_pos[k] - ridx.inst_pos[c]) <= 1) {
                        adjacent = true;
                        break;
                    }
                }
                if (adjacent) continue;

                const Coord wc = design.cellW(c, die);
                Coord clo = 0, chi = 0;
                ridx.slotBounds(design, pl, c, clo, chi);
                const Coord avail_c = chi - clo;
                const Coord new_max_w = std::max(max_w, wc);
                const Coord new_min_avail = std::min(min_avail, avail_c);
                if (new_max_w > new_min_avail) continue;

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

        cell_boxes.resize(K);
        std::vector<std::vector<HPWL>> cost(K, std::vector<HPWL>(K, 0));
        std::vector<std::vector<Coord>> best_x(K, std::vector<Coord>(K, 0));
        HPWL orig_total = 0;

        for (int a = 0; a < K; ++a) {
            const int32_t cid = iset[a];
            const Coord wa = design.cellW(cid, die);
            buildExtNetBoxes(design, pl, die, cid, cell_boxes[a]);
            const auto& boxes = cell_boxes[a];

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

}  // namespace placer3d::detailed_detail
