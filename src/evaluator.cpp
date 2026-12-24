#include "placer3d/evaluator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace placer3d {

namespace {

inline uint64_t packGridKey(int32_t gx, int32_t gy) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(gx)) << 32) |
           static_cast<uint32_t>(gy);
}

}  // namespace

HPWL computeNetHPWL(const Design& design, const Placement& pl, int32_t net_id) {
    constexpr Coord INF = std::numeric_limits<Coord>::max();
    constexpr Coord NINF = std::numeric_limits<Coord>::min();

    Coord t_minx = INF, t_maxx = NINF, t_miny = INF, t_maxy = NINF;
    Coord b_minx = INF, b_maxx = NINF, b_miny = INF, b_maxy = NINF;
    bool has_top = false, has_bot = false;

    for (int32_t p = design.net_pin_start[net_id]; p < design.net_pin_start[net_id + 1]; ++p) {
        const auto& np = design.net_pins[p];
        const Die d = pl.inst_die[np.inst_id];
        const PinOffset off = design.pinOffset(np.inst_id, np.pin_id, d);
        const Coord px = pl.inst_x[np.inst_id] + off.dx;
        const Coord py = pl.inst_y[np.inst_id] + off.dy;
        if (d == Die::Top) {
            has_top = true;
            if (px < t_minx) t_minx = px;
            if (px > t_maxx) t_maxx = px;
            if (py < t_miny) t_miny = py;
            if (py > t_maxy) t_maxy = py;
        } else {
            has_bot = true;
            if (px < b_minx) b_minx = px;
            if (px > b_maxx) b_maxx = px;
            if (py < b_miny) b_miny = py;
            if (py > b_maxy) b_maxy = py;
        }
    }

    if (has_top && has_bot) {
        const Coord tx = pl.term_x[net_id];
        const Coord ty = pl.term_y[net_id];
        if (tx < t_minx) t_minx = tx;
        if (tx > t_maxx) t_maxx = tx;
        if (ty < t_miny) t_miny = ty;
        if (ty > t_maxy) t_maxy = ty;

        if (tx < b_minx) b_minx = tx;
        if (tx > b_maxx) b_maxx = tx;
        if (ty < b_miny) b_miny = ty;
        if (ty > b_maxy) b_maxy = ty;
    }

    HPWL hpwl = 0;
    if (has_top) {
        hpwl += static_cast<HPWL>(t_maxx - t_minx) + static_cast<HPWL>(t_maxy - t_miny);
    }
    if (has_bot) {
        hpwl += static_cast<HPWL>(b_maxx - b_minx) + static_cast<HPWL>(b_maxy - b_miny);
    }
    return hpwl;
}

HPWL computeHPWL(const Design& design, const Placement& pl) {
    const int32_t num_nets = design.numNets();
    HPWL total = 0;
#pragma omp parallel for reduction(+ : total) schedule(static) if (num_nets > 2000)
    for (int32_t n = 0; n < num_nets; ++n) {
        total += computeNetHPWL(design, pl, n);
    }
    return total;
}

EvalResult evaluate(const Design& design, const Placement& pl) {
    EvalResult res;
    res.legal = true;

    const int32_t n_insts = design.numInsts();
    const int32_t n_nets  = design.numNets();

    if (static_cast<int32_t>(pl.inst_die.size()) != n_insts ||
        static_cast<int32_t>(pl.inst_x.size()) != n_insts ||
        static_cast<int32_t>(pl.inst_y.size()) != n_insts) {
        res.legal = false;
        res.error_msg = "Instance placement vector size mismatch";
        return res;
    }
    if (n_nets > 0 &&
        (static_cast<int32_t>(pl.net_has_term.size()) != n_nets ||
         static_cast<int32_t>(pl.term_x.size()) != n_nets ||
         static_cast<int32_t>(pl.term_y.size()) != n_nets)) {
        res.legal = false;
        res.error_msg = "Terminal placement vector size mismatch";
        return res;
    }

    // 1. Check utilization, die bounds, row alignment, and overlaps per die
    for (int d_idx = 0; d_idx < 2; ++d_idx) {
        const Die d = (d_idx == 1) ? Die::Top : Die::Bottom;
        const DieRows& rows = design.rows[d_idx];

        std::vector<std::vector<int32_t>> row_cells(rows.repeat_cnt);
        Area used_area = 0;
        int32_t cnt = 0;

        for (int32_t i = 0; i < n_insts; ++i) {
            if (pl.inst_die[i] != d) continue;
            ++cnt;
            const Coord x = pl.inst_x[i];
            const Coord y = pl.inst_y[i];
            const Coord w = design.cellW(i, d);
            const Coord h = design.cellH(i, d);
            used_area += design.cellArea(i, d);

            // Die & row horizontal bounds
            if (x < rows.start_x || x + w > rows.endX() ||
                x < design.die_lx || x + w > design.die_ux ||
                y < design.die_ly || y + h > design.die_uy) {
                res.legal = false;
                std::ostringstream oss;
                oss << "Instance " << design.inst_names[i] << " out of bounds on "
                    << (d == Die::Top ? "Top" : "Bottom") << " die at (" << x << "," << y << ")";
                res.error_msg = oss.str();
                return res;
            }

            // Row alignment
            if (y < rows.start_y || (y - rows.start_y) % rows.row_height != 0) {
                res.legal = false;
                std::ostringstream oss;
                oss << "Instance " << design.inst_names[i] << " not aligned to row on "
                    << (d == Die::Top ? "Top" : "Bottom") << " die at y=" << y;
                res.error_msg = oss.str();
                return res;
            }
            const int32_t r = (y - rows.start_y) / rows.row_height;
            if (r < 0 || r >= rows.repeat_cnt || h != rows.row_height) {
                res.legal = false;
                std::ostringstream oss;
                oss << "Instance " << design.inst_names[i] << " row index/height invalid on "
                    << (d == Die::Top ? "Top" : "Bottom") << " die (r=" << r << ")";
                res.error_msg = oss.str();
                return res;
            }
            row_cells[r].push_back(i);
        }

        if (d == Die::Top) {
            res.top_area = used_area;
            res.num_top  = cnt;
        } else {
            res.bot_area = used_area;
            res.num_bot  = cnt;
        }

        // Exact utilization check: used_area * 100 <= max_util * die_area
        if (used_area > design.maxArea(d)) {
            res.legal = false;
            std::ostringstream oss;
            oss << (d == Die::Top ? "Top" : "Bottom") << " die utilization exceeded: "
                << used_area << " > " << design.maxArea(d)
                << " (" << (100.0 * static_cast<double>(used_area) / static_cast<double>(design.dieArea()))
                << "% > " << design.max_util[d_idx] << "%)";
            res.error_msg = oss.str();
            return res;
        }

        // Overlap check per row
        for (int32_t r = 0; r < rows.repeat_cnt; ++r) {
            auto& cells = row_cells[r];
            if (cells.size() <= 1) continue;
            std::sort(cells.begin(), cells.end(), [&](int32_t a, int32_t b) {
                return pl.inst_x[a] < pl.inst_x[b];
            });
            for (size_t k = 0; k + 1 < cells.size(); ++k) {
                int32_t c1 = cells[k];
                int32_t c2 = cells[k + 1];
                if (pl.inst_x[c1] + design.cellW(c1, d) > pl.inst_x[c2]) {
                    res.legal = false;
                    std::ostringstream oss;
                    oss << "Overlap on " << (d == Die::Top ? "Top" : "Bottom") << " die row " << r
                        << ": " << design.inst_names[c1] << " [" << pl.inst_x[c1] << ","
                        << (pl.inst_x[c1] + design.cellW(c1, d)) << "] vs "
                        << design.inst_names[c2] << " [" << pl.inst_x[c2] << ","
                        << (pl.inst_x[c2] + design.cellW(c2, d)) << "]";
                    res.error_msg = oss.str();
                    return res;
                }
            }
        }
    }

    // 2. Check crossing nets, terminal boundary, terminal-to-terminal Chebyshev spacing, and HPWL
    const Coord tmin_x = design.termMinX();
    const Coord tmax_x = design.termMaxX();
    const Coord tmin_y = design.termMinY();
    const Coord tmax_y = design.termMaxY();
    const Coord pitch_x = design.termPitchX();
    const Coord pitch_y = design.termPitchY();

    std::unordered_map<uint64_t, std::vector<int32_t>> grid;
    grid.reserve(static_cast<size_t>(n_nets));

    constexpr Coord INF  = std::numeric_limits<Coord>::max();
    constexpr Coord NINF = std::numeric_limits<Coord>::min();

    for (int32_t n = 0; n < n_nets; ++n) {
        Coord t_minx = INF, t_maxx = NINF, t_miny = INF, t_maxy = NINF;
        Coord b_minx = INF, b_maxx = NINF, b_miny = INF, b_maxy = NINF;
        bool has_top = false, has_bot = false;

        for (int32_t p = design.net_pin_start[n]; p < design.net_pin_start[n + 1]; ++p) {
            const auto& np = design.net_pins[p];
            const Die d = pl.inst_die[np.inst_id];
            const PinOffset off = design.pinOffset(np.inst_id, np.pin_id, d);
            const Coord px = pl.inst_x[np.inst_id] + off.dx;
            const Coord py = pl.inst_y[np.inst_id] + off.dy;
            if (d == Die::Top) {
                has_top = true;
                t_minx = std::min(t_minx, px);
                t_maxx = std::max(t_maxx, px);
                t_miny = std::min(t_miny, py);
                t_maxy = std::max(t_maxy, py);
            } else {
                has_bot = true;
                b_minx = std::min(b_minx, px);
                b_maxx = std::max(b_maxx, px);
                b_miny = std::min(b_miny, py);
                b_maxy = std::max(b_maxy, py);
            }
        }

        const bool is_cross = (has_top && has_bot);
        const bool has_term = (pl.net_has_term[n] != 0);
        if (is_cross != has_term) {
            res.legal = false;
            std::ostringstream oss;
            oss << "Net " << design.net_names[n] << (is_cross ? " missing terminal" : " has spurious terminal");
            res.error_msg = oss.str();
            return res;
        }

        if (is_cross) {
            if (pitch_x <= 0 || pitch_y <= 0) {
                res.legal = false;
                res.error_msg = "Invalid non-positive terminal pitch for crossing net " + design.net_names[n];
                return res;
            }
            ++res.num_terms;
            const Coord tx = pl.term_x[n];
            const Coord ty = pl.term_y[n];

            if (tx < tmin_x || tx > tmax_x || ty < tmin_y || ty > tmax_y) {
                res.legal = false;
                std::ostringstream oss;
                oss << "Terminal for net " << design.net_names[n] << " at (" << tx << "," << ty
                    << ") violates boundary [" << tmin_x << "," << tmax_x << "] x ["
                    << tmin_y << "," << tmax_y << "]";
                res.error_msg = oss.str();
                return res;
            }

            // Spatial hash check against 3x3 neighboring bins
            const int32_t gx = (tx - design.die_lx) / pitch_x;
            const int32_t gy = (ty - design.die_ly) / pitch_y;
            for (int32_t dx = -1; dx <= 1; ++dx) {
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    auto it = grid.find(packGridKey(gx + dx, gy + dy));
                    if (it == grid.end()) continue;
                    for (int32_t other : it->second) {
                        const int64_t adx = std::abs(static_cast<int64_t>(tx) - pl.term_x[other]);
                        const int64_t ady = std::abs(static_cast<int64_t>(ty) - pl.term_y[other]);
                        if (adx < pitch_x && ady < pitch_y) {
                            res.legal = false;
                            std::ostringstream oss;
                            oss << "Terminal spacing violation between " << design.net_names[n]
                                << " (" << tx << "," << ty << ") and " << design.net_names[other]
                                << " (" << pl.term_x[other] << "," << pl.term_y[other] << ")";
                            res.error_msg = oss.str();
                            return res;
                        }
                    }
                }
            }
            grid[packGridKey(gx, gy)].push_back(n);

            t_minx = std::min(t_minx, tx);
            t_maxx = std::max(t_maxx, tx);
            t_miny = std::min(t_miny, ty);
            t_maxy = std::max(t_maxy, ty);

            b_minx = std::min(b_minx, tx);
            b_maxx = std::max(b_maxx, tx);
            b_miny = std::min(b_miny, ty);
            b_maxy = std::max(b_maxy, ty);
        }

        if (has_top) {
            res.top_hpwl += static_cast<HPWL>(t_maxx - t_minx) + static_cast<HPWL>(t_maxy - t_miny);
        }
        if (has_bot) {
            res.bot_hpwl += static_cast<HPWL>(b_maxx - b_minx) + static_cast<HPWL>(b_maxy - b_miny);
        }
    }

    res.total_hpwl = res.top_hpwl + res.bot_hpwl;
    return res;
}

}  // namespace placer3d
