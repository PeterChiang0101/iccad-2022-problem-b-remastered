#pragma once

#include "placer3d/types.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <unordered_map>
#include <vector>

namespace placer3d {

struct LibCellSpec {
    Coord w = 0;
    Coord h = 0;
    std::vector<PinOffset> pins;  // Indexed by canonical pin_id (0..pin_count-1)
};

struct DieRows {
    Coord start_x      = 0;
    Coord start_y      = 0;
    Coord row_length   = 0;
    Coord row_height   = 0;
    int32_t repeat_cnt = 0;

    Coord endX() const noexcept { return start_x + row_length; }
    Coord endY() const noexcept { return start_y + row_height * repeat_cnt; }
};

struct NetPin {
    int32_t inst_id = -1;
    int32_t pin_id  = -1;
};

struct Design {
    // Die geometry (identical for Top and Bottom)
    Coord die_lx = 0;
    Coord die_ly = 0;
    Coord die_ux = 0;
    Coord die_uy = 0;

    // Utilization limits (percentage 0..100)
    int32_t max_util[2] = {0, 0};  // [0]=Bottom, [1]=Top
    DieRows rows[2];               // [0]=Bottom, [1]=Top
    std::string tech_name[2];      // [0]=Bottom, [1]=Top

    // Hybrid bonding terminal rules
    Coord term_size_x  = 0;
    Coord term_size_y  = 0;
    Coord term_spacing = 0;

    // Canonical library cells indexed by lib_id (0..num_lib_cells-1)
    std::vector<std::string> lib_cell_names;
    std::vector<LibCellSpec> lib_cells[2];  // [0]=Bottom tech, [1]=Top tech

    // Instances indexed by inst_id (0..num_insts-1)
    std::vector<std::string> inst_names;
    std::vector<int32_t> inst_lib_id;
    std::vector<Coord> inst_w[2];
    std::vector<Coord> inst_h[2];
    std::vector<Area> inst_area[2];

    // Nets indexed by net_id (0..num_nets-1)
    std::vector<std::string> net_names;
    // CSR storage for net -> pins
    std::vector<int32_t> net_pin_start;  // size = num_nets + 1
    std::vector<NetPin> net_pins;        // size = total_pins

    // CSR storage for inst -> incident nets (deduplicated per instance)
    std::vector<int32_t> inst_net_start;  // size = num_insts + 1
    std::vector<int32_t> inst_nets;
    // CSR storage for inst -> incident net pins (for exact pin offsets)
    std::vector<int32_t> inst_pin_start;  // size = num_insts + 1
    struct InstPinRef {
        int32_t net_id;
        int32_t pin_id;
    };
    std::vector<InstPinRef> inst_pins;

    // Fast lookup maps (populated during parsing)
    std::unordered_map<std::string, int32_t> inst_name_to_id;
    std::unordered_map<std::string, int32_t> net_name_to_id;

    // Convenience accessors
    int32_t numInsts() const noexcept { return static_cast<int32_t>(inst_lib_id.size()); }
    int32_t numNets() const noexcept { return static_cast<int32_t>(net_names.size()); }
    int32_t numPins() const noexcept { return static_cast<int32_t>(net_pins.size()); }
    int32_t numLibCells() const noexcept { return static_cast<int32_t>(lib_cell_names.size()); }

    Coord dieW() const noexcept { return die_ux - die_lx; }
    Coord dieH() const noexcept { return die_uy - die_ly; }
    Area dieArea() const noexcept { return static_cast<Area>(dieW()) * static_cast<Area>(dieH()); }

    // Exact integer maximum allowed total cell area on die d:
    // floor(max_util[d] * dieArea() / 100)
    Area maxArea(Die d) const noexcept {
        return (static_cast<Area>(max_util[dieIdx(d)]) * dieArea()) / 100;
    }

    Coord cellW(int32_t inst, Die d) const noexcept { return inst_w[dieIdx(d)][inst]; }
    Coord cellH(int32_t inst, Die d) const noexcept { return inst_h[dieIdx(d)][inst]; }
    Area cellArea(int32_t inst, Die d) const noexcept { return inst_area[dieIdx(d)][inst]; }

    PinOffset pinOffset(int32_t inst, int32_t pin_id, Die d) const noexcept {
        return lib_cells[dieIdx(d)][inst_lib_id[inst]].pins[pin_id];
    }

    int32_t netDegree(int32_t net_id) const noexcept {
        return net_pin_start[net_id + 1] - net_pin_start[net_id];
    }

    // Legal terminal center bounds
    Coord termMinX() const noexcept { return die_lx + term_spacing + term_size_x / 2; }
    Coord termMaxX() const noexcept { return die_ux - term_spacing - term_size_x / 2; }
    Coord termMinY() const noexcept { return die_ly + term_spacing + term_size_y / 2; }
    Coord termMaxY() const noexcept { return die_uy - term_spacing - term_size_y / 2; }
    Coord termPitchX() const noexcept { return term_size_x + term_spacing; }
    Coord termPitchY() const noexcept { return term_size_y + term_spacing; }

    int32_t termGridCols() const noexcept {
        Coord span = termMaxX() - termMinX();
        return span < 0 ? 0 : (span / termPitchX()) + 1;
    }
    int32_t termGridRows() const noexcept {
        Coord span = termMaxY() - termMinY();
        return span < 0 ? 0 : (span / termPitchY()) + 1;
    }
    int32_t maxGridTerminals() const noexcept {
        return termGridCols() * termGridRows();
    }

    bool isSameTech() const noexcept {
        return tech_name[0] == tech_name[1];
    }

    void buildConnectivity();
};

}  // namespace placer3d
