#pragma once

#include "placer3d/design.hpp"

#include <vector>

namespace placer3d {

struct Placement {
    std::vector<Die> inst_die;          // size = numInsts
    std::vector<Coord> inst_x;          // lower-left x, size = numInsts
    std::vector<Coord> inst_y;          // lower-left y, size = numInsts

    std::vector<uint8_t> net_has_term;  // 1 if crossing-die net, size = numNets
    std::vector<Coord> term_x;          // center x, size = numNets
    std::vector<Coord> term_y;          // center y, size = numNets

    void init(const Design& d) {
        inst_die.assign(d.numInsts(), Die::Bottom);
        inst_x.assign(d.numInsts(), 0);
        inst_y.assign(d.numInsts(), 0);
        net_has_term.assign(d.numNets(), 0);
        term_x.assign(d.numNets(), 0);
        term_y.assign(d.numNets(), 0);
    }

    // Recompute net_has_term flags from current inst_die assignments.
    int32_t updateCrossingFlags(const Design& d) {
        int32_t cnt = 0;
        const int32_t num_nets = d.numNets();
        for (int32_t n = 0; n < num_nets; ++n) {
            bool has_top = false, has_bot = false;
            for (int32_t p = d.net_pin_start[n]; p < d.net_pin_start[n + 1]; ++p) {
                if (inst_die[d.net_pins[p].inst_id] == Die::Top) has_top = true;
                else has_bot = true;
                if (has_top && has_bot) break;
            }
            uint8_t cross = (has_top && has_bot) ? 1 : 0;
            net_has_term[n] = cross;
            cnt += cross;
        }
        return cnt;
    }
};

}  // namespace placer3d
