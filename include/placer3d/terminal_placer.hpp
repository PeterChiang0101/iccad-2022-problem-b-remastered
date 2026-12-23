#pragma once

#include "placer3d/design.hpp"
#include "placer3d/placement.hpp"

namespace placer3d {

struct TerminalPlacerParams {
    int swap_passes     = 8;
    int search_radius   = 6;
    int offgrid_passes  = 4;
    bool verbose        = true;
};

// Compute optimal legal hybrid bonding terminal locations for all crossing nets.
// Updates pl.net_has_term, pl.term_x, pl.term_y.
void placeTerminals(const Design& design,
                    Placement& pl,
                    const TerminalPlacerParams& params = {});

}  // namespace placer3d
