#pragma once

#include "placer3d/design.hpp"
#include "placer3d/placement.hpp"

namespace placer3d {

struct DetailedPlacerParams {
    int outer_iters           = 8;
    int optimal_region_passes = 3;
    int reinsert_passes       = 2;
    int window_passes         = 2;
    int ism_passes            = 2;
    int cross_die_passes      = 3;
    int max_net_deg_ism       = 64;
    bool selective_policy     = true;
    bool verbose              = true;
};

// Stage 6: Iterative 3D Detailed Placement & Co-Optimization:
//  1. Single-Row Optimal Cell Positioning (exact O(n log n) clumping DP)
//  2. Optimal Region Moves & Swaps (whitespace move + equal/similar-width cell swap)
//  3. Local Window Permutation Reordering (exact k=3,4 adjacent cells)
//  4. Independent Set Matching (exact Hungarian/Jonker-Volgenant linear assignment)
//  5. True-3D Cross-Die Cell Migration & Cross-Die Swaps (utilization + terminal aware)
//  6. Re-optimization of hybrid bonding terminals after every outer pass
void runDetailedPlacement(const Design& design,
                          Placement& pl,
                          const DetailedPlacerParams& params = {});

// Exposed for unit testing: exact single-row optimal positioning on one die.
void optimizeSingleRowPositions(const Design& design, Die die, Placement& pl);

}  // namespace placer3d
