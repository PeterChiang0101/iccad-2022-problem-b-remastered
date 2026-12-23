#pragma once

#include "placer3d/design.hpp"
#include "placer3d/global_placer.hpp"
#include "placer3d/placement.hpp"

namespace placer3d {

// Legalize all instances on both TopDie and BottomDie using capacity-aware multi-row Abacus
// with guaranteed overflow repair. Populates pl.inst_x and pl.inst_y (integer, row-aligned, non-overlapping).
void legalizePlacement(const Design& design,
                       const GlobalPlacementState& state,
                       Placement& pl,
                       bool verbose = true);

// Legalize a single die (useful after cross-die perturbation or refinement).
void legalizeSingleDie(const Design& design,
                       Die die,
                       const std::vector<double>& target_cx,
                       const std::vector<double>& target_cy,
                       Placement& pl,
                       bool verbose = false);

}  // namespace placer3d
