#pragma once

#include "placer3d/design.hpp"
#include "placer3d/placement.hpp"

namespace placer3d {

// Specialized high-accuracy solver for tiny benchmarks (e.g. N <= 32, like case1).
// Enumerates legal tier partitions (or samples high-quality ones) and runs
// parallel multi-start Simulated Annealing + exact terminal placement.
Placement solveSmallDesign(const Design& design, uint32_t seed = 42, bool verbose = true);

}  // namespace placer3d
