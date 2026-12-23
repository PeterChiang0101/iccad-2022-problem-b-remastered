#pragma once

#include "placer3d/design.hpp"
#include "placer3d/global_placer.hpp"

#include <vector>

namespace placer3d {

struct PartitionParams {
    int fm_passes          = 12;
    int swap_passes        = 8;
    int bin_dim            = 16;      // Local spatial density grid for balanced tiering
    double local_den_w     = 0.0;     // Penalty weight on local die density imbalance (auto-calibrated if <= 0)
    double cut_penalty_w   = 0.0;     // Extra penalty per crossing net (auto-calibrated)
    uint32_t seed          = 42;
    bool verbose           = true;
};

// Discretize continuous z in [0, 1] into an exact utilization-feasible die assignment.
std::vector<Die> discretizePartition(const Design& design,
                                     const GlobalPlacementState& state,
                                     bool verbose = true);

// Refine die assignment using Geometry-Aware FM (1-cell flips + 2-cell local swaps)
// directly optimizing exact 2-die HPWL with optimal terminals + local balance + terminal capacity.
void refinePartitionGeometryAware(const Design& design,
                                  const GlobalPlacementState& state,
                                  std::vector<Die>& inst_die,
                                  const PartitionParams& params);

}  // namespace placer3d
