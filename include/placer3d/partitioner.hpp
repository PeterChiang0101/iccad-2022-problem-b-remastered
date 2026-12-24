#pragma once

#include "placer3d/design.hpp"
#include "placer3d/global_placer.hpp"

#include <vector>

namespace placer3d {

struct PartitionParams {
    int fm_passes          = 12;
    int swap_passes        = 8;
    int burst_passes       = 2;       // Connected-frontier multi-cell FM burst passes with prefix rollback
    int burst_depth        = 16;      // Max steps per connected-frontier burst
    int max_burst_seeds    = 0;       // 0 = auto-scaled with N (max(4500, N/5))
    int bin_dim            = 0;       // 0 = auto (16/32/40); >0 = explicit grid dimension
    double local_den_w     = 0.0;     // Penalty weight on local die density imbalance (auto-calibrated if <= 0)
    double cut_penalty_w   = -1.0;    // Extra penalty per crossing net (< 0 = auto)
    uint32_t seed          = 42;
    bool verbose           = true;
};

// Discretize continuous z in [0, 1] into an exact utilization-feasible die assignment.
std::vector<Die> discretizePartition(const Design& design,
                                     const GlobalPlacementState& state,
                                     bool verbose = true);

// Pin-density-aware tier assignment: places highest pin-density (deg / area) cells
// onto the preferred (smaller-tech) die up to `top_fill_frac * maxArea(Top)` while
// strictly guaranteeing utilization feasibility on both dies.
std::vector<Die> pinDensityPartition(const Design& design,
                                     double top_fill_frac = 0.998,
                                     double deg_exponent  = 1.0,
                                     bool verbose = true);

// Spatially-balanced local-bin pin-density tier assignment on converged 2D coordinates.
// Balances Top/Bottom area within every local spatial bin while prioritizing
// high-pin-density/small cells for the preferred die and strictly guaranteeing global legality.
std::vector<Die> localBinPinDensityPartition(const Design& design,
                                             const GlobalPlacementState& state,
                                             int bin_dim = 12,
                                             double deg_exponent = 0.5,
                                             double top_fill_frac = 0.995,
                                             bool verbose = true);

// Refine die assignment using Geometry-Aware FM (1-cell flips + 2-cell local swaps + frontier bursts)
// directly optimizing exact 2-die HPWL with optimal terminals + local balance + terminal capacity.
// Returns relative 2-die HPWL reduction fraction (e.g. 0.01 = 1% reduction).
double refinePartitionGeometryAware(const Design& design,
                                    const GlobalPlacementState& state,
                                    std::vector<Die>& inst_die,
                                    const PartitionParams& params);

}  // namespace placer3d
