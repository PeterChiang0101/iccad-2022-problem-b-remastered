#pragma once

#include "placer3d/design.hpp"
#include "placer3d/placement.hpp"

#include <vector>

namespace placer3d {

struct GlobalPlacementState {
    // Continuous cell centers in design coordinates
    std::vector<double> x;
    std::vector<double> y;
    // Continuous soft tier in [0, 1]: 0 = Bottom, 1 = Top
    std::vector<double> z;
    // Continuous terminal centers (for crossing nets)
    std::vector<double> tx;
    std::vector<double> ty;
};

struct GlobalPlacerParams {
    int max_iters_stage1   = 600;
    int max_iters_stage2   = 650;
    double target_density  = 0.99;  // Pack real cells tightly, fillers absorb whitespace
    double stop_overflow   = 0.055;
    double gamma_exp       = 0.90;  // DREAMPlace WA gamma sharpness exponent (0.5=blurry, 1.0=sharp)
    double z_wl_weight     = 0.10;  // Relative weight of z-wirelength in Stage 1
    double z_bin_weight    = 0.02;  // Late binarity push in Stage 1
    double f_bias          = 0.85;  // Target top-die fill bias within feasible window [0, 1]
    double init_den_ratio  = 4e-4;
    double stage2_warm_den = 0.005; // Density/wl ratio for Stage 2
    double term_den_scale  = 0.30;  // Relative weight of terminal electrostatic field
    bool stage2_fresh_start = false; // If true, initialize Stage 2 from die center
    bool pin_density_z_init = false; // If true, initialize Stage 1 z using pin-density prior
    int bin_dim_override   = 0;     // 0 = auto based on numInsts
    uint32_t seed          = 42;
    bool verbose           = true;
};

// Stage 1A: True-3D analytical global placement (continuous x, y, z in [0,1])
// using dual-die 2D electrostatic density fields + smooth global area barrier.
GlobalPlacementState runStage1True3D(const Design& design,
                                     const GlobalPlacerParams& params);

// Stage 1B: Pure Shrunk-2D analytical global placement (1 single 2D electrostatic field
// with 3D-scaled effective cell footprints for ultra-clean global 2D topology).
GlobalPlacementState runStage1Shrunk2D(const Design& design,
                                       const GlobalPlacerParams& params);

// Stage 3: Coupled Bi-Die + Terminal analytical global placement with fixed die assignment.
// Warm-starts from continuous (x, y) in `state` and jointly optimizes Top cells, Bottom cells,
// and crossing-net virtual terminals under three 2D electrostatic fields.
void runStage2BiDie(const Design& design,
                    const std::vector<Die>& inst_die,
                    GlobalPlacementState& state,
                    const GlobalPlacerParams& params);

}  // namespace placer3d
