#pragma once

#include "placer3d/design.hpp"
#include "placer3d/placement.hpp"

#include <vector>

namespace placer3d {

struct CoreRegion {
    bool active = false;
    Coord lx = 0, ux = 0;
    Coord ly = 0, uy = 0;
    int32_t row_lo[2] = {0, 0};  // [0]=Bottom, [1]=Top
    int32_t row_hi[2] = {0, 0};  // exclusive [row_lo, row_hi)
};

struct GlobalPlacementState {
    // Continuous cell centers in design coordinates
    std::vector<double> x;
    std::vector<double> y;
    // Continuous soft tier in [0, 1]: 0 = Bottom, 1 = Top
    std::vector<double> z;
    // Continuous terminal centers (for crossing nets)
    std::vector<double> tx;
    std::vector<double> ty;
    // Active compact core region used during global placement
    CoreRegion core;
};

struct GlobalPlacerParams {
    int max_iters_stage1   = 800;
    int max_iters_stage2   = 700;
    int polish_iters       = 45;    // Stationary ultra-sharp local polish iterations at end of Stage 2
    double core_density    = 0.0;   // <=0 uses full die with perimeter-ring fillers (circle/oval core!); >0 uses square CoreBox
    double target_density  = 1.00;
    double stop_overflow   = 0.050;
    double gamma_scale     = 1.0;   // Multiplier on base_gamma (e.g. 0.5=ultra-sharp, 1.0=standard)
    double z_wl_weight     = 0.10;  // Relative weight of z-wirelength in Stage 1
    double z_bin_weight    = 0.02;  // Late binarity push in Stage 1
    double f_bias          = 0.85;  // Target top-die fill bias within feasible window [0, 1]
    double init_den_ratio  = 4e-4;
    double stage2_warm_den = 0.005; // Density/wl ratio for Stage 2
    double term_den_scale  = 0.35;  // Relative weight of terminal electrostatic field
    bool stage2_fresh_start = false; // If true, initialize Stage 2 from center
    bool pin_density_z_init = false; // If true, initialize Stage 1 z using pin-density prior
    bool late_sharpen_gamma = false; // If true, hold macro WA gamma until ovf < 0.15 before sharpening
    int bin_dim_override   = 0;     // 0 = auto based on numInsts
    uint32_t seed          = 42;
    bool verbose           = true;
};

CoreRegion computeCoreRegion(const Design& design,
                             Area req_bot_area,
                             Area req_top_area,
                             double core_density);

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
