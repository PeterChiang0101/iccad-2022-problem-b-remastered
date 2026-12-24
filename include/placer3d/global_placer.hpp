#pragma once

#include "placer3d/design.hpp"
#include "placer3d/placement.hpp"

#include <cstdint>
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
    // Convergence telemetry (optional, for profiling/debugging)
    int iters_stage1 = 0;
    int iters_stage2 = 0;
    double final_ovf_stage1 = 0.0;
    double final_ovf_stage2 = 0.0;
};

struct GlobalPlacerParams {
    int max_iters_stage1    = 800;
    int max_iters_stage2    = 700;
    int polish_iters        = 45;    // Stationary ultra-sharp local polish iterations at end of Stage 2
    double core_density     = 0.0;   // <=0 uses full die with perimeter-ring fillers; >0 uses square CoreBox
    double target_density   = 1.00;
    double stage2_target_density = -1.0; // <= 0 uses target_density
    double stop_overflow    = 0.050;
    double gamma_scale      = 1.0;   // Multiplier on base_gamma
    double z_wl_weight      = 0.10;  // Relative weight of z-wirelength (cutsize regularization) in Stage 1
    double z_bin_weight     = 0.02;  // Late binarity push in Stage 1
    double f_bias           = 0.85;  // Target top-die fill bias within feasible window [0, 1]
    double init_den_ratio   = 4e-4;
    double stage2_warm_den  = 0.005; // Density/wl ratio for Stage 2
    double term_den_scale   = 0.35;  // Relative weight of terminal electrostatic field
    bool stage2_fresh_start = false; // If true, initialize Stage 2 from center
    bool pin_density_z_init = false; // If true, initialize Stage 1 z using pin-density prior
    bool late_sharpen_gamma = false; // If true, hold macro WA gamma until ovf < 0.15 before sharpening
    // Bistratal Wirelength + 3D eDensity (Liao et al., arXiv:2310.07424v2)
    bool use_bihpwl         = true;  // Adaptive planar gradient & bistratal WL objective
    bool use_fda            = true;  // Exact O(deg) Finite Difference Approximation depth gradients
    bool use_3d_fft         = true;  // True 3D eDensity via 3D DCT/IDCT/IDST Poisson solver
    int nz_bins             = 8;     // Power-of-2 z bins for 3D FFT
    double z_max_ratio      = 0.5;   // Z = z_max_ratio * sqrt(W * H), cell depth d = Z / 2
    double fda_weight       = 1.0;   // Multiplier on FDA depth gradient
    bool adaptive_schedule  = true;  // Adaptive WA gamma and density penalty controller
    bool dreamplace_opt     = false; // Hyperedge precond + backtracking Nesterov + gentle lambda/gamma
    bool true3d_free_z      = true;  // Remove hard projectZFeasible; use utilization fillers & center z init
    double den_pre_alpha    = 1.0;   // Density preconditioner multiplier (dreamplace_opt)
    double ref_dhpwl_scale  = 0.025; // Reference dHPWL scale for lambda update
    double gamma_z_ratio    = 0.25;  // Initial/base gamma_z scale relative to Z (true3d_free_z)
    double max_disp_cap     = 0.0;   // <=0 uses mode default
    int bin_dim_override    = 0;     // 0 = auto based on numInsts
    uint32_t seed           = 42;
    bool verbose            = true;
};

// Unique-instance pin bounds within a net (handles duplicate pins on the same instance).
struct UniqueNetInst {
    int32_t inst_id = -1;
    double min_dxt = 0.0, max_dxt = 0.0;
    double min_dyt = 0.0, max_dyt = 0.0;
    double min_dxb = 0.0, max_dxb = 0.0;
    double min_dyb = 0.0, max_dyb = 0.0;
};

// Exact O(deg) Bistratal HPWL (or plain HPWL if !use_bihpwl) and optional FDA depth gradients
// for a single net represented by its unique instances.
// Writes per-uinst FDA gradient into out_gz[0..uinsts.size()-1].
double computeNetBiHPWLAndFDA(const std::vector<UniqueNetInst>& uinsts,
                               const std::vector<double>& cx,
                               const std::vector<double>& cy,
                               const std::vector<uint8_t>& delta,
                               double z_max,
                               bool use_bihpwl,
                               bool use_fda,
                               double fda_weight,
                               std::vector<double>& out_gz);

CoreRegion computeCoreRegion(const Design& design,
                             Area req_bot_area,
                             Area req_top_area,
                             double core_density);

// Stage 1A: True-3D analytical global placement (continuous x, y, z)
// with Bistratal WL + Adaptive Planar Gradients + FDA depth gradients + 3D/Dual-2D eDensity.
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
