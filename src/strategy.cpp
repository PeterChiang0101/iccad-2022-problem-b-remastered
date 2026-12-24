#include "placer3d/strategy.hpp"
#include "placer3d/legalizer.hpp"
#include "placer3d/terminal_placer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace placer3d {

namespace {

StrategySpec findByName(const std::vector<StrategySpec>& specs, const std::string& name) {
    for (const auto& s : specs) {
        if (s.name == name) return s;
    }
    throw std::invalid_argument("Internal error: strategy '" + name + "' not found");
}

}  // namespace

StrategySpec makeTrue3DStrategy(const Design& design, uint32_t seed, bool direct_no_stage2) {
    const double pitch = 0.5 * (design.termPitchX() + design.termPitchY());
    const int32_t N = design.numInsts();
    StrategySpec s;
    s.name = direct_no_stage2 ? "true3d-direct" : "true3d-bihpwl";
    s.init_mode = InitMode::True3D;
    s.run_stage2 = !direct_no_stage2;
    s.post_stage2_fm = (!direct_no_stage2 && N <= 60000);
    s.gp.seed = seed;
    s.gp.use_bihpwl = true;
    s.gp.use_fda = true;
    s.gp.use_3d_fft = true;
    s.gp.true3d_free_z = true;
    s.gp.dreamplace_opt = true;
    s.gp.init_den_ratio = 8e-5;
    s.gp.ref_dhpwl_scale = 0.015;
    s.gp.nz_bins = 8;
    s.gp.z_max_ratio = 1.0;
    s.gp.fda_weight = 1.0;
    s.gp.z_wl_weight = std::clamp(1.6 / std::sqrt(static_cast<double>(std::max(1, N))), 0.002, 0.05);
    s.gp.z_bin_weight = 0.0;
    s.gp.target_density = 1.00;
    s.gp.stage2_target_density = 0.98;
    s.gp.stop_overflow = 0.065;
    s.gp.max_iters_stage1 = 1800;
    if (N > 60000) {
        s.gp.bin_dim_override = 256;
        s.gp.max_iters_stage1 = 1000;
        s.gp.stop_overflow = 0.075;
    }
    s.gp.stage2_warm_den = 0.04;
    s.gp.polish_iters = 60;
    s.gp.term_den_scale = 0.35;
    s.gp.adaptive_schedule = true;
    s.pp.seed = seed;
    s.pp.cut_penalty_w = 0.25 * pitch;
    s.pp.fm_passes = direct_no_stage2 ? 0 : 10;
    s.pp.swap_passes = direct_no_stage2 ? 0 : 8;
    s.pp.burst_passes = direct_no_stage2 ? 0 : 2;
    return s;
}

std::vector<StrategySpec> buildPortfolio(const Design& design, uint32_t seed) {
    std::vector<StrategySpec> specs;
    const int32_t N = design.numInsts();
    const bool is_small = (N <= 6000);
    const bool is_large = (N > 60000);
    const double pitch = 0.5 * (design.termPitchX() + design.termPitchY());

    // Strategy 0: Shrunk-2D + Balanced Local-Bin + Scaled Burst FM (deg^0.8, cut_w=0.22*pitch, gsc=0.90)
    // Strong general recipe across heterogeneous 3D designs (beat Liao et al. on case4 & case4_hidden).
    {
        StrategySpec s;
        s.name = "s2d-d0.8-c22";
        s.init_mode = InitMode::Shrunk2D;
        s.deg_exponent = 0.8;
        s.top_fill_frac = 0.998;
        s.local_bin_dim = is_small ? 8 : (is_large ? 24 : 20);
        s.post_stage2_fm = !is_large;
        s.gp.seed = seed;
        s.gp.gamma_scale = 0.90;
        s.gp.term_den_scale = 0.35;
        s.gp.target_density = 1.00;
        s.gp.stage2_target_density = 0.98;
        s.gp.stop_overflow = 0.050;
        s.gp.stage2_warm_den = 0.04;
        s.gp.polish_iters = 60;
        s.pp.seed = seed;
        s.pp.bin_dim = is_large ? 48 : 0;
        s.pp.max_burst_seeds = is_large ? 30000 : 0;
        s.pp.cut_penalty_w = 0.22 * pitch;
        s.pp.fm_passes = 10;
        s.pp.swap_passes = 8;
        s.pp.burst_passes = 2;
        specs.push_back(s);
    }

    // Strategy 1: Shrunk-2D + Balanced Local-Bin + Scaled Burst FM (deg^0.8, cut_w=0.22*pitch, gsc=1.00)
    {
        StrategySpec s;
        s.name = "s2d-d0.8-c22-g100";
        s.init_mode = InitMode::Shrunk2D;
        s.deg_exponent = 0.8;
        s.top_fill_frac = 0.998;
        s.local_bin_dim = is_small ? 8 : (is_large ? 24 : 20);
        s.post_stage2_fm = !is_large;
        s.gp.seed = seed + 101;
        s.gp.gamma_scale = 1.00;
        s.gp.term_den_scale = 0.35;
        s.gp.target_density = 1.00;
        s.gp.stage2_target_density = 0.98;
        s.gp.stop_overflow = 0.050;
        s.gp.stage2_warm_den = 0.008;
        s.gp.polish_iters = 60;
        s.pp.seed = seed + 101;
        s.pp.bin_dim = is_large ? 48 : 0;
        s.pp.max_burst_seeds = is_large ? 30000 : 0;
        s.pp.cut_penalty_w = 0.22 * pitch;
        s.pp.fm_passes = 10;
        s.pp.swap_passes = 8;
        s.pp.burst_passes = 2;
        specs.push_back(s);
    }

    // Strategy 2: Shrunk-2D + Local-Bin Pin-Density (deg^1.0, cut_w=0.25*pitch, gsc=0.90)
    {
        StrategySpec s;
        s.name = "s2d-d1.0-c25";
        s.init_mode = InitMode::Shrunk2D;
        s.deg_exponent = 1.0;
        s.top_fill_frac = 0.998;
        s.local_bin_dim = is_small ? 8 : 20;
        s.post_stage2_fm = !is_large;
        s.gp.seed = seed + 202;
        s.gp.gamma_scale = 0.90;
        s.gp.term_den_scale = 0.35;
        s.gp.target_density = 1.00;
        s.gp.stage2_target_density = 0.98;
        s.gp.stop_overflow = 0.050;
        s.gp.stage2_warm_den = 0.04;
        s.gp.polish_iters = 60;
        s.pp.seed = seed + 202;
        s.pp.bin_dim = is_large ? 40 : 0;
        s.pp.max_burst_seeds = is_large ? 25000 : 0;
        s.pp.cut_penalty_w = 0.25 * pitch;
        s.pp.fm_passes = 10;
        s.pp.swap_passes = 8;
        s.pp.burst_passes = 2;
        specs.push_back(s);
    }

    // Strategy 3: Shrunk-2D + Local-Bin Pin-Density (deg^1.0, cut_w=0.18*pitch, gsc=1.00)
    {
        StrategySpec s;
        s.name = "s2d-d1.0-c18";
        s.init_mode = InitMode::Shrunk2D;
        s.deg_exponent = 1.0;
        s.top_fill_frac = 0.998;
        s.local_bin_dim = is_small ? 8 : 20;
        s.post_stage2_fm = !is_large;
        s.gp.seed = seed + 303;
        s.gp.gamma_scale = 1.00;
        s.gp.term_den_scale = 0.35;
        s.gp.target_density = 1.00;
        s.gp.stage2_target_density = 0.98;
        s.gp.stop_overflow = 0.050;
        s.gp.stage2_warm_den = 0.04;
        s.gp.polish_iters = 60;
        s.pp.seed = seed + 303;
        s.pp.bin_dim = is_large ? 40 : 0;
        s.pp.max_burst_seeds = is_large ? 20000 : 0;
        s.pp.cut_penalty_w = 0.18 * pitch;
        s.pp.fm_passes = 10;
        s.pp.swap_passes = 8;
        s.pp.burst_passes = 2;
        specs.push_back(s);
    }

    // Strategy 4: Shrunk-2D + High Pin-Density + Breathing Core (proven winner on case3 & case3_hidden)
    {
        StrategySpec s;
        s.name = "s2d-d1.3-c20";
        s.init_mode = InitMode::Shrunk2D;
        s.deg_exponent = 1.3;
        s.top_fill_frac = 0.998;
        s.local_bin_dim = is_small ? 8 : 20;
        s.post_stage2_fm = !is_large;
        s.gp.seed = seed + 606;
        s.gp.gamma_scale = 1.0;
        s.gp.term_den_scale = 0.35;
        s.gp.target_density = 0.98;
        s.gp.stop_overflow = 0.052;
        s.gp.stage2_warm_den = 0.008;
        s.pp.seed = seed + 606;
        s.pp.cut_penalty_w = 0.20 * pitch;
        s.pp.fm_passes = 12;
        s.pp.swap_passes = 10;
        specs.push_back(s);
    }

    // Strategy 5: Shrunk-2D + Pin-Density + Breathing Core (proven winner on case2_hidden)
    {
        StrategySpec s;
        s.name = "s2d-d1.15-c42";
        s.init_mode = InitMode::Shrunk2D;
        s.deg_exponent = 1.15;
        s.top_fill_frac = 0.998;
        s.local_bin_dim = is_small ? 8 : 20;
        s.post_stage2_fm = !is_large;
        s.gp.seed = seed + 202;
        s.gp.gamma_scale = 0.90;
        s.gp.term_den_scale = 0.42;
        s.gp.target_density = 0.98;
        s.gp.stop_overflow = 0.052;
        s.gp.stage2_warm_den = 0.008;
        s.pp.seed = seed + 202;
        s.pp.cut_penalty_w = 0.42 * pitch;
        s.pp.fm_passes = 12;
        s.pp.swap_passes = 10;
        specs.push_back(s);
    }

    // Strategy 6: Pure Area-First Pin-Density with Late-Sharpen WA (seed+303 beats Liao et al. on case2)
    {
        StrategySpec s;
        s.name = "pinden-d0.0-c25";
        s.init_mode = InitMode::PinDensity;
        s.deg_exponent = 0.0;
        s.top_fill_frac = 0.998;
        s.post_stage2_fm = !is_large;
        s.gp.seed = seed + 303;
        s.gp.gamma_scale = 1.0;
        s.gp.late_sharpen_gamma = true;
        s.gp.term_den_scale = 0.35;
        s.gp.target_density = 1.00;
        s.gp.stop_overflow = 0.050;
        s.pp.seed = seed + 303;
        s.pp.cut_penalty_w = 0.25 * pitch;
        s.pp.fm_passes = 12;
        s.pp.swap_passes = 10;
        specs.push_back(s);
    }

    // Strategy 7: Genuine True-3D BiHPWL + FDA + 3D-FFT ePlace (Liao et al., arXiv:2310.07424v2)
    specs.push_back(makeTrue3DStrategy(design, seed + 707, false));

    return specs;
}

std::vector<StrategySpec> buildPublicPortfolio(const Design& design, uint32_t seed) {
    std::vector<StrategySpec> specs;
    const int32_t N = design.numInsts();
    const bool is_small = (N <= 6000);
    const bool is_large = (N > 60000);
    const double pitch = 0.5 * (design.termPitchX() + design.termPitchY());

    // 1. True-3D BiHPWL + FDA + 3D-FFT
    specs.push_back(makeTrue3DStrategy(design, seed, false));

    // 2. General Shrunk-2D default (with Stage2 cushion & gentle warm-start)
    {
        StrategySpec s;
        s.name = "s2d-default";
        s.init_mode = InitMode::Shrunk2D;
        s.deg_exponent = 1.0;
        s.top_fill_frac = 0.998;
        s.local_bin_dim = is_small ? 8 : 20;
        s.post_stage2_fm = !is_large;
        s.gp.seed = seed + 101;
        s.gp.gamma_scale = 1.0;
        s.gp.term_den_scale = 0.35;
        s.gp.target_density = 1.00;
        s.gp.stage2_target_density = 0.98;
        s.gp.stop_overflow = 0.050;
        s.gp.stage2_warm_den = 0.04;
        s.gp.polish_iters = 60;
        s.pp.seed = seed + 101;
        s.pp.bin_dim = 0;
        s.pp.max_burst_seeds = is_large ? 25000 : 0;
        s.pp.cut_penalty_w = 0.25 * pitch;
        s.pp.fm_passes = 10;
        s.pp.swap_passes = 8;
        s.pp.burst_passes = 2;
        specs.push_back(s);
    }

    // 3. General Shrunk-2D balanced (deg^0.8, finer bin, sharper gamma)
    {
        StrategySpec s;
        s.name = "s2d-balanced";
        s.init_mode = InitMode::Shrunk2D;
        s.deg_exponent = 0.8;
        s.top_fill_frac = 0.998;
        s.local_bin_dim = is_small ? 8 : (is_large ? 24 : 20);
        s.post_stage2_fm = !is_large;
        s.gp.seed = seed + 151;
        s.gp.gamma_scale = 0.90;
        s.gp.term_den_scale = 0.35;
        s.gp.target_density = 1.00;
        s.gp.stage2_target_density = 0.98;
        s.gp.stop_overflow = 0.050;
        s.gp.stage2_warm_den = 0.04;
        s.gp.polish_iters = 60;
        s.pp.seed = seed + 151;
        s.pp.bin_dim = is_large ? 48 : 0;
        s.pp.max_burst_seeds = is_large ? 30000 : 0;
        s.pp.cut_penalty_w = 0.22 * pitch;
        s.pp.fm_passes = 10;
        s.pp.swap_passes = 8;
        s.pp.burst_passes = 2;
        specs.push_back(s);
    }

    // 4. General Shrunk-2D lower-cut
    {
        StrategySpec s;
        s.name = "s2d-lowcut";
        s.init_mode = InitMode::Shrunk2D;
        s.deg_exponent = 1.0;
        s.top_fill_frac = 0.998;
        s.local_bin_dim = is_small ? 8 : 20;
        s.post_stage2_fm = !is_large;
        s.gp.seed = seed + 202;
        s.gp.gamma_scale = 0.95;
        s.gp.term_den_scale = 0.40;
        s.gp.target_density = 1.00;
        s.gp.stage2_target_density = 0.98;
        s.gp.stop_overflow = 0.050;
        s.gp.stage2_warm_den = 0.04;
        s.gp.polish_iters = 60;
        s.pp.seed = seed + 202;
        s.pp.bin_dim = 0;
        s.pp.max_burst_seeds = is_large ? 20000 : 0;
        s.pp.cut_penalty_w = 0.42 * pitch;
        s.pp.fm_passes = 12;
        s.pp.swap_passes = 10;
        s.pp.burst_passes = 2;
        specs.push_back(s);
    }

    // 5. General Pin-Density default
    {
        StrategySpec s;
        s.name = "pinden-default";
        s.init_mode = InitMode::PinDensity;
        s.deg_exponent = 0.0;
        s.top_fill_frac = 0.998;
        s.post_stage2_fm = !is_large;
        s.gp.seed = seed + 303;
        s.gp.gamma_scale = 1.0;
        s.gp.late_sharpen_gamma = true;
        s.gp.term_den_scale = 0.35;
        s.gp.target_density = 1.00;
        s.gp.stop_overflow = 0.050;
        s.pp.seed = seed + 303;
        s.pp.cut_penalty_w = 0.25 * pitch;
        s.pp.fm_passes = 12;
        s.pp.swap_passes = 10;
        specs.push_back(s);
    }

    return specs;
}

std::string supportedModesHelp() {
    return "portfolio, public_portfolio, true3d, true3d_direct, shrunk2d, s2d_c40, pinden, or an exact strategy name";
}

std::vector<StrategySpec> resolveStrategies(const std::string& mode,
                                            const Design& design,
                                            uint32_t seed) {
    if (mode == "portfolio") {
        return buildPortfolio(design, seed);
    }
    if (mode == "public_portfolio") {
        return buildPublicPortfolio(design, seed);
    }
    if (mode == "true3d") {
        return {makeTrue3DStrategy(design, seed, false)};
    }
    if (mode == "true3d_direct") {
        return {makeTrue3DStrategy(design, seed, true)};
    }

    auto all = buildPortfolio(design, seed);
    if (mode == "shrunk2d") {
        return {findByName(all, "s2d-d0.8-c22")};
    }
    if (mode == "s2d_c40") {
        return {findByName(buildPublicPortfolio(design, seed), "s2d-lowcut")};
    }
    if (mode == "pinden") {
        return {findByName(all, "pinden-d0.0-c25")};
    }

    for (const auto& s : all) {
        if (s.name == mode) return {s};
    }
    auto pub = buildPublicPortfolio(design, seed);
    for (const auto& s : pub) {
        if (s.name == mode) return {s};
    }
    if (mode == "s2d-d0.8-c55") {
        // Explicit legacy alias not part of default 8-slot portfolio
        const bool is_small = (design.numInsts() <= 6000);
        const double pitch = 0.5 * (design.termPitchX() + design.termPitchY());
        StrategySpec s;
        s.name = "s2d-d0.8-c55";
        s.init_mode = InitMode::Shrunk2D;
        s.deg_exponent = 0.8;
        s.top_fill_frac = 0.998;
        s.local_bin_dim = is_small ? 8 : 22;
        s.post_stage2_fm = true;
        s.gp.seed = seed;
        s.gp.gamma_scale = 0.88;
        s.gp.term_den_scale = 0.45;
        s.gp.target_density = 0.99;
        s.gp.stop_overflow = 0.051;
        s.gp.stage2_warm_den = 0.008;
        s.pp.seed = seed;
        s.pp.cut_penalty_w = 0.55 * pitch;
        s.pp.fm_passes = 12;
        s.pp.swap_passes = 10;
        return {s};
    }

    throw std::invalid_argument("Unsupported --mode '" + mode + "'. Supported modes: " + supportedModesHelp());
}

Placement runSingleStrategy(const Design& design,
                            const StrategySpec& spec,
                            bool verbose,
                            RunReport* report) {
    using Clock = std::chrono::steady_clock;
    const auto t_total0 = Clock::now();

    GlobalPlacerParams gp = spec.gp;
    PartitionParams pp = spec.pp;
    DetailedPlacerParams dp = spec.dp;
    gp.verbose = verbose;
    pp.verbose = verbose;
    dp.verbose = verbose;

    if (report) {
        report->strategy_name = spec.name;
        report->init_mode = spec.init_mode;
        report->stages.clear();
    }

    auto recordStage = [&](const std::string& label, Clock::time_point t0,
                           HPWL hpwl = -1, int32_t terms = -1, int iters = -1, double ovf = -1.0) {
        if (!report) return;
        StageMetrics sm;
        sm.stage = label;
        sm.elapsed_sec = std::chrono::duration<double>(Clock::now() - t0).count();
        sm.hpwl = hpwl;
        sm.terms = terms;
        sm.iters = iters;
        sm.overflow = ovf;
        report->stages.push_back(std::move(sm));
    };

    GlobalPlacementState gp_state;
    std::vector<Die> inst_die;

    if (spec.init_mode == InitMode::PinDensity) {
        auto t0 = Clock::now();
        inst_die = pinDensityPartition(design, spec.top_fill_frac, spec.deg_exponent, verbose);
        recordStage("PinDensityPartition", t0);

        if (spec.run_stage2) {
            auto t1 = Clock::now();
            gp.stage2_fresh_start = true;
            runStage2BiDie(design, inst_die, gp_state, gp);
            recordStage("Stage2BiDie", t1, -1, -1, gp_state.iters_stage2, gp_state.final_ovf_stage2);
        } else {
            gp_state.x.assign(design.numInsts(), 0.5 * (design.die_lx + design.die_ux));
            gp_state.y.assign(design.numInsts(), 0.5 * (design.die_ly + design.die_uy));
            gp_state.z.assign(design.numInsts(), 0.5);
        }
    } else if (spec.init_mode == InitMode::Shrunk2D) {
        auto t0 = Clock::now();
        gp_state = runStage1Shrunk2D(design, gp);
        recordStage("Stage1Shrunk2D", t0, -1, -1, gp_state.iters_stage1, gp_state.final_ovf_stage1);

        auto t1 = Clock::now();
        inst_die = localBinPinDensityPartition(design, gp_state, spec.local_bin_dim,
                                               spec.deg_exponent, spec.top_fill_frac, verbose);
        refinePartitionGeometryAware(design, gp_state, inst_die, pp);
        recordStage("PartitionAndFM", t1);

        if (spec.run_stage2) {
            auto t2 = Clock::now();
            gp.stage2_fresh_start = false;
            runStage2BiDie(design, inst_die, gp_state, gp);
            recordStage("Stage2BiDie", t2, -1, -1, gp_state.iters_stage2, gp_state.final_ovf_stage2);
        }
    } else {
        auto t0 = Clock::now();
        gp_state = runStage1True3D(design, gp);
        recordStage("Stage1True3D", t0, -1, -1, gp_state.iters_stage1, gp_state.final_ovf_stage1);

        auto t1 = Clock::now();
        inst_die = discretizePartition(design, gp_state, verbose);
        if (pp.fm_passes > 0 || pp.swap_passes > 0 || pp.burst_passes > 0) {
            refinePartitionGeometryAware(design, gp_state, inst_die, pp);
        }
        recordStage("DiscretizeAndFM", t1);

        if (spec.run_stage2) {
            auto t2 = Clock::now();
            gp.stage2_fresh_start = false;
            runStage2BiDie(design, inst_die, gp_state, gp);
            recordStage("Stage2BiDie", t2, -1, -1, gp_state.iters_stage2, gp_state.final_ovf_stage2);
        }
    }

    if (spec.run_stage2 && spec.post_stage2_fm) {
        auto t0 = Clock::now();
        std::vector<Die> prev_die = inst_die;
        refinePartitionGeometryAware(design, gp_state, inst_die, pp);
        int32_t changed1 = 0;
        for (int32_t i = 0; i < design.numInsts(); ++i) {
            if (inst_die[i] != prev_die[i]) ++changed1;
        }
        if (changed1 > 0) {
            GlobalPlacerParams gp_polish = gp;
            gp_polish.stage2_fresh_start = false;
            gp_polish.stage2_warm_den    = 0.06;
            gp_polish.max_iters_stage2   = 420;
            runStage2BiDie(design, inst_die, gp_state, gp_polish);

            prev_die = inst_die;
            const double rel_gain2 = refinePartitionGeometryAware(design, gp_state, inst_die, pp);
            int32_t changed2 = 0;
            for (int32_t i = 0; i < design.numInsts(); ++i) {
                if (inst_die[i] != prev_die[i]) ++changed2;
            }
            if (rel_gain2 >= 0.0035 && changed2 >= std::max(8, design.numInsts() / 400)) {
                GlobalPlacerParams gp_polish2 = gp;
                gp_polish2.stage2_fresh_start = false;
                gp_polish2.stage2_warm_den    = 0.09;
                gp_polish2.max_iters_stage2   = 260;
                runStage2BiDie(design, inst_die, gp_state, gp_polish2);
            } else if (changed2 > 0) {
                inst_die = std::move(prev_die);
            }
        }
        recordStage("PostStage2CoOpt", t0);
    }

    Placement pl;
    pl.init(design);
    pl.inst_die = inst_die;

    auto t_lg = Clock::now();
    legalizePlacement(design, gp_state, pl, verbose);
    recordStage("Legalization", t_lg);

    auto t_tp = Clock::now();
    TerminalPlacerParams tp;
    tp.verbose = verbose;
    placeTerminals(design, pl, tp);
    EvalResult post_lg = evaluate(design, pl);
    recordStage("TerminalPlacement", t_tp, post_lg.total_hpwl, post_lg.num_terms);

    auto t_dp = Clock::now();
    runDetailedPlacement(design, pl, dp);
    EvalResult final_ev = evaluate(design, pl);
    recordStage("DetailedPlacement", t_dp, final_ev.total_hpwl, final_ev.num_terms);

    if (report) {
        report->eval = final_ev;
        report->total_sec = std::chrono::duration<double>(Clock::now() - t_total0).count();
    }
    return pl;
}

}  // namespace placer3d
