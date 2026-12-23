#include "placer3d/detailed_placer.hpp"
#include "placer3d/evaluator.hpp"
#include "placer3d/global_placer.hpp"
#include "placer3d/legalizer.hpp"
#include "placer3d/parser.hpp"
#include "placer3d/partitioner.hpp"
#include "placer3d/small_solver.hpp"
#include "placer3d/terminal_placer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <omp.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace placer3d;

namespace {

struct StrategySpec {
    std::string name;
    bool use_pin_density_part = false;
    double deg_exponent       = 1.0;
    double top_fill_frac      = 0.998;
    bool post_stage2_fm       = false;
    GlobalPlacerParams gp;
    PartitionParams pp;
    DetailedPlacerParams dp;
};

Placement runSingleStrategy(const Design& design, const StrategySpec& spec, bool verbose) {
    GlobalPlacerParams gp = spec.gp;
    PartitionParams pp = spec.pp;
    DetailedPlacerParams dp = spec.dp;
    gp.verbose = verbose;
    pp.verbose = verbose;
    dp.verbose = verbose;

    GlobalPlacementState gp_state;
    std::vector<Die> inst_die;

    if (spec.use_pin_density_part) {
        // Pin-Density Tiering + Coupled Bi-Die Global Placement from center
        inst_die = pinDensityPartition(design, spec.top_fill_frac, spec.deg_exponent, verbose);
        gp.stage2_fresh_start = true;
        runStage2BiDie(design, inst_die, gp_state, gp);

        if (spec.post_stage2_fm) {
            // Refine partition on converged Stage 2 geometry, then run a quick warm Bi-Die polish
            refinePartitionGeometryAware(design, gp_state, inst_die, pp);
            GlobalPlacerParams gp_polish = gp;
            gp_polish.stage2_fresh_start = false;
            gp_polish.stage2_warm_den    = 0.04;
            gp_polish.max_iters_stage2   = 250;
            runStage2BiDie(design, inst_die, gp_state, gp_polish);
        }
    } else {
        // True-3D ePlace -> Discretize -> Geometry-Aware FM -> Coupled Bi-Die ePlace
        gp_state = runStage1True3D(design, gp);
        inst_die = discretizePartition(design, gp_state, verbose);
        refinePartitionGeometryAware(design, gp_state, inst_die, pp);
        gp.stage2_fresh_start = false;
        runStage2BiDie(design, inst_die, gp_state, gp);

        if (spec.post_stage2_fm) {
            refinePartitionGeometryAware(design, gp_state, inst_die, pp);
            GlobalPlacerParams gp_polish = gp;
            gp_polish.stage2_fresh_start = false;
            gp_polish.stage2_warm_den    = 0.04;
            gp_polish.max_iters_stage2   = 250;
            runStage2BiDie(design, inst_die, gp_state, gp_polish);
        }
    }

    // Legalize both dies
    Placement pl;
    pl.init(design);
    pl.inst_die = inst_die;
    legalizePlacement(design, gp_state, pl, verbose);

    // Hybrid bonding terminal placement
    TerminalPlacerParams tp;
    tp.verbose = verbose;
    placeTerminals(design, pl, tp);

    // Iterative 3D Detailed Placement & Cross-Die Co-Optimization
    runDetailedPlacement(design, pl, dp);
    return pl;
}

std::vector<StrategySpec> buildPortfolio(const Design& design, uint32_t seed) {
    std::vector<StrategySpec> specs;
    const bool is_small = (design.numInsts() <= 6000);

    // Strategy 0: Pin-Density (deg^1.0 / area, full top fill) + Bi-Die + Post-FM + Polish
    {
        StrategySpec s;
        s.name = "pinden-d1.0-f998";
        s.use_pin_density_part = true;
        s.deg_exponent = 1.0;
        s.top_fill_frac = 0.998;
        s.post_stage2_fm = true;
        s.gp.seed = seed;
        s.gp.max_iters_stage2 = 650;
        s.gp.target_density = 0.98;
        s.gp.stop_overflow = 0.06;
        s.pp.seed = seed;
        s.pp.fm_passes = 10;
        s.pp.swap_passes = 8;
        specs.push_back(s);
    }

    // Strategy 1: Pin-Density (deg^0.3 / area, full top fill) + Bi-Die + Post-FM + Polish
    {
        StrategySpec s;
        s.name = "pinden-d0.3-f998";
        s.use_pin_density_part = true;
        s.deg_exponent = 0.3;
        s.top_fill_frac = 0.998;
        s.post_stage2_fm = true;
        s.gp.seed = seed + 101;
        s.gp.max_iters_stage2 = 650;
        s.gp.target_density = 0.99;
        s.gp.stop_overflow = 0.06;
        s.pp.seed = seed + 101;
        s.pp.fm_passes = 10;
        s.pp.swap_passes = 8;
        specs.push_back(s);
    }

    // Strategy 2: Pin-Density balanced top fill (0.93) + Hi-Res bins + Post-FM + Polish
    {
        StrategySpec s;
        s.name = "pinden-d0.6-f93";
        s.use_pin_density_part = true;
        s.deg_exponent = 0.6;
        s.top_fill_frac = 0.93;
        s.post_stage2_fm = true;
        s.gp.seed = seed + 202;
        s.gp.max_iters_stage2 = 650;
        s.gp.target_density = 0.99;
        s.gp.stop_overflow = 0.06;
        if (is_small) s.gp.bin_dim_override = 128;
        s.pp.seed = seed + 202;
        s.pp.fm_passes = 10;
        s.pp.swap_passes = 8;
        specs.push_back(s);
    }

    // Strategy 3: Pure Area-First (deg^0.0 / area) + Compact density 1.00 + Post-FM + Polish
    {
        StrategySpec s;
        s.name = "pinden-d0.0-c100";
        s.use_pin_density_part = true;
        s.deg_exponent = 0.0;
        s.top_fill_frac = 0.998;
        s.post_stage2_fm = true;
        s.gp.seed = seed + 303;
        s.gp.max_iters_stage2 = 650;
        s.gp.target_density = 1.00;
        s.gp.stop_overflow = 0.06;
        if (is_small) s.gp.bin_dim_override = 128;
        s.pp.seed = seed + 303;
        s.pp.fm_passes = 10;
        s.pp.swap_passes = 8;
        specs.push_back(s);
    }

    // Strategy 4: True-3D ePlace with Pin-Density z-prior + Bi-Die + Post-FM + Polish
    {
        StrategySpec s;
        s.name = "true3d-pdinit";
        s.use_pin_density_part = false;
        s.post_stage2_fm = true;
        s.gp.seed = seed + 404;
        s.gp.pin_density_z_init = true;
        s.gp.z_wl_weight = 0.10;
        s.gp.z_bin_weight = 0.02;
        s.gp.stage2_warm_den = 0.004;
        s.gp.target_density = 0.98;
        s.pp.seed = seed + 404;
        specs.push_back(s);
    }

    // Strategy 5: True-3D ePlace spatial folding + Bi-Die + Post-FM + Polish
    {
        StrategySpec s;
        s.name = "true3d-spatial";
        s.use_pin_density_part = false;
        s.post_stage2_fm = true;
        s.gp.seed = seed + 505;
        s.gp.pin_density_z_init = false;
        s.gp.z_wl_weight = 0.08;
        s.gp.z_bin_weight = 0.01;
        s.gp.stage2_warm_den = 0.003;
        s.gp.target_density = 0.98;
        s.pp.seed = seed + 505;
        specs.push_back(s);
    }

    // Strategy 6: True-3D spatial folding, compact density 1.00 + finer bins (small cases)
    {
        StrategySpec s;
        s.name = "true3d-compact";
        s.use_pin_density_part = false;
        s.post_stage2_fm = true;
        s.gp.seed = seed + 606;
        s.gp.pin_density_z_init = false;
        s.gp.z_wl_weight = 0.05;
        s.gp.z_bin_weight = 0.01;
        s.gp.stage2_warm_den = 0.003;
        s.gp.target_density = 1.00;
        if (is_small) s.gp.bin_dim_override = 128;
        s.pp.seed = seed + 606;
        specs.push_back(s);
    }

    // Strategy 7: True-3D with stronger min-cut z_wl + pin-density init + compact
    {
        StrategySpec s;
        s.name = "true3d-pd-c100";
        s.use_pin_density_part = false;
        s.post_stage2_fm = true;
        s.gp.seed = seed + 707;
        s.gp.pin_density_z_init = true;
        s.gp.z_wl_weight = 0.16;
        s.gp.z_bin_weight = 0.04;
        s.gp.stage2_warm_den = 0.005;
        s.gp.target_density = 1.00;
        if (is_small) s.gp.bin_dim_override = 128;
        s.pp.seed = seed + 707;
        specs.push_back(s);
    }

    return specs;
}

void printUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " <input.txt> <output.txt> [options]\n"
              << "Options:\n"
              << "  --threads N         Total OpenMP threads (default: min(64, max_threads))\n"
              << "  --mode M            portfolio (default), pinden, true3d\n"
              << "  --seed S            Random seed (default: 42)\n"
              << "  --quiet             Suppress progress logs\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        printUsage(argv[0]);
        return 1;
    }

    std::string input_path  = argv[1];
    std::string output_path = argv[2];
    Config cfg;
    cfg.num_threads = std::min(128, omp_get_max_threads());
    std::string mode = "portfolio";

    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            cfg.num_threads = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            cfg.seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--quiet") == 0) {
            cfg.verbose = false;
        } else {
            std::cerr << "Unknown option: " << argv[i] << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    const auto t_start = std::chrono::steady_clock::now();

    try {
        Design design = parseDesign(input_path);
        if (cfg.verbose) {
            std::printf("[placer3d] Loaded %s: %d insts, %d nets, die %dx%d, mode=%s, threads=%d\n",
                        input_path.c_str(), design.numInsts(), design.numNets(),
                        design.dieW(), design.dieH(), mode.c_str(), cfg.num_threads);
        }

        Placement best_pl;
        EvalResult best_eval;
        best_eval.legal = false;
        best_eval.total_hpwl = std::numeric_limits<HPWL>::max();

        if (design.numInsts() <= 16) {
            omp_set_num_threads(std::min(16, cfg.num_threads));
            best_pl = solveSmallDesign(design, cfg.seed, cfg.verbose);
            best_eval = evaluate(design, best_pl);
        } else {
            auto specs = buildPortfolio(design, cfg.seed);
            if (mode == "pinden") {
                specs.resize(1);
            } else if (mode == "true3d") {
                specs = {specs[5]};
            }

            const int num_strats = static_cast<int>(specs.size());
            if (num_strats == 1) {
                omp_set_num_threads(std::min(32, cfg.num_threads));
                best_pl = runSingleStrategy(design, specs[0], cfg.verbose);
                best_eval = evaluate(design, best_pl);
            } else {
                // Fork-based process-level portfolio: each child gets its own persistent OpenMP pool
                // (avoids libgomp nested-parallelism thread-creation overhead!)
                const int inner_threads = std::max(1, std::min(16, cfg.num_threads / num_strats));
                const pid_t parent_pid = getpid();
                std::vector<std::string> tmp_files(num_strats);
                std::vector<pid_t> pids(num_strats, -1);

                std::fflush(stdout);
                std::fflush(stderr);
                for (int s = 0; s < num_strats; ++s) {
                    tmp_files[s] = "/tmp/placer3d_p" + std::to_string(parent_pid) + "_s" + std::to_string(s) + ".out";
                    pid_t pid = fork();
                    if (pid == 0) {
                        // Child process
                        omp_set_num_threads(inner_threads);
                        const auto ts0 = std::chrono::steady_clock::now();
                        Placement cand = runSingleStrategy(design, specs[s], false);
                        EvalResult ev = evaluate(design, cand);
                        const double dt = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - ts0).count();
                        if (ev.legal) {
                            writePlacement(design, cand, tmp_files[s]);
                        }
                        if (cfg.verbose) {
                            std::printf("  [Portfolio] %-16s | %s | HPWL=%12lld | Terms=%6d | %.2fs\n",
                                        specs[s].name.c_str(),
                                        ev.legal ? "LEGAL  " : "ILLEGAL",
                                        static_cast<long long>(ev.total_hpwl),
                                        ev.num_terms, dt);
                            std::fflush(stdout);
                        }
                        _exit(ev.legal ? 0 : 1);
                    } else if (pid > 0) {
                        pids[s] = pid;
                    } else {
                        throw std::runtime_error("fork() failed for portfolio worker");
                    }
                }

                // Wait for all workers and pick the best legal placement
                int best_idx = -1;
                for (int s = 0; s < num_strats; ++s) {
                    int status = 0;
                    waitpid(pids[s], &status, 0);
                    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
                        Placement cand = parsePlacement(design, tmp_files[s]);
                        EvalResult ev = evaluate(design, cand);
                        if (ev.legal && ev.total_hpwl < best_eval.total_hpwl) {
                            best_eval = ev;
                            best_pl = std::move(cand);
                            best_idx = s;
                        }
                    }
                    std::remove(tmp_files[s].c_str());
                }
                if (best_idx >= 0 && cfg.verbose) {
                    std::printf("  [Portfolio] Winner: %s (HPWL=%lld)\n",
                                specs[best_idx].name.c_str(),
                                static_cast<long long>(best_eval.total_hpwl));
                }
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(t_end - t_start).count();

        if (!best_eval.legal) {
            std::cerr << "[ERROR] Internal legality check FAILED: " << best_eval.error_msg << "\n";
            return 2;
        }

        writePlacement(design, best_pl, output_path);

        if (cfg.verbose) {
            std::printf("[placer3d] DONE in %.2fs | LEGAL | HPWL=%lld (Top=%lld, Bot=%lld) | Terms=%d\n",
                        elapsed,
                        static_cast<long long>(best_eval.total_hpwl),
                        static_cast<long long>(best_eval.top_hpwl),
                        static_cast<long long>(best_eval.bot_hpwl),
                        best_eval.num_terms);
        }
    } catch (const std::exception& ex) {
        std::cerr << "[FATAL] " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
