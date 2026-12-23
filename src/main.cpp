#include "placer3d/detailed_placer.hpp"
#include "placer3d/evaluator.hpp"
#include "placer3d/global_placer.hpp"
#include "placer3d/legalizer.hpp"
#include "placer3d/parser.hpp"
#include "placer3d/partitioner.hpp"
#include "placer3d/small_solver.hpp"
#include "placer3d/terminal_placer.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <omp.h>
#include <string>

using namespace placer3d;

static void printUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " <input.txt> <output.txt> [options]\n"
              << "Options:\n"
              << "  --threads N    Number of OpenMP threads (default: 16)\n"
              << "  --seed S       Random seed (default: 42)\n"
              << "  --quiet        Suppress progress logs\n";
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printUsage(argv[0]);
        return 1;
    }

    std::string input_path  = argv[1];
    std::string output_path = argv[2];
    Config cfg;
    cfg.num_threads = std::min(16, omp_get_max_threads());

    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            cfg.num_threads = std::max(1, std::atoi(argv[++i]));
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

    omp_set_num_threads(cfg.num_threads);
    const auto t_start = std::chrono::steady_clock::now();

    try {
        Design design = parseDesign(input_path);
        if (cfg.verbose) {
            std::printf("[placer3d] Loaded %s: %d insts, %d nets, die %dx%d, threads=%d\n",
                        input_path.c_str(), design.numInsts(), design.numNets(),
                        design.dieW(), design.dieH(), cfg.num_threads);
        }

        Placement pl;
        if (design.numInsts() <= 16) {
            pl = solveSmallDesign(design, cfg.seed, cfg.verbose);
        } else {
            // Stage 1: True-3D analytical global placement
            GlobalPlacerParams gp_params;
            gp_params.seed    = cfg.seed;
            gp_params.verbose = cfg.verbose;
            GlobalPlacementState gp_state = runStage1True3D(design, gp_params);

            // Stage 2: Exact utilization-feasible discretization + Geometry-Aware FM/Swap refinement
            std::vector<Die> inst_die = discretizePartition(design, gp_state, cfg.verbose);
            PartitionParams part_params;
            part_params.seed    = cfg.seed;
            part_params.verbose = cfg.verbose;
            refinePartitionGeometryAware(design, gp_state, inst_die, part_params);

            // Stage 3: Coupled Bi-Die + Terminal analytical global placement
            runStage2BiDie(design, inst_die, gp_state, gp_params);

            // Stage 4: Capacity-aware multi-row Abacus legalization
            pl.init(design);
            pl.inst_die = inst_die;
            legalizePlacement(design, gp_state, pl, cfg.verbose);

            // Stage 5: Hybrid bonding terminal placement & off-grid refinement
            TerminalPlacerParams tp_params;
            tp_params.verbose = cfg.verbose;
            placeTerminals(design, pl, tp_params);

            // Stage 6: Iterative 3D Detailed Placement & Cross-Die Co-Optimization
            DetailedPlacerParams dp_params;
            dp_params.verbose = cfg.verbose;
            runDetailedPlacement(design, pl, dp_params);
        }

        // Self-check legality and score
        EvalResult eval = evaluate(design, pl);
        const auto t_end = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(t_end - t_start).count();

        if (!eval.legal) {
            std::cerr << "[ERROR] Internal legality check FAILED: " << eval.error_msg << "\n";
            return 2;
        }

        writePlacement(design, pl, output_path);

        if (cfg.verbose) {
            std::printf("[placer3d] DONE in %.2fs | LEGAL | HPWL=%lld (Top=%lld, Bot=%lld) | Terms=%d\n",
                        elapsed,
                        static_cast<long long>(eval.total_hpwl),
                        static_cast<long long>(eval.top_hpwl),
                        static_cast<long long>(eval.bot_hpwl),
                        eval.num_terms);
        }
    } catch (const std::exception& ex) {
        std::cerr << "[FATAL] " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
