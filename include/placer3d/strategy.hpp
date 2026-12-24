#pragma once

#include "placer3d/design.hpp"
#include "placer3d/detailed_placer.hpp"
#include "placer3d/evaluator.hpp"
#include "placer3d/global_placer.hpp"
#include "placer3d/partitioner.hpp"
#include "placer3d/placement.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace placer3d {

enum class InitMode { True3D, PinDensity, Shrunk2D };

inline const char* initModeName(InitMode m) noexcept {
    switch (m) {
        case InitMode::True3D:     return "True3D";
        case InitMode::PinDensity: return "PinDensity";
        case InitMode::Shrunk2D:   return "Shrunk2D";
    }
    return "Unknown";
}

struct StrategySpec {
    std::string name;
    InitMode init_mode   = InitMode::True3D;
    double deg_exponent  = 1.0;
    double top_fill_frac = 0.998;
    int local_bin_dim    = 12;
    bool run_stage2      = true;
    bool post_stage2_fm  = true;
    GlobalPlacerParams gp;
    PartitionParams pp;
    DetailedPlacerParams dp;
};

struct StageMetrics {
    std::string stage;
    double elapsed_sec = 0.0;
    HPWL hpwl          = -1;
    int32_t terms      = -1;
    int iters          = -1;
    double overflow    = -1.0;
};

struct RunReport {
    std::string strategy_name;
    InitMode init_mode = InitMode::True3D;
    double total_sec   = 0.0;
    EvalResult eval;
    std::vector<StageMetrics> stages;
};

StrategySpec makeTrue3DStrategy(const Design& design, uint32_t seed, bool direct_no_stage2 = false);

std::vector<StrategySpec> buildPortfolio(const Design& design, uint32_t seed);

std::vector<StrategySpec> buildPublicPortfolio(const Design& design, uint32_t seed);

// Name-based mode & strategy resolver. Throws std::invalid_argument on unknown mode.
std::vector<StrategySpec> resolveStrategies(const std::string& mode,
                                            const Design& design,
                                            uint32_t seed);

std::string supportedModesHelp();

Placement runSingleStrategy(const Design& design,
                            const StrategySpec& spec,
                            bool verbose,
                            RunReport* report = nullptr);

}  // namespace placer3d
