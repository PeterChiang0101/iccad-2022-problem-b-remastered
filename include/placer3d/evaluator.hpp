#pragma once

#include "placer3d/design.hpp"
#include "placer3d/placement.hpp"

#include <string>

namespace placer3d {

struct EvalResult {
    bool legal          = false;
    HPWL total_hpwl     = 0;
    HPWL top_hpwl       = 0;
    HPWL bot_hpwl       = 0;
    Area top_area       = 0;
    Area bot_area       = 0;
    int32_t num_top     = 0;
    int32_t num_bot     = 0;
    int32_t num_terms   = 0;
    std::string error_msg;
};

// Full legality verification + exact HPWL computation (mirrors official evaluator).
EvalResult evaluate(const Design& design, const Placement& pl);

// Fast parallel exact HPWL computation (assumes net_has_term is up to date).
HPWL computeHPWL(const Design& design, const Placement& pl);

// Compute exact HPWL for a single net.
HPWL computeNetHPWL(const Design& design, const Placement& pl, int32_t net_id);

}  // namespace placer3d
