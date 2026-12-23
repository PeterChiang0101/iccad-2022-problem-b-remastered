#pragma once

#include "placer3d/design.hpp"
#include "placer3d/placement.hpp"

#include <string>

namespace placer3d {

Design parseDesign(const std::string& filename);

void writePlacement(const Design& design, const Placement& pl, const std::string& filename);

Placement parsePlacement(const Design& design, const std::string& filename);

}  // namespace placer3d
