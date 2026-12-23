#pragma once

#include <cstdint>
#include <string>

namespace placer3d {

using Coord = int32_t;
using Area  = int64_t;
using HPWL  = int64_t;

enum class Die : uint8_t {
    Bottom = 0,
    Top    = 1
};

inline constexpr Die otherDie(Die d) noexcept {
    return d == Die::Top ? Die::Bottom : Die::Top;
}

inline constexpr int dieIdx(Die d) noexcept {
    return static_cast<int>(d);
}

struct PinOffset {
    Coord dx = 0;
    Coord dy = 0;
};

struct Config {
    int num_threads = 16;
    uint32_t seed   = 42;
    bool verbose    = true;
    int restarts    = 1;
};

}  // namespace placer3d
