#pragma once

#include <array>

#include "types.hpp"

namespace hpic::shape {

// First-order shape: weights for the left and right cells.
std::array<real_t, 2> first_order(real_t fraction);

// Name used by the old implementation.
inline std::array<real_t, 2> bspline(real_t fraction)
{
    return first_order(fraction);
}

}
