#pragma once

#include <array>
#include <vector>

#include "types.hpp"

namespace hpic {

// EB[i][0..2] = E, EB[i][3..5] = B.
// i and nghost are code-cell indices. EB and EB_b have shape
// (Nx + 2 * nghost, 6).
struct Fields {
    std::vector<std::array<real_t, 6>> EB;
    std::vector<std::array<real_t, 6>> EB_b;
    index_t nghost = 0;

    Fields() = default;
    explicit Fields(index_t nx, index_t ghost = 1)
        : EB(nx + 2 * ghost),
          EB_b(nx + 2 * ghost),
          nghost(ghost)
    {}

    index_t nx() const noexcept
    {
        return EB.size() >= 2 * nghost ? EB.size() - 2 * nghost : 0;
    }
};

}
