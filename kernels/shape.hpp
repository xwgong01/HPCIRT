#ifndef SHAPE_HPP
#define SHAPE_HPP

#include <array>
#include "../global/enum.hpp"

namespace hpic {
namespace shape {

KOKKOS_INLINE_FUNCTION
std::array<real_t, 2> bspline(real_t di)
{
    return {1.0 - di, di};
}

}
}

#endif
