#include "../include/shape.hpp"

namespace hpic::shape {

std::array<real_t, 2> first_order(real_t fraction)
{
    return {1.0 - fraction, fraction};
}

}
