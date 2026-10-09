#ifndef SIMULATION_HPP
#define SIMULATION_HPP

#include "parameters.hpp"
#include "../containers/domain.hpp"

namespace hpic {
namespace simulation {

template <Dimension D>
void update_fields(Domain<D>&, const Parameters&, int)
{
    // Field solver placeholder.
}

}
}

#endif
