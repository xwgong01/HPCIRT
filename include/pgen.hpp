#pragma once

#include "field.hpp"
#include "particle.hpp"

namespace hpic::pgen {

void uniform_cold_plasma(Fields& fields, Particles& particles,
                         index_t particles_per_cell,
                         real_t ion_charge = 1.0,
                         real_t ion_mass = 1.0);

}
