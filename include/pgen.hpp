#pragma once

#include <cstdint>

#include "field.hpp"
#include "particle.hpp"

namespace hpic::pgen {

void uniform_cold_plasma(Fields& fields, Particles& particles,
                         index_t particles_per_cell,
                         real_t ion_charge = 1.0,
                         real_t ion_mass = 1.0,
                         real_t drift_ux = 0.0,
                         real_t drift_uy = 0.0,
                         real_t drift_uz = 0.0);

void uniform_maxwellian_plasma(Fields& fields, Particles& particles,
                               index_t particles_per_cell,
                                real_t ion_temperature,
                                real_t ion_charge = 1.0,
                                real_t ion_mass = 1.0,
                                std::uint64_t seed = 12345,
                                real_t drift_ux = 0.0,
                                real_t drift_uy = 0.0,
                                real_t drift_uz = 0.0);

void counterstreaming_ions(Fields& fields, Particles& particles,
                           index_t particles_per_cell_per_beam,
                           real_t ion_temperature, real_t drift_ux,
                           real_t ion_charge = 1.0,
                           real_t ion_mass = 1.0,
                           real_t density_perturbation = 0.0,
                           index_t perturbation_mode = 1,
                           std::uint64_t seed = 12345);

}
