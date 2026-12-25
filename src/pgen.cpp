#include "../include/pgen.hpp"

#include "../include/deposit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>

namespace hpic::pgen {

void uniform_cold_plasma(Fields& fields, Particles& particles,
                         index_t particles_per_cell, real_t ion_charge,
                         real_t ion_mass, real_t drift_ux,
                         real_t drift_uy, real_t drift_uz)
{
    if (fields.nx() == 0 || particles_per_cell == 0) {
        throw std::invalid_argument("Nx and particles_per_cell must be positive");
    }
    if (ion_charge <= 0.0 || ion_mass <= 0.0) {
        throw std::invalid_argument("ion charge and mass must be positive");
    }

    const index_t count = fields.nx() * particles_per_cell;
    if (count > particles.capacity()) {
        throw std::invalid_argument("particle capacity is too small for pgen");
    }

    for (auto& value : fields.EB) value.fill(0.0);
    for (auto& value : fields.EB_b) value.fill(0.0);
    std::fill(fields.N.begin(), fields.N.end(), 0.0);
    std::fill(fields.N_b.begin(), fields.N_b.end(), 0.0);
    for (auto& value : fields.J_p) value = {0.0, 0.0, 0.0};
    for (auto& value : fields.J_p_b) value = {0.0, 0.0, 0.0};

    particles.charge = ion_charge;
    particles.mass = ion_mass;
    particles.set_npart(count);
    const real_t weight = 1.0 / static_cast<real_t>(particles_per_cell);

    for (index_t cell = 0; cell < fields.nx(); ++cell) {
        for (index_t ppc = 0; ppc < particles_per_cell; ++ppc) {
            const index_t p = cell * particles_per_cell + ppc;
            particles.id[p] = p;
            particles.x[p] = static_cast<real_t>(cell)
                           + (static_cast<real_t>(ppc) + 0.5)
                             / static_cast<real_t>(particles_per_cell);
            particles.ux[p] = drift_ux;
            particles.uy[p] = drift_uy;
            particles.uz[p] = drift_uz;
            particles.w[p] = weight;
            particles.x_b[p] = particles.x[p];
            particles.ux_b[p] = drift_ux;
            particles.uy_b[p] = drift_uy;
            particles.uz_b[p] = drift_uz;
        }
    }

    deposit(particles, fields);
}

void uniform_maxwellian_plasma(Fields& fields, Particles& particles,
                               index_t particles_per_cell,
                               real_t ion_temperature,
                               real_t ion_charge, real_t ion_mass,
                               std::uint64_t seed)
{
    if (ion_temperature < 0.0) {
        throw std::invalid_argument("ion temperature must be non-negative");
    }

    uniform_cold_plasma(fields, particles, particles_per_cell,
                        ion_charge, ion_mass);

    // Non-relativistic Maxwellian in proper-velocity components; valid for
    // the intended low-temperature initial conditions (T_i << m_i c^2).
    const real_t sigma = std::sqrt(ion_temperature / ion_mass);
    if (sigma > 0.0) {
        std::mt19937_64 random(seed);
        std::normal_distribution<real_t> normal(0.0, sigma);
        for (index_t p = 0; p < particles.npart(); ++p) {
            particles.ux[p] = normal(random);
            particles.uy[p] = normal(random);
            particles.uz[p] = normal(random);
            particles.ux_b[p] = particles.ux[p];
            particles.uy_b[p] = particles.uy[p];
            particles.uz_b[p] = particles.uz[p];
        }
    }

    deposit(particles, fields);
}

}
