#include "../include/deposit.hpp"
#include "../include/boundary.hpp"
#include "../include/shape.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace hpic {
namespace {

real_t periodic_coordinate(real_t x, index_t nx)
{
    const real_t length = static_cast<real_t>(nx);
    x = std::fmod(x, length);
    return x < 0.0 ? x + length : x;
}

}

void deposit(const Particles& particles, Fields& fields, bool buffer)
{
    if (fields.EB.empty() || fields.nx() == 0) {
        throw std::invalid_argument("cannot deposit into an empty field array");
    }
    if (particles.npart() > particles.capacity()) {
        throw std::invalid_argument("npart is larger than the particle arrays");
    }
    if (particles.mass == 0.0) {
        throw std::invalid_argument("particle mass must not be zero");
    }
    if (fields.N.size() != fields.EB.size()
        || fields.N_b.size() != fields.EB.size()
        || fields.J_p.size() != fields.EB.size()
        || fields.J_p_b.size() != fields.EB.size()) {
        throw std::invalid_argument("field array sizes do not match");
    }

    auto& N = buffer ? fields.N_b : fields.N;
    auto& J_p = buffer ? fields.J_p_b : fields.J_p;

#pragma omp parallel for
    for (std::ptrdiff_t i = 0;
         i < static_cast<std::ptrdiff_t>(fields.EB.size()); ++i) {
        N[static_cast<index_t>(i)] = 0.0;
        J_p[static_cast<index_t>(i)] = {0.0, 0.0, 0.0};
    }

    const auto number = static_cast<std::ptrdiff_t>(particles.npart());
    const index_t first = fields.nghost;
    const index_t nx = fields.nx();

#pragma omp parallel for
    for (std::ptrdiff_t p = 0; p < number; ++p) {
        const index_t particle = static_cast<index_t>(p);
        const real_t x = periodic_coordinate(
            buffer ? particles.x_b[particle] : particles.x[particle], nx);
        const index_t cell = static_cast<index_t>(std::floor(x));
        const real_t fraction = x - static_cast<real_t>(cell);
        const auto weights = shape::first_order(fraction);

        const index_t left = first + cell;
        const index_t right = first + ((cell + 1) % nx);

        const real_t ux = buffer ? particles.ux_b[particle] : particles.ux[particle];
        const real_t uy = buffer ? particles.uy_b[particle] : particles.uy[particle];
        const real_t uz = buffer ? particles.uz_b[particle] : particles.uz[particle];
        const real_t gamma = std::sqrt(1.0 + ux * ux + uy * uy + uz * uz);
        const real_t weight = particles.w[particle];
        const real_t charge_weight = particles.charge * weight;
        const real_t current[3] = {charge_weight * ux / gamma,
                                   charge_weight * uy / gamma,
                                   charge_weight * uz / gamma};

        for (int component = 0; component < 2; ++component) {
            const index_t cell_index = component == 0 ? left : right;
            const real_t contribution = weight * weights[component];

#pragma omp atomic update
            N[cell_index] += contribution;

            for (int direction = 0; direction < 3; ++direction) {
#pragma omp atomic update
                J_p[cell_index][direction] += weights[component] * current[direction];
            }
        }
    }

    Boundary boundary(fields.nx());
    boundary.apply_bcs(fields);
}

}
