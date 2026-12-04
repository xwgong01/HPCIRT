#include "../include/boundary.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace hpic {
namespace {

void wrap(real_t& x, real_t length)
{
    x = std::fmod(x, length);
    if (x < 0.0) {
        x += length;
    }
}

template <typename T>
void periodic_ghosts(std::vector<T>& field, index_t nx, index_t nghost)
{
    if (nghost == 0) {
        return;
    }

#pragma omp parallel for
    for (std::ptrdiff_t g = 0;
         g < static_cast<std::ptrdiff_t>(nghost); ++g) {
        const index_t ghost = static_cast<index_t>(g);
        const index_t offset = ghost % nx;

        field[ghost] = field[nghost + nx - 1 - offset];
        field[nghost + nx + ghost] = field[nghost + offset];
    }
}

}

void Boundary::apply_bcs(Fields& fields) const
{
    if (condition_ != periodic) {
        return;
    }
    if (fields.nx() != nx_) {
        throw std::invalid_argument("boundary and field sizes do not match");
    }
    if (nx_ == 0) {
        return;
    }
    if (fields.EB_b.size() != fields.EB.size()
        || fields.N.size() != fields.EB.size()
        || fields.N_b.size() != fields.EB.size()
        || fields.J_p.size() != fields.EB.size()
        || fields.J_p_b.size() != fields.EB.size()) {
        throw std::invalid_argument("field array sizes do not match");
    }

    periodic_ghosts(fields.EB, nx_, fields.nghost);
    periodic_ghosts(fields.EB_b, nx_, fields.nghost);
}

void Boundary::apply_bcs(Particles& particles, bool buffer) const
{
    if (condition_ != periodic || nx_ == 0) {
        return;
    }
    if (particles.npart() > particles.capacity()) {
        throw std::invalid_argument("npart is larger than the particle arrays");
    }

    auto& x = buffer ? particles.x_b : particles.x;
    const real_t length = static_cast<real_t>(nx_);
    const auto number = static_cast<std::ptrdiff_t>(particles.npart());

#pragma omp parallel for
    for (std::ptrdiff_t p = 0; p < number; ++p) {
        wrap(x[static_cast<index_t>(p)], length);
    }
}

}
