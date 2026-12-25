#include "../include/pusher.hpp"
#include "../include/boundary.hpp"
#include "../include/shape.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace hpic {
namespace {

std::array<real_t, 6> interpolate(const Fields& fields, real_t x,
                                  bool use_buffer)
{
    const index_t nx = fields.nx();
    const index_t first = fields.nghost;
    const index_t last = first + nx - 1;
    const bool has_right_ghost = fields.nghost > 0;
    real_t periodic_x = std::fmod(x, static_cast<real_t>(nx));
    if (periodic_x < 0.0) {
        periodic_x += static_cast<real_t>(nx);
    }
    const real_t grid_x = periodic_x + static_cast<real_t>(fields.nghost);

    index_t left = first;
    index_t right = first;
    real_t fraction = 0.0;

    if (nx > 1 && grid_x > static_cast<real_t>(first)
        && ((has_right_ghost && grid_x < static_cast<real_t>(last + 1))
            || (!has_right_ghost && grid_x < static_cast<real_t>(last)))) {
        left = static_cast<index_t>(std::floor(grid_x));
        right = left + 1;
        fraction = grid_x - static_cast<real_t>(left);
    } else if (nx > 1 && grid_x >= static_cast<real_t>(last)) {
        left = last;
        right = has_right_ghost && grid_x < static_cast<real_t>(last + 1)
              ? left + 1 : left;
        fraction = right == left ? 0.0 : grid_x - static_cast<real_t>(left);
    }

    std::array<real_t, 6> field{};
    const auto weights = shape::first_order(fraction);
    const auto& EB = use_buffer ? fields.EB_b : fields.EB;
    for (index_t k = 0; k < 6; ++k) {
        field[k] = weights[0] * EB[left][k]
                 + weights[1] * EB[right][k];
    }
    return field;
}

void boris(real_t& ux, real_t& uy, real_t& uz,
           const std::array<real_t, 6>& field,
           real_t q_over_m, real_t dt)
{
    const real_t half_qdt = 0.5 * q_over_m * dt;

    // Half electric-field push.
    const real_t umx = ux + half_qdt * field[0];
    const real_t umy = uy + half_qdt * field[1];
    const real_t umz = uz + half_qdt * field[2];

    const real_t gamma = std::sqrt(1.0 + umx * umx + umy * umy + umz * umz);

    // Rotation by the magnetic field.
    const real_t tx = half_qdt * field[3] / gamma;
    const real_t ty = half_qdt * field[4] / gamma;
    const real_t tz = half_qdt * field[5] / gamma;
    const real_t t2 = tx * tx + ty * ty + tz * tz;

    const real_t upx = umx + umy * tz - umz * ty;
    const real_t upy = umy + umz * tx - umx * tz;
    const real_t upz = umz + umx * ty - umy * tx;

    const real_t sx = 2.0 * tx / (1.0 + t2);
    const real_t sy = 2.0 * ty / (1.0 + t2);
    const real_t sz = 2.0 * tz / (1.0 + t2);

    const real_t uxp = umx + upy * sz - upz * sy;
    const real_t uyp = umy + upz * sx - upx * sz;
    const real_t uzp = umz + upx * sy - upy * sx;

    // Second half electric-field push.
    ux = uxp + half_qdt * field[0];
    uy = uyp + half_qdt * field[1];
    uz = uzp + half_qdt * field[2];
}

}

Pusher::Pusher(real_t dt)
    : dt_(dt)
{}

void Pusher::push(Fields& fields, Particles& particles, push_mode mode) const
{
    push_impl(fields, particles, mode, false, false);
}

void Pusher::push_midpoint(Fields& fields, Particles& particles,
                           push_mode mode) const
{
    push_impl(fields, particles, mode, true, true);
}

void Pusher::push_impl(Fields& fields, Particles& particles,
                       push_mode mode, bool midpoint,
                       bool use_buffer_fields) const
{
    if (fields.EB.empty() || fields.nx() == 0) {
        throw std::invalid_argument("cannot push with an empty field array");
    }
    if (particles.npart() > particles.capacity()) {
        throw std::invalid_argument("npart is larger than the particle arrays");
    }
    if (particles.mass == 0.0) {
        throw std::invalid_argument("particle mass must not be zero");
    }

    const real_t q_over_m = particles.charge / particles.mass;

    Boundary boundary(fields.nx());
    boundary.apply_bcs(fields);
    boundary.apply_bcs(particles);

    const auto number = static_cast<std::ptrdiff_t>(particles.npart());

#pragma omp parallel for
    for (std::ptrdiff_t p = 0; p < number; ++p) {
        const index_t i = static_cast<index_t>(p);
        const real_t x0 = particles.x[i];
        real_t ux = particles.ux[i];
        real_t uy = particles.uy[i];
        real_t uz = particles.uz[i];
        const real_t gamma0 = std::sqrt(1.0 + ux * ux + uy * uy + uz * uz);
        const real_t xmid = midpoint
            ? x0 + 0.5 * dt_ * ux / gamma0 : x0;
        const auto field = interpolate(fields, xmid, use_buffer_fields);

        boris(ux, uy, uz, field, q_over_m, dt_);

        const real_t gamma = std::sqrt(
            1.0 + ux * ux + uy * uy + uz * uz);
        const real_t new_x = midpoint
            ? xmid + 0.5 * dt_ * ux / gamma
            : x0 + dt_ * ux / gamma;

        if (mode == predict) {
            particles.ux_b[i] = ux;
            particles.uy_b[i] = uy;
            particles.uz_b[i] = uz;
            particles.x_b[i] = midpoint ? xmid : new_x;
        } else {
            particles.ux[i] = ux;
            particles.uy[i] = uy;
            particles.uz[i] = uz;
            particles.x[i] = new_x;
        }
    }

    boundary.apply_bcs(particles, mode == predict);
}

}
