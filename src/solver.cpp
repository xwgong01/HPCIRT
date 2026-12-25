#include "../include/solver.hpp"

#include "../include/boundary.hpp"
#include "../include/deposit.hpp"
#include "../include/pusher.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace hpic {
namespace {

index_t cell_index(const Fields& fields, index_t cell)
{
    return fields.nghost + cell % fields.nx();
}

enum class AmpereStage { first_predict, second_predict, correct };

std::array<real_t, 3> curl_b(const Fields& fields, index_t cell,
                             bool use_buffer)
{
    const auto& EB = use_buffer ? fields.EB_b : fields.EB;
    const index_t nx = fields.nx();
    const real_t dBz = 0.5 * (EB[cell_index(fields, cell + 1)][5]
                             - EB[cell_index(fields, cell + nx - 1)][5]);
    const real_t dBy = 0.5 * (EB[cell_index(fields, cell + 1)][4]
                             - EB[cell_index(fields, cell + nx - 1)][4]);
    return {0.0, -dBz, dBy};
}

void faraday_kernel(Fields& fields, real_t dt, bool use_buffer_e = false)
{
    const auto& input = use_buffer_e ? fields.EB_b : fields.EB;
    auto& output = fields.EB_b;
    const auto nx = static_cast<std::ptrdiff_t>(fields.nx());
#pragma omp parallel for
    for (std::ptrdiff_t c = 0; c < nx; ++c) {
        const index_t cell = static_cast<index_t>(c);
        const index_t i = cell_index(fields, cell);
        const index_t left = cell_index(fields, cell + fields.nx() - 1);
        const index_t right = cell_index(fields, cell + 1);

        // B' = B - dt curl(E), with x as the only spatial coordinate.
        const real_t dEz = 0.5 * (input[right][2] - input[left][2]);
        const real_t dEy = 0.5 * (input[right][1] - input[left][1]);
        output[i][3] = input[i][3];
        output[i][4] = input[i][4] + dt * dEz;
        output[i][5] = input[i][5] - dt * dEy;
    }
}

void ampere_kernel(Fields& fields, AmpereStage stage,
                   real_t ion_charge, real_t eta, real_t nu,
                   real_t pe_k, real_t pe_gamma)
{
    const bool use_buffer = stage != AmpereStage::correct;
    const bool use_buffer_particles = stage == AmpereStage::second_predict;
    const auto& magnetic = use_buffer ? fields.EB_b : fields.EB;
    const auto& density = use_buffer_particles ? fields.N_b : fields.N;
    const auto& ion_flux = use_buffer_particles ? fields.J_p_b : fields.J_p;
    auto& output = use_buffer ? fields.EB_b : fields.EB;
    const auto nx = static_cast<std::ptrdiff_t>(fields.nx());
#pragma omp parallel for
    for (std::ptrdiff_t c = 0; c < nx; ++c) {
        const index_t cell = static_cast<index_t>(c);
        const index_t i = cell_index(fields, cell);
        const index_t left = cell_index(fields, cell + fields.nx() - 1);
        const index_t right = cell_index(fields, cell + 1);
        const auto j = curl_b(fields, cell, use_buffer);
        const auto jl = curl_b(fields, cell + fields.nx() - 1, use_buffer);
        const auto jr = curl_b(fields, cell + 1, use_buffer);
        const real_t lap_j[3] = {jr[0] - 2.0 * j[0] + jl[0],
                                 jr[1] - 2.0 * j[1] + jl[1],
                                 jr[2] - 2.0 * j[2] + jl[2]};

        const real_t n = density[i];
        const real_t ne = ion_charge * n;
        const real_t inv_ne = ne > 1e-30 ? 1.0 / ne : 0.0;
        const real_t ue[3] = {
            ion_flux[i][0] / (n > 1e-30 ? n : 1.0) - j[0] * inv_ne,
            ion_flux[i][1] / (n > 1e-30 ? n : 1.0) - j[1] * inv_ne,
            ion_flux[i][2] / (n > 1e-30 ? n : 1.0) - j[2] * inv_ne
        };
        const real_t b[3] = {magnetic[i][3], magnetic[i][4], magnetic[i][5]};

        const real_t pressure_left = pe_k * std::pow(
            std::max(ion_charge * density[left], 0.0), pe_gamma);
        const real_t pressure_right = pe_k * std::pow(
            std::max(ion_charge * density[right], 0.0), pe_gamma);
        const real_t grad_p[3] = {0.5 * (pressure_right - pressure_left), 0.0, 0.0};

        // Quasineutrality: n_e = Z n_i, with |q_e| = 1 in code units.
        // u_e = u_i - curl(B)/n_e; the Hall contribution is included
        // through -u_e x B, so it must not be added a second time.
        // E' = -u_e x B - grad(Pe)/n_e + eta curl(B) - nu Delta curl(B).
        output[i][0] = -(ue[1] * b[2] - ue[2] * b[1])
                     - grad_p[0] * inv_ne
                     + eta * j[0] - nu * lap_j[0];
        output[i][1] = -(ue[2] * b[0] - ue[0] * b[2])
                     - grad_p[1] * inv_ne
                     + eta * j[1] - nu * lap_j[1];
        output[i][2] = -(ue[0] * b[1] - ue[1] * b[0])
                     - grad_p[2] * inv_ne
                     + eta * j[2] - nu * lap_j[2];
    }
}

void average_fields(Fields& fields)
{
    const auto nx = static_cast<std::ptrdiff_t>(fields.nx());
#pragma omp parallel for
    for (std::ptrdiff_t c = 0; c < nx; ++c) {
        const index_t i = cell_index(fields, static_cast<index_t>(c));
        for (index_t k = 0; k < 6; ++k) {
            fields.EB_b[i][k] = 0.5 * (fields.EB[i][k] + fields.EB_b[i][k]);
        }
    }
}

void correct_magnetic_field(Fields& fields, real_t dt)
{
    const auto nx = static_cast<std::ptrdiff_t>(fields.nx());
#pragma omp parallel for
    for (std::ptrdiff_t c = 0; c < nx; ++c) {
        const index_t cell = static_cast<index_t>(c);
        const index_t i = cell_index(fields, cell);
        const index_t left = cell_index(fields, cell + fields.nx() - 1);
        const index_t right = cell_index(fields, cell + 1);
        const real_t dEz = 0.5 * (fields.EB_b[right][2] - fields.EB_b[left][2]);
        const real_t dEy = 0.5 * (fields.EB_b[right][1] - fields.EB_b[left][1]);
        fields.EB[i][4] += dt * dEz;
        fields.EB[i][5] -= dt * dEy;
    }
}

}

void Solver::operator()(Fields& fields, Particles& particles) const
{
    if (fields.nx() == 0) {
        throw std::invalid_argument("solver needs at least one field cell");
    }
    if (particles.charge <= 0.0) {
        throw std::invalid_argument("ion charge state must be positive");
    }

    Boundary boundary(fields.nx());
    Pusher pusher(dt_);

    // First field predictor from the n-level ion density and flux.
    deposit(particles, fields);
    faraday_kernel(fields, dt_);
    ampere_kernel(fields, AmpereStage::first_predict, particles.charge,
                  eta_, nu_, pe_k_, pe_gamma_);
    average_fields(fields);
    boundary.apply_bcs(fields);

    // First particle predictor: midpoint positions and buffered velocities.
    pusher.push_midpoint(fields, particles, predict);
    deposit(particles, fields, true);

    // Re-predict fields from the first particle predictor.
    faraday_kernel(fields, dt_, true);
    ampere_kernel(fields, AmpereStage::second_predict, particles.charge,
                  eta_, nu_, pe_k_, pe_gamma_);
    average_fields(fields);
    boundary.apply_bcs(fields);

    // Correct particles using the second half-step field estimate.
    pusher.push_midpoint(fields, particles, formal);
    deposit(particles, fields);

    // Correct B with E^(1/2), then obtain E^(n+1) from n+1 quantities.
    correct_magnetic_field(fields, dt_);
    ampere_kernel(fields, AmpereStage::correct, particles.charge,
                  eta_, nu_, pe_k_, pe_gamma_);
    boundary.apply_bcs(fields);
}

}
