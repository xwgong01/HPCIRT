#include "boundary.hpp"
#include "deposit.hpp"
#include "pusher.hpp"
#include "shape.hpp"
#include "solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double pi = 3.14159265358979323846;

void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

void require_near(double actual, double expected, double tolerance,
                  const std::string& message)
{
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + ": got " + std::to_string(actual)
                                 + ", expected " + std::to_string(expected));
    }
}

void test_shape()
{
    for (double fraction : {0.0, 0.1, 0.5, 0.9, 1.0}) {
        const auto weights = hpic::shape::first_order(fraction);
        require(weights[0] >= 0.0 && weights[1] >= 0.0,
                "CIC weights must be non-negative");
        require_near(weights[0] + weights[1], 1.0, 1e-15,
                     "CIC weights must sum to one");
        require_near(weights[1], fraction, 1e-15,
                     "right CIC weight must equal the particle fraction");
    }
}

void test_deposit()
{
    hpic::Fields fields(4, 1);
    hpic::Particles particles(3, 3);
    particles.charge = 1.0;
    particles.mass = 2.0;
    particles.x = {0.25, 1.5, 3.75};
    particles.ux = {0.2, -0.4, 0.6};
    particles.uy = {0.1, 0.0, -0.2};
    particles.uz = {0.0, 0.3, 0.1};
    particles.w = {0.5, 0.25, 0.25};

    hpic::deposit(particles, fields);

    double deposited_weight = 0.0;
    std::array<double, 3> deposited_flux{};
    for (std::size_t cell = 0; cell < fields.nx(); ++cell) {
        const auto i = fields.nghost + cell;
        deposited_weight += fields.N[i];
        for (std::size_t d = 0; d < 3; ++d) deposited_flux[d] += fields.J_p[i][d];
    }
    require_near(deposited_weight, 1.0, 1e-14,
                 "periodic CIC deposition must conserve total particle weight");

    std::array<double, 3> expected_flux{};
    for (std::size_t p = 0; p < particles.npart(); ++p) {
        const double u2 = particles.ux[p] * particles.ux[p]
                        + particles.uy[p] * particles.uy[p]
                        + particles.uz[p] * particles.uz[p];
        const double gamma = std::sqrt(1.0 + u2);
        expected_flux[0] += particles.w[p] * particles.ux[p] / gamma;
        expected_flux[1] += particles.w[p] * particles.uy[p] / gamma;
        expected_flux[2] += particles.w[p] * particles.uz[p] / gamma;
    }
    for (std::size_t d = 0; d < 3; ++d) {
        require_near(deposited_flux[d], expected_flux[d], 1e-14,
                     "deposited particle flux must match the weighted relativistic moment");
    }
}

void test_periodic_boundary()
{
    constexpr std::size_t nx = 4;
    hpic::Fields fields(nx, 2);
    hpic::Particles particles(3, 3);
    particles.x = {-1.25, 4.5, 10.25};
    particles.x_b = {8.0, -4.5, 3.0};
    hpic::Boundary boundary(nx);

    for (std::size_t cell = 0; cell < nx; ++cell) {
        fields.EB[fields.nghost + cell][0] = 10.0 + cell;
        fields.EB_b[fields.nghost + cell][0] = 20.0 + cell;
    }
    boundary.apply_bcs(fields);
    boundary.apply_bcs(particles);
    boundary.apply_bcs(particles, true);

    require_near(particles.x[0], 2.75, 1e-14, "negative particle position wraps periodically");
    require_near(particles.x[1], 0.5, 1e-14, "right particle crossing wraps periodically");
    require_near(particles.x[2], 2.25, 1e-14, "multiple-box crossing wraps periodically");
    require_near(particles.x_b[0], 0.0, 1e-14, "buffer positions are wrapped too");
    require_near(particles.x_b[1], 3.5, 1e-14, "negative buffer positions are wrapped");

    for (std::size_t ghost = 0; ghost < fields.nghost; ++ghost) {
        require_near(fields.EB[ghost][0],
                     fields.EB[fields.nghost + nx - 1 - ghost][0], 0.0,
                     "left field ghost must copy the right physical edge");
        require_near(fields.EB[fields.nghost + nx + ghost][0],
                     fields.EB[fields.nghost + ghost][0], 0.0,
                     "right field ghost must copy the left physical edge");
    }
}

void fill_uniform_field(hpic::Fields& fields, const std::array<double, 6>& value)
{
    for (std::size_t cell = 0; cell < fields.nx(); ++cell) {
        fields.EB[fields.nghost + cell] = value;
    }
    hpic::Boundary(fields.nx()).apply_bcs(fields);
}

void test_boris_electric_push()
{
    hpic::Fields fields(8, 2);
    fill_uniform_field(fields, {0.3, -0.1, 0.2, 0.0, 0.0, 0.0});
    hpic::Particles particles(1, 1);
    particles.charge = 1.5;
    particles.mass = 2.0;
    particles.x[0] = 2.0;
    particles.ux[0] = 0.3;
    particles.uy[0] = -0.2;
    particles.uz[0] = 0.1;
    particles.w[0] = 1.0;
    constexpr double dt = 0.04;

    const double old_ux = particles.ux[0];
    const double old_uy = particles.uy[0];
    const double old_uz = particles.uz[0];
    const double old_x = particles.x[0];
    hpic::Pusher(dt).push(fields, particles);

    const double factor = particles.charge / particles.mass * dt;
    const double expected_ux = old_ux + factor * 0.3;
    const double expected_uy = old_uy - factor * 0.1;
    const double expected_uz = old_uz + factor * 0.2;
    const double gamma = std::sqrt(1.0 + expected_ux * expected_ux
                                  + expected_uy * expected_uy
                                  + expected_uz * expected_uz);
    require_near(particles.ux[0], expected_ux, 1e-14,
                 "Boris electric push must update relativistic momentum by qE dt/m");
    require_near(particles.uy[0], expected_uy, 1e-14,
                 "Boris electric push must update y momentum by qE dt/m");
    require_near(particles.uz[0], expected_uz, 1e-14,
                 "Boris electric push must update z momentum by qE dt/m");
    require_near(particles.x[0], old_x + dt * expected_ux / gamma, 1e-14,
                 "particle position must advance using the updated relativistic velocity");
}

void test_boris_magnetic_rotation()
{
    hpic::Fields fields(8, 2);
    fill_uniform_field(fields, {0.0, 0.0, 0.0, 0.0, 0.0, 0.7});
    hpic::Particles particles(1, 1);
    particles.charge = 1.0;
    particles.mass = 1.0;
    particles.x[0] = 2.0;
    particles.ux[0] = 0.3;
    particles.uy[0] = -0.4;
    particles.uz[0] = 0.2;
    particles.w[0] = 1.0;
    const double u2_before = particles.ux[0] * particles.ux[0]
                           + particles.uy[0] * particles.uy[0]
                           + particles.uz[0] * particles.uz[0];

    hpic::Pusher(0.2).push(fields, particles);
    const double u2_after = particles.ux[0] * particles.ux[0]
                          + particles.uy[0] * particles.uy[0]
                          + particles.uz[0] * particles.uz[0];
    require_near(u2_after, u2_before, 1e-14,
                 "a magnetic-only Boris step must preserve particle kinetic energy");
}

void test_solver_faraday_sign()
{
    constexpr std::size_t nx = 32;
    constexpr double dt = 1e-3;
    hpic::Fields fields(nx, 2);
    hpic::Particles particles(nx, nx);
    particles.charge = 1.0;
    particles.mass = 1.0;
    for (std::size_t cell = 0; cell < nx; ++cell) {
        const auto p = cell;
        particles.x[p] = static_cast<double>(cell) + 0.5;
        particles.w[p] = 1.0;
        const double phase = 2.0 * pi * static_cast<double>(cell) / nx;
        fields.EB[fields.nghost + cell][1] = std::sin(phase);
        fields.EB[fields.nghost + cell][2] = 0.5 * std::cos(phase);
    }
    hpic::Boundary(nx).apply_bcs(fields);
    const std::size_t cell = 4;
    const auto i = fields.nghost + cell;
    const double left = fields.EB[i - 1][1];
    const double right = fields.EB[i + 1][1];
    const double expected = -dt * 0.5 * (right - left);
    const double expected_by = dt * 0.5
        * (fields.EB[i + 1][2] - fields.EB[i - 1][2]);

    hpic::Solver solver(dt);
    solver(fields, particles);

    require(fields.EB[i][5] * expected > 0.0,
            "Faraday update must produce Bz with the correct curl(E) sign");
    require(fields.EB[i][4] * expected_by > 0.0,
            "Faraday update must produce By with the correct curl(E) sign");
    require(std::abs(fields.EB[i][5]) > 0.25 * std::abs(expected)
            && std::abs(fields.EB[i][5]) < 2.0 * std::abs(expected),
            "Faraday update must have the expected first-order magnitude");
}

void test_solver_electron_pressure_ohm_term()
{
    constexpr std::size_t nx = 32;
    constexpr std::size_t ppc = 4;
    constexpr double dt = 1e-5;
    constexpr double pe_k = 0.2;
    constexpr double gamma = 5.0 / 3.0;
    hpic::Fields fields(nx, 2);
    hpic::Particles particles(nx * ppc, nx * ppc);
    particles.charge = 1.0;
    particles.mass = 1.0;
    for (std::size_t cell = 0; cell < nx; ++cell) {
        const double cell_weight = 1.0 + 0.2 * std::cos(2.0 * pi * cell / nx);
        for (std::size_t ppc_index = 0; ppc_index < ppc; ++ppc_index) {
            const auto p = cell * ppc + ppc_index;
            particles.x[p] = cell + (static_cast<double>(ppc_index) + 0.5) / ppc;
            particles.w[p] = cell_weight / ppc;
        }
    }

    hpic::Solver(dt, 0.0, 0.0, pe_k, gamma)(fields, particles);
    const auto n = fields.nghost;
    double max_error = 0.0;
    for (std::size_t cell = 0; cell < nx; ++cell) {
        const auto i = n + cell;
        const auto left = n + (cell + nx - 1) % nx;
        const auto right = n + (cell + 1) % nx;
        const double ne = fields.N[i];
        const double p_left = pe_k * std::pow(fields.N[left], gamma);
        const double p_right = pe_k * std::pow(fields.N[right], gamma);
        const double expected_ex = -0.5 * (p_right - p_left) / ne;
        max_error = std::max(max_error, std::abs(fields.EB[i][0] - expected_ex));
    }
    require(max_error < 1e-12,
            "Ohm-law Ex must match the discrete electron pressure gradient");
}

void test_solver_hall_ohm_terms()
{
    constexpr std::size_t nx = 32;
    constexpr double dt = 1e-4;
    constexpr double charge = 1.0;
    constexpr double pe_k = 0.05;
    constexpr double gamma = 5.0 / 3.0;
    hpic::Fields fields(nx, 2);
    hpic::Particles particles(nx, nx);
    particles.charge = charge;
    particles.mass = 2.0;

    for (std::size_t cell = 0; cell < nx; ++cell) {
        const auto i = fields.nghost + cell;
        const double phase = 2.0 * pi * static_cast<double>(cell) / nx;
        fields.EB[i][3] = 0.2;
        fields.EB[i][4] = 0.1 * std::cos(phase);
        fields.EB[i][5] = 0.1 * std::sin(phase);
        particles.x[cell] = static_cast<double>(cell) + 0.5;
        particles.ux[cell] = 0.1;
        particles.uy[cell] = 0.05;
        particles.uz[cell] = -0.02;
        particles.w[cell] = 1.0;
    }
    hpic::Boundary(nx).apply_bcs(fields);

    hpic::Solver solver(dt, 0.0, 0.0, pe_k, gamma);
    solver(fields, particles);

    double max_error = 0.0;
    for (std::size_t cell = 0; cell < nx; ++cell) {
        const auto i = fields.nghost + cell;
        const auto left = fields.nghost + (cell + nx - 1) % nx;
        const auto right = fields.nghost + (cell + 1) % nx;
        const double d_by = 0.5 * (fields.EB[right][4] - fields.EB[left][4]);
        const double d_bz = 0.5 * (fields.EB[right][5] - fields.EB[left][5]);
        const double j[3] = {0.0, -d_bz, d_by};
        const double n = fields.N[i];
        const double ne = charge * n;
        const double ue[3] = {
            fields.J_p[i][0] / n - j[0] / ne,
            fields.J_p[i][1] / n - j[1] / ne,
            fields.J_p[i][2] / n - j[2] / ne
        };
        const double b[3] = {fields.EB[i][3], fields.EB[i][4], fields.EB[i][5]};
        const double p_left = pe_k * std::pow(charge * fields.N[left], gamma);
        const double p_right = pe_k * std::pow(charge * fields.N[right], gamma);
        const double grad_px = 0.5 * (p_right - p_left);
        const double expected[3] = {
            -(ue[1] * b[2] - ue[2] * b[1]) - grad_px / ne,
            -(ue[2] * b[0] - ue[0] * b[2]),
            -(ue[0] * b[1] - ue[1] * b[0])
        };
        for (std::size_t component = 0; component < 3; ++component) {
            max_error = std::max(max_error,
                                 std::abs(fields.EB[i][component] - expected[component]));
        }
    }
    require(max_error < 1e-12,
            "Ohm-law electric field must match electron flow, Hall, and pressure terms");
}

std::vector<double> pressure_wave_state(double dt, std::size_t steps)
{
    constexpr std::size_t nx = 32;
    constexpr std::size_t ppc = 4;
    hpic::Fields fields(nx, 2);
    hpic::Particles particles(nx * ppc, nx * ppc);
    particles.charge = 1.0;
    particles.mass = 1.0;
    for (std::size_t cell = 0; cell < nx; ++cell) {
        const double cell_weight = 1.0 + 0.2 * std::cos(2.0 * pi * cell / nx);
        for (std::size_t subcell = 0; subcell < ppc; ++subcell) {
            const auto p = cell * ppc + subcell;
            particles.x[p] = cell + (static_cast<double>(subcell) + 0.5) / ppc;
            particles.w[p] = cell_weight / ppc;
        }
    }
    hpic::Solver solver(dt, 0.0, 0.0, 0.2, 5.0 / 3.0);
    for (std::size_t step = 0; step < steps; ++step) solver(fields, particles);

    std::vector<double> state;
    state.reserve(2 * nx + 2 * particles.npart());
    for (std::size_t cell = 0; cell < nx; ++cell) {
        const auto i = fields.nghost + cell;
        state.push_back(fields.N[i]);
        state.push_back(fields.EB[i][0]);
    }
    for (std::size_t p = 0; p < particles.npart(); ++p) {
        state.push_back(particles.x[p]);
        state.push_back(particles.ux[p]);
    }
    return state;
}

double rms_difference(const std::vector<double>& lhs,
                      const std::vector<double>& rhs)
{
    require(lhs.size() == rhs.size(), "convergence states must have equal sizes");
    double sum = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        const double delta = lhs[i] - rhs[i];
        sum += delta * delta;
    }
    return std::sqrt(sum / static_cast<double>(lhs.size()));
}

void test_solver_timestep_convergence()
{
    const auto reference = pressure_wave_state(0.00025, 80);
    const double coarse_error = rms_difference(
        pressure_wave_state(0.002, 10), reference);
    const double medium_error = rms_difference(
        pressure_wave_state(0.001, 20), reference);
    const double fine_error = rms_difference(
        pressure_wave_state(0.0005, 40), reference);

    require(coarse_error > 1.5 * medium_error,
            "halving dt must reduce the solver error for the pressure-wave test");
    require(medium_error > 1.5 * fine_error,
            "a second dt refinement must continue reducing solver error");
}

void run_test(const std::string& name)
{
    if (name == "shape") return test_shape();
    if (name == "deposit") return test_deposit();
    if (name == "periodic_boundary") return test_periodic_boundary();
    if (name == "boris_electric") return test_boris_electric_push();
    if (name == "boris_magnetic") return test_boris_magnetic_rotation();
    if (name == "faraday") return test_solver_faraday_sign();
    if (name == "ohm_pressure") return test_solver_electron_pressure_ohm_term();
    if (name == "ohm_hall") return test_solver_hall_ohm_terms();
    if (name == "timestep_convergence") return test_solver_timestep_convergence();
    throw std::runtime_error("unknown test case: " + name);
}

}

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "usage: test_algorithms <test-name>\n";
        return EXIT_FAILURE;
    }
    try {
        run_test(argv[1]);
        std::cout << "PASS " << argv[1] << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << argv[1] << ": " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
