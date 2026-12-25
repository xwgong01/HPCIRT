#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "../include/deposit.hpp"
#include "../include/pgen.hpp"
#include "../include/solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

class ColdPlasmaRun {
public:
    ColdPlasmaRun(std::size_t nx, std::size_t particles_per_cell, double dt,
                  double ion_charge, double ion_mass,
                  double drift_ux, double drift_uy, double drift_uz)
        : fields_(nx, 2),
          particles_(nx * particles_per_cell),
          solver_(dt)
    {
        hpic::pgen::uniform_cold_plasma(fields_, particles_,
                                        particles_per_cell,
                                        ion_charge, ion_mass,
                                        drift_ux, drift_uy, drift_uz);
    }

    void run(std::size_t steps)
    {
        for (std::size_t step = 0; step < steps; ++step) {
            solver_(fields_, particles_);
        }
    }

    py::dict energy() const
    {
        double ion_rest = 0.0;
        double ion_kinetic = 0.0;
        for (std::size_t p = 0; p < particles_.npart(); ++p) {
            const double u2 = particles_.ux[p] * particles_.ux[p]
                            + particles_.uy[p] * particles_.uy[p]
                            + particles_.uz[p] * particles_.uz[p];
            ion_rest += particles_.mass * particles_.w[p];
            ion_kinetic += particles_.mass * particles_.w[p]
                         * (std::sqrt(1.0 + u2) - 1.0);
        }

        double field_energy = 0.0;
        for (std::size_t i = fields_.nghost;
             i < fields_.nghost + fields_.nx(); ++i) {
            for (std::size_t k = 0; k < 6; ++k) {
                field_energy += 0.5 * fields_.EB[i][k] * fields_.EB[i][k];
            }
        }

        py::dict result;
        result["ion_rest"] = ion_rest;
        result["ion_kinetic"] = ion_kinetic;
        result["field"] = field_energy;
        result["total"] = ion_rest + ion_kinetic + field_energy;
        return result;
    }

    double max_speed() const
    {
        double value = 0.0;
        for (std::size_t p = 0; p < particles_.npart(); ++p) {
            value = std::max(value, std::sqrt(
                particles_.ux[p] * particles_.ux[p]
              + particles_.uy[p] * particles_.uy[p]
              + particles_.uz[p] * particles_.uz[p]));
        }
        return value;
    }

    double max_abs_field() const
    {
        double value = 0.0;
        for (std::size_t i = fields_.nghost;
             i < fields_.nghost + fields_.nx(); ++i) {
            for (double component : fields_.EB[i]) {
                value = std::max(value, std::abs(component));
            }
        }
        return value;
    }

    std::vector<double> density() const
    {
        return std::vector<double>(fields_.N.begin() + fields_.nghost,
                                   fields_.N.begin() + fields_.nghost + fields_.nx());
    }

private:
    hpic::Fields fields_;
    hpic::Particles particles_;
    hpic::Solver solver_;
};

class UserRun {
public:
    UserRun(std::size_t nx, std::size_t particle_capacity, double dt,
            double ion_charge, double ion_mass)
        : fields_(nx, 2), particles_(particle_capacity), solver_(dt),
          dt_(dt), ion_charge_(ion_charge), ion_mass_(ion_mass)
    {
        if (ion_charge <= 0.0 || ion_mass <= 0.0) {
            throw std::invalid_argument("ion charge and mass must be positive");
        }
        particles_.charge = ion_charge;
        particles_.mass = ion_mass;
        clear();
    }

    void clear()
    {
        for (auto& row : fields_.EB) row.fill(0.0);
        for (auto& row : fields_.EB_b) row.fill(0.0);
        std::fill(fields_.N.begin(), fields_.N.end(), 0.0);
        std::fill(fields_.N_b.begin(), fields_.N_b.end(), 0.0);
        for (auto& row : fields_.J_p) row = {0.0, 0.0, 0.0};
        for (auto& row : fields_.J_p_b) row = {0.0, 0.0, 0.0};
        particles_.set_npart(0);
    }

    void set_field(std::size_t cell, double ex, double ey, double ez,
                   double bx, double by, double bz)
    {
        if (cell >= fields_.nx()) {
            throw std::out_of_range("field cell index out of range");
        }
        fields_.EB[fields_.nghost + cell] = {ex, ey, ez, bx, by, bz};
    }

    void add_particle(double x, double ux, double uy, double uz,
                      double weight = 1.0)
    {
        const std::size_t p = particles_.npart();
        if (p >= particles_.capacity()) {
            throw std::out_of_range("particle capacity exceeded");
        }
        particles_.id[p] = p;
        particles_.x[p] = x;
        particles_.ux[p] = ux;
        particles_.uy[p] = uy;
        particles_.uz[p] = uz;
        particles_.w[p] = weight;
        particles_.x_b[p] = x;
        particles_.ux_b[p] = ux;
        particles_.uy_b[p] = uy;
        particles_.uz_b[p] = uz;
        particles_.set_npart(p + 1);
    }

    void deposit_particles() { hpic::deposit(particles_, fields_); }
    void step() { solver_(fields_, particles_); }

    void initialize_maxwellian(std::size_t particles_per_cell,
                               double ion_temperature,
                               double electron_temperature,
                               double pe_gamma = 5.0 / 3.0,
                               std::uint64_t seed = 12345,
                               double drift_ux = 0.0,
                               double drift_uy = 0.0,
                               double drift_uz = 0.0)
    {
        if (electron_temperature < 0.0 || pe_gamma <= 0.0) {
            throw std::invalid_argument("electron temperature and gamma are invalid");
        }
        hpic::pgen::uniform_maxwellian_plasma(
            fields_, particles_, particles_per_cell, ion_temperature,
            ion_charge_, ion_mass_, seed, drift_ux, drift_uy, drift_uz);
        const double initial_ne = ion_charge_; // uniform N_i = 1
        const double pe_k = electron_temperature
                          / std::pow(initial_ne, pe_gamma);
        pe_k_ = pe_k;
        solver_ = hpic::Solver(dt_, 0.0, 0.0, pe_k, pe_gamma);
        ion_temperature_ = ion_temperature;
        electron_temperature_ = electron_temperature;
        pe_gamma_ = pe_gamma;
    }

    void initialize_counterstream(std::size_t particles_per_cell_per_beam,
                                  double ion_temperature,
                                  double electron_temperature,
                                  double drift_ux,
                                  double density_perturbation = 0.01,
                                  std::size_t perturbation_mode = 1,
                                  double pe_gamma = 5.0 / 3.0,
                                  std::uint64_t seed = 12345)
    {
        if (electron_temperature < 0.0 || pe_gamma <= 0.0) {
            throw std::invalid_argument("electron temperature and gamma are invalid");
        }
        hpic::pgen::counterstreaming_ions(
            fields_, particles_, particles_per_cell_per_beam,
            ion_temperature, drift_ux, ion_charge_, ion_mass_,
            density_perturbation, perturbation_mode, seed);
        const double initial_ne = ion_charge_;
        const double pe_k = electron_temperature
                          / std::pow(initial_ne, pe_gamma);
        pe_k_ = pe_k;
        solver_ = hpic::Solver(dt_, 0.0, 0.0, pe_k, pe_gamma);
        ion_temperature_ = ion_temperature;
        electron_temperature_ = electron_temperature;
        pe_gamma_ = pe_gamma;
    }

    double ion_temperature() const { return ion_temperature_; }
    double electron_temperature() const { return electron_temperature_; }
    double pe_gamma() const { return pe_gamma_; }

    void run(std::size_t steps)
    {
        for (std::size_t i = 0; i < steps; ++i) step();
    }

    std::vector<std::array<double, 6>> field_state() const
    {
        return std::vector<std::array<double, 6>>(
            fields_.EB.begin() + fields_.nghost,
            fields_.EB.begin() + fields_.nghost + fields_.nx());
    }

    std::vector<std::array<double, 5>> particle_state() const
    {
        std::vector<std::array<double, 5>> state;
        state.reserve(particles_.npart());
        for (std::size_t p = 0; p < particles_.npart(); ++p) {
            state.push_back({particles_.x[p], particles_.ux[p],
                             particles_.uy[p], particles_.uz[p],
                             particles_.w[p]});
        }
        return state;
    }

    std::vector<double> density() const
    {
        return std::vector<double>(fields_.N.begin() + fields_.nghost,
                                   fields_.N.begin() + fields_.nghost + fields_.nx());
    }

    py::dict energy() const
    {
        double rest = 0.0;
        double kinetic = 0.0;
        for (std::size_t p = 0; p < particles_.npart(); ++p) {
            const double u2 = particles_.ux[p] * particles_.ux[p]
                            + particles_.uy[p] * particles_.uy[p]
                            + particles_.uz[p] * particles_.uz[p];
            rest += particles_.mass * particles_.w[p];
            kinetic += particles_.mass * particles_.w[p]
                     * (std::sqrt(1.0 + u2) - 1.0);
        }
        double field = 0.0;
        double electron_internal = 0.0;
        for (std::size_t i = fields_.nghost;
             i < fields_.nghost + fields_.nx(); ++i) {
            for (double component : fields_.EB[i]) field += 0.5 * component * component;
            if (pe_gamma_ != 1.0) {
                const double ne = ion_charge_ * fields_.N[i];
                electron_internal += pe_k_ * std::pow(std::max(ne, 0.0), pe_gamma_)
                                   / (pe_gamma_ - 1.0);
            }
        }
        py::dict result;
        result["ion_rest"] = rest;
        result["ion_kinetic"] = kinetic;
        result["electron_internal"] = electron_internal;
        result["field"] = field;
        result["total"] = rest + kinetic + electron_internal + field;
        return result;
    }

private:
    hpic::Fields fields_;
    hpic::Particles particles_;
    hpic::Solver solver_;
    double dt_;
    double ion_charge_;
    double ion_mass_;
    double ion_temperature_ = 0.0;
    double electron_temperature_ = 0.0;
    double pe_gamma_ = 5.0 / 3.0;
    double pe_k_ = 0.0;
};

PYBIND11_MODULE(_hpic_test, module)
{
    py::class_<ColdPlasmaRun>(module, "ColdPlasmaRun")
        .def(py::init<std::size_t, std::size_t, double, double, double,
                      double, double, double>(),
             py::arg("nx"), py::arg("particles_per_cell"), py::arg("dt"),
             py::arg("ion_charge") = 1.0, py::arg("ion_mass") = 1.0,
             py::arg("drift_ux") = 0.0, py::arg("drift_uy") = 0.0,
             py::arg("drift_uz") = 0.0)
        .def("run", &ColdPlasmaRun::run)
        .def("energy", &ColdPlasmaRun::energy)
        .def("max_speed", &ColdPlasmaRun::max_speed)
        .def("max_abs_field", &ColdPlasmaRun::max_abs_field)
        .def("density", &ColdPlasmaRun::density);

    py::class_<UserRun>(module, "UserRun")
        .def(py::init<std::size_t, std::size_t, double, double, double>(),
             py::arg("nx"), py::arg("particle_capacity"), py::arg("dt"),
             py::arg("ion_charge") = 1.0, py::arg("ion_mass") = 1.0)
        .def("clear", &UserRun::clear)
        .def("set_field", &UserRun::set_field,
             py::arg("cell"), py::arg("ex"), py::arg("ey"), py::arg("ez"),
             py::arg("bx"), py::arg("by"), py::arg("bz"))
        .def("add_particle", &UserRun::add_particle,
             py::arg("x"), py::arg("ux"), py::arg("uy"), py::arg("uz"),
             py::arg("weight") = 1.0)
        .def("deposit", &UserRun::deposit_particles)
        .def("initialize_maxwellian", &UserRun::initialize_maxwellian,
             py::arg("particles_per_cell"), py::arg("ion_temperature"),
             py::arg("electron_temperature"), py::arg("pe_gamma") = 5.0 / 3.0,
             py::arg("seed") = 12345, py::arg("drift_ux") = 0.0,
             py::arg("drift_uy") = 0.0, py::arg("drift_uz") = 0.0)
        .def("initialize_counterstream", &UserRun::initialize_counterstream,
             py::arg("particles_per_cell_per_beam"),
             py::arg("ion_temperature"), py::arg("electron_temperature"),
             py::arg("drift_ux"), py::arg("density_perturbation") = 0.01,
             py::arg("perturbation_mode") = 1,
             py::arg("pe_gamma") = 5.0 / 3.0,
             py::arg("seed") = 12345)
        .def_property_readonly("ion_temperature", &UserRun::ion_temperature)
        .def_property_readonly("electron_temperature", &UserRun::electron_temperature)
        .def_property_readonly("pe_gamma", &UserRun::pe_gamma)
        .def("step", &UserRun::step)
        .def("run", &UserRun::run)
        .def("fields", &UserRun::field_state)
        .def("particles", &UserRun::particle_state)
        .def("density", &UserRun::density)
        .def("energy", &UserRun::energy);
}
