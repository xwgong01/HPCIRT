#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "../include/pgen.hpp"
#include "../include/solver.hpp"

#include <algorithm>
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
}
