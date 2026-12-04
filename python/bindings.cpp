#include <Kokkos_Core.hpp>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <type_traits>
#include <variant>

#include "containers/domain.hpp"
#include "kernels/boundaries.hpp"
#include "kernels/boundary_config.hpp"
#include "kernels/compact.hpp"
#include "kernels/deposit.hpp"
#include "kernels/field_boundaries.hpp"
#include "kernels/pusher.hpp"
#include "kernels/range.hpp"
#include "pgen/periodic_2d_box/pgen.hpp"
#include "simulation/parameters.hpp"
#include "simulation/simulation.hpp"

namespace py = pybind11;
using namespace hpic;

template <Dimension D>
class Simulator {
public:
    explicit Simulator(const std::string& filename):
        params {filename},
        domain {make_domain(params)}
    {}

    void initialize()
    {
        const auto particle_boundary = boundary_config::particles<D>(params);
        const auto field_boundary_values = boundary_config::fields<D>(params);
        pgen::init_fields(domain, params);
        field_boundary::apply(domain.fields, domain.mesh, field_boundary_values);
        auto initializer = pgen::init_particles(domain, params);
        Kokkos::parallel_for(
            "python_init_particles",
            RangeActivePrtls(0, domain.particles.npart),
            initializer);
        Kokkos::fence();
        deposit_particles();
        initialized = true;
        step_number = 0;
    }

    void set_particles(
        py::array_t<real_t> positions,
        py::array_t<real_t> momenta
    )
    {
        if (positions.ndim() != 2 || positions.shape(1) != 3 ||
            momenta.ndim() != 2 || momenta.shape(1) != 3 ||
            positions.shape(0) != momenta.shape(0)) {
            throw std::runtime_error(
                "positions and momenta must have shape (npart, 3)");
        }

        const npart_t count = static_cast<npart_t>(positions.shape(0));
        if (count > domain.particles.nmax) {
            throw std::runtime_error("too many particles");
        }

        auto position = positions.unchecked<2>();
        auto momentum = momenta.unchecked<2>();
        auto tag = Kokkos::create_mirror_view(domain.particles.tag);
        auto u1 = Kokkos::create_mirror_view(domain.particles.u1);
        auto u2 = Kokkos::create_mirror_view(domain.particles.u2);
        auto u3 = Kokkos::create_mirror_view(domain.particles.u3);
        auto i1 = Kokkos::create_mirror_view(domain.particles.i1);
        auto di1 = Kokkos::create_mirror_view(domain.particles.di1);

        const auto& origin = domain.mesh.origins();
        auto split = [](real_t value, int cells, real_t origin_value,
                        real_t width, real_t& index, real_t& fraction) {
            real_t coordinate = (value - origin_value) / width;
            coordinate -= floor(coordinate / cells) * cells;
            if (coordinate < 0.0) coordinate += cells;
            index = floor(coordinate);
            fraction = coordinate - index;
        };

        for (npart_t p = 0; p < domain.particles.nmax; ++p) {
            tag(p) = p < count ? alive : dead;
        }
        for (npart_t p = 0; p < count; ++p) {
            u1(p) = momentum(p, 0);
            u2(p) = momentum(p, 1);
            u3(p) = momentum(p, 2);
            split(position(p, 0), domain.mesh.cells()[0], origin[0],
                domain.mesh.cell_width(0), i1(p), di1(p));
        }

        Kokkos::deep_copy(domain.particles.tag, tag);
        Kokkos::deep_copy(domain.particles.u1, u1);
        Kokkos::deep_copy(domain.particles.u2, u2);
        Kokkos::deep_copy(domain.particles.u3, u3);
        Kokkos::deep_copy(domain.particles.i1, i1);
        Kokkos::deep_copy(domain.particles.di1, di1);

        if constexpr (D == Dim::_2D || D == Dim::_3D) {
            auto i2 = Kokkos::create_mirror_view(domain.particles.i2);
            auto di2 = Kokkos::create_mirror_view(domain.particles.di2);
            for (npart_t p = 0; p < count; ++p) {
                split(position(p, 1), domain.mesh.cells()[1], origin[1],
                    domain.mesh.cell_width(1), i2(p), di2(p));
            }
            Kokkos::deep_copy(domain.particles.i2, i2);
            Kokkos::deep_copy(domain.particles.di2, di2);
        }
        if constexpr (D == Dim::_3D) {
            auto i3 = Kokkos::create_mirror_view(domain.particles.i3);
            auto di3 = Kokkos::create_mirror_view(domain.particles.di3);
            for (npart_t p = 0; p < count; ++p) {
                split(position(p, 2), domain.mesh.cells()[2], origin[2],
                    domain.mesh.cell_width(2), i3(p), di3(p));
            }
            Kokkos::deep_copy(domain.particles.i3, i3);
            Kokkos::deep_copy(domain.particles.di3, di3);
        }

        domain.particles.npart = count;
        initialized = true;
        deposit_particles();
    }

    void deposit()
    {
        if (!initialized) initialize();
        deposit_particles();
    }

    void step()
    {
        if (!initialized) {
            initialize();
        }

        const real_t dt = params.get<real_t>("simulation.dt");
        RangeActivePrtls range(0, domain.particles.npart);
        const auto particle_boundary = boundary_config::particles<D>(params);
        const auto field_boundary_values = boundary_config::fields<D>(params);

        field_boundary::apply(domain.fields, domain.mesh, field_boundary_values);

        pusher::Pusher<D> formal(
            dt, domain.particles, domain.fields, pusher::formal);
        boundaries::Boundaries<D> boundaries(
            domain.particles,
            particle_boundary,
            domain.mesh.cells());
        Kokkos::parallel_for(
            "python_formal_and_boundary",
            range,
            KOKKOS_LAMBDA(const npart_t p) {
                formal(p);
                boundaries(p);
            });
        Kokkos::fence();

        CompactParticles<D> compact(domain.particles);
        Kokkos::parallel_for("python_compact_particles", range, compact);
        Kokkos::fence();
        domain.particles.npart = compact.count();
        compact.copy_back();
        pgen::poststep(domain, params, step_number);
        deposit_particles();
        ++step_number;
    }

    py::dict particles() const
    {
        Kokkos::fence();
        const npart_t count = domain.particles.npart;
        py::array_t<real_t> position({count, 3});
        py::array_t<real_t> momentum({count, 3});
        auto position_out = position.mutable_unchecked<2>();
        auto momentum_out = momentum.mutable_unchecked<2>();

        auto i1 = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), domain.particles.i1);
        auto di1 = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), domain.particles.di1);
        auto u1 = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), domain.particles.u1);
        auto u2 = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), domain.particles.u2);
        auto u3 = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), domain.particles.u3);

        const auto& origin = domain.mesh.origins();
        for (npart_t p = 0; p < count; ++p) {
            position_out(p, 0) = origin[0] +
                (i1(p) + di1(p)) * domain.mesh.cell_width(0);
            position_out(p, 1) = 0.0;
            position_out(p, 2) = 0.0;
            momentum_out(p, 0) = u1(p);
            momentum_out(p, 1) = u2(p);
            momentum_out(p, 2) = u3(p);
        }

        if constexpr (D == Dim::_2D || D == Dim::_3D) {
            auto i2 = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), domain.particles.i2);
            auto di2 = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), domain.particles.di2);
            for (npart_t p = 0; p < count; ++p) {
                position_out(p, 1) = origin[1] +
                    (i2(p) + di2(p)) * domain.mesh.cell_width(1);
            }
        }

        if constexpr (D == Dim::_3D) {
            auto i3 = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), domain.particles.i3);
            auto di3 = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), domain.particles.di3);
            for (npart_t p = 0; p < count; ++p) {
                position_out(p, 2) = origin[2] +
                    (i3(p) + di3(p)) * domain.mesh.cell_width(2);
            }
        }

        py::dict result;
        result["position"] = std::move(position);
        result["momentum"] = std::move(momentum);
        return result;
    }

    py::dict fields() const
    {
        Kokkos::fence();
        auto eb = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), domain.fields.EB);
        const auto& cells = domain.mesh.cells();
        const auto& ghosts = domain.mesh.ghosts();

        py::dict result;
        if constexpr (D == Dim::_1D) {
            py::array_t<real_t> electric({cells[0], 3});
            py::array_t<real_t> magnetic({cells[0], 3});
            auto e = electric.mutable_unchecked<2>();
            auto b = magnetic.mutable_unchecked<2>();
            for (int i = 0; i < cells[0]; ++i) {
                for (int component = 0; component < 3; ++component) {
                    e(i, component) = eb(i + ghosts[0], component);
                    b(i, component) = eb(i + ghosts[0], component + 3);
                }
            }
            result["E"] = std::move(electric);
            result["B"] = std::move(magnetic);
        } else if constexpr (D == Dim::_2D) {
            py::array_t<real_t> electric({cells[0], cells[1], 3});
            py::array_t<real_t> magnetic({cells[0], cells[1], 3});
            auto e = electric.mutable_unchecked<3>();
            auto b = magnetic.mutable_unchecked<3>();
            for (int i = 0; i < cells[0]; ++i) {
                for (int j = 0; j < cells[1]; ++j) {
                    for (int component = 0; component < 3; ++component) {
                        e(i, j, component) =
                            eb(i + ghosts[0], j + ghosts[1], component);
                        b(i, j, component) =
                            eb(i + ghosts[0], j + ghosts[1], component + 3);
                    }
                }
            }
            result["E"] = std::move(electric);
            result["B"] = std::move(magnetic);
        } else {
            py::array_t<real_t> electric({cells[0], cells[1], cells[2], 3});
            py::array_t<real_t> magnetic({cells[0], cells[1], cells[2], 3});
            auto e = electric.mutable_unchecked<4>();
            auto b = magnetic.mutable_unchecked<4>();
            for (int i = 0; i < cells[0]; ++i) {
                for (int j = 0; j < cells[1]; ++j) {
                    for (int k = 0; k < cells[2]; ++k) {
                        for (int component = 0; component < 3; ++component) {
                            e(i, j, k, component) = eb(
                                i + ghosts[0], j + ghosts[1], k + ghosts[2],
                                component);
                            b(i, j, k, component) = eb(
                                i + ghosts[0], j + ghosts[1], k + ghosts[2],
                                component + 3);
                        }
                    }
                }
            }
            result["E"] = std::move(electric);
            result["B"] = std::move(magnetic);
        }
        py::dict density_current = densities();
        result["rho"] = density_current["rho"];
        result["J"] = density_current["J"];
        return result;
    }

    py::dict densities() const
    {
        Kokkos::fence();
        auto rho = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), domain.fields.rho);
        auto J = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), domain.fields.J);
        const auto& cells = domain.mesh.cells();
        const auto& ghosts = domain.mesh.ghosts();
        py::dict result;

        if constexpr (D == Dim::_1D) {
            py::array_t<real_t> charge({cells[0]});
            py::array_t<real_t> current({cells[0], 3});
            auto charge_out = charge.mutable_unchecked<1>();
            auto current_out = current.mutable_unchecked<2>();
            for (int i = 0; i < cells[0]; ++i) {
                charge_out(i) = rho(i + ghosts[0]);
                for (int component = 0; component < 3; ++component) {
                    current_out(i, component) = J(i + ghosts[0], component);
                }
            }
            result["rho"] = std::move(charge);
            result["J"] = std::move(current);
        } else if constexpr (D == Dim::_2D) {
            py::array_t<real_t> charge({cells[0], cells[1]});
            py::array_t<real_t> current({cells[0], cells[1], 3});
            auto charge_out = charge.mutable_unchecked<2>();
            auto current_out = current.mutable_unchecked<3>();
            for (int i = 0; i < cells[0]; ++i) {
                for (int j = 0; j < cells[1]; ++j) {
                    charge_out(i, j) = rho(i + ghosts[0], j + ghosts[1]);
                    for (int component = 0; component < 3; ++component) {
                        current_out(i, j, component) =
                            J(i + ghosts[0], j + ghosts[1], component);
                    }
                }
            }
            result["rho"] = std::move(charge);
            result["J"] = std::move(current);
        } else {
            py::array_t<real_t> charge({cells[0], cells[1], cells[2]});
            py::array_t<real_t> current({cells[0], cells[1], cells[2], 3});
            auto charge_out = charge.mutable_unchecked<3>();
            auto current_out = current.mutable_unchecked<4>();
            for (int i = 0; i < cells[0]; ++i) {
                for (int j = 0; j < cells[1]; ++j) {
                    for (int k = 0; k < cells[2]; ++k) {
                        charge_out(i, j, k) = rho(
                            i + ghosts[0], j + ghosts[1], k + ghosts[2]);
                        for (int component = 0; component < 3; ++component) {
                            current_out(i, j, k, component) = J(
                                i + ghosts[0], j + ghosts[1], k + ghosts[2], component);
                        }
                    }
                }
            }
            result["rho"] = std::move(charge);
            result["J"] = std::move(current);
        }
        return result;
    }

private:
    void deposit_particles()
    {
        deposit::current(domain);
        const auto field_boundary_values = boundary_config::fields<D>(params);
        field_boundary::apply(domain.fields, domain.mesh, field_boundary_values);
    }

    static Domain<D> make_domain(const Parameters& params)
    {
        const auto cells = params.get<std::vector<int>>("simulation.resolution");
        const auto extent = params.get<std::vector<real_t>>("simulation.extent");
        const auto origin = params.get<std::vector<real_t>>(
            "simulation.origin", std::vector<real_t>(cells.size(), 0.0));
        const auto nmax = params.get<npart_t>("particles.nmax");
        const auto npart = params.get<npart_t>("particles.npart", nmax);
        const auto mass = params.get<real_t>("particles.mass");
        const auto charge = params.get<real_t>("particles.charge");
        return Domain<D>(nmax, npart, mass, charge, cells, extent, origin);
    }

    Parameters params;
    Domain<D> domain;
    bool initialized = false;
    int step_number = 0;
};

using SimulatorVariant = std::variant<
    std::monostate,
    Simulator<Dim::_1D>,
    Simulator<Dim::_2D>,
    Simulator<Dim::_3D>>;

class PySimulation {
public:
    explicit PySimulation(const std::string& filename)
    {
        Parameters params(filename);
        const auto resolution = params.get<std::vector<int>>(
            "simulation.resolution");
        switch (resolution.size()) {
            case 1:
                simulator.emplace<Simulator<Dim::_1D>>(filename);
                break;
            case 2:
                simulator.emplace<Simulator<Dim::_2D>>(filename);
                break;
            case 3:
                simulator.emplace<Simulator<Dim::_3D>>(filename);
                break;
            default:
                throw std::runtime_error("resolution must have 1, 2, or 3 dimensions");
        }
    }

    void initialize()
    {
        std::visit([](auto& value) {
            using T = std::decay_t<decltype(value)>;
            if constexpr (!std::is_same_v<T, std::monostate>) {
                value.initialize();
            }
        }, simulator);
    }

    void step()
    {
        py::gil_scoped_release release;
        std::visit([](auto& value) {
            using T = std::decay_t<decltype(value)>;
            if constexpr (!std::is_same_v<T, std::monostate>) {
                value.step();
            }
        }, simulator);
    }

    void set_particles(
        py::array_t<real_t> positions,
        py::array_t<real_t> momenta
    )
    {
        std::visit([&](auto& value) {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                throw std::runtime_error("simulation is not initialized");
            } else {
                value.set_particles(positions, momenta);
            }
        }, simulator);
    }

    void deposit()
    {
        py::gil_scoped_release release;
        std::visit([](auto& value) {
            using T = std::decay_t<decltype(value)>;
            if constexpr (!std::is_same_v<T, std::monostate>) {
                value.deposit();
            }
        }, simulator);
    }

    py::dict particles() const
    {
        return std::visit([](const auto& value) -> py::dict {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                throw std::runtime_error("simulation is not initialized");
            } else {
                return value.particles();
            }
        }, simulator);
    }

    py::dict fields() const
    {
        return std::visit([](const auto& value) -> py::dict {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                throw std::runtime_error("simulation is not initialized");
            } else {
                return value.fields();
            }
        }, simulator);
    }

private:
    SimulatorVariant simulator;
};

static std::unique_ptr<Kokkos::ScopeGuard> kokkos_guard;

PYBIND11_MODULE(hpic, module)
{
    kokkos_guard = std::make_unique<Kokkos::ScopeGuard>();

    py::class_<PySimulation>(module, "Simulation")
        .def(py::init<const std::string&>())
        .def("initialize", &PySimulation::initialize)
        .def("step", &PySimulation::step)
        .def("set_particles", &PySimulation::set_particles)
        .def("deposit", &PySimulation::deposit)
        .def("particles", &PySimulation::particles)
        .def("fields", &PySimulation::fields);
}
