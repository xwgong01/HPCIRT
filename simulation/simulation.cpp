#include <Kokkos_Core.hpp>
#include <array>
#include <iostream>
#include "simulation.hpp"
#include "../containers/domain.hpp"
#include "../kernels/boundaries.hpp"
#include "../kernels/boundary_config.hpp"
#include "../kernels/field_boundaries.hpp"
#include "../kernels/pusher.hpp"
#include "../kernels/range.hpp"
#include "../kernels/compact.hpp"
#include "../io/hdf5_writer.hpp"
#include "../pgen/periodic_2d_box/pgen.hpp"

namespace hpic {
namespace simulation {

template <Dimension D>
void run(const Parameters& params)
{
    const auto ncells = params.get<std::vector<int>>("simulation.resolution");
    const auto extent = params.get<std::vector<real_t>>("simulation.extent");
    const auto origin = params.get<std::vector<real_t>>(
        "simulation.origin", std::vector<real_t>(ncells.size(), 0.0));
    const real_t dt = params.get<real_t>("simulation.dt");
    const int nsteps = params.get<int>("simulation.nsteps");
    const npart_t nmax = params.get<npart_t>("particles.nmax");
    const npart_t npart = params.get<npart_t>("particles.npart", nmax);
    const real_t mass = params.get<real_t>("particles.mass");
    const real_t charge = params.get<real_t>("particles.charge");
    Domain<D> domain(
        nmax, npart, mass, charge, ncells, extent, origin
    );

    const auto particle_boundary = boundary_config::particles<D>(params);
    const auto field_boundary = boundary_config::fields<D>(params);

    pgen::init_fields(domain, params);
    field_boundary::apply(domain.fields, domain.mesh, field_boundary);
    auto initializer = pgen::init_particles(domain, params);
    RangeActivePrtls init_range(0, domain.particles.npart);
    Kokkos::parallel_for("init_particles", init_range, initializer);
    Kokkos::fence();

    io::Writer<D> writer(params);
    writer.write(0, 0.0, domain);

    boundaries::Boundaries<D> boundaries(
        domain.particles, particle_boundary, domain.mesh.cells());

    for (int step = 0; step < nsteps; ++step) {
        RangeActivePrtls range(0, domain.particles.npart);
        field_boundary::apply(domain.fields, domain.mesh, field_boundary);
        pusher::Pusher<D> formal_pusher(
            dt, domain.particles, domain.fields, pusher::formal);
        Kokkos::parallel_for("push_and_boundary", range,
            KOKKOS_LAMBDA(const npart_t p) {
                formal_pusher(p);
                boundaries(p);
            });
        Kokkos::fence();

        CompactParticles<D> compact(domain.particles);
        Kokkos::parallel_for("compact_particles", range, compact);
        Kokkos::fence();
        domain.particles.npart = compact.count();
        compact.copy_back();
        pgen::poststep(domain, params, step);
        writer.write(step + 1, (step + 1) * dt, domain);
    }
}

}
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: simulation <params.toml>\n";
        return 1;
    }

    Kokkos::initialize(argc, argv);
    {
        hpic::Parameters params(argv[1]);
        const auto resolution = params.get<std::vector<int>>(
            "simulation.resolution");
        switch (resolution.size()) {
            case 1: hpic::simulation::run<hpic::Dim::_1D>(params); break;
            case 2: hpic::simulation::run<hpic::Dim::_2D>(params); break;
            case 3: hpic::simulation::run<hpic::Dim::_3D>(params); break;
            default: return 1;
        }
    }
    Kokkos::finalize();
    return 0;
}
