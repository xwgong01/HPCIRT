#include <Kokkos_Core.hpp>
#include <array>
#include <iostream>
#include "simulation.hpp"
#include "../containers/domain.hpp"
#include "../kernels/boundaries.hpp"
#include "../kernels/pusher.hpp"
#include "../pgen/test_push/pgen.hpp"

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

    pgen::init_fields(domain, params);
    pgen::init_particles(domain, params);

    std::array<particle_boundaries, 6> particle_boundary {
        absorb, absorb, absorb, absorb, absorb, absorb
    };
    boundaries::Boundaries<D> boundaries(particle_boundary);
    pusher::Pusher<D> pusher(
        dt,
        domain.particles,
        domain.fields,
        boundaries,
        domain.mesh.cells()
    );

    for (int step = 0; step < nsteps; ++step) {
        pusher.push(pusher::prediction);

        // Update electromagnetic fields here.
        update_fields(domain, params, step);

        pusher.push(pusher::formal);
        pgen::poststep(domain, params, step);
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
