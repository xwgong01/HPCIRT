#include <Kokkos_Core.hpp>
#include <cassert>
#include "../containers/fields.hpp"
#include "../containers/particles.hpp"
#include "../kernels/boundaries.hpp"
#include "../kernels/pusher.hpp"

using namespace hpic;

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    {
        Mesh<Dim::_1D> mesh({2}, {1.0}, {0.0});
        Fields<Dim::_1D> fields(mesh);
        Particles<Dim::_1D> particles(1, 1, 1.0, 1.0);

        auto host_eb = Kokkos::create_mirror_view(fields.EB);
        auto host_i1 = Kokkos::create_mirror_view(particles.i1);
        auto host_u1 = Kokkos::create_mirror_view(particles.u1);
        auto host_u2 = Kokkos::create_mirror_view(particles.u2);
        auto host_u3 = Kokkos::create_mirror_view(particles.u3);

        host_i1(0) = 0;
        host_u1(0) = 0;
        host_u2(0) = 0;
        host_u3(0) = 0;
        host_eb(1, 0) = 1.0;
        host_eb(1, 1) = 0.0;
        host_eb(1, 2) = 0.0;
        host_eb(1, 3) = 0.0;
        host_eb(1, 4) = 0.0;
        host_eb(1, 5) = 0.0;

        Kokkos::deep_copy(fields.EB, host_eb);
        Kokkos::deep_copy(particles.i1, host_i1);
        Kokkos::deep_copy(particles.u1, host_u1);
        Kokkos::deep_copy(particles.u2, host_u2);
        Kokkos::deep_copy(particles.u3, host_u3);

        boundaries::Boundaries<Dim::_1D> boundary(
            particles, {absorb, absorb, absorb, absorb, absorb, absorb}, {2}
        );
        pusher::Pusher<Dim::_1D> pusher(0.1, particles, fields, pusher::formal);
        pusher(0);
        boundary(0);
        Kokkos::fence();

        host_u1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.u1);
        assert(host_u1(0) > 0.0);
    }
    Kokkos::finalize();
    return 0;
}
