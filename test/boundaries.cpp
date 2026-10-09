#include <Kokkos_Core.hpp>
#include <cassert>
#include "../containers/particles.hpp"
#include "../kernels/boundaries.hpp"

using namespace hpic;

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    {
        Particles<Dim::_1D> particles(1, 1, 1.0, 1.0);
        auto tag = Kokkos::create_mirror_view(particles.tag);
        auto i1 = Kokkos::create_mirror_view(particles.i1);
        auto di1 = Kokkos::create_mirror_view(particles.di1);
        auto u1 = Kokkos::create_mirror_view(particles.u1);

        tag(0) = alive;
        i1(0) = 2;
        di1(0) = 0.5;
        u1(0) = 1.0;
        Kokkos::deep_copy(particles.tag, tag);
        Kokkos::deep_copy(particles.i1, i1);
        Kokkos::deep_copy(particles.di1, di1);
        Kokkos::deep_copy(particles.u1, u1);

        boundaries::Boundaries<Dim::_1D> boundary(
            {reflect, absorb, absorb, absorb, absorb, absorb}
        );
        boundary.apply(particles, {3});
        Kokkos::fence();

        tag = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.tag);
        i1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.i1);
        di1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.di1);
        u1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.u1);
        assert(tag(0) == alive);
        assert(i1(0) == 2);
        assert(di1(0) == 0.5);
        assert(u1(0) == 1.0);
    }
    Kokkos::finalize();
    return 0;
}
