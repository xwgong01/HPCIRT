#ifndef COMPACT_HPP
#define COMPACT_HPP

#include <Kokkos_Core.hpp>
#include "../containers/particles.hpp"

namespace hpic {

template <Dimension D>
class CompactParticles {
    public:
    explicit CompactParticles(Particles<D>& particles):
        particles {particles}, counter {"active_particle_count", 1},
        tag {"tag_compact", particles.nmax},
        u1 {"u1_compact", particles.nmax},
        u2 {"u2_compact", particles.nmax},
        u3 {"u3_compact", particles.nmax}
    {
        Kokkos::deep_copy(counter, 0);
        allocate_positions();
    }

    KOKKOS_FUNCTION
    void operator()(const npart_t p) const
    {
        if (particles.tag(p) == dead) return;
        const npart_t q = Kokkos::atomic_fetch_add(counter.data(), 1);
        tag(q) = alive;
        u1(q) = particles.u1(p);
        u2(q) = particles.u2(p);
        u3(q) = particles.u3(p);
        copy_positions(p, q);
    }

    npart_t count()
    {
        auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), counter);
        return host(0);
    }

    void copy_back()
    {
        Kokkos::deep_copy(particles.tag, tag);
        Kokkos::deep_copy(particles.u1, u1);
        Kokkos::deep_copy(particles.u2, u2);
        Kokkos::deep_copy(particles.u3, u3);
        Kokkos::deep_copy(particles.i1, i1);
        Kokkos::deep_copy(particles.di1, di1);
        if constexpr(D == Dim::_2D || D == Dim::_3D){
            Kokkos::deep_copy(particles.i2, i2);
            Kokkos::deep_copy(particles.di2, di2);
        }
        if constexpr(D == Dim::_3D){
            Kokkos::deep_copy(particles.i3, i3);
            Kokkos::deep_copy(particles.di3, di3);
        }
    }

    private:
    Particles<D>& particles;
    array_t<npart_t*> counter;
    array_t<particle_tags*> tag;
    array_t<real_t*> u1, u2, u3;
    array_t<real_t*> i1, i2, i3;
    array_t<real_t*> di1, di2, di3;

    void allocate_positions()
    {
        i1 = array_t<real_t*>("i1_compact", particles.nmax);
        di1 = array_t<real_t*>("di1_compact", particles.nmax);
        if constexpr(D == Dim::_2D || D == Dim::_3D){
            i2 = array_t<real_t*>("i2_compact", particles.nmax);
            di2 = array_t<real_t*>("di2_compact", particles.nmax);
        }
        if constexpr(D == Dim::_3D){
            i3 = array_t<real_t*>("i3_compact", particles.nmax);
            di3 = array_t<real_t*>("di3_compact", particles.nmax);
        }
    }

    KOKKOS_INLINE_FUNCTION
    void copy_positions(npart_t p, npart_t q) const
    {
        i1(q) = particles.i1(p);
        di1(q) = particles.di1(p);
        if constexpr(D == Dim::_2D || D == Dim::_3D){
            i2(q) = particles.i2(p);
            di2(q) = particles.di2(p);
        }
        if constexpr(D == Dim::_3D){
            i3(q) = particles.i3(p);
            di3(q) = particles.di3(p);
        }
    }
};

}

#endif
