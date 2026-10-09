#ifndef PGEN_HPP
#define PGEN_HPP

#include <Kokkos_Core.hpp>
#include "../../containers/domain.hpp"
#include "../../simulation/parameters.hpp"

namespace hpic {
namespace pgen {

template <Dimension D>
void init_fields(Domain<D>& domain, const Parameters&)
{
    Kokkos::deep_copy(domain.fields.EB, 0.0);
}

template <Dimension D>
void init_particles(Domain<D>& domain, const Parameters&)
{
    const npart_t npart = domain.particles.npart;
    auto tag = domain.particles.tag;
    auto u1 = domain.particles.u1;
    auto u2 = domain.particles.u2;
    auto u3 = domain.particles.u3;

    Kokkos::parallel_for("init_particles", npart, KOKKOS_LAMBDA(const npart_t p) {
        tag(p) = alive;
        u1(p) = 0.0;
        u2(p) = 0.0;
        u3(p) = 0.0;
    });

    if constexpr(D == Dim::_1D){
        auto i1 = domain.particles.i1;
        auto di1 = domain.particles.di1;
        Kokkos::parallel_for("init_position", npart, KOKKOS_LAMBDA(const npart_t p) {
            i1(p) = 0.0;
            di1(p) = 0.0;
        });
    } else if constexpr(D == Dim::_2D){
        auto i1 = domain.particles.i1;
        auto i2 = domain.particles.i2;
        auto di1 = domain.particles.di1;
        auto di2 = domain.particles.di2;
        Kokkos::parallel_for("init_position", npart, KOKKOS_LAMBDA(const npart_t p) {
            i1(p) = 0.0; i2(p) = 0.0;
            di1(p) = 0.0; di2(p) = 0.0;
        });
    } else {
        auto i1 = domain.particles.i1;
        auto i2 = domain.particles.i2;
        auto i3 = domain.particles.i3;
        auto di1 = domain.particles.di1;
        auto di2 = domain.particles.di2;
        auto di3 = domain.particles.di3;
        Kokkos::parallel_for("init_position", npart, KOKKOS_LAMBDA(const npart_t p) {
            i1(p) = 0.0; i2(p) = 0.0; i3(p) = 0.0;
            di1(p) = 0.0; di2(p) = 0.0; di3(p) = 0.0;
        });
    }
}

template <Dimension D>
void poststep(Domain<D>&, const Parameters&, int)
{}

}
}

#endif
