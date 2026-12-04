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
struct ParticleInitializer {
    array_t<particle_tags*> tag;
    array_t<real_t*> i1, i2, i3;
    array_t<real_t*> di1, di2, di3;
    array_t<real_t*> u1, u2, u3;

    explicit ParticleInitializer(Domain<D>& domain):
        tag {domain.particles.tag},
        i1 {domain.particles.i1},
        i2 {domain.particles.i2},
        i3 {domain.particles.i3},
        di1 {domain.particles.di1},
        di2 {domain.particles.di2},
        di3 {domain.particles.di3},
        u1 {domain.particles.u1},
        u2 {domain.particles.u2},
        u3 {domain.particles.u3}
    {}

    KOKKOS_FUNCTION
    void operator()(const npart_t p) const
    {
        tag(p) = alive;
        u1(p) = 0.0;
        u2(p) = 0.0;
        u3(p) = 0.0;
        i1(p) = 0.0;
        di1(p) = 0.0;
        if constexpr(D == Dim::_2D || D == Dim::_3D){
            i2(p) = 0.0;
            di2(p) = 0.0;
        }
        if constexpr(D == Dim::_3D){
            i3(p) = 0.0;
            di3(p) = 0.0;
        }
    }
};

template <Dimension D>
ParticleInitializer<D> init_particles(Domain<D>& domain, const Parameters&)
{
    return ParticleInitializer<D>(domain);
}

template <Dimension D>
void poststep(Domain<D>&, const Parameters&, int)
{}

}
}

#endif
