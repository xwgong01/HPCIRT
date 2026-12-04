#ifndef PERIODIC_2D_BOX_PGEN_HPP
#define PERIODIC_2D_BOX_PGEN_HPP

#include <Kokkos_Core.hpp>

#include <cmath>

#include "../../containers/domain.hpp"
#include "../../simulation/parameters.hpp"

namespace hpic {
namespace pgen {

template <Dimension D>
void init_fields(Domain<D>& domain, const Parameters& params)
{
    if constexpr(D == Dim::_2D) {
        const real_t ex = params.get<real_t>("pgen.Ex", 0.1);
        const real_t b0 = params.get<real_t>("pgen.B0", 1.0);
        const auto& cells = domain.mesh.cells();
        const auto& ghosts = domain.mesh.ghosts();
        const auto& origin = domain.mesh.origins();
        const real_t dx = domain.mesh.cell_width(0);
        const real_t length = domain.mesh.extents()[0];

        auto host = Kokkos::create_mirror_view(domain.fields.EB);
        for (std::size_t i = 0; i < host.extent(0); ++i) {
            for (std::size_t j = 0; j < host.extent(1); ++j) {
                for (int component = 0; component < 6; ++component) {
                    host(i, j, component) = 0.0;
                }

                if (i >= static_cast<std::size_t>(ghosts[0]) &&
                    i < static_cast<std::size_t>(ghosts[0] + cells[0]) &&
                    j >= static_cast<std::size_t>(ghosts[1]) &&
                    j < static_cast<std::size_t>(ghosts[1] + cells[1])) {
                    const int cell_i = static_cast<int>(i) - ghosts[0];
                    const real_t x = origin[0] + cell_i * dx;
                    host(i, j, 0) = ex;
                    host(i, j, 5) = b0 *
                        sin(2.0 * acos(-1.0) * x / length);
                }
            }
        }
        Kokkos::deep_copy(domain.fields.EB, host);
    } else {
        Kokkos::deep_copy(domain.fields.EB, 0.0);
    }
}

template <Dimension D>
struct ParticleInitializer {
    array_t<particle_tags*> tag;
    array_t<real_t*> i1, i2, i3;
    array_t<real_t*> di1, di2, di3;
    array_t<real_t*> u1, u2, u3;
    int n1;
    int n2;
    int nside;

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
        u3 {domain.particles.u3},
        n1 {domain.mesh.cells()[0]},
        n2 {D == Dim::_1D ? 1 : domain.mesh.cells()[1]},
        nside {static_cast<int>(ceil(sqrt(
            static_cast<real_t>(domain.particles.npart))))}
    {}

    KOKKOS_FUNCTION
    void operator()(const npart_t p) const
    {
        tag(p) = alive;
        u1(p) = 0.0;
        u2(p) = 0.0;
        u3(p) = 0.0;

        if constexpr(D == Dim::_2D) {
            const int ix = p % nside;
            const int iy = p / nside;
            const real_t x = (ix + 0.5) * n1 / nside;
            const real_t y = (iy + 0.5) * n2 / nside;
            i1(p) = floor(x);
            di1(p) = x - i1(p);
            i2(p) = floor(y);
            di2(p) = y - i2(p);
        } else {
            i1(p) = 0.0;
            di1(p) = 0.0;
            if constexpr(D == Dim::_3D) {
                i2(p) = 0.0;
                di2(p) = 0.0;
                i3(p) = 0.0;
                di3(p) = 0.0;
            }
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

} // namespace pgen
} // namespace hpic

#endif
