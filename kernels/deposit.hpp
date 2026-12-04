#ifndef DEPOSIT_HPP
#define DEPOSIT_HPP

#include <Kokkos_Core.hpp>

#include <cmath>

#include "../containers/domain.hpp"

namespace hpic {
namespace deposit {

template <Dimension D>
void clear(Domain<D>& domain)
{
    Kokkos::deep_copy(domain.fields.rho, 0.0);
    Kokkos::deep_copy(domain.fields.J, 0.0);
}

template <Dimension D>
class CIC
{
    public:
    explicit CIC(Domain<D>& domain):
        particles {domain.particles},
        rho {domain.fields.rho},
        J {domain.fields.J},
        n1 {domain.mesh.cells()[0]},
        n2 {domain.mesh.cells()[1]},
        g1 {domain.mesh.ghosts()[0]},
        g2 {domain.mesh.ghosts()[1]},
        volume {domain.mesh.cell_width(0) * domain.mesh.cell_width(1)},
        charge {domain.particles.charge}
    {}

    KOKKOS_FUNCTION
    void operator()(const npart_t p) const
    {
        if (particles.tag(p) == dead) {
            return;
        }

        real_t x = particles.i1(p) + particles.di1(p);
        real_t y = particles.i2(p) + particles.di2(p);
        x -= floor(x / n1) * n1;
        y -= floor(y / n2) * n2;
        if (x < 0.0) x += n1;
        if (y < 0.0) y += n2;

        const int x0 = static_cast<int>(floor(x));
        const int y0 = static_cast<int>(floor(y));
        const int x1 = (x0 + 1) % n1;
        const int y1 = (y0 + 1) % n2;
        const real_t wx = x - x0;
        const real_t wy = y - y0;
        const real_t gamma = sqrt(
            1.0 + particles.u1(p) * particles.u1(p)
            + particles.u2(p) * particles.u2(p)
            + particles.u3(p) * particles.u3(p));
        const real_t current[3] {
            charge * particles.u1(p) / gamma / volume,
            charge * particles.u2(p) / gamma / volume,
            charge * particles.u3(p) / gamma / volume
        };
        const real_t charge_density = charge / volume;

        add(x0, y0, (1.0 - wx) * (1.0 - wy), charge_density, current);
        add(x1, y0, wx * (1.0 - wy), charge_density, current);
        add(x0, y1, (1.0 - wx) * wy, charge_density, current);
        add(x1, y1, wx * wy, charge_density, current);
    }

    private:
    Particles<D>& particles;
    array_t<real_t**> rho;
    array_t<real_t***> J;
    int n1;
    int n2;
    int g1;
    int g2;
    real_t volume;
    real_t charge;

    KOKKOS_INLINE_FUNCTION
    void add(
        int i,
        int j,
        real_t weight,
        real_t charge_density,
        const real_t current[3]
    ) const
    {
        const int ii = i + g1;
        const int jj = j + g2;
        Kokkos::atomic_add(&rho(ii, jj), charge_density * weight);
        for (int component = 0; component < 3; ++component) {
            Kokkos::atomic_add(
                &J(ii, jj, component), current[component] * weight);
        }
    }
};

template <Dimension D>
void current(Domain<D>& domain)
{
    clear(domain);
    if constexpr(D == Dim::_2D) {
        CIC<D> kernel(domain);
        Kokkos::parallel_for(
            "deposit_charge_current", domain.particles.npart, kernel);
        Kokkos::fence();
    }
}

} // namespace deposit
} // namespace hpic

#endif
