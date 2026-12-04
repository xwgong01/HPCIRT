#include <Kokkos_Core.hpp>

#include <array>
#include <cassert>
#include <cmath>

#include "../containers/domain.hpp"
#include "../kernels/deposit.hpp"
#include "../kernels/field_boundaries.hpp"

using namespace hpic;

void test_periodic_deposition()
{
    Domain<Dim::_2D> domain(
        1, 1, 1.0, 1.0,
        {4, 4}, {1.0, 1.0}, {0.0, 0.0}
    );

    auto tag = Kokkos::create_mirror_view(domain.particles.tag);
    auto i1 = Kokkos::create_mirror_view(domain.particles.i1);
    auto i2 = Kokkos::create_mirror_view(domain.particles.i2);
    auto di1 = Kokkos::create_mirror_view(domain.particles.di1);
    auto di2 = Kokkos::create_mirror_view(domain.particles.di2);
    auto u1 = Kokkos::create_mirror_view(domain.particles.u1);
    auto u2 = Kokkos::create_mirror_view(domain.particles.u2);
    auto u3 = Kokkos::create_mirror_view(domain.particles.u3);

    tag(0) = alive;
    i1(0) = 3.0;
    i2(0) = 3.0;
    di1(0) = 0.75;
    di2(0) = 0.25;
    u1(0) = 0.6;
    u2(0) = -0.4;
    u3(0) = 0.2;
    Kokkos::deep_copy(domain.particles.tag, tag);
    Kokkos::deep_copy(domain.particles.i1, i1);
    Kokkos::deep_copy(domain.particles.i2, i2);
    Kokkos::deep_copy(domain.particles.di1, di1);
    Kokkos::deep_copy(domain.particles.di2, di2);
    Kokkos::deep_copy(domain.particles.u1, u1);
    Kokkos::deep_copy(domain.particles.u2, u2);
    Kokkos::deep_copy(domain.particles.u3, u3);

    deposit::current(domain);
    field_boundary::apply(domain.fields, domain.mesh, {
        periodic, periodic, periodic, periodic, match, match
    });

    auto rho = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), domain.fields.rho);
    auto J = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), domain.fields.J);
    const real_t volume = 1.0 / 16.0;
    const real_t gamma = std::sqrt(1.0 + 0.6 * 0.6 + 0.4 * 0.4 + 0.2 * 0.2);
    real_t total_charge = 0.0;
    real_t total_current[3] {0.0, 0.0, 0.0};
    for (int i = 1; i <= 4; ++i) {
        for (int j = 1; j <= 4; ++j) {
            total_charge += rho(i, j) * volume;
            for (int component = 0; component < 3; ++component) {
                total_current[component] += J(i, j, component) * volume;
            }
        }
    }

    assert(std::abs(total_charge - 1.0) < 1.0e-12);
    assert(std::abs(total_current[0] - 0.6 / gamma) < 1.0e-12);
    assert(std::abs(total_current[1] + 0.4 / gamma) < 1.0e-12);
    assert(std::abs(total_current[2] - 0.2 / gamma) < 1.0e-12);

    for (int j = 0; j < 6; ++j) {
        assert(rho(0, j) == rho(4, j));
        assert(rho(5, j) == rho(1, j));
        for (int component = 0; component < 3; ++component) {
            assert(J(0, j, component) == J(4, j, component));
            assert(J(5, j, component) == J(1, j, component));
        }
    }
    for (int i = 0; i < 6; ++i) {
        assert(rho(i, 0) == rho(i, 4));
        assert(rho(i, 5) == rho(i, 1));
        for (int component = 0; component < 3; ++component) {
            assert(J(i, 0, component) == J(i, 4, component));
            assert(J(i, 5, component) == J(i, 1, component));
        }
    }
}

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    {
        test_periodic_deposition();
    }
    Kokkos::finalize();
    return 0;
}
