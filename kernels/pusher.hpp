#ifndef PUSHER_HPP
#define PUSHER_HPP

#include <Kokkos_Core.hpp>
#include <cmath>
#include <array>
#include "../containers/particles.hpp"
#include "../containers/fields.hpp"
#include "boundaries.hpp"
#include "shape.hpp"

namespace hpic {
namespace pusher {

enum push_mode { prediction, formal };

template <Dimension D>
class Pusher {
    public:
    Pusher(real_t dt, Particles<D>& particles, Fields<D>& fields,
        boundaries::Boundaries<D>& boundaries, const std::vector<int>& ncells):
        dt {dt},
        particles {particles},
        fields {fields},
        boundaries {boundaries},
        ncells {ncells}
    {}

    void push(push_mode mode)
    {
        auto u1 = particles.u1;
        auto u2 = particles.u2;
        auto u3 = particles.u3;
        const npart_t npart = particles.npart;
        const real_t q_m = particles.charge / particles.mass;

        if constexpr(D == Dim::_1D){
            auto i1 = particles.i1;
            auto di1 = particles.di1;
            auto EB = fields.EB;
            Kokkos::parallel_for("push", npart, KOKKOS_LAMBDA(const npart_t p) {
                auto field = getInterpolatedFields<1>(p, EB, i1, di1, 1);
                update(u1(p), u2(p), u3(p), field, q_m, dt);
                updatePosition(i1(p), di1(p), u1(p), u2(p), u3(p), dt);
            });
        } else if constexpr(D == Dim::_2D){
            auto i1 = particles.i1;
            auto i2 = particles.i2;
            auto di1 = particles.di1;
            auto di2 = particles.di2;
            auto EB = fields.EB;
            Kokkos::parallel_for("push", npart, KOKKOS_LAMBDA(const npart_t p) {
                auto field = getInterpolatedFields<1>(p, EB, i1, i2, di1, di2, 1);
                update(u1(p), u2(p), u3(p), field, q_m, dt);
                updatePosition(i1(p), di1(p), u1(p), u2(p), u3(p), dt);
                updatePosition(i2(p), di2(p), u2(p), u1(p), u3(p), dt);
            });
        } else {
            auto i1 = particles.i1;
            auto i2 = particles.i2;
            auto i3 = particles.i3;
            auto di1 = particles.di1;
            auto di2 = particles.di2;
            auto di3 = particles.di3;
            auto EB = fields.EB;
            Kokkos::parallel_for("push", npart, KOKKOS_LAMBDA(const npart_t p) {
                auto field = getInterpolatedFields<1>(p, EB, i1, i2, i3, di1, di2, di3, 1);
                update(u1(p), u2(p), u3(p), field, q_m, dt);
                updatePosition(i1(p), di1(p), u1(p), u2(p), u3(p), dt);
                updatePosition(i2(p), di2(p), u2(p), u1(p), u3(p), dt);
                updatePosition(i3(p), di3(p), u3(p), u1(p), u2(p), dt);
            });
        }
        Kokkos::fence();
        if (mode == prediction) {
            savePrevious();
        }
        if (mode == formal) {
            boundaries.apply(particles, ncells);
        }
    }

    private:
    real_t dt;
    Particles<D>& particles;
    Fields<D>& fields;
    boundaries::Boundaries<D>& boundaries;
    const std::vector<int>& ncells;

    void savePrevious()
    {
        Kokkos::deep_copy(particles.u1_prev, particles.u1);
        Kokkos::deep_copy(particles.u2_prev, particles.u2);
        Kokkos::deep_copy(particles.u3_prev, particles.u3);
        if constexpr(D == Dim::_1D){
            Kokkos::deep_copy(particles.i1_prev, particles.i1);
            Kokkos::deep_copy(particles.di1_prev, particles.di1);
        } else if constexpr(D == Dim::_2D){
            Kokkos::deep_copy(particles.i1_prev, particles.i1);
            Kokkos::deep_copy(particles.i2_prev, particles.i2);
            Kokkos::deep_copy(particles.di1_prev, particles.di1);
            Kokkos::deep_copy(particles.di2_prev, particles.di2);
        } else {
            Kokkos::deep_copy(particles.i1_prev, particles.i1);
            Kokkos::deep_copy(particles.i2_prev, particles.i2);
            Kokkos::deep_copy(particles.i3_prev, particles.i3);
            Kokkos::deep_copy(particles.di1_prev, particles.di1);
            Kokkos::deep_copy(particles.di2_prev, particles.di2);
            Kokkos::deep_copy(particles.di3_prev, particles.di3);
        }
    }

    KOKKOS_INLINE_FUNCTION
    static void updatePosition(real_t& i, real_t& di, real_t u,
        real_t u_other1, real_t u_other2, real_t dt)
    {
        real_t gamma = sqrt(1 + u * u + u_other1 * u_other1 + u_other2 * u_other2);
        real_t x = i + di + u / gamma * dt;
        i = static_cast<real_t>(static_cast<int>(floor(x)));
        di = x - i;
    }

    template <int order>
    KOKKOS_INLINE_FUNCTION
    static std::array<real_t, 6> getInterpolatedFields(
        npart_t p,
        const array_t<real_t**> EB,
        const array_t<real_t*> i1,
        const array_t<real_t*> di1,
        int nghost
    )
    {
        static_assert(order == 1);
        auto w1 = shape::bspline(di1(p));
        int x = static_cast<int>(i1(p)) + nghost;
        int x1 = x + 1 < static_cast<int>(EB.extent(0)) ? x + 1 : x;
        std::array<real_t, 6> field {};
        for (int k = 0; k < 6; ++k) {
            field[k] = w1[0] * EB(x, k) + w1[1] * EB(x1, k);
        }
        return field;
    }

    template <int order>
    KOKKOS_INLINE_FUNCTION
    static std::array<real_t, 6> getInterpolatedFields(
        npart_t p,
        const array_t<real_t***> EB,
        const array_t<real_t*> i1,
        const array_t<real_t*> i2,
        const array_t<real_t*> di1,
        const array_t<real_t*> di2,
        int nghost
    )
    {
        static_assert(order == 1);
        auto w1 = shape::bspline(di1(p));
        auto w2 = shape::bspline(di2(p));
        int x = static_cast<int>(i1(p)) + nghost;
        int y = static_cast<int>(i2(p)) + nghost;
        int x1 = x + 1 < static_cast<int>(EB.extent(0)) ? x + 1 : x;
        int y1 = y + 1 < static_cast<int>(EB.extent(1)) ? y + 1 : y;
        std::array<real_t, 6> field {};
        for (int k = 0; k < 6; ++k) {
            field[k] =
                w1[0] * w2[0] * EB(x, y, k) +
                w1[1] * w2[0] * EB(x1, y, k) +
                w1[0] * w2[1] * EB(x, y1, k) +
                w1[1] * w2[1] * EB(x1, y1, k);
        }
        return field;
    }

    template <int order>
    KOKKOS_INLINE_FUNCTION
    static std::array<real_t, 6> getInterpolatedFields(
        npart_t p,
        const array_t<real_t****> EB,
        const array_t<real_t*> i1,
        const array_t<real_t*> i2,
        const array_t<real_t*> i3,
        const array_t<real_t*> di1,
        const array_t<real_t*> di2,
        const array_t<real_t*> di3,
        int nghost
    )
    {
        static_assert(order == 1);
        auto w1 = shape::bspline(di1(p));
        auto w2 = shape::bspline(di2(p));
        auto w3 = shape::bspline(di3(p));
        int x = static_cast<int>(i1(p)) + nghost;
        int y = static_cast<int>(i2(p)) + nghost;
        int z = static_cast<int>(i3(p)) + nghost;
        int x1 = x + 1 < static_cast<int>(EB.extent(0)) ? x + 1 : x;
        int y1 = y + 1 < static_cast<int>(EB.extent(1)) ? y + 1 : y;
        int z1 = z + 1 < static_cast<int>(EB.extent(2)) ? z + 1 : z;
        std::array<real_t, 6> field {};
        for (int k = 0; k < 6; ++k) {
            field[k] = 0.0;
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    for (int c = 0; c < 2; ++c) {
                        int xx = a == 0 ? x : x1;
                        int yy = b == 0 ? y : y1;
                        int zz = c == 0 ? z : z1;
                        field[k] += w1[a] * w2[b] * w3[c] * EB(xx, yy, zz, k);
                    }
                }
            }
        }
        return field;
    }

    KOKKOS_FUNCTION
    static void update(
        real_t& u1,
        real_t& u2,
        real_t& u3,
        const std::array<real_t, 6>& field,
        real_t q_m,
        real_t dt
    )
    {
        real_t um1 = u1 + q_m * field[0] * dt / 2;
        real_t um2 = u2 + q_m * field[1] * dt / 2;
        real_t um3 = u3 + q_m * field[2] * dt / 2;

        real_t gamma = sqrt(1 + um1 * um1 + um2 * um2 + um3 * um3);
        real_t t1 = q_m * field[3] * dt / (2 * gamma);
        real_t t2 = q_m * field[4] * dt / (2 * gamma);
        real_t t3 = q_m * field[5] * dt / (2 * gamma);
        real_t tsq = t1 * t1 + t2 * t2 + t3 * t3;

        real_t up1 = um1 + um2 * t3 - um3 * t2;
        real_t up2 = um2 + um3 * t1 - um1 * t3;
        real_t up3 = um3 + um1 * t2 - um2 * t1;

        real_t s1 = 2 * t1 / (1 + tsq);
        real_t s2 = 2 * t2 / (1 + tsq);
        real_t s3 = 2 * t3 / (1 + tsq);

        u1 = um1 + up2 * s3 - up3 * s2 + q_m * field[0] * dt / 2;
        u2 = um2 + up3 * s1 - up1 * s3 + q_m * field[1] * dt / 2;
        u3 = um3 + up1 * s2 - up2 * s1 + q_m * field[2] * dt / 2;
    }
};

}
}

#endif
