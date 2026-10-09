#ifndef BOUNDARIES_HPP
#define BOUNDARIES_HPP

#include <Kokkos_Core.hpp>
#include <array>
#include "../containers/particles.hpp"

namespace hpic {
namespace boundaries {

template <Dimension D>
class Boundaries {
    public:
    std::array<particle_boundaries, 6> particle;

    explicit Boundaries(
        const std::array<particle_boundaries, 6>& particle
    ):
        particle {particle}
    {}

    void apply(Particles<D>& particles, const std::vector<int>& ncells) const
    {
        auto tag = particles.tag;
        auto i1 = particles.i1;
        auto di1 = particles.di1;
        auto u1 = particles.u1;
        const npart_t npart = particles.npart;
        const auto boundary = particle;
        const int n1 = ncells[0];

        if constexpr(D == Dim::_1D){
            Kokkos::parallel_for("particle_boundary", npart,
                KOKKOS_LAMBDA(const npart_t p) {
                    apply_one(tag(p), i1(p), di1(p), u1(p), n1,
                        boundary[0], boundary[1]);
                });
        } else if constexpr(D == Dim::_2D){
            auto i2 = particles.i2;
            auto di2 = particles.di2;
            auto u2 = particles.u2;
            const int n2 = ncells[1];
            Kokkos::parallel_for("particle_boundary", npart,
                KOKKOS_LAMBDA(const npart_t p) {
                    apply_one(tag(p), i1(p), di1(p), u1(p), n1,
                        boundary[0], boundary[1]);
                    apply_one(tag(p), i2(p), di2(p), u2(p), n2,
                        boundary[2], boundary[3]);
                });
        } else {
            auto i2 = particles.i2;
            auto i3 = particles.i3;
            auto di2 = particles.di2;
            auto di3 = particles.di3;
            auto u2 = particles.u2;
            auto u3 = particles.u3;
            const int n2 = ncells[1];
            const int n3 = ncells[2];
            Kokkos::parallel_for("particle_boundary", npart,
                KOKKOS_LAMBDA(const npart_t p) {
                    apply_one(tag(p), i1(p), di1(p), u1(p), n1,
                        boundary[0], boundary[1]);
                    apply_one(tag(p), i2(p), di2(p), u2(p), n2,
                        boundary[2], boundary[3]);
                    apply_one(tag(p), i3(p), di3(p), u3(p), n3,
                        boundary[4], boundary[5]);
                });
        }
    }

    private:
    KOKKOS_INLINE_FUNCTION
    static void apply_one(
        particle_tags& tag,
        real_t& i,
        real_t& di,
        real_t& u,
        int ncell,
        particle_boundaries lower,
        particle_boundaries upper
    )
    {
        if (tag == dead) {
            return;
        }

        real_t x = i + di;
        if (x < 0.0) {
            if (lower == absorb) {
                tag = dead;
                return;
            }
            x = -x;
            u = -u;
        }
        if (x >= static_cast<real_t>(ncell)) {
            if (upper == absorb) {
                tag = dead;
                return;
            }
            x = 2.0 * ncell - x;
            u = -u;
        }

        i = static_cast<real_t>(static_cast<int>(x));
        di = x - i;
    }
};

}
}

#endif
