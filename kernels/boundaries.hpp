#ifndef BOUNDARIES_HPP
#define BOUNDARIES_HPP

#include <Kokkos_Core.hpp>
#include <array>
#include <cmath>
#include "../containers/particles.hpp"

namespace hpic {
namespace boundaries {

template <Dimension D>
class Boundaries {
    public:
    explicit Boundaries(
        Particles<D>& particles,
        const std::array<particle_boundaries, 6>& particle,
        const std::vector<int>& ncells
    ):
        particles {particles},
        particle {particle},
        n1 {ncells[0]},
        n2 {D >= Dim::_2D ? ncells[1] : 0},
        n3 {D == Dim::_3D ? ncells[2] : 0}
    {}

    KOKKOS_FUNCTION
    void operator()(const npart_t p) const
    {
        if (particles.tag(p) == dead) {
            return;
        }

        if constexpr(D == Dim::_1D){
            apply_one(particles.tag(p), particles.i1(p), particles.di1(p),
                particles.u1(p), n1, particle[0], particle[1]);
        } else if constexpr(D == Dim::_2D){
            apply_one(particles.tag(p), particles.i1(p), particles.di1(p),
                particles.u1(p), n1, particle[0], particle[1]);
            apply_one(particles.tag(p), particles.i2(p), particles.di2(p),
                particles.u2(p), n2, particle[2], particle[3]);
        } else {
            apply_one(particles.tag(p), particles.i1(p), particles.di1(p),
                particles.u1(p), n1, particle[0], particle[1]);
            apply_one(particles.tag(p), particles.i2(p), particles.di2(p),
                particles.u2(p), n2, particle[2], particle[3]);
            apply_one(particles.tag(p), particles.i3(p), particles.di3(p),
                particles.u3(p), n3, particle[4], particle[5]);
        }
    }

    private:
    Particles<D>& particles;
    std::array<particle_boundaries, 6> particle;
    int n1;
    int n2;
    int n3;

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

        if (lower == periodic_particle || upper == periodic_particle) {
            real_t x = i + di;
            x -= floor(x / static_cast<real_t>(ncell)) * ncell;
            if (x < 0.0) {
                x += ncell;
            }
            i = static_cast<real_t>(static_cast<int>(x));
            di = x - i;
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
