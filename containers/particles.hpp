#ifndef PARTICLES_HPP
#define PARTICLES_HPP

#include <Kokkos_Core.hpp>
#include <array>
#include <cassert>
#include "enum.hpp"
#include "mesh.hpp"

namespace hpic {

template <Dimension D>
struct Particles {
    public:
    npart_t nmax;
    npart_t npart;
    array_t<particle_tags*> tag;
    array_t<real_t*> i1, i2, i3;
    array_t<real_t*> di1, di2, di3;
    array_t<real_t*> u1, u2, u3;
    array_t<real_t*> i1_prev, i2_prev, i3_prev;
    array_t<real_t*> di1_prev, di2_prev, di3_prev;
    array_t<real_t*> u1_prev, u2_prev, u3_prev;
    real_t mass;
    real_t charge;

    public:
    inline Particles(npart_t nmax, npart_t npart, real_t mass, real_t charge):
        nmax {nmax},
        npart {npart},
        mass {mass},
        charge {charge}
    {
        tag = array_t<particle_tags*>("tag", nmax);
        Kokkos::parallel_for("initialize_particle_tags", nmax,
            KOKKOS_LAMBDA(const npart_t p) {
                tag(p) = alive;
            });
        u1 = array_t<real_t*>("u1", nmax);
        u2 = array_t<real_t*>("u2", nmax);
        u3 = array_t<real_t*>("u3", nmax);
        u1_prev = array_t<real_t*>("u1_prev", nmax);
        u2_prev = array_t<real_t*>("u2_prev", nmax);
        u3_prev = array_t<real_t*>("u3_prev", nmax);
        if constexpr(D == Dim::_1D){
            i1 = array_t<real_t*>("i1", nmax);
            di1 = array_t<real_t*>("di1", nmax);
            i1_prev = array_t<real_t*>("i1_prev", nmax);
            di1_prev = array_t<real_t*>("di1_prev", nmax);
        }
        else if constexpr(D == Dim::_2D){
            i1 = array_t<real_t*>("i1", nmax);
            i2 = array_t<real_t*>("i2", nmax);
            di1 = array_t<real_t*>("di1", nmax);
            di2 = array_t<real_t*>("di2", nmax);
            i1_prev = array_t<real_t*>("i1_prev", nmax);
            i2_prev = array_t<real_t*>("i2_prev", nmax);
            di1_prev = array_t<real_t*>("di1_prev", nmax);
            di2_prev = array_t<real_t*>("di2_prev", nmax);
        }
        else if constexpr(D == Dim::_3D){
            i1 = array_t<real_t*>("i1", nmax);
            i2 = array_t<real_t*>("i2", nmax);
            i3 = array_t<real_t*>("i3", nmax);
            di1 = array_t<real_t*>("di1", nmax);
            di2 = array_t<real_t*>("di2", nmax);
            di3 = array_t<real_t*>("di3", nmax);
            i1_prev = array_t<real_t*>("i1_prev", nmax);
            i2_prev = array_t<real_t*>("i2_prev", nmax);
            i3_prev = array_t<real_t*>("i3_prev", nmax);
            di1_prev = array_t<real_t*>("di1_prev", nmax);
            di2_prev = array_t<real_t*>("di2_prev", nmax);
            di3_prev = array_t<real_t*>("di3_prev", nmax);
        }
    }


};

}


#endif
