#ifndef DOMAIN_HPP
#define DOMAIN_HPP

#include "particles.hpp"
#include "mesh.hpp"
#include "fields.hpp"

namespace hpic {

template <Dimension D>
struct Domain {
    private:
    
    public:
    Particles<D> particles;
    Mesh<D> mesh;
    Fields<D> fields;

    inline Domain(
        npart_t nmax,
        npart_t npart,
        real_t mass,
        real_t charge,
        const std::vector<int>& ncells,
        const std::vector<real_t>& extent,
        const std::vector<real_t>& origin
    ):
        particles {nmax, npart, mass, charge},
        mesh {ncells, extent, origin},
        fields {mesh}
    {}
};
}

#endif
