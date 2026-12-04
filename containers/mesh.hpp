#ifndef MESH_HPP
#define MESH_HPP

#include <Kokkos_Core.hpp>
#include <array>
#include <cassert>
#include <vector>
#include "enum.hpp"

namespace hpic {

template <Dimension D>
struct Mesh {
    private:
    std::vector<int> ncells;
    std::vector<int> nghost;
    std::vector<real_t> extent;
    std::vector<real_t> origin;

    public:
    inline Mesh(
        const std::vector<int>& ncells,
        const std::vector<real_t>& extent,
        const std::vector<real_t>& origin,
        int nghost = 1
    ):
        ncells {ncells},
        nghost {std::vector<int>(static_cast<std::size_t>(D), nghost)},
        extent {extent},
        origin {origin}
    {
        assert(ncells.size() == static_cast<std::size_t>(D));
        assert(extent.size() == static_cast<std::size_t>(D));
        assert(origin.size() == static_cast<std::size_t>(D));
    }

    const std::vector<int>& cells() const { return ncells; }
    const std::vector<int>& ghosts() const { return nghost; }
    const std::vector<real_t>& extents() const { return extent; }
    const std::vector<real_t>& origins() const { return origin; }

    real_t cell_width(std::size_t axis) const
    {
        assert(axis < ncells.size());
        return extent[axis] / static_cast<real_t>(ncells[axis]);
    }



};

}


#endif
