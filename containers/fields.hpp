#ifndef FIELDS_HPP
#define FIELDS_HPP

#include <Kokkos_Core.hpp>
#include <array>
#include <cassert>
#include "enum.hpp"
#include "mesh.hpp"

namespace hpic {

template <Dimension D>
struct Fields;

template <>
struct Fields<Dim::_1D> {
    array_t<real_t**> EB;
    std::vector<int> nghost;

    explicit Fields(const Mesh<Dim::_1D>& mesh):
        EB(),
        nghost {mesh.ghosts()}
    {
        assert(mesh.cells().size() == static_cast<std::size_t>(Dim::_1D));
        EB = array_t<real_t**>("EB", mesh.cells()[0] + 2 * nghost[0], 6);
    }
};

template <>
struct Fields<Dim::_2D> {
    array_t<real_t***> EB;
    std::vector<int> nghost;

    explicit Fields(const Mesh<Dim::_2D>& mesh):
        EB(),
        nghost {mesh.ghosts()}
    {
        assert(mesh.cells().size() == static_cast<std::size_t>(Dim::_2D));
        EB = array_t<real_t***>("EB", mesh.cells()[0] + 2 * nghost[0], mesh.cells()[1] + 2 * nghost[1], 6);
    }
};

template <>
struct Fields<Dim::_3D> {
    array_t<real_t****> EB;
    std::vector<int> nghost;

    explicit Fields(const Mesh<Dim::_3D>& mesh):
        EB(),
        nghost {mesh.ghosts()}
    {
        assert(mesh.cells().size() == static_cast<std::size_t>(Dim::_3D));
        EB = array_t<real_t****>("EB", mesh.cells()[0] + 2 * nghost[0], mesh.cells()[1] + 2 * nghost[1], mesh.cells()[2] + 2 * nghost[2], 6);
    }
};

}


#endif
