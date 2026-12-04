#ifndef ENUM_HPP
#define ENUM_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <Kokkos_Core.hpp>

namespace hpic {
using real_t = double;

using idx_t = std::size_t;

using npart_t = int;

enum Dimension : std::uint8_t { _1D = 1, _2D = 2, _3D = 3 };

using Dim = Dimension;

enum particle_boundaries : std::uint8_t {
    absorb,
    reflect,
    periodic_particle
};

enum particle_tags : std::uint8_t {
    dead,
    alive
};

enum field_boundaries : std::uint8_t {
    match,
    periodic
};

template <typename T>
using array_t = Kokkos::View<T>;

using coord_t = std::array<real_t, 3>;

}
#endif
