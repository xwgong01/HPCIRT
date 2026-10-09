#ifndef INTERPOLATE_HPP
#define INTERPOLATE_HPP

#include <array>
#include "../global/enum.hpp"
#include "shape.hpp"

namespace hpic {
namespace interpolate {

KOKKOS_INLINE_FUNCTION
int clamp_index(int i, std::size_t size)
{
    if (i < 0) {
        return 0;
    }
    if (i >= static_cast<int>(size)) {
        return static_cast<int>(size) - 1;
    }
    return i;
}

KOKKOS_INLINE_FUNCTION
int next_index(int i, std::size_t size)
{
    i = clamp_index(i, size);
    return clamp_index(i + 1, size);
}

KOKKOS_INLINE_FUNCTION
std::array<real_t, 6> get(
    const array_t<real_t**> EB,
    int i1,
    real_t di1
)
{
    auto w1 = shape::bspline(di1);
    i1 = clamp_index(i1, EB.extent(0));
    int j1 = next_index(i1, EB.extent(0));
    std::array<real_t, 6> result {};

    for (int k = 0; k < 6; ++k) {
        result[k] = w1[0] * EB(i1, k) + w1[1] * EB(j1, k);
    }
    return result;
}

KOKKOS_INLINE_FUNCTION
std::array<real_t, 6> get(
    const array_t<real_t***> EB,
    int i1,
    int i2,
    real_t di1,
    real_t di2
)
{
    auto w1 = shape::bspline(di1);
    auto w2 = shape::bspline(di2);
    i1 = clamp_index(i1, EB.extent(0));
    i2 = clamp_index(i2, EB.extent(1));
    int j1 = next_index(i1, EB.extent(0));
    int j2 = next_index(i2, EB.extent(1));
    std::array<real_t, 6> result {};

    for (int k = 0; k < 6; ++k) {
        result[k] =
            w1[0] * w2[0] * EB(i1, i2, k) +
            w1[1] * w2[0] * EB(j1, i2, k) +
            w1[0] * w2[1] * EB(i1, j2, k) +
            w1[1] * w2[1] * EB(j1, j2, k);
    }
    return result;
}

KOKKOS_INLINE_FUNCTION
std::array<real_t, 6> get(
    const array_t<real_t****> EB,
    int i1,
    int i2,
    int i3,
    real_t di1,
    real_t di2,
    real_t di3
)
{
    auto w1 = shape::bspline(di1);
    auto w2 = shape::bspline(di2);
    auto w3 = shape::bspline(di3);
    i1 = clamp_index(i1, EB.extent(0));
    i2 = clamp_index(i2, EB.extent(1));
    i3 = clamp_index(i3, EB.extent(2));
    int j1 = next_index(i1, EB.extent(0));
    int j2 = next_index(i2, EB.extent(1));
    int j3 = next_index(i3, EB.extent(2));
    std::array<real_t, 6> result {};

    for (int k = 0; k < 6; ++k) {
        result[k] = 0.0;
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                for (int c = 0; c < 2; ++c) {
                    int x = a == 0 ? i1 : j1;
                    int y = b == 0 ? i2 : j2;
                    int z = c == 0 ? i3 : j3;
                    result[k] += w1[a] * w2[b] * w3[c] * EB(x, y, z, k);
                }
            }
        }
    }
    return result;
}

}
}

#endif
