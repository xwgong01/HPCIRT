#ifndef FIELD_BOUNDARIES_HPP
#define FIELD_BOUNDARIES_HPP

#include <Kokkos_Core.hpp>

#include <array>

#include "../containers/fields.hpp"
#include "../containers/mesh.hpp"

namespace hpic {
namespace field_boundary {

inline int source_index(
    int index,
    int cells,
    int ghosts,
    field_boundaries lower,
    field_boundaries upper
)
{
    if (index < ghosts && lower == periodic) {
        return cells + index;
    }
    if (index >= ghosts + cells && upper == periodic) {
        return ghosts + index - ghosts - cells;
    }
    return index;
}

void apply_1d(
    Fields<Dim::_1D>& fields,
    const Mesh<Dim::_1D>& mesh,
    const std::array<field_boundaries, 6>& boundary
)
{
    const int n1 = mesh.cells()[0] + 2 * mesh.ghosts()[0];
    using host_eb = Kokkos::View<real_t**, Kokkos::LayoutRight, Kokkos::HostSpace>;
    using host_rho = Kokkos::View<real_t*, Kokkos::LayoutRight, Kokkos::HostSpace>;
    using host_J = Kokkos::View<real_t**, Kokkos::LayoutRight, Kokkos::HostSpace>;
    host_eb source_eb("source_eb", n1, 6);
    host_rho source_rho("source_rho", n1);
    host_J source_J("source_J", n1, 3);
    host_eb eb("eb", n1, 6);
    host_rho rho("rho", n1);
    host_J J("J", n1, 3);
    Kokkos::deep_copy(source_eb, fields.EB);
    Kokkos::deep_copy(source_rho, fields.rho);
    Kokkos::deep_copy(source_J, fields.J);
    Kokkos::deep_copy(eb, source_eb);
    Kokkos::deep_copy(rho, source_rho);
    Kokkos::deep_copy(J, source_J);

    for (int i = 0; i < n1; ++i) {
        const int source_i = source_index(
            i, mesh.cells()[0], mesh.ghosts()[0], boundary[0], boundary[1]);
        if (source_i != i) {
            rho(i) = source_rho(source_i);
            for (int component = 0; component < 6; ++component) {
                eb(i, component) = source_eb(source_i, component);
            }
            for (int component = 0; component < 3; ++component) {
                J(i, component) = source_J(source_i, component);
            }
        }
    }
    Kokkos::deep_copy(fields.EB, eb);
    Kokkos::deep_copy(fields.rho, rho);
    Kokkos::deep_copy(fields.J, J);
}

void apply_2d(
    Fields<Dim::_2D>& fields,
    const Mesh<Dim::_2D>& mesh,
    const std::array<field_boundaries, 6>& boundary
)
{
    const int n1 = mesh.cells()[0] + 2 * mesh.ghosts()[0];
    const int n2 = mesh.cells()[1] + 2 * mesh.ghosts()[1];
    using host_eb = Kokkos::View<real_t***, Kokkos::LayoutRight, Kokkos::HostSpace>;
    using host_rho = Kokkos::View<real_t**, Kokkos::LayoutRight, Kokkos::HostSpace>;
    using host_J = Kokkos::View<real_t***, Kokkos::LayoutRight, Kokkos::HostSpace>;
    host_eb source_eb("source_eb", n1, n2, 6);
    host_rho source_rho("source_rho", n1, n2);
    host_J source_J("source_J", n1, n2, 3);
    host_eb eb("eb", n1, n2, 6);
    host_rho rho("rho", n1, n2);
    host_J J("J", n1, n2, 3);
    Kokkos::deep_copy(source_eb, fields.EB);
    Kokkos::deep_copy(source_rho, fields.rho);
    Kokkos::deep_copy(source_J, fields.J);
    Kokkos::deep_copy(eb, source_eb);
    Kokkos::deep_copy(rho, source_rho);
    Kokkos::deep_copy(J, source_J);

    for (int i = 0; i < n1; ++i) {
        const int source_i = source_index(
            i, mesh.cells()[0], mesh.ghosts()[0], boundary[0], boundary[1]);
        for (int j = 0; j < n2; ++j) {
            const int source_j = source_index(
                j, mesh.cells()[1], mesh.ghosts()[1], boundary[2], boundary[3]);
            if (source_i != i || source_j != j) {
                rho(i, j) = source_rho(source_i, source_j);
                for (int component = 0; component < 6; ++component) {
                    eb(i, j, component) =
                        source_eb(source_i, source_j, component);
                }
                for (int component = 0; component < 3; ++component) {
                    J(i, j, component) =
                        source_J(source_i, source_j, component);
                }
            }
        }
    }
    Kokkos::deep_copy(fields.EB, eb);
    Kokkos::deep_copy(fields.rho, rho);
    Kokkos::deep_copy(fields.J, J);
}

void apply_3d(
    Fields<Dim::_3D>& fields,
    const Mesh<Dim::_3D>& mesh,
    const std::array<field_boundaries, 6>& boundary
)
{
    const int n1 = mesh.cells()[0] + 2 * mesh.ghosts()[0];
    const int n2 = mesh.cells()[1] + 2 * mesh.ghosts()[1];
    const int n3 = mesh.cells()[2] + 2 * mesh.ghosts()[2];
    using host_eb = Kokkos::View<real_t****, Kokkos::LayoutRight, Kokkos::HostSpace>;
    using host_rho = Kokkos::View<real_t***, Kokkos::LayoutRight, Kokkos::HostSpace>;
    using host_J = Kokkos::View<real_t****, Kokkos::LayoutRight, Kokkos::HostSpace>;
    host_eb source_eb("source_eb", n1, n2, n3, 6);
    host_rho source_rho("source_rho", n1, n2, n3);
    host_J source_J("source_J", n1, n2, n3, 3);
    host_eb eb("eb", n1, n2, n3, 6);
    host_rho rho("rho", n1, n2, n3);
    host_J J("J", n1, n2, n3, 3);
    Kokkos::deep_copy(source_eb, fields.EB);
    Kokkos::deep_copy(source_rho, fields.rho);
    Kokkos::deep_copy(source_J, fields.J);
    Kokkos::deep_copy(eb, source_eb);
    Kokkos::deep_copy(rho, source_rho);
    Kokkos::deep_copy(J, source_J);

    for (int i = 0; i < n1; ++i) {
        const int source_i = source_index(
            i, mesh.cells()[0], mesh.ghosts()[0], boundary[0], boundary[1]);
        for (int j = 0; j < n2; ++j) {
            const int source_j = source_index(
                j, mesh.cells()[1], mesh.ghosts()[1], boundary[2], boundary[3]);
            for (int k = 0; k < n3; ++k) {
                const int source_k = source_index(
                    k, mesh.cells()[2], mesh.ghosts()[2], boundary[4], boundary[5]);
                if (source_i != i || source_j != j || source_k != k) {
                    rho(i, j, k) = source_rho(source_i, source_j, source_k);
                    for (int component = 0; component < 6; ++component) {
                        eb(i, j, k, component) =
                            source_eb(source_i, source_j, source_k, component);
                    }
                    for (int component = 0; component < 3; ++component) {
                        J(i, j, k, component) =
                            source_J(source_i, source_j, source_k, component);
                    }
                }
            }
        }
    }
    Kokkos::deep_copy(fields.EB, eb);
    Kokkos::deep_copy(fields.rho, rho);
    Kokkos::deep_copy(fields.J, J);
}

template <Dimension D>
void apply(
    Fields<D>& fields,
    const Mesh<D>& mesh,
    const std::array<field_boundaries, 6>& boundary
)
{
    if constexpr(D == Dim::_1D) {
        apply_1d(fields, mesh, boundary);
    } else if constexpr(D == Dim::_2D) {
        apply_2d(fields, mesh, boundary);
    } else {
        apply_3d(fields, mesh, boundary);
    }
}

} // namespace field_boundary
} // namespace hpic

#endif
