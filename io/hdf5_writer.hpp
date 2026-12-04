#ifndef HDF5_WRITER_HPP
#define HDF5_WRITER_HPP

#include <Kokkos_Core.hpp>
#include <hdf5.h>

#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../containers/domain.hpp"
#include "../simulation/parameters.hpp"

namespace hpic {
namespace io {
namespace writer_detail {

inline void check(herr_t status, const char* operation)
{
    if (status < 0) {
        throw std::runtime_error(
            std::string("HDF5 operation failed: ") + operation);
    }
}

inline hid_t check_id(hid_t id, const char* operation)
{
    if (id < 0) {
        throw std::runtime_error(
            std::string("HDF5 operation failed: ") + operation);
    }
    return id;
}

template <typename T>
void write_scalar(hid_t group, const char* name, hid_t type, const T& value)
{
    hid_t space = check_id(H5Screate(H5S_SCALAR), "H5Screate");
    hid_t dataset = check_id(
        H5Dcreate2(group, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
        "H5Dcreate2");
    check(H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value), "H5Dwrite");
    check(H5Dclose(dataset), "H5Dclose");
    check(H5Sclose(space), "H5Sclose");
}

template <typename T>
void write_vector(
    hid_t group,
    const char* name,
    hid_t type,
    const std::vector<T>& values
)
{
    const hsize_t size = static_cast<hsize_t>(values.size());
    hid_t space = check_id(
        H5Screate_simple(1, &size, nullptr), "H5Screate_simple");
    hid_t dataset = check_id(
        H5Dcreate2(group, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
        "H5Dcreate2");
    if (!values.empty()) {
        check(H5Dwrite(
            dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()), "H5Dwrite");
    }
    check(H5Dclose(dataset), "H5Dclose");
    check(H5Sclose(space), "H5Sclose");
}

template <typename T>
void write_array(
    hid_t group,
    const char* name,
    hid_t type,
    const std::vector<hsize_t>& dimensions,
    const std::vector<T>& values
)
{
    hid_t space = check_id(H5Screate_simple(
        static_cast<int>(dimensions.size()), dimensions.data(), nullptr),
        "H5Screate_simple");
    hid_t dataset = check_id(
        H5Dcreate2(group, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
        "H5Dcreate2");
    if (!values.empty()) {
        check(H5Dwrite(
            dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()), "H5Dwrite");
    }
    check(H5Dclose(dataset), "H5Dclose");
    check(H5Sclose(space), "H5Sclose");
}

} // namespace writer_detail

template <Dimension D>
class Writer {
    public:
    explicit Writer(const Parameters& params):
        directory {params.get<std::string>("output.directory", "output")},
        every {params.get<int>("output.every", 1)},
        save_initial {params.get<bool>("output.save_initial", true)},
        include_ghost {params.get<bool>("output.include_ghost", false)},
        output {params.get<std::vector<std::string>>(
            "output.output", {"E", "B", "position", "momentum"})}
    {
        if (every <= 0) {
            throw std::runtime_error("output.every must be positive");
        }
        check_output_names();
        std::filesystem::create_directories(directory);
    }

    void write(int step, real_t time, const Domain<D>& domain) const
    {
        if (step == 0) {
            if (!save_initial) {
                return;
            }
        } else if (step % every != 0) {
            return;
        }

        Kokkos::fence();

        std::ostringstream filename;
        filename << "step_" << std::setfill('0') << std::setw(6)
                 << step << ".h5";
        const auto path = std::filesystem::path(directory) / filename.str();

        hid_t file = writer_detail::check_id(
            H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT),
            "H5Fcreate");
        hid_t metadata = writer_detail::check_id(
            H5Gcreate2(file, "metadata", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
            "H5Gcreate2");

        write_metadata(metadata, step, time, domain);

        if (selected("E") || selected("B")) {
            hid_t fields = writer_detail::check_id(
                H5Gcreate2(file, "fields", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                "H5Gcreate2");
            write_fields(fields, domain);
            writer_detail::check(H5Gclose(fields), "H5Gclose");
        }

        if (selected("position") || selected("momentum")) {
            hid_t particles = writer_detail::check_id(
                H5Gcreate2(file, "particles", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                "H5Gcreate2");
            write_particles(particles, domain);
            writer_detail::check(H5Gclose(particles), "H5Gclose");
        }

        writer_detail::check(H5Gclose(metadata), "H5Gclose");
        writer_detail::check(H5Fclose(file), "H5Fclose");
    }

    private:
    std::string directory;
    int every;
    bool save_initial;
    bool include_ghost;
    std::vector<std::string> output;

    bool selected(const std::string& name) const
    {
        for (const auto& item : output) {
            if (item == name) {
                return true;
            }
        }
        return false;
    }

    void check_output_names() const
    {
        for (const auto& item : output) {
            if (item != "E" && item != "B" &&
                item != "position" && item != "momentum") {
                throw std::runtime_error("unknown output item: " + item);
            }
        }
    }

    void write_metadata(
        hid_t metadata,
        int step,
        real_t time,
        const Domain<D>& domain
    ) const
    {
        const int dimension = static_cast<int>(D);
        const int npart = domain.particles.npart;
        const int ghost = include_ghost ? 1 : 0;

        writer_detail::write_scalar(metadata, "step", H5T_NATIVE_INT, step);
        writer_detail::write_scalar(metadata, "time", H5T_NATIVE_DOUBLE, time);
        writer_detail::write_scalar(metadata, "dimension", H5T_NATIVE_INT, dimension);
        writer_detail::write_scalar(metadata, "npart", H5T_NATIVE_INT, npart);
        writer_detail::write_scalar(metadata, "include_ghost", H5T_NATIVE_INT, ghost);

        std::vector<int> cells = domain.mesh.cells();
        std::vector<int> ghosts = domain.mesh.ghosts();
        std::vector<real_t> origin = domain.mesh.origins();
        std::vector<real_t> extent = domain.mesh.extents();
        std::vector<real_t> spacing;
        for (int axis = 0; axis < static_cast<int>(D); ++axis) {
            spacing.push_back(domain.mesh.cell_width(static_cast<std::size_t>(axis)));
        }

        writer_detail::write_vector(metadata, "cells", H5T_NATIVE_INT, cells);
        writer_detail::write_vector(metadata, "ghosts", H5T_NATIVE_INT, ghosts);
        writer_detail::write_vector(metadata, "origin", H5T_NATIVE_DOUBLE, origin);
        writer_detail::write_vector(metadata, "extent", H5T_NATIVE_DOUBLE, extent);
        writer_detail::write_vector(metadata, "spacing", H5T_NATIVE_DOUBLE, spacing);
    }

    void write_fields(hid_t fields, const Domain<D>& domain) const
    {
        auto eb = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), domain.fields.EB);
        const auto& cells = domain.mesh.cells();
        const auto& ghosts = domain.mesh.ghosts();

        if constexpr(D == Dim::_1D) {
            const int n1 = include_ghost ? cells[0] + 2 * ghosts[0] : cells[0];
            const int start1 = include_ghost ? 0 : ghosts[0];
            std::vector<real_t> electric(static_cast<std::size_t>(n1) * 3);
            std::vector<real_t> magnetic(static_cast<std::size_t>(n1) * 3);
            for (int i = 0; i < n1; ++i) {
                for (int component = 0; component < 3; ++component) {
                    electric[3 * i + component] = eb(i + start1, component);
                    magnetic[3 * i + component] = eb(i + start1, 3 + component);
                }
            }
            if (selected("E")) {
                writer_detail::write_array(fields, "E", H5T_NATIVE_DOUBLE,
                    {static_cast<hsize_t>(n1), 3}, electric);
            }
            if (selected("B")) {
                writer_detail::write_array(fields, "B", H5T_NATIVE_DOUBLE,
                    {static_cast<hsize_t>(n1), 3}, magnetic);
            }
        } else if constexpr(D == Dim::_2D) {
            const int n1 = include_ghost ? cells[0] + 2 * ghosts[0] : cells[0];
            const int n2 = include_ghost ? cells[1] + 2 * ghosts[1] : cells[1];
            const int start1 = include_ghost ? 0 : ghosts[0];
            const int start2 = include_ghost ? 0 : ghosts[1];
            const std::size_t size = static_cast<std::size_t>(n1) * n2 * 3;
            std::vector<real_t> electric(size);
            std::vector<real_t> magnetic(size);
            for (int i = 0; i < n1; ++i) {
                for (int j = 0; j < n2; ++j) {
                    const std::size_t offset =
                        (static_cast<std::size_t>(i) * n2 + j) * 3;
                    for (int component = 0; component < 3; ++component) {
                        electric[offset + component] =
                            eb(i + start1, j + start2, component);
                        magnetic[offset + component] =
                            eb(i + start1, j + start2, 3 + component);
                    }
                }
            }
            if (selected("E")) {
                writer_detail::write_array(fields, "E", H5T_NATIVE_DOUBLE,
                    {static_cast<hsize_t>(n1), static_cast<hsize_t>(n2), 3}, electric);
            }
            if (selected("B")) {
                writer_detail::write_array(fields, "B", H5T_NATIVE_DOUBLE,
                    {static_cast<hsize_t>(n1), static_cast<hsize_t>(n2), 3}, magnetic);
            }
        } else {
            const int n1 = include_ghost ? cells[0] + 2 * ghosts[0] : cells[0];
            const int n2 = include_ghost ? cells[1] + 2 * ghosts[1] : cells[1];
            const int n3 = include_ghost ? cells[2] + 2 * ghosts[2] : cells[2];
            const int start1 = include_ghost ? 0 : ghosts[0];
            const int start2 = include_ghost ? 0 : ghosts[1];
            const int start3 = include_ghost ? 0 : ghosts[2];
            const std::size_t size =
                static_cast<std::size_t>(n1) * n2 * n3 * 3;
            std::vector<real_t> electric(size);
            std::vector<real_t> magnetic(size);
            for (int i = 0; i < n1; ++i) {
                for (int j = 0; j < n2; ++j) {
                    for (int k = 0; k < n3; ++k) {
                        const std::size_t offset =
                            ((static_cast<std::size_t>(i) * n2 + j) * n3 + k) * 3;
                        for (int component = 0; component < 3; ++component) {
                            electric[offset + component] = eb(
                                i + start1, j + start2, k + start3, component);
                            magnetic[offset + component] = eb(
                                i + start1, j + start2, k + start3, 3 + component);
                        }
                    }
                }
            }
            if (selected("E")) {
                writer_detail::write_array(fields, "E", H5T_NATIVE_DOUBLE,
                    {static_cast<hsize_t>(n1), static_cast<hsize_t>(n2),
                     static_cast<hsize_t>(n3), 3}, electric);
            }
            if (selected("B")) {
                writer_detail::write_array(fields, "B", H5T_NATIVE_DOUBLE,
                    {static_cast<hsize_t>(n1), static_cast<hsize_t>(n2),
                     static_cast<hsize_t>(n3), 3}, magnetic);
            }
        }
    }

    void write_particles(hid_t particles, const Domain<D>& domain) const
    {
        const npart_t count = domain.particles.npart;
        const bool save_position = selected("position");
        const bool save_momentum = selected("momentum");
        const auto& origin = domain.mesh.origins();

        std::vector<real_t> position(static_cast<std::size_t>(count) * 3, 0.0);
        std::vector<real_t> momentum(static_cast<std::size_t>(count) * 3, 0.0);

        if (save_position) {
            auto i1 = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), domain.particles.i1);
            auto di1 = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), domain.particles.di1);
            for (npart_t p = 0; p < count; ++p) {
                position[3 * p] = origin[0] +
                    (i1(p) + di1(p)) * domain.mesh.cell_width(0);
            }
            if constexpr(D == Dim::_2D || D == Dim::_3D) {
                auto i2 = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), domain.particles.i2);
                auto di2 = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), domain.particles.di2);
                for (npart_t p = 0; p < count; ++p) {
                    position[3 * p + 1] = origin[1] +
                        (i2(p) + di2(p)) * domain.mesh.cell_width(1);
                }
            }
            if constexpr(D == Dim::_3D) {
                auto i3 = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), domain.particles.i3);
                auto di3 = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), domain.particles.di3);
                for (npart_t p = 0; p < count; ++p) {
                    position[3 * p + 2] = origin[2] +
                        (i3(p) + di3(p)) * domain.mesh.cell_width(2);
                }
            }
        }

        if (save_momentum) {
            auto u1 = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), domain.particles.u1);
            auto u2 = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), domain.particles.u2);
            auto u3 = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), domain.particles.u3);
            for (npart_t p = 0; p < count; ++p) {
                momentum[3 * p] = u1(p);
                momentum[3 * p + 1] = u2(p);
                momentum[3 * p + 2] = u3(p);
            }
        }

        if (save_position) {
            writer_detail::write_array(particles, "position", H5T_NATIVE_DOUBLE,
                {static_cast<hsize_t>(count), 3}, position);
        }
        if (save_momentum) {
            writer_detail::write_array(particles, "momentum", H5T_NATIVE_DOUBLE,
                {static_cast<hsize_t>(count), 3}, momentum);
        }
    }
};

} // namespace io
} // namespace hpic

#endif
