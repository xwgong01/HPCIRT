#include <Kokkos_Core.hpp>
#include <hdf5.h>

#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../containers/domain.hpp"
#include "../io/hdf5_writer.hpp"
#include "../simulation/parameters.hpp"

using namespace hpic;

struct Dataset {
    std::vector<hsize_t> dimensions;
    std::vector<real_t> values;
};

Dataset read_dataset(const std::filesystem::path& path, const char* name)
{
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    assert(file >= 0);
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    assert(dataset >= 0);
    const hid_t space = H5Dget_space(dataset);
    assert(space >= 0);

    const int rank = H5Sget_simple_extent_ndims(space);
    assert(rank > 0);
    Dataset result;
    result.dimensions.resize(static_cast<std::size_t>(rank));
    H5Sget_simple_extent_dims(space, result.dimensions.data(), nullptr);

    std::size_t size = 1;
    for (const hsize_t dimension : result.dimensions) {
        size *= static_cast<std::size_t>(dimension);
    }
    result.values.resize(size);
    assert(H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
        H5P_DEFAULT, result.values.data()) >= 0);

    assert(H5Sclose(space) >= 0);
    assert(H5Dclose(dataset) >= 0);
    assert(H5Fclose(file) >= 0);
    return result;
}

int read_scalar_int(const std::filesystem::path& path, const char* name)
{
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    assert(file >= 0);
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    assert(dataset >= 0);
    int value = 0;
    assert(H5Dread(dataset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL,
        H5P_DEFAULT, &value) >= 0);
    assert(H5Dclose(dataset) >= 0);
    assert(H5Fclose(file) >= 0);
    return value;
}

bool has_dataset(const std::filesystem::path& path, const char* name)
{
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    assert(file >= 0);
    const htri_t result = H5Lexists(file, name, H5P_DEFAULT);
    assert(H5Fclose(file) >= 0);
    return result > 0;
}

void test_writer()
{
    const auto directory = std::filesystem::temp_directory_path() / "hpic_data_writer_test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);

    Domain<Dim::_2D> domain(
        3, 2, 1.0, -1.0,
        {2, 3}, {4.0, 6.0}, {10.0, 20.0}
    );

    auto eb = Kokkos::create_mirror_view(domain.fields.EB);
    for (std::size_t i = 0; i < eb.extent(0); ++i) {
        for (std::size_t j = 0; j < eb.extent(1); ++j) {
            for (int component = 0; component < 6; ++component) {
                eb(i, j, component) = -999.0;
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int component = 0; component < 6; ++component) {
                eb(i + 1, j + 1, component) =
                    100.0 * i + 10.0 * j + component;
            }
        }
    }
    Kokkos::deep_copy(domain.fields.EB, eb);

    auto i1 = Kokkos::create_mirror_view(domain.particles.i1);
    auto i2 = Kokkos::create_mirror_view(domain.particles.i2);
    auto di1 = Kokkos::create_mirror_view(domain.particles.di1);
    auto di2 = Kokkos::create_mirror_view(domain.particles.di2);
    auto u1 = Kokkos::create_mirror_view(domain.particles.u1);
    auto u2 = Kokkos::create_mirror_view(domain.particles.u2);
    auto u3 = Kokkos::create_mirror_view(domain.particles.u3);
    i1(0) = 1; di1(0) = 0.25; i2(0) = 2; di2(0) = 0.50;
    i1(1) = 0; di1(1) = 0.50; i2(1) = 1; di2(1) = 0.25;
    u1(0) = 1.0; u2(0) = 2.0; u3(0) = 3.0;
    u1(1) = 4.0; u2(1) = 5.0; u3(1) = 6.0;
    Kokkos::deep_copy(domain.particles.i1, i1);
    Kokkos::deep_copy(domain.particles.i2, i2);
    Kokkos::deep_copy(domain.particles.di1, di1);
    Kokkos::deep_copy(domain.particles.di2, di2);
    Kokkos::deep_copy(domain.particles.u1, u1);
    Kokkos::deep_copy(domain.particles.u2, u2);
    Kokkos::deep_copy(domain.particles.u3, u3);

    const auto parameter_file = directory / "params.toml";
    std::ofstream config(parameter_file);
    config << "[output]\n"
           << "directory = \"" << directory.string() << "\"\n"
           << "every = 1\n"
           << "save_initial = true\n"
           << "include_ghost = false\n"
           << "output = [\"E\", \"B\", \"position\", \"momentum\"]\n";
    config.close();

    Parameters params(parameter_file.string());
    io::Writer<Dim::_2D> writer(params);
    writer.write(7, 0.35, domain);

    const auto path = directory / "step_000007.h5";
    assert(std::filesystem::exists(path));
    assert(read_scalar_int(path, "/metadata/step") == 7);
    assert(read_scalar_int(path, "/metadata/npart") == 2);

    const Dataset electric = read_dataset(path, "/fields/E");
    assert((electric.dimensions == std::vector<hsize_t> {2, 3, 3}));
    assert(electric.values[0] == 0.0);
    assert(electric.values[2] == 2.0);
    assert(electric.values[9] == 100.0);

    const Dataset position = read_dataset(path, "/particles/position");
    assert((position.dimensions == std::vector<hsize_t> {2, 3}));
    assert(std::abs(position.values[0] - 12.5) < 1.0e-12);
    assert(std::abs(position.values[1] - 25.0) < 1.0e-12);
    assert(position.values[2] == 0.0);

    const Dataset momentum = read_dataset(path, "/particles/momentum");
    assert(momentum.values[0] == 1.0);
    assert(momentum.values[1] == 2.0);
    assert(momentum.values[2] == 3.0);

    const auto selection_directory =
        std::filesystem::temp_directory_path() / "hpic_data_writer_selection_test";
    std::filesystem::remove_all(selection_directory);
    std::filesystem::create_directories(selection_directory);
    const auto selection_file = selection_directory / "params.toml";
    std::ofstream selection_config(selection_file);
    selection_config << "[output]\n"
                     << "directory = \"" << selection_directory.string() << "\"\n"
                     << "every = 1\n"
                     << "save_initial = true\n"
                     << "output = [\"E\"]\n";
    selection_config.close();

    Parameters selection_params(selection_file.string());
    io::Writer<Dim::_2D> selection_writer(selection_params);
    selection_writer.write(0, 0.0, domain);
    const auto selection_output = selection_directory / "step_000000.h5";
    assert(has_dataset(selection_output, "/fields/E"));
    assert(!has_dataset(selection_output, "/fields/B"));
    assert(!has_dataset(selection_output, "/particles/position"));

    std::filesystem::remove_all(directory);
    std::filesystem::remove_all(selection_directory);
}

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    {
        test_writer();
    }
    Kokkos::finalize();
    return 0;
}
