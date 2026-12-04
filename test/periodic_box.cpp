#include <Kokkos_Core.hpp>

#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>

#include "../containers/domain.hpp"
#include "../kernels/boundaries.hpp"
#include "../kernels/boundary_config.hpp"
#include "../kernels/field_boundaries.hpp"
#include "../pgen/periodic_2d_box/pgen.hpp"

using namespace hpic;

void test_fields_and_particles()
{
    const auto parameter_file =
        std::filesystem::temp_directory_path() / "hpic_periodic_box_test.toml";
    std::ofstream config(parameter_file);
    config << "[pgen]\nEx = 0.25\nB0 = 2.0\n"
           << "[boundary]\n"
           << "particle = [[\"periodic\", \"periodic\"], "
           << "[\"periodic\", \"periodic\"]]\n"
           << "field = [[\"periodic\", \"periodic\"], "
           << "[\"periodic\", \"periodic\"]]\n";
    config.close();
    Parameters params(parameter_file.string());

    Domain<Dim::_2D> domain(
        100, 100, 1.0, 1.0,
        {4, 4}, {1.0, 1.0}, {0.0, 0.0}
    );
    pgen::init_fields(domain, params);
    const auto field_boundary = boundary_config::fields<Dim::_2D>(params);
    field_boundary::apply(domain.fields, domain.mesh, field_boundary);

    auto fields = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), domain.fields.EB);
    assert(fields(1, 1, 0) == 0.25);
    assert(std::abs(fields(2, 1, 5) - 2.0) < 1.0e-12);
    assert(std::abs(fields(0, 1, 5) + 2.0) < 1.0e-12);
    assert(std::abs(fields(5, 1, 5)) < 1.0e-12);
    assert(fields(1, 0, 5) == fields(1, 1, 5));
    assert(fields(1, 5, 5) == fields(1, 1, 5));
    assert(fields(2, 1, 4) == 0.0);

    auto initializer = pgen::init_particles(domain, params);
    Kokkos::parallel_for("periodic_box_init", domain.particles.npart, initializer);
    Kokkos::fence();
    auto i1 = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), domain.particles.i1);
    auto di1 = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), domain.particles.di1);
    auto i2 = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), domain.particles.i2);
    auto di2 = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), domain.particles.di2);
    assert(i1(0) == 0.0);
    assert(std::abs(di1(0) - 0.2) < 1.0e-12);
    assert(i1(99) == 3.0);
    assert(std::abs(di1(99) - 0.8) < 1.0e-12);
    assert(i2(0) == 0.0);
    assert(std::abs(di2(0) - 0.2) < 1.0e-12);
}

void test_periodic_particles()
{
    Particles<Dim::_2D> particles(1, 1, 1.0, 1.0);
    auto tag = Kokkos::create_mirror_view(particles.tag);
    auto i1 = Kokkos::create_mirror_view(particles.i1);
    auto di1 = Kokkos::create_mirror_view(particles.di1);
    auto i2 = Kokkos::create_mirror_view(particles.i2);
    auto di2 = Kokkos::create_mirror_view(particles.di2);
    auto u1 = Kokkos::create_mirror_view(particles.u1);
    auto u2 = Kokkos::create_mirror_view(particles.u2);

    tag(0) = alive;
    i1(0) = -1.0;
    di1(0) = 0.75;
    i2(0) = 4.0;
    di2(0) = 0.25;
    u1(0) = 2.0;
    u2(0) = -3.0;
    Kokkos::deep_copy(particles.tag, tag);
    Kokkos::deep_copy(particles.i1, i1);
    Kokkos::deep_copy(particles.di1, di1);
    Kokkos::deep_copy(particles.i2, i2);
    Kokkos::deep_copy(particles.di2, di2);
    Kokkos::deep_copy(particles.u1, u1);
    Kokkos::deep_copy(particles.u2, u2);

    boundaries::Boundaries<Dim::_2D> boundary(
        particles,
        {periodic_particle, periodic_particle,
         periodic_particle, periodic_particle,
         periodic_particle, periodic_particle},
        {4, 4}
    );
    boundary(0);
    Kokkos::fence();

    i1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.i1);
    di1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.di1);
    i2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.i2);
    di2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.di2);
    u1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.u1);
    u2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.u2);
    assert(i1(0) == 3.0);
    assert(std::abs(di1(0) - 0.75) < 1.0e-12);
    assert(i2(0) == 0.0);
    assert(std::abs(di2(0) - 0.25) < 1.0e-12);
    assert(u1(0) == 2.0);
    assert(u2(0) == -3.0);
}

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    {
        test_fields_and_particles();
        test_periodic_particles();
    }
    Kokkos::finalize();
    return 0;
}
