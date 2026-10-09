#include <Kokkos_Core.hpp>
#include <cassert>
#include "../containers/domain.hpp"

using namespace hpic;

void test_1d()
{
    Domain<Dim::_1D> domain(
        10, 5, 1.0, -1.0,
        {4}, {1.0}, {0.0}
    );

    assert(domain.fields.EB.extent(0) == 6);
    assert(domain.fields.EB.extent(1) == 6);
}

void test_2d()
{
    Domain<Dim::_2D> domain(
        10, 5, 1.0, -1.0,
        {4, 5}, {1.0, 1.0}, {0.0, 0.0}
    );

    assert(domain.fields.EB.extent(0) == 6);
    assert(domain.fields.EB.extent(1) == 7);
    assert(domain.fields.EB.extent(2) == 6);
}

void test_3d()
{
    Domain<Dim::_3D> domain(
        10, 5, 1.0, -1.0,
        {4, 5, 6}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}
    );

    assert(domain.fields.EB.extent(0) == 6);
    assert(domain.fields.EB.extent(1) == 7);
    assert(domain.fields.EB.extent(2) == 8);
    assert(domain.fields.EB.extent(3) == 6);
}

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    {
        test_1d();
        test_2d();
        test_3d();
    }
    Kokkos::finalize();
    return 0;
}
