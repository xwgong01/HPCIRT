#include <Kokkos_Core.hpp>
#include <cassert>
#include "../containers/fields.hpp"
#include "../kernels/interpolate.hpp"

using namespace hpic;

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    {
        Mesh<Dim::_1D> mesh({2}, {1.0}, {0.0});
        Fields<Dim::_1D> fields(mesh);
        auto host = Kokkos::create_mirror_view(fields.EB);

        for (int k = 0; k < 6; ++k) {
            host(1, k) = static_cast<real_t>(k);
            host(2, k) = static_cast<real_t>(k + 10);
        }
        Kokkos::deep_copy(fields.EB, host);

        auto value = interpolate::get(fields.EB, 1, 0.25);
        for (int k = 0; k < 6; ++k) {
            assert(value[k] == static_cast<real_t>(k) + 2.5);
        }
    }
    Kokkos::finalize();
    return 0;
}
