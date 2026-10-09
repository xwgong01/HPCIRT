#include <Kokkos_Core.hpp>
#include <cassert>
#include "../global/enum.hpp"
using namespace hpic;

int main(int argc, char** argv) {
    Kokkos::initialize(argc, argv);
    {
        array_t<real_t***> a("test", 3, 4, 5);
        Kokkos::parallel_for("set", 60, KOKKOS_LAMBDA(const int i) {
            a.data()[i] = 2.0;
        });
        Kokkos::fence();
        auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
        assert(host(0, 0, 0) == 2.0);
    }
    Kokkos::finalize();

    return 0;
}
