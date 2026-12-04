#pragma once

#include <cstddef>

namespace hpic {

// All solver quantities use normalized code units:
// one code length = one grid spacing and one code time = one time unit.
// Therefore c_code = 1. Physical units are applied outside the solver.
using real_t = double;
using index_t = std::size_t;

}
