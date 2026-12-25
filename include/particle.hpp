#pragma once

#include <stdexcept>
#include <vector>

#include "types.hpp"

namespace hpic {

// Every member array has length Npmax. Only [0, npart()) is active.
// x and x_b are code coordinates: one grid spacing has length 1.
struct Particles {
    // Species charge and mass in the user setup's self-consistent units.
    real_t charge = 1.0;
    real_t mass = 1.0;

    std::vector<index_t> id;
    std::vector<real_t> ux;
    std::vector<real_t> uy;
    std::vector<real_t> uz;
    std::vector<real_t> x;
    std::vector<real_t> w;

    std::vector<real_t> ux_b;
    std::vector<real_t> uy_b;
    std::vector<real_t> uz_b;
    std::vector<real_t> x_b;

    explicit Particles(index_t Npmax, index_t number = 0)
        : id(Npmax),
          ux(Npmax),
          uy(Npmax),
          uz(Npmax),
          x(Npmax),
          w(Npmax),
          ux_b(Npmax),
          uy_b(Npmax),
          uz_b(Npmax),
          x_b(Npmax),
          npart_(number)
    {
        if (number > Npmax) {
            throw std::invalid_argument("npart is larger than Npmax");
        }
    }

    index_t npart() const noexcept { return npart_; }

    void set_npart(index_t number)
    {
        if (number > id.size()) {
            throw std::invalid_argument("npart is larger than Npmax");
        }
        npart_ = number;
    }

    index_t capacity() const noexcept { return id.size(); }

private:
    index_t npart_ = 0;
};

}
