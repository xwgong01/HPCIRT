#pragma once

#include "field.hpp"
#include "particle.hpp"

namespace hpic {

// Deposit formal particles into N and particle flux J_p = w * u / gamma.
// If buffer is true, use x_b/u*_b and write N_b/J_p_b instead.
void deposit(const Particles& particles, Fields& fields, bool buffer = false);

}
