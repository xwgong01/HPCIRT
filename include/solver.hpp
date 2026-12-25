#pragma once

#include "field.hpp"
#include "particle.hpp"

namespace hpic {

class Solver {
public:
    Solver(real_t dt, real_t eta = 0.0, real_t nu = 0.0,
           real_t pe_k = 0.0, real_t pe_gamma = 5.0 / 3.0)
        : dt_(dt), eta_(eta), nu_(nu), pe_k_(pe_k), pe_gamma_(pe_gamma)
    {}

    // Advance fields and particles by one time step.
    void operator()(Fields& fields, Particles& particles) const;

private:
    real_t dt_;
    real_t eta_;
    real_t nu_;
    real_t pe_k_;
    real_t pe_gamma_;
};

}
