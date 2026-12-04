#pragma once

#include "field.hpp"
#include "particle.hpp"

namespace hpic {

enum push_mode {
    formal,
    predict,
    prediction = predict
};

// Relativistic Boris pusher in normalized code units with c = 1.
// x is a code coordinate and dt is a code time step. There is no physical
// dx here: one code cell and one code time unit both have value 1.
class Pusher {
public:
    explicit Pusher(real_t dt, real_t q_over_m = 1.0);

    void push(const Fields& fields, Particles& particles,
              push_mode mode = formal) const;

    // Allows the shortest syntax: pusher(fields, particles).
    void operator()(const Fields& fields, Particles& particles,
                    push_mode mode = formal) const
    {
        push(fields, particles, mode);
    }

private:
    real_t dt_;
    real_t q_over_m_;
};

}
