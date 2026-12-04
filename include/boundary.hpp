#pragma once

#include "field.hpp"
#include "particle.hpp"

namespace hpic {

enum boundary_condition {
    periodic
};

class Boundary {
public:
    explicit Boundary(index_t nx, boundary_condition condition = periodic)
        : nx_(nx), condition_(condition)
    {}

    void apply_bcs(Fields& fields) const;
    void apply_bcs(Particles& particles, bool buffer = false) const;

    void apply_bcs(Fields& fields, Particles& particles,
                   bool buffer = false) const
    {
        apply_bcs(fields);
        apply_bcs(particles, buffer);
    }

private:
    index_t nx_;
    boundary_condition condition_;
};

using boundary = Boundary;

}
