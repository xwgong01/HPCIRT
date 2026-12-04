#ifndef BOUNDARY_CONFIG_HPP
#define BOUNDARY_CONFIG_HPP

#include <array>
#include <cctype>
#include <stdexcept>
#include <string>
#include <vector>

#include "../global/enum.hpp"
#include "../simulation/parameters.hpp"

namespace hpic {
namespace boundary_config {

inline std::string lower_case(std::string value)
{
    for (char& character : value) {
        character = static_cast<char>(
            std::tolower(static_cast<unsigned char>(character)));
    }
    return value;
}

inline particle_boundaries particle_type(const std::string& name)
{
    const std::string value = lower_case(name);
    if (value == "periodic") {
        return periodic_particle;
    }
    if (value == "reflect") {
        return reflect;
    }
    if (value == "absorb") {
        return absorb;
    }
    throw std::runtime_error("unknown particle boundary: " + name);
}

inline field_boundaries field_type(const std::string& name)
{
    const std::string value = lower_case(name);
    if (value == "periodic") {
        return periodic;
    }
    if (value == "match") {
        return match;
    }
    throw std::runtime_error("unknown field boundary: " + name);
}

template <Dimension D>
std::array<particle_boundaries, 6> particles(const Parameters& params)
{
    std::array<particle_boundaries, 6> result {
        absorb, absorb, absorb, absorb, absorb, absorb
    };
    const auto values = params.get<std::vector<std::vector<std::string>>>(
        "boundary.particle");
    if (values.size() != static_cast<std::size_t>(D)) {
        throw std::runtime_error("boundary.particle has invalid dimension");
    }

    for (std::size_t axis = 0; axis < values.size(); ++axis) {
        if (values[axis].size() != 2) {
            throw std::runtime_error("boundary.particle needs lower and upper values");
        }
        result[2 * axis] = particle_type(values[axis][0]);
        result[2 * axis + 1] = particle_type(values[axis][1]);
    }
    return result;
}

template <Dimension D>
std::array<field_boundaries, 6> fields(const Parameters& params)
{
    std::array<field_boundaries, 6> result {
        match, match, match, match, match, match
    };
    const auto values = params.get<std::vector<std::vector<std::string>>>(
        "boundary.field");
    if (values.size() != static_cast<std::size_t>(D)) {
        throw std::runtime_error("boundary.field has invalid dimension");
    }

    for (std::size_t axis = 0; axis < values.size(); ++axis) {
        if (values[axis].size() != 2) {
            throw std::runtime_error("boundary.field needs lower and upper values");
        }
        result[2 * axis] = field_type(values[axis][0]);
        result[2 * axis + 1] = field_type(values[axis][1]);
    }
    return result;
}

} // namespace boundary_config
} // namespace hpic

#endif
