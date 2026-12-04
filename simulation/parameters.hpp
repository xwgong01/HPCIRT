#ifndef PARAMETERS_HPP
#define PARAMETERS_HPP

#include <toml++/toml.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include "../global/enum.hpp"

namespace hpic {

class Parameters {
    public:
    explicit Parameters(const std::string& filename):
        table {toml::parse_file(filename)}
    {}

    template <typename T>
    T get(const std::string& path) const
    {
        const toml::node* node = &table;
        std::size_t begin = 0;
        while (begin < path.size()) {
            std::size_t end = path.find('.', begin);
            if (end == std::string::npos) {
                end = path.size();
            }
            auto table_node = node->as_table();
            if (table_node == nullptr) {
                throw std::runtime_error("invalid parameter path: " + path);
            }
            node = table_node->get(path.substr(begin, end - begin));
            if (node == nullptr) {
                throw std::runtime_error("missing parameter: " + path);
            }
            begin = end + 1;
        }

        if constexpr(std::is_same_v<T, std::vector<int>>) {
            return read_array<int>(*node, path);
        } else if constexpr(std::is_same_v<T, std::vector<real_t>>) {
            return read_array<real_t>(*node, path);
        } else if constexpr(std::is_same_v<T, std::vector<std::string>>) {
            return read_array<std::string>(*node, path);
        } else if constexpr(std::is_same_v<T, std::vector<std::vector<std::string>>>) {
            return read_nested_string_array(*node, path);
        } else {
            auto value = node->value<T>();
            if (!value) {
                throw std::runtime_error("invalid parameter type: " + path);
            }
            return *value;
        }
    }

    template <typename T>
    T get(const std::string& path, const T& default_value) const
    {
        try {
            return get<T>(path);
        } catch (const std::runtime_error&) {
            return default_value;
        }
    }

    private:
    toml::table table;

    template <typename T>
    std::vector<T> read_array(const toml::node& node, const std::string& path) const
    {
        const auto* array = node.as_array();
        if (array == nullptr) {
            throw std::runtime_error("parameter is not an array: " + path);
        }

        std::vector<T> values;
        for (const auto& item : *array) {
            auto value = item.value<T>();
            if (!value) {
                throw std::runtime_error("invalid array parameter: " + path);
            }
            values.push_back(*value);
        }
        return values;
    }

    std::vector<std::vector<std::string>> read_nested_string_array(
        const toml::node& node,
        const std::string& path
    ) const
    {
        const auto* array = node.as_array();
        if (array == nullptr) {
            throw std::runtime_error("parameter is not an array: " + path);
        }

        std::vector<std::vector<std::string>> values;
        for (const auto& row_node : *array) {
            const auto* row = row_node.as_array();
            if (row == nullptr) {
                throw std::runtime_error("invalid nested array parameter: " + path);
            }

            std::vector<std::string> row_values;
            for (const auto& item : *row) {
                auto value = item.value<std::string>();
                if (!value) {
                    throw std::runtime_error("invalid nested array parameter: " + path);
                }
                row_values.push_back(*value);
            }
            values.push_back(row_values);
        }
        return values;
    }
};

}

#endif
