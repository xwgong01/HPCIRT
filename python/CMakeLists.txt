cmake_minimum_required(VERSION 3.16)
project(hpic_python LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(Kokkos REQUIRED CONFIG)

include(FetchContent)
FetchContent_Declare(
    tomlplusplus
    GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
    GIT_TAG v3.4.0
)
FetchContent_MakeAvailable(tomlplusplus)

pybind11_add_module(hpic bindings.cpp)
target_include_directories(hpic PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/..
    ${CMAKE_CURRENT_LIST_DIR}/../global
)
target_link_libraries(hpic PRIVATE
    Kokkos::kokkos
    tomlplusplus::tomlplusplus
)
