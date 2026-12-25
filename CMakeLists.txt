cmake_minimum_required(VERSION 3.16)
project(hpic1d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_library(hpic1d
    src/boundary.cpp
    src/deposit.cpp
    src/pusher.cpp
    src/shape.cpp
    src/solver.cpp
)
target_include_directories(hpic1d PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hpic1d PUBLIC OpenMP::OpenMP_CXX)
