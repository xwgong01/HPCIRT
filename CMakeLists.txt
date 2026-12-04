cmake_minimum_required(VERSION 3.16)
project(hpic_array_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Kokkos REQUIRED CONFIG)
find_package(HDF5 REQUIRED COMPONENTS C)

include(FetchContent)
FetchContent_Declare(
    tomlplusplus
    GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
    GIT_TAG v3.4.0
)
FetchContent_MakeAvailable(tomlplusplus)

add_executable(array_t_test test/array_t.cpp)
target_include_directories(array_t_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/global)
target_link_libraries(array_t_test PRIVATE Kokkos::kokkos)

add_executable(domain_test test/domain.cpp)
target_include_directories(domain_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/global)
target_link_libraries(domain_test PRIVATE Kokkos::kokkos)

add_executable(pusher_test test/pusher.cpp)
target_include_directories(pusher_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/global)
target_link_libraries(pusher_test PRIVATE Kokkos::kokkos)

add_executable(interpolate_test test/interpolate.cpp)
target_include_directories(interpolate_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/global)
target_link_libraries(interpolate_test PRIVATE Kokkos::kokkos)

add_executable(boundaries_test test/boundaries.cpp)
target_include_directories(boundaries_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/global)
target_link_libraries(boundaries_test PRIVATE Kokkos::kokkos)

add_executable(simulation simulation/simulation.cpp)
target_include_directories(simulation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/global
    ${HDF5_INCLUDE_DIRS}
)
target_link_libraries(simulation PRIVATE
    Kokkos::kokkos
    tomlplusplus::tomlplusplus
    ${HDF5_LIBRARIES}
)

add_executable(data_writer_test test/data_writer.cpp)
target_include_directories(data_writer_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/global
    ${HDF5_INCLUDE_DIRS}
)
target_link_libraries(data_writer_test PRIVATE
    Kokkos::kokkos
    tomlplusplus::tomlplusplus
    ${HDF5_LIBRARIES}
)

add_executable(periodic_box_test test/periodic_box.cpp)
target_include_directories(periodic_box_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/global
)
target_link_libraries(periodic_box_test PRIVATE
    Kokkos::kokkos
    tomlplusplus::tomlplusplus
)

add_executable(deposition_test test/deposition.cpp)
target_include_directories(deposition_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/global
)
target_link_libraries(deposition_test PRIVATE Kokkos::kokkos)

enable_testing()
add_test(NAME array_t_test COMMAND array_t_test)
add_test(NAME domain_test COMMAND domain_test)
add_test(NAME pusher_test COMMAND pusher_test)
add_test(NAME interpolate_test COMMAND interpolate_test)
add_test(NAME boundaries_test COMMAND boundaries_test)
add_test(NAME data_writer_test COMMAND data_writer_test)
add_test(NAME periodic_box_test COMMAND periodic_box_test)
add_test(NAME deposition_test COMMAND deposition_test)
