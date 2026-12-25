cmake_minimum_required(VERSION 3.16)
project(hpic1d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

execute_process(
    COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE pybind11_status
)
if(NOT pybind11_status EQUAL 0)
    message(FATAL_ERROR "Install pybind11 with: ${Python_EXECUTABLE} -m pip install pybind11")
endif()
find_package(pybind11 CONFIG REQUIRED PATHS ${pybind11_DIR} NO_DEFAULT_PATH)

add_library(hpic1d
    src/boundary.cpp
    src/deposit.cpp
    src/pgen.cpp
    src/pusher.cpp
    src/shape.cpp
    src/solver.cpp
)
set_target_properties(hpic1d PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(hpic1d PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hpic1d PUBLIC OpenMP::OpenMP_CXX)

pybind11_add_module(_hpic_test tests/pybind_module.cpp)
target_link_libraries(_hpic_test PRIVATE hpic1d)

enable_testing()
add_executable(test_algorithms tests/test_algorithms.cpp)
target_link_libraries(test_algorithms PRIVATE hpic1d)

foreach(algorithm_test IN ITEMS
        shape
        deposit
        periodic_boundary
        boris_electric
        boris_magnetic
        faraday
        ohm_pressure
        ohm_hall
        timestep_convergence)
    add_test(NAME algorithm_${algorithm_test}
        COMMAND test_algorithms ${algorithm_test})
endforeach()

add_test(NAME cold_uniform_plasma
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cold_plasma.py)
set_tests_properties(cold_uniform_plasma PROPERTIES
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:_hpic_test>")
