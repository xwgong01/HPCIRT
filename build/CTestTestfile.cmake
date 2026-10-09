# CMake generated Testfile for 
# Source directory: /home/xingwei/Documents/Observatoire/M2/HPC
# Build directory: /home/xingwei/Documents/Observatoire/M2/HPC/build
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(array_t_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/array_t_test")
set_tests_properties(array_t_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;42;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
add_test(domain_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/domain_test")
set_tests_properties(domain_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;43;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
add_test(pusher_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/pusher_test")
set_tests_properties(pusher_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;44;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
add_test(interpolate_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/interpolate_test")
set_tests_properties(interpolate_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;45;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
add_test(boundaries_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/boundaries_test")
set_tests_properties(boundaries_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;46;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
subdirs("_deps/tomlplusplus-build")
