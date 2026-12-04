# CMake generated Testfile for 
# Source directory: /home/xingwei/Documents/Observatoire/M2/HPC
# Build directory: /home/xingwei/Documents/Observatoire/M2/HPC/build
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(array_t_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/array_t_test")
set_tests_properties(array_t_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;80;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
add_test(domain_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/domain_test")
set_tests_properties(domain_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;81;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
add_test(pusher_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/pusher_test")
set_tests_properties(pusher_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;82;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
add_test(interpolate_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/interpolate_test")
set_tests_properties(interpolate_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;83;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
add_test(boundaries_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/boundaries_test")
set_tests_properties(boundaries_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;84;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
add_test(data_writer_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/data_writer_test")
set_tests_properties(data_writer_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;85;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
add_test(periodic_box_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/periodic_box_test")
set_tests_properties(periodic_box_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;86;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
add_test(deposition_test "/home/xingwei/Documents/Observatoire/M2/HPC/build/deposition_test")
set_tests_properties(deposition_test PROPERTIES  _BACKTRACE_TRIPLES "/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;87;add_test;/home/xingwei/Documents/Observatoire/M2/HPC/CMakeLists.txt;0;")
subdirs("_deps/tomlplusplus-build")
