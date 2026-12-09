# test.c built through the package's CMake config file:
#
#   cmake -S dylib/tests -B <build> -DCMAKE_PREFIX_PATH=<unpacked package> -DMLXRT_WANTED=<version>
cmake_minimum_required(VERSION 3.16)
project(mlxrt_test C)

find_package(mlxrt ${MLXRT_WANTED} EXACT REQUIRED CONFIG)
message(STATUS "mlxrt ${mlxrt_VERSION}: ${mlxrt_INCLUDE_DIRS}")

add_executable(test_cmake test.c)
target_link_libraries(test_cmake PRIVATE mlxrt::mlxrt)
