# The runtime layer: C functions of this library next to mlx-c's, compiled into the same static
# library (mlxc). crates/mlx-rt-sys/build.rs copies this directory into its copy of mlx-c and
# includes this file at the end of mlx-c's CMakeLists.txt, after the mlxc target is defined.
#
#   src/array.cpp   C++ against MLX: arrays over memory MLX does not own, with a report of
#                   whether MLX copied it (mlx/rt/array.h)
#   src/coreml.mm   Objective-C++ against Core ML, with automatic reference counting: models,
#                   predictions, inputs read in place and outputs written into memory of ours
#                   (mlx/rt/coreml.h). Only with MLX_RT_COREML. It includes no MLX header.
#
# The frameworks are linked by whoever links the library: Core ML (and Foundation) for
# coreml.mm, besides what MLX needs.

option(MLX_RT_COREML "Build the Core ML bridge of the runtime layer" ON)

set(MLX_RT_DIR ${CMAKE_CURRENT_LIST_DIR}/runtime)

target_sources(mlxc PRIVATE ${MLX_RT_DIR}/src/array.cpp)
target_include_directories(mlxc PUBLIC $<BUILD_INTERFACE:${MLX_RT_DIR}>)

if(MLX_RT_COREML)
  enable_language(OBJCXX)
  target_sources(mlxc PRIVATE ${MLX_RT_DIR}/src/coreml.mm)
  target_compile_definitions(mlxc PUBLIC MLX_RT_COREML)
  set_target_properties(mlxc PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
  set_source_files_properties(${MLX_RT_DIR}/src/coreml.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
endif()
