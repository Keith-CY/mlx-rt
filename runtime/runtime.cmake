# The runtime layer: C functions of this library next to mlx-c's, compiled into the same static
# library (mlxc). crates/mlx-rt-sys/build.rs copies this directory into its copy of mlx-c and
# includes this file at the end of mlx-c's CMakeLists.txt, after the mlxc target is defined.
#
#   src/array.cpp   C++ against MLX: arrays over memory MLX does not own, with a report of
#                   whether MLX copied it (mlx/rt/array.h)
#   src/export.cpp  an exporter for a function with keyword arguments, which mlx-c does not
#                   offer (mlx/rt/export.h)
#   src/fft.cpp     MLX's short-time Fourier transforms, which mlx-c does not offer (mlx/rt/fft.h)
#   src/metal.cpp   MLX's shader library from bytes in memory rather than a file (mlx/rt/metal.h),
#                   over patches/mlx/0001-metallib-from-memory.patch; the limits of MLX's
#                   command buffers
#   src/coreml.mm   Objective-C++ against Core ML, with automatic reference counting: models,
#                   predictions, inputs read in place and outputs written into memory of ours
#                   (mlx/rt/coreml.h). Only with MLX_RT_COREML. It includes no MLX header.
#   src/coreai.swift  Swift against Core AI (mlx/rt/coreai.h), with MLX_RT_COREAI. Not built
#                   here: CMake's Makefile generator does not compile Swift, so
#                   crates/mlx-rt-sys/build.rs compiles it into a static library of its own. It
#                   sees MLX only as Metal buffers, which array.cpp gives it.
#
# The frameworks are linked by whoever links the library: Core ML (and Foundation) for
# coreml.mm, besides what MLX needs.

option(MLX_RT_COREML "Build the Core ML bridge of the runtime layer" ON)
option(MLX_RT_COREAI "Declare the Core AI bridge of the runtime layer (built by build.rs)" OFF)

set(MLX_RT_DIR ${CMAKE_CURRENT_LIST_DIR})

target_sources(mlxc PRIVATE ${MLX_RT_DIR}/src/array.cpp ${MLX_RT_DIR}/src/export.cpp
                             ${MLX_RT_DIR}/src/fft.cpp ${MLX_RT_DIR}/src/metal.cpp)
target_include_directories(mlxc PUBLIC $<BUILD_INTERFACE:${MLX_RT_DIR}>)

if(MLX_RT_COREML)
  enable_language(OBJCXX)
  target_sources(mlxc PRIVATE ${MLX_RT_DIR}/src/coreml.mm)
  target_compile_definitions(mlxc PUBLIC MLX_RT_COREML)
  set_target_properties(mlxc PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
  set_source_files_properties(${MLX_RT_DIR}/src/coreml.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
endif()

if(MLX_RT_COREAI)
  target_compile_definitions(mlxc PUBLIC MLX_RT_COREAI)
endif()
