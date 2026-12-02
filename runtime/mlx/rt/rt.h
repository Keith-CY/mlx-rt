/*
 * mlx-rt runtime layer: the C functions it adds next to mlx-c's. Built into the same library as
 * mlx-c (see runtime/runtime.cmake). The Core ML bridge is there when the library was built with
 * MLX_RT_COREML.
 */
#ifndef MLX_RT_H
#define MLX_RT_H

#include "mlx/c/mlx.h"
#include "mlx/rt/array.h"
#ifdef MLX_RT_COREML
#include "mlx/rt/coreml.h"
#endif

#endif
