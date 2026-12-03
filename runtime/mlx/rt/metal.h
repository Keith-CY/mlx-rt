/*
 * mlx-rt runtime layer: MLX's shader library from memory, so that a program needs no
 * mlx.metallib beside it. Needs the patch patches/mlx/0001-metallib-from-memory.patch.
 */
#ifndef MLX_RT_METAL_H
#define MLX_RT_METAL_H

#include <stddef.h>

#include "mlx/c/string.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Gives MLX the bytes of its shader library (mlx.metallib), which it then loads with Metal's
 * `newLibraryWithData:error:` before it looks for any file. The bytes must stay valid until the
 * library is loaded, which happens at the first operation on the GPU; this function must be
 * called before that. A library that Metal refuses is an error of that first operation, not a
 * fall back to files.
 */
int mlx_rt_metal_set_library_data(const void* data, size_t size);

/**
 * Where MLX loaded its shader library from: "data" for the bytes given above, otherwise the path
 * of the file. Empty until the library is loaded.
 */
int mlx_rt_metal_library_origin(mlx_string* res);

#ifdef __cplusplus
}
#endif

#endif
