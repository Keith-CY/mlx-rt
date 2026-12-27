/*
 * mlx-rt runtime layer: MLX's shader library from memory, so that a program needs no
 * mlx.metallib beside it (needs the patch patches/mlx/0001-metallib-from-memory.patch), and the
 * limits of MLX's command buffers.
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

/**
 * How much MLX puts in one command buffer before it commits it and starts the next: `ops`
 * operations, and inputs of `megabytes` MiB, each input counted once (whichever is passed
 * first). The values in use: those set with mlx_rt_metal_set_command_buffer_limits, otherwise
 * the environment's MLX_MAX_OPS_PER_BUFFER and MLX_MAX_MB_PER_BUFFER, otherwise MLX's for the
 * GPU's class.
 */
int mlx_rt_metal_command_buffer_limits(int* ops, int* megabytes);

/**
 * Sets the limits above for the whole process, over the environment, for the command buffers
 * MLX fills from then on on every thread. A value of 0 or less leaves that limit as it is.
 */
int mlx_rt_metal_set_command_buffer_limits(int ops, int megabytes);

#ifdef __cplusplus
}
#endif

#endif
