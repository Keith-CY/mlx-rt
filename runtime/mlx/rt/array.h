/*
 * mlx-rt runtime layer: arrays over memory that MLX does not own, and how an array was handed
 * over to or from another framework.
 */
#ifndef MLX_RT_ARRAY_H
#define MLX_RT_ARRAY_H

#include <stdbool.h>
#include <stddef.h>

#include "mlx/c/array.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * What was copied when an array was handed over between MLX and another framework.
 */
typedef enum mlx_rt_copied_ {
  /** Nothing: the other side used the memory as it was. */
  MLX_RT_COPIED_NO = 0,
  /** MLX converted the array to the element type the other side takes: one copy. */
  MLX_RT_COPIED_CONVERTED = 1,
  /** The array was a view (strided, offset into a larger array, or broadcast) and MLX made it
     contiguous: one copy. */
  MLX_RT_COPIED_CONTIGUOUS = 2,
  /** Core ML did not use the memory it was given and used memory of its own; the values were
     copied once between the two. */
  MLX_RT_COPIED_COREML_ALLOCATED = 3,
  /** MLX could not take the memory without a copy (Metal refused it, usually because it does not
     start on a page boundary) and copied it into memory of its own. */
  MLX_RT_COPIED_REFUSED = 4,
} mlx_rt_copied;

/**
 * The report of one hand-over: what was copied, and whether the memory the receiving side got
 * starts on a page boundary.
 */
typedef struct mlx_rt_handover_ {
  mlx_rt_copied copied;
  bool page_aligned;
} mlx_rt_handover;

/**
 * The size of a page of virtual memory in bytes: 16384 on Apple silicon.
 */
size_t mlx_rt_page_size(void);

/**
 * An array over `length` bytes at `data`, memory that the caller owns.
 *
 * MLX takes the memory without a copy when `data` starts on a page boundary and Metal accepts it
 * for a buffer without a copy (`newBufferWithBytesNoCopy`) that reads at `data`; Apple documents
 * `length` as a whole number of pages too. `length` must be at least the array's size in bytes.
 * Otherwise MLX copies the bytes into memory of its own. `*copied` says which happened; mlx-c's
 * `mlx_array_new_data_managed` does the same but does not say.
 *
 * MLX never writes into memory it was given this way: it reuses only buffers its own allocator
 * made.
 *
 * `release(payload)` is called exactly once, and must not call MLX:
 * - without a copy, when MLX no longer needs the memory: after the last array that uses it is gone
 *   and the GPU work that read it has completed, which can be on a thread of Metal's;
 * - after a copy, before this function returns;
 * - if this function fails, before it returns.
 *
 * Returns 0 on success. On failure, reports the error through mlx-c's error handler and returns
 * a non-zero value.
 */
int mlx_rt_array_new_external(
    mlx_array* res,
    bool* copied,
    void* data,
    size_t length,
    const int* shape,
    int dim,
    mlx_dtype dtype,
    void* payload,
    void (*release)(void* payload));

/**
 * An array over a part of the memory of `whole`, which must be computed: `shape` and `dtype`
 * from `offset` bytes into it. The part shares the memory, and keeps it alive, as an array
 * sliced from `whole` would; nothing is copied. `offset` must be a multiple of the size of an
 * element of `dtype`, and the part must lie within `whole`.
 *
 * Returns 0 on success. On failure, reports the error through mlx-c's error handler and returns
 * a non-zero value.
 */
int mlx_rt_array_new_part(
    mlx_array* res,
    const mlx_array whole,
    size_t offset,
    const int* shape,
    int dim,
    mlx_dtype dtype);

/**
 * Makes `array` ready to be read in place by another framework: of `dtype` (converted by MLX if
 * not: MLX_RT_COPIED_CONVERTED), evaluated, and laid out row-major without gaps (copied by MLX if
 * not: MLX_RT_COPIED_CONTIGUOUS). The shape must be `shape`. `*res` is a new handle: to `array`
 * itself if nothing had to change, or to the copy. Evaluates on the calling thread's default
 * stream, and returns once the array is computed.
 */
int mlx_rt_array_prepare(
    mlx_array* res,
    mlx_rt_copied* copied,
    const mlx_array array,
    mlx_dtype dtype,
    const int* shape,
    int dim);

/**
 * The Metal buffer under an evaluated array, for a framework that reads or writes MLX's memory
 * through Metal buffers (Core AI): `*buffer` is the `id<MTLBuffer>`, not retained, valid while
 * the array lives; `*offset` is where the array's first element is, in bytes. MLX's allocator
 * makes buffers in shared storage with untracked hazards: nothing orders another framework's
 * reads and writes against MLX's but waiting for MLX (an evaluated array is computed).
 *
 * Fails if the array is not evaluated.
 */
int mlx_rt_array_metal_buffer(void** buffer, size_t* offset, const mlx_array array);

/**
 * A new array of `shape` and `dtype` in memory of MLX's allocator, evaluated but not written: for
 * another framework to write into before anyone reads it.
 */
int mlx_rt_array_new_unwritten(mlx_array* res, const int* shape, int dim, mlx_dtype dtype);

/**
 * A copy of `array` (evaluated first) in a buffer of MLX's allocator that no other array shares,
 * row-major: for another framework to write into in place, as Core AI does a state.
 */
int mlx_rt_array_new_unshared(mlx_array* res, const mlx_array array);

/**
 * Commits the work encoded on the calling thread's default GPU stream and waits until it has
 * completed; `*queue` is then that stream's `id<MTLCommandQueue>`, not retained, valid while the
 * thread lives. Work another framework encodes on that queue runs after MLX's committed work
 * and before MLX's next command buffer, which is committed later on the same queue.
 */
int mlx_rt_gpu_queue(void** queue);

#ifdef __cplusplus
}
#endif

#endif
