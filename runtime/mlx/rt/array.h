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

#ifdef __cplusplus
}
#endif

#endif
