/*
 * mlx-rt runtime layer: an exporter (`mlx::core::exporter`) for a function that takes keyword
 * arguments. mlx-c 0.8.0 makes an exporter from a function of positional arguments only
 * (`mlx_function_exporter_new`); the keyword arguments of `mlx_function_exporter_apply_kwargs`
 * are then inputs of the trace that the function is never given.
 */
#ifndef MLX_RT_EXPORT_H
#define MLX_RT_EXPORT_H

#include <stdbool.h>

#include "mlx/c/closure.h"
#include "mlx/c/export.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * `mlx::core::exporter(file, fun, shapeless)` for a function of positional and keyword
 * arguments. The file is created, or emptied, at once. The result is used and freed with
 * mlx-c's functions (`mlx_function_exporter_apply_kwargs`, `mlx_function_exporter_free`); its
 * `ctx` is null on failure, with the reason given to mlx-c's error handler.
 */
mlx_function_exporter mlx_rt_function_exporter_new_kwargs(
    const char* file,
    const mlx_closure_kwargs fun,
    bool shapeless);

#ifdef __cplusplus
}
#endif

#endif
