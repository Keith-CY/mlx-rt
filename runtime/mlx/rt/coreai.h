/*
 * mlx-rt runtime layer: Core AI models whose inputs, outputs and states are MLX arrays.
 *
 * Implemented in Swift (runtime/src/coreai.swift), since Core AI has no interface in C or
 * Objective-C; the functions here are its `@_cdecl` exports. The Swift side sees no MLX type: an
 * array reaches it as the Metal buffer MLX's allocator made for it and a byte offset
 * (mlx_rt_array_metal_buffer), and Core AI reads and writes that buffer through a view
 * (`NDArray.RawView`, `MutableRawView`) made inside the task that runs the inference, because
 * views are non-escapable and cannot be kept between two C calls.
 *
 * Inputs: an evaluated, contiguous MLX array of the input's element type and shape. MLX's buffers
 * are in shared storage with untracked hazards, so nothing orders Core AI's reads against MLX's
 * writes but waiting for MLX: the array must be computed (evaluated) when it is given.
 *
 * Outputs: written by Core AI into arrays the caller made beforehand (mlx_rt_array_new_unwritten),
 * given as output views. States: arrays read and written in place by every inference given them.
 *
 * Compute units: CPU only, the GPU preferred, or the Neural Engine preferred. CPU only runs with
 * mlx_rt_coreai_prediction_start (`run`), which reads and writes the buffers in place. A preferred
 * unit runs only with mlx_rt_coreai_prediction_encode, on the worker's own command queue: `run`
 * would copy every value, and its GPU work would go to a queue of Core AI's own, outside any order
 * of this library. With the GPU preferred, Core AI's command buffers all go to the queue given and
 * wait for the work before them there; with the Neural Engine preferred, Core AI does not wait for
 * the work already on the queue, so the caller must wait for it (mlx_rt_gpu_queue does) before
 * encoding. Core AI's `.default` (every unit, chosen by Core AI) is not offered: it encodes its GPU
 * work on a queue of its own and blocks the caller until it has run.
 *
 * Availability: macOS 27 or later at run time. The library is built against the macOS 27 SDK but
 * for macOS 14: before macOS 27 every function here fails, except mlx_rt_coreai_available, which
 * says so.
 *
 * Threads: models and functions may be used from any thread. A prediction is set up and started on
 * one thread; its completion is reported on any thread. No MLX array is touched here.
 *
 * Errors: functions that return int return 0 on success; on failure they report the error through
 * mlx-c's error handler and return a non-zero value.
 */
#ifndef MLX_RT_COREAI_H
#define MLX_RT_COREAI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "mlx/c/array.h"
#include "mlx/rt/array.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Which processors Core AI may use (SpecializationOptions). */
typedef enum mlx_rt_coreai_units_ {
  /** SpecializationOptions.cpuOnly */
  MLX_RT_COREAI_CPU_ONLY = 0,
  /* 1 was SpecializationOptions.default, no longer offered; loading with it fails */
  /** SpecializationOptions(preferredComputeUnitKind: .gpu), encoded only */
  MLX_RT_COREAI_PREFER_GPU = 2,
  /** SpecializationOptions(preferredComputeUnitKind: .neuralEngine), encoded only */
  MLX_RT_COREAI_PREFER_NEURAL_ENGINE = 3,
} mlx_rt_coreai_units;

/** The compute units Core AI reports on this machine. */
typedef struct mlx_rt_coreai_unit_kinds_ {
  bool cpu;
  bool gpu;
  bool neural_engine;
} mlx_rt_coreai_unit_kinds;

/** Which list of a function's values. */
typedef enum mlx_rt_coreai_kind_ {
  MLX_RT_COREAI_INPUT = 0,
  MLX_RT_COREAI_OUTPUT = 1,
  MLX_RT_COREAI_STATE = 2,
} mlx_rt_coreai_kind;

/** An input, output or state of a function: an array. */
typedef struct mlx_rt_coreai_value_ {
  /** Valid as long as the function */
  const char* name;
  mlx_dtype dtype;
  int dim;
  /** `dim` sizes, -1 for a dynamic one; valid as long as the function */
  const int64_t* shape;
  /** `dim` strides in elements that avoid a layout change inside Core AI, or NULL if the
     descriptor gives none; valid as long as the function */
  const int64_t* preferred_strides;
} mlx_rt_coreai_value;

typedef struct mlx_rt_coreai_model_ {
  void* ctx;
} mlx_rt_coreai_model;

typedef struct mlx_rt_coreai_function_ {
  void* ctx;
} mlx_rt_coreai_function;

typedef struct mlx_rt_coreai_prediction_ {
  void* ctx;
} mlx_rt_coreai_prediction;

/** True on macOS 27 or later, where Core AI is. */
bool mlx_rt_coreai_available(void);

/** For tests: act as on a system without Core AI (true), or as the system is (false). */
void _mlx_rt_coreai_act_unavailable(bool unavailable);

/** The compute units Core AI reports. */
int mlx_rt_coreai_available_units(mlx_rt_coreai_unit_kinds* res);

/**
 * Loads a model: an `.aimodel` (specialized for this machine when it is loaded, which is cached)
 * or an `.aimodelc` compiled ahead of time. `cache_directory` is reserved and must be NULL: the
 * shared cache is used.
 */
int mlx_rt_coreai_model_load(
    mlx_rt_coreai_model* res,
    const char* path,
    mlx_rt_coreai_units units,
    const char* cache_directory);

/** Lets go of a model. Functions and predictions keep what they need. */
void mlx_rt_coreai_model_free(mlx_rt_coreai_model model);

/** The names of the model's functions, in byte order. */
size_t mlx_rt_coreai_model_functions(mlx_rt_coreai_model model);
/** Valid as long as the model */
const char* mlx_rt_coreai_model_function_name(mlx_rt_coreai_model model, size_t index);

/** Loads the model's function `name`. */
int mlx_rt_coreai_function_load(mlx_rt_coreai_function* res, mlx_rt_coreai_model model, const char* name);

void mlx_rt_coreai_function_free(mlx_rt_coreai_function function);

/** How many values of `kind` the function has. */
size_t mlx_rt_coreai_function_count(mlx_rt_coreai_function function, mlx_rt_coreai_kind kind);

/** Value `index` of `kind`, in the order of names in bytes. */
int mlx_rt_coreai_function_value(
    mlx_rt_coreai_value* res,
    mlx_rt_coreai_function function,
    mlx_rt_coreai_kind kind,
    size_t index);

/** An inference of `function`, to give inputs, outputs and states to and run once. */
int mlx_rt_coreai_prediction_new(mlx_rt_coreai_prediction* res, mlx_rt_coreai_function function);

/** Lets go of a prediction. One that is still running keeps what it needs and lets go of it when
   it ends. */
void mlx_rt_coreai_prediction_free(mlx_rt_coreai_prediction prediction);

/**
 * Gives value `index` of `kind`: the Metal buffer `buffer` (an `id<MTLBuffer>` in shared storage,
 * not retained) from byte `offset`, row-major, of the value's element type and of `shape` (which
 * fills in the value's dynamic sizes). An input is read, an output written, a state read and
 * written.
 *
 * `pin` is the caller's hold on the array that owns the buffer: `release(pin)` is called exactly
 * once, when Core AI has let go of the memory (from any thread, after the inference has ended), or
 * before this function returns if it fails. Until then the array must stay alive, and no one else
 * may write it (nor read it, for an output or a state).
 */
int mlx_rt_coreai_prediction_set(
    mlx_rt_coreai_prediction prediction,
    mlx_rt_coreai_kind kind,
    size_t index,
    void* buffer,
    size_t offset,
    const int* shape,
    int dim,
    void* pin,
    void (*release)(void* pin));

/**
 * Starts the inference in a Swift task (`InferenceFunction.run`) and returns. `done(payload)` is
 * called exactly once: when the inference has ended, successfully or not, on a thread of Swift's
 * (possibly before this function returns); or, if this function fails, before it returns. For a
 * model loaded with MLX_RT_COREAI_CPU_ONLY; it fails for one with a preferred unit.
 */
int mlx_rt_coreai_prediction_start(
    mlx_rt_coreai_prediction prediction,
    void (*done)(void* payload),
    void* payload);

/**
 * Encodes the inference on `queue` (an `id<MTLCommandQueue>`, not retained: the worker's, from
 * mlx_rt_gpu_queue) through a `ComputeStream` over it (`InferenceFunction.encode`), and returns;
 * `done(payload)` is called as by mlx_rt_coreai_prediction_start, once the work encoded has
 * completed. Inputs, outputs and states are given as `AsyncValue`s over their buffers, which no
 * unit copies. The work committed to `queue` before this call must have completed: with the
 * Neural Engine preferred, Core AI does not wait for it (mlx_rt_gpu_queue waits for the worker's
 * stream). With the Neural Engine preferred, this call blocks while the inference runs (about a
 * millisecond for a small encoder).
 */
int mlx_rt_coreai_prediction_encode(
    mlx_rt_coreai_prediction prediction,
    void* queue,
    void (*done)(void* payload),
    void* payload);

/** True once the inference has ended, successfully or not. */
bool mlx_rt_coreai_prediction_done(mlx_rt_coreai_prediction prediction);

/**
 * After the end: 0 if the inference succeeded and every output was written into the buffer it was
 * given; otherwise the error. If Core AI returned an output in memory of its own instead,
 * `*copied` (one per output, in order) is set and the values are copied into the given buffer,
 * which is not an error.
 */
int mlx_rt_coreai_prediction_finish(mlx_rt_coreai_prediction prediction, bool* copied, size_t outputs);

/** For tests: cancels the Swift task that runs a started inference. What that does to the
   inference is reported by mlx_rt_coreai_prediction_finish. */
void _mlx_rt_coreai_prediction_cancel_task(mlx_rt_coreai_prediction prediction);

#ifdef __cplusplus
}
#endif

#endif
