/*
 * mlx-rt runtime layer: Core ML models whose inputs and outputs are MLX arrays.
 *
 * Inputs: an evaluated, contiguous MLX array of the input's element type is given to Core ML as a
 * multi-array over the array's own memory (`MLMultiArray initWithDataPointer:`). The caller keeps
 * the array alive ("pins" it) until Core ML lets go of that memory.
 *
 * Outputs: each output gets memory of this library, page-aligned and a whole number of pages,
 * which Core ML is asked to write into (`MLPredictionOptions.outputBackings`). Core ML may ignore
 * that request; whether it used the memory is checked by object identity, as its documentation
 * says to. Used memory is then taken by MLX without a copy; otherwise Core ML's own result is
 * copied once. Every hand-over reports what was copied (mlx_rt_handover).
 *
 * Compute units: CPU only, or CPU and Neural Engine. Core ML's modes that include the GPU are not
 * offered: Core ML would submit Metal work of its own, which no scheduler of this library orders.
 *
 * Threads: a model may be used from any thread. A prediction is set up, started and read on one
 * thread (the thread whose arrays it reads and makes); its completion is reported on any thread.
 * No MLX array is touched off the thread that calls these functions.
 *
 * Errors: functions that return int return 0 on success; on failure they report the error through
 * mlx-c's error handler and return a non-zero value.
 *
 * Requires macOS 14 (asynchronous predictions).
 */
#ifndef MLX_RT_COREML_H
#define MLX_RT_COREML_H

#include <stdbool.h>
#include <stddef.h>

#include "mlx/c/array.h"
#include "mlx/rt/array.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Which processors Core ML may use (MLComputeUnits). */
typedef enum mlx_rt_coreml_units_ {
  /** MLComputeUnitsCPUOnly */
  MLX_RT_COREML_CPU_ONLY = 0,
  /** MLComputeUnitsCPUAndNeuralEngine. Without a Neural Engine, Core ML runs on the CPU. */
  MLX_RT_COREML_CPU_AND_NEURAL_ENGINE = 1,
} mlx_rt_coreml_units;

/** Where an output is written. */
typedef enum mlx_rt_coreml_backing_ {
  /** Page-aligned memory of this library, taken by MLX without a copy. The default. */
  MLX_RT_COREML_BACKING_HOST = 0,
  /** No backing: Core ML allocates the output, and it is copied once. */
  MLX_RT_COREML_BACKING_NONE = 1,
  /** For tests: memory that starts 64 bytes past a page boundary, which MLX cannot take without a
     copy. */
  MLX_RT_COREML_BACKING_MISALIGNED = 2,
} mlx_rt_coreml_backing;

/** What Core ML can use in this process (MLModel.availableComputeDevices). */
typedef struct mlx_rt_coreml_devices_ {
  bool cpu;
  bool gpu;
  bool neural_engine;
  /** MLNeuralEngineComputeDevice.totalCoreCount, 0 without a Neural Engine */
  int neural_engine_cores;
} mlx_rt_coreml_devices;

/** An input or output of a model: a multi-array of fixed shape. */
typedef struct mlx_rt_coreml_feature_ {
  /** Valid as long as the model */
  const char* name;
  mlx_dtype dtype;
  int dim;
  /** `dim` sizes, valid as long as the model */
  const int* shape;
} mlx_rt_coreml_feature;

typedef struct mlx_rt_coreml_model_ {
  void* ctx;
} mlx_rt_coreml_model;

typedef struct mlx_rt_coreml_prediction_ {
  void* ctx;
} mlx_rt_coreml_prediction;

/** Lists the compute devices Core ML reports for this process. */
int mlx_rt_coreml_available_devices(mlx_rt_coreml_devices* res);

/**
 * Compiles a model (`.mlpackage` or `.mlmodel`) for this machine and moves the result to
 * `destination`, a path ending in `.mlmodelc` that does not exist yet.
 */
int mlx_rt_coreml_compile(const char* source, const char* destination);

/**
 * Loads a model. `path` is a compiled model (`.mlmodelc`), or a `.mlpackage` or `.mlmodel`, which
 * is compiled first into a temporary directory that is removed with the model.
 *
 * Every input and output must be a multi-array of fixed shape whose element type is Float16,
 * Float32, Float64 or Int32. The features are listed by name, in byte order.
 *
 * Core ML specializes a model for the device the first time it is loaded with a configuration and
 * caches that by path; such a first load can take seconds.
 */
int mlx_rt_coreml_model_load(mlx_rt_coreml_model* res, const char* path, mlx_rt_coreml_units units);

/**
 * Loads one function of a model that has several (`MLModelConfiguration.functionName`), as
 * mlx_rt_coreml_model_load loads the default one. The inputs and outputs listed are that
 * function's. `function` NULL is the default function, on any macOS; a name needs macOS 15 and is
 * an error before it. A name the model does not have is an error of Core ML's.
 *
 * Each function is a model of its own to Core ML: it is specialized and cached apart, and loading
 * two functions of one path gives two models.
 */
int mlx_rt_coreml_model_load_function(
    mlx_rt_coreml_model* res,
    const char* path,
    mlx_rt_coreml_units units,
    const char* function);

/** Lets go of a model. Predictions still running keep what they need. */
void mlx_rt_coreml_model_free(mlx_rt_coreml_model model);

size_t mlx_rt_coreml_model_inputs(mlx_rt_coreml_model model);
size_t mlx_rt_coreml_model_outputs(mlx_rt_coreml_model model);
int mlx_rt_coreml_model_input(mlx_rt_coreml_feature* res, mlx_rt_coreml_model model, size_t index);
int mlx_rt_coreml_model_output(mlx_rt_coreml_feature* res, mlx_rt_coreml_model model, size_t index);

/**
 * Makes `array` ready to be read in place as input `index`: of the input's element type
 * (converted by MLX if not: MLX_RT_COPIED_CONVERTED), evaluated, and laid out row-major without
 * gaps (copied by MLX if not: MLX_RT_COPIED_CONTIGUOUS). The shape must be the input's.
 *
 * `*res` is a new handle: to `array` itself if nothing had to change, or to the copy. Evaluates on
 * the calling thread's default stream.
 */
int mlx_rt_coreml_prepare_input(
    mlx_array* res,
    mlx_rt_copied* copied,
    mlx_rt_coreml_model model,
    size_t index,
    const mlx_array array);

/** A prediction of `model`, to give inputs to and then run or start once. */
int mlx_rt_coreml_prediction_new(mlx_rt_coreml_prediction* res, mlx_rt_coreml_model model);

/**
 * Lets go of a prediction. A prediction that is still running keeps what it needs and lets go of
 * it when it ends.
 */
void mlx_rt_coreml_prediction_free(mlx_rt_coreml_prediction prediction);

/**
 * Gives `array`, as returned by mlx_rt_coreml_prepare_input, to the prediction as input `index`,
 * as a multi-array over the array's own memory.
 *
 * `pin` is the caller's hold on the array: `release(pin)` is called exactly once, when Core ML
 * has let go of the memory (from any thread, possibly long after the prediction has ended), or
 * before this function returns if it fails. Until then the array must stay alive and unchanged.
 *
 * `res` says whether Core ML's multi-array reads the array's memory (MLX_RT_COPIED_NO; otherwise
 * Core ML copied it when the multi-array was made) and whether that memory is page-aligned.
 * Neither says what Core ML does inside a prediction: it may still convert or repack the input
 * for the Neural Engine.
 */
int mlx_rt_coreml_prediction_set_input(
    mlx_rt_handover* res,
    mlx_rt_coreml_prediction prediction,
    size_t index,
    const mlx_array array,
    void* pin,
    void (*release)(void* pin));

/** Chooses where output `index` is written (before the prediction runs). */
int mlx_rt_coreml_prediction_set_backing(
    mlx_rt_coreml_prediction prediction,
    size_t index,
    mlx_rt_coreml_backing backing);

/**
 * Runs the prediction and waits for it, on the calling thread. Core ML's synchronous prediction
 * is not thread-safe; predictions of one model run this way are serialized.
 */
int mlx_rt_coreml_prediction_run(mlx_rt_coreml_prediction prediction);

/**
 * Starts the prediction and returns (`predictionFromFeatures:options:completionHandler:`).
 * `done(payload)` is called exactly once: when the prediction has ended, successfully or not, on
 * a thread of Core ML's (possibly before this function returns); or, if this function fails,
 * before it returns. `done` must not call MLX.
 */
int mlx_rt_coreml_prediction_start(
    mlx_rt_coreml_prediction prediction,
    void (*done)(void* payload),
    void* payload);

/** True once the prediction has ended, successfully or not. */
bool mlx_rt_coreml_prediction_done(mlx_rt_coreml_prediction prediction);

/**
 * Output `index` of an ended prediction as a new array of the calling thread, once per output. An
 * error if the prediction failed: the error is Core ML's.
 *
 * `res` says what was copied: nothing if Core ML wrote into the backing and MLX took it as it
 * was; MLX_RT_COPIED_COREML_ALLOCATED if Core ML used memory of its own; MLX_RT_COPIED_REFUSED
 * if MLX would not take the backing without a copy.
 */
int mlx_rt_coreml_prediction_output(
    mlx_array* res,
    mlx_rt_handover* handover,
    mlx_rt_coreml_prediction prediction,
    size_t index);

/** For tests: the memory Core ML was given for output `index`, NULL before the prediction ran or
   without a backing. */
const void* _mlx_rt_coreml_prediction_backing(mlx_rt_coreml_prediction prediction, size_t index);

/** For tests: the memory Core ML's multi-array for input `index` reported as its storage. */
const void* _mlx_rt_coreml_prediction_input_data(mlx_rt_coreml_prediction prediction, size_t index);

#ifdef __cplusplus
}
#endif

#endif
