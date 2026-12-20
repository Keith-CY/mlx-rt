// The Core ML bridge of the runtime layer: see mlx/rt/coreml.h. Objective-C++ with ARC. MLX's
// classes are used only through internal.h (array.cpp).
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <sys/mman.h>

#include <algorithm>
#include <cstring>
#include <mutex>

#include "internal.h"
#include "mlx/rt/coreml.h"

using mlx_rt::Failure;

namespace {

std::string text(NSString* string) {
  return string ? std::string(string.UTF8String) : std::string();
}

std::string describe(NSError* error) {
  if (!error) {
    return "no reason given";
  }
  return text(error.localizedDescription) + " (" + text(error.domain) + " " + std::to_string(error.code) + ")";
}

// Runs `body` inside an autorelease pool (the threads that call in are not Cocoa threads and
// have none), turning a C++ or Objective-C exception into a reported error.
template <typename Body>
int guarded(Body&& body) {
  int status = 0;
  @autoreleasepool {
    try {
      body();
    } catch (const std::exception& e) {
      MLX_RT_REPORT(e.what());
      status = 1;
    } catch (...) {
      MLX_RT_REPORT("Core ML raised an exception");
      status = 1;
    }
  }
  return status;
}

mlx_dtype dtype_of(MLMultiArrayDataType type, const std::string& what) {
  switch (type) {
    case MLMultiArrayDataTypeFloat16:
      return MLX_FLOAT16;
    case MLMultiArrayDataTypeFloat32:
      return MLX_FLOAT32;
    case MLMultiArrayDataTypeFloat64:
      return MLX_FLOAT64;
    case MLMultiArrayDataTypeInt32:
      return MLX_INT32;
    default:
      throw Failure(what + " has an element type this library does not handle (" + std::to_string((long)type) + ")");
  }
}

// One input or output of a model.
struct Feature {
  std::string name;
  NSString* key = nil;
  MLMultiArrayDataType type = MLMultiArrayDataTypeFloat32;
  mlx_dtype dtype = MLX_FLOAT32;
  std::vector<int> shape;

  size_t count() const {
    size_t count = 1;
    for (int size : shape) {
      count *= static_cast<size_t>(size);
    }
    return count;
  }

  size_t bytes() const {
    return count() * mlx_rt::item_size(dtype);
  }

  NSArray<NSNumber*>* ns_shape() const {
    NSMutableArray<NSNumber*>* sizes = [NSMutableArray arrayWithCapacity:shape.size()];
    for (int size : shape) {
      [sizes addObject:@(size)];
    }
    return sizes;
  }

  // row-major, in elements
  NSArray<NSNumber*>* ns_strides() const {
    NSMutableArray<NSNumber*>* strides = [NSMutableArray arrayWithCapacity:shape.size()];
    long stride = 1;
    for (size_t i = shape.size(); i-- > 0;) {
      [strides insertObject:@(stride) atIndex:0];
      stride *= shape[i];
    }
    return strides;
  }
};

// The shape of a multi-array feature, which must be fixed.
std::vector<int> fixed_shape(MLMultiArrayConstraint* constraint, const std::string& what) {
  std::vector<int> shape;
  for (NSNumber* size in constraint.shape) {
    shape.push_back(size.intValue);
  }
  MLMultiArrayShapeConstraint* flexible = constraint.shapeConstraint;
  bool fixed = true;
  switch (flexible.type) {
    case MLMultiArrayShapeConstraintTypeEnumerated:
      fixed = flexible.enumeratedShapes.count <= 1;
      break;
    case MLMultiArrayShapeConstraintTypeRange:
      for (NSValue* range in flexible.sizeRangeForDimension) {
        fixed = fixed && range.rangeValue.length == 0;
      }
      break;
    default:
      break;
  }
  if (!fixed) {
    throw Failure(what + " has a flexible shape; only fixed shapes are handled in this version");
  }
  for (int size : shape) {
    if (size <= 0) {
      throw Failure(what + " has shape " + mlx_rt::shape_text(shape) + ", which has no elements");
    }
  }
  return shape;
}

std::vector<Feature> features(NSDictionary<NSString*, MLFeatureDescription*>* described, const char* kind) {
  std::vector<Feature> features;
  NSArray<NSString*>* names = [described.allKeys sortedArrayUsingSelector:@selector(compare:)];
  for (NSString* name in names) {
    MLFeatureDescription* description = described[name];
    std::string what = std::string(kind) + " " + text(name);
    if (description.type != MLFeatureTypeMultiArray || !description.multiArrayConstraint) {
      throw Failure(what + " is not a multi-array; only multi-arrays are handled");
    }
    Feature feature;
    feature.name = text(name);
    feature.key = name;
    feature.type = description.multiArrayConstraint.dataType;
    feature.dtype = dtype_of(feature.type, what);
    feature.shape = fixed_shape(description.multiArrayConstraint, what);
    features.push_back(std::move(feature));
  }
  return features;
}

struct Model {
  MLModel* model = nil;
  // the compiled copy of a model given as a package, removed with the model
  NSURL* compiled = nil;
  std::vector<Feature> inputs;
  std::vector<Feature> outputs;
  // Core ML's synchronous prediction is not thread-safe
  std::mutex serial;

  ~Model() {
    @autoreleasepool {
      model = nil;
      if (compiled) {
        [[NSFileManager defaultManager] removeItemAtURL:compiled error:nil];
      }
    }
  }
};

// Page-aligned memory of whole pages, for an output; unmapped when the last holder goes (the
// prediction, Core ML's multi-array over it, the MLX array over it).
struct Host {
  void* base = nullptr;
  size_t mapped = 0;
  // where the values start: `base`, or past it in the misaligned test mode
  void* data = nullptr;
  size_t length = 0;

  static std::shared_ptr<Host> make(size_t bytes, size_t offset) {
    size_t page = mlx_rt::page_size();
    size_t mapped = std::max(page, (bytes + offset + page - 1) / page * page);
    void* base = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (base == MAP_FAILED) {
      throw Failure("could not map " + std::to_string(mapped) + " bytes for an output");
    }
    auto host = std::make_shared<Host>();
    host->base = base;
    host->mapped = mapped;
    host->data = static_cast<char*>(base) + offset;
    host->length = mapped - offset;
    return host;
  }

  ~Host() {
    if (base) {
      munmap(base, mapped);
    }
  }
};

struct Input {
  MLMultiArray* array = nil;
  // what the multi-array reported as its storage
  const void* data = nullptr;
};

struct Output {
  mlx_rt_coreml_backing backing = MLX_RT_COREML_BACKING_HOST;
  std::shared_ptr<Host> host;
  MLMultiArray* given = nil;
  bool taken = false;
};

struct Prediction {
  std::shared_ptr<Model> model;
  std::vector<Input> inputs;
  std::vector<Output> outputs;
  bool started = false;

  // written by the completion, read by the thread that reads the outputs
  std::mutex mutex;
  bool done = false;
  id<MLFeatureProvider> result = nil;
  std::string error;

  // The input features and the options with the output backings, once; the prediction is started
  // after this.
  MLDictionaryFeatureProvider* begin(MLPredictionOptions** options) {
    if (started) {
      throw Failure("a prediction runs once");
    }
    NSMutableDictionary<NSString*, MLFeatureValue*>* values = [NSMutableDictionary dictionary];
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (!inputs[i].array) {
        throw Failure("input " + model->inputs[i].name + " was not given");
      }
      values[model->inputs[i].key] = [MLFeatureValue featureValueWithMultiArray:inputs[i].array];
    }
    NSError* error = nil;
    MLDictionaryFeatureProvider* provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:values
                                                                                               error:&error];
    if (!provider) {
      throw Failure("Core ML refused the inputs: " + describe(error));
    }
    NSMutableDictionary<NSString*, id>* backings = [NSMutableDictionary dictionary];
    for (size_t i = 0; i < outputs.size(); ++i) {
      Output& output = outputs[i];
      const Feature& feature = model->outputs[i];
      if (output.backing == MLX_RT_COREML_BACKING_NONE) {
        continue;
      }
      size_t offset = output.backing == MLX_RT_COREML_BACKING_MISALIGNED ? 64 : 0;
      output.host = Host::make(feature.bytes(), offset);
      // Core ML's multi-array keeps the memory mapped for as long as it lives
      std::shared_ptr<Host> kept = output.host;
      output.given = [[MLMultiArray alloc] initWithDataPointer:output.host->data
                                                         shape:feature.ns_shape()
                                                      dataType:feature.type
                                                       strides:feature.ns_strides()
                                                   deallocator:^(void*) {
                                                     (void)kept;
                                                   }
                                                         error:&error];
      if (!output.given) {
        throw Failure("making the backing of output " + feature.name + ": " + describe(error));
      }
      backings[feature.key] = output.given;
    }
    MLPredictionOptions* made = [[MLPredictionOptions alloc] init];
    made.outputBackings = backings;
    *options = made;
    started = true;
    return provider;
  }

  // Lets go of the multi-arrays over the inputs; Core ML keeps them for as long as it needs them.
  void let_go_of_inputs() {
    for (Input& input : inputs) {
      input.array = nil;
    }
  }

  void end(id<MLFeatureProvider> output, NSError* failure) {
    std::lock_guard<std::mutex> lock(mutex);
    result = output;
    if (!output) {
      error = "Core ML: the prediction failed: " + describe(failure);
    }
    done = true;
  }
};

std::shared_ptr<Model>& model_of(mlx_rt_coreml_model model) {
  if (!model.ctx) {
    throw Failure("an empty Core ML model handle");
  }
  return *static_cast<std::shared_ptr<Model>*>(model.ctx);
}

std::shared_ptr<Prediction>& prediction_of(mlx_rt_coreml_prediction prediction) {
  if (!prediction.ctx) {
    throw Failure("an empty Core ML prediction handle");
  }
  return *static_cast<std::shared_ptr<Prediction>*>(prediction.ctx);
}

void describe_feature(mlx_rt_coreml_feature* res, const Feature& feature) {
  res->name = feature.name.c_str();
  res->dtype = feature.dtype;
  res->dim = static_cast<int>(feature.shape.size());
  res->shape = feature.shape.data();
}

// Reads one element of Core ML's storage as a double.
double read_element(const void* bytes, long offset, MLMultiArrayDataType type) {
  switch (type) {
    case MLMultiArrayDataTypeFloat16:
      return static_cast<const __fp16*>(bytes)[offset];
    case MLMultiArrayDataTypeFloat32:
      return static_cast<const float*>(bytes)[offset];
    case MLMultiArrayDataTypeFloat64:
      return static_cast<const double*>(bytes)[offset];
    case MLMultiArrayDataTypeInt32:
      return static_cast<const int32_t*>(bytes)[offset];
    default:
      return 0;
  }
}

void write_element(void* to, size_t index, mlx_dtype dtype, double value) {
  switch (dtype) {
    case MLX_FLOAT16:
      static_cast<__fp16*>(to)[index] = static_cast<__fp16>(value);
      break;
    case MLX_FLOAT32:
      static_cast<float*>(to)[index] = static_cast<float>(value);
      break;
    case MLX_FLOAT64:
      static_cast<double*>(to)[index] = value;
      break;
    case MLX_INT32:
      static_cast<int32_t*>(to)[index] = static_cast<int32_t>(value);
      break;
    default:
      break;
  }
}

// Copies a multi-array that Core ML allocated, with whatever strides and element type it has,
// into `to`, row-major in the feature's element type.
void copy_out(MLMultiArray* from, const Feature& feature, void* to) {
  NSArray<NSNumber*>* shape = from.shape;
  NSArray<NSNumber*>* strides = from.strides;
  size_t dim = shape.count;
  std::vector<long> sizes(dim);
  std::vector<long> steps(dim);
  size_t count = 1;
  for (size_t d = 0; d < dim; ++d) {
    sizes[d] = shape[d].longValue;
    steps[d] = strides[d].longValue;
    count *= static_cast<size_t>(sizes[d]);
  }
  if (count != feature.count()) {
    throw Failure(
        "Core ML returned " + std::to_string(count) + " values for output " + feature.name + ", which has " +
        std::to_string(feature.count()));
  }
  MLMultiArrayDataType type = from.dataType;
  bool same = dtype_of(type, "output " + feature.name) == feature.dtype;
  bool packed = true;
  long expected = 1;
  for (size_t d = dim; d-- > 0;) {
    packed = packed && (sizes[d] == 1 || steps[d] == expected);
    expected *= sizes[d];
  }
  mlx_dtype dtype = feature.dtype;
  size_t item = mlx_rt::item_size(dtype);
  [from getBytesWithHandler:^(const void* bytes, NSInteger) {
    if (same && packed) {
      std::memcpy(to, bytes, count * item);
      return;
    }
    std::vector<long> index(dim, 0);
    for (size_t n = 0; n < count; ++n) {
      long offset = 0;
      for (size_t d = 0; d < dim; ++d) {
        offset += index[d] * steps[d];
      }
      write_element(to, n, dtype, read_element(bytes, offset, type));
      for (size_t d = dim; d-- > 0;) {
        if (++index[d] < sizes[d]) {
          break;
        }
        index[d] = 0;
      }
    }
  }];
}

} // namespace

extern "C" int mlx_rt_coreml_available_devices(mlx_rt_coreml_devices* res) {
  return guarded([&] {
    *res = mlx_rt_coreml_devices{};
    for (id<MLComputeDeviceProtocol> device in MLModel.availableComputeDevices) {
      id object = device;
      if ([object isKindOfClass:[MLCPUComputeDevice class]]) {
        res->cpu = true;
      } else if ([object isKindOfClass:[MLGPUComputeDevice class]]) {
        res->gpu = true;
      } else if ([object isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
        res->neural_engine = true;
        res->neural_engine_cores = static_cast<int>(((MLNeuralEngineComputeDevice*)object).totalCoreCount);
      }
    }
  });
}

extern "C" int mlx_rt_coreml_compile(const char* source, const char* destination) {
  return guarded([&] {
    NSURL* from = [NSURL fileURLWithPath:@(source)];
    NSURL* to = [NSURL fileURLWithPath:@(destination)];
    NSFileManager* files = [NSFileManager defaultManager];
    if ([files fileExistsAtPath:to.path]) {
      throw Failure(std::string(destination) + " exists already");
    }
    NSError* error = nil;
    NSURL* compiled = [MLModel compileModelAtURL:from error:&error];
    if (!compiled) {
      throw Failure("compiling " + std::string(source) + ": " + describe(error));
    }
    if (![files moveItemAtURL:compiled toURL:to error:&error]) {
      [files removeItemAtURL:compiled error:nil];
      throw Failure("moving the compiled model to " + std::string(destination) + ": " + describe(error));
    }
  });
}

extern "C" int mlx_rt_coreml_model_load(mlx_rt_coreml_model* res, const char* path, mlx_rt_coreml_units units) {
  return mlx_rt_coreml_model_load_function(res, path, units, nullptr);
}

extern "C" int mlx_rt_coreml_model_load_function(
    mlx_rt_coreml_model* res,
    const char* path,
    mlx_rt_coreml_units units,
    const char* function) {
  return guarded([&] {
    MLModelConfiguration* configuration = [[MLModelConfiguration alloc] init];
    if (function) {
      if (@available(macOS 15.0, *)) {
        configuration.functionName = @(function);
      } else {
        throw Failure(
            "loading function " + std::string(function) + " of " + std::string(path) +
            ": a model's functions need macOS 15");
      }
    }
    switch (units) {
      case MLX_RT_COREML_CPU_ONLY:
        configuration.computeUnits = MLComputeUnitsCPUOnly;
        break;
      case MLX_RT_COREML_CPU_AND_NEURAL_ENGINE:
        configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        break;
      default:
        throw Failure("unknown compute units " + std::to_string(static_cast<int>(units)));
    }
    auto model = std::make_shared<Model>();
    NSURL* url = [NSURL fileURLWithPath:@(path)];
    NSString* extension = url.pathExtension.lowercaseString;
    NSURL* compiled = url;
    if ([extension isEqualToString:@"mlpackage"] || [extension isEqualToString:@"mlmodel"]) {
      NSError* error = nil;
      compiled = [MLModel compileModelAtURL:url error:&error];
      if (!compiled) {
        throw Failure("compiling " + std::string(path) + ": " + describe(error));
      }
      model->compiled = compiled;
    } else if (![extension isEqualToString:@"mlmodelc"]) {
      throw Failure(std::string(path) + " is not a Core ML model (.mlmodelc, .mlpackage or .mlmodel)");
    }
    NSError* error = nil;
    model->model = [MLModel modelWithContentsOfURL:compiled configuration:configuration error:&error];
    if (!model->model) {
      const std::string what = function ? "function " + std::string(function) + " of " : "";
      throw Failure("loading " + what + std::string(path) + ": " + describe(error));
    }
    MLModelDescription* description = model->model.modelDescription;
    model->inputs = features(description.inputDescriptionsByName, "input");
    model->outputs = features(description.outputDescriptionsByName, "output");
    res->ctx = new std::shared_ptr<Model>(std::move(model));
  });
}

extern "C" void mlx_rt_coreml_model_free(mlx_rt_coreml_model model) {
  @autoreleasepool {
    delete static_cast<std::shared_ptr<Model>*>(model.ctx);
  }
}

extern "C" size_t mlx_rt_coreml_model_inputs(mlx_rt_coreml_model model) {
  return model.ctx ? model_of(model)->inputs.size() : 0;
}

extern "C" size_t mlx_rt_coreml_model_outputs(mlx_rt_coreml_model model) {
  return model.ctx ? model_of(model)->outputs.size() : 0;
}

extern "C" int mlx_rt_coreml_model_input(mlx_rt_coreml_feature* res, mlx_rt_coreml_model model, size_t index) {
  return guarded([&] {
    auto& inputs = model_of(model)->inputs;
    if (index >= inputs.size()) {
      throw Failure("the model has " + std::to_string(inputs.size()) + " inputs, not " + std::to_string(index + 1));
    }
    describe_feature(res, inputs[index]);
  });
}

extern "C" int mlx_rt_coreml_model_output(mlx_rt_coreml_feature* res, mlx_rt_coreml_model model, size_t index) {
  return guarded([&] {
    auto& outputs = model_of(model)->outputs;
    if (index >= outputs.size()) {
      throw Failure("the model has " + std::to_string(outputs.size()) + " outputs, not " + std::to_string(index + 1));
    }
    describe_feature(res, outputs[index]);
  });
}

extern "C" int mlx_rt_coreml_prepare_input(
    mlx_array* res,
    mlx_rt_copied* copied,
    mlx_rt_coreml_model model,
    size_t index,
    const mlx_array array) {
  return guarded([&] {
    auto& inputs = model_of(model)->inputs;
    if (index >= inputs.size()) {
      throw Failure("the model has " + std::to_string(inputs.size()) + " inputs, not " + std::to_string(index + 1));
    }
    const Feature& feature = inputs[index];
    mlx_rt_copied how = MLX_RT_COPIED_NO;
    mlx_array ready;
    try {
      ready = mlx_rt::prepare(array, feature.dtype, feature.shape, &how);
    } catch (const std::exception& e) {
      throw Failure("input " + feature.name + ": " + e.what());
    }
    mlx_array_free(*res);
    *res = ready;
    *copied = how;
  });
}

extern "C" int mlx_rt_coreml_prediction_new(mlx_rt_coreml_prediction* res, mlx_rt_coreml_model model) {
  return guarded([&] {
    auto prediction = std::make_shared<Prediction>();
    prediction->model = model_of(model);
    prediction->inputs.resize(prediction->model->inputs.size());
    prediction->outputs.resize(prediction->model->outputs.size());
    res->ctx = new std::shared_ptr<Prediction>(std::move(prediction));
  });
}

extern "C" void mlx_rt_coreml_prediction_free(mlx_rt_coreml_prediction prediction) {
  @autoreleasepool {
    delete static_cast<std::shared_ptr<Prediction>*>(prediction.ctx);
  }
}

extern "C" int mlx_rt_coreml_prediction_set_input(
    mlx_rt_handover* res,
    mlx_rt_coreml_prediction handle,
    size_t index,
    const mlx_array array,
    void* pin,
    void (*release)(void* pin)) {
  // fires once: when Core ML's multi-array goes, or when this function fails
  auto once = std::make_shared<mlx_rt::ReleaseOnce>([pin, release]() {
    if (release) {
      release(pin);
    }
  });
  return guarded([&] {
    Prediction& prediction = *prediction_of(handle);
    if (prediction.started) {
      throw Failure("the prediction has started; its inputs cannot change");
    }
    if (index >= prediction.inputs.size()) {
      throw Failure(
          "the model has " + std::to_string(prediction.inputs.size()) + " inputs, not " + std::to_string(index + 1));
    }
    const Feature& feature = prediction.model->inputs[index];
    mlx_rt::Layout layout = mlx_rt::layout(array);
    std::string what = "input " + feature.name;
    if (!layout.available) {
      throw Failure(what + ": the array is not evaluated (use mlx_rt_coreml_prepare_input)");
    }
    if (layout.dtype != feature.dtype || layout.shape != feature.shape) {
      throw Failure(what + ": the array's element type or shape is not the input's (use mlx_rt_coreml_prepare_input)");
    }
    if (!layout.row_contiguous) {
      throw Failure(what + ": the array is not contiguous (use mlx_rt_coreml_prepare_input)");
    }
    std::shared_ptr<mlx_rt::ReleaseOnce> held = once;
    NSError* error = nil;
    MLMultiArray* multi = [[MLMultiArray alloc] initWithDataPointer:layout.data
                                                              shape:feature.ns_shape()
                                                           dataType:feature.type
                                                            strides:feature.ns_strides()
                                                        deallocator:^(void*) {
                                                          held->fire();
                                                        }
                                                              error:&error];
    if (!multi) {
      throw Failure("Core ML refused " + what + ": " + describe(error));
    }
    __block const void* seen = nullptr;
    [multi getBytesWithHandler:^(const void* bytes, NSInteger) {
      seen = bytes;
    }];
    prediction.inputs[index].array = multi;
    prediction.inputs[index].data = seen;
    res->copied = seen == layout.data ? MLX_RT_COPIED_NO : MLX_RT_COPIED_COREML_ALLOCATED;
    res->page_aligned = mlx_rt::page_aligned(seen);
  });
}

extern "C" int mlx_rt_coreml_prediction_set_backing(
    mlx_rt_coreml_prediction handle,
    size_t index,
    mlx_rt_coreml_backing backing) {
  return guarded([&] {
    Prediction& prediction = *prediction_of(handle);
    if (prediction.started) {
      throw Failure("the prediction has started; its outputs cannot change");
    }
    if (index >= prediction.outputs.size()) {
      throw Failure(
          "the model has " + std::to_string(prediction.outputs.size()) + " outputs, not " + std::to_string(index + 1));
    }
    if (backing != MLX_RT_COREML_BACKING_HOST && backing != MLX_RT_COREML_BACKING_NONE &&
        backing != MLX_RT_COREML_BACKING_MISALIGNED) {
      throw Failure("unknown backing " + std::to_string(static_cast<int>(backing)));
    }
    prediction.outputs[index].backing = backing;
  });
}

extern "C" int mlx_rt_coreml_prediction_run(mlx_rt_coreml_prediction handle) {
  return guarded([&] {
    std::shared_ptr<Prediction> prediction = prediction_of(handle);
    MLPredictionOptions* options = nil;
    MLDictionaryFeatureProvider* features = prediction->begin(&options);
    prediction->let_go_of_inputs();
    NSError* error = nil;
    id<MLFeatureProvider> output = nil;
    {
      std::lock_guard<std::mutex> serial(prediction->model->serial);
      output = [prediction->model->model predictionFromFeatures:features options:options error:&error];
    }
    prediction->end(output, error);
    if (!output) {
      throw Failure("Core ML: the prediction failed: " + describe(error));
    }
  });
}

extern "C" int mlx_rt_coreml_prediction_start(
    mlx_rt_coreml_prediction handle,
    void (*done)(void* payload),
    void* payload) {
  bool started = false;
  int status = guarded([&] {
    std::shared_ptr<Prediction> prediction = prediction_of(handle);
    MLPredictionOptions* options = nil;
    MLDictionaryFeatureProvider* features = prediction->begin(&options);
    prediction->let_go_of_inputs();
    // copies: a block captures a variable of reference type, as the lambda's captures are, by
    // reference, and this function's arguments are gone by the time Core ML calls the block
    void (*on_done)(void*) = done;
    void* context = payload;
    [prediction->model->model predictionFromFeatures:features
                                             options:options
                                   completionHandler:^(id<MLFeatureProvider> output, NSError* error) {
                                     prediction->end(output, error);
                                     if (on_done) {
                                       on_done(context);
                                     }
                                   }];
    started = true;
  });
  if (!started && done) {
    done(payload);
  }
  return status;
}

extern "C" bool mlx_rt_coreml_prediction_done(mlx_rt_coreml_prediction handle) {
  if (!handle.ctx) {
    return false;
  }
  Prediction& prediction = *prediction_of(handle);
  std::lock_guard<std::mutex> lock(prediction.mutex);
  return prediction.done;
}

extern "C" int mlx_rt_coreml_prediction_output(
    mlx_array* res,
    mlx_rt_handover* handover,
    mlx_rt_coreml_prediction handle,
    size_t index) {
  return guarded([&] {
    Prediction& prediction = *prediction_of(handle);
    if (index >= prediction.outputs.size()) {
      throw Failure(
          "the model has " + std::to_string(prediction.outputs.size()) + " outputs, not " + std::to_string(index + 1));
    }
    id<MLFeatureProvider> result = nil;
    {
      std::lock_guard<std::mutex> lock(prediction.mutex);
      if (!prediction.done) {
        throw Failure("the prediction has not ended");
      }
      if (!prediction.error.empty()) {
        throw Failure(prediction.error);
      }
      result = prediction.result;
    }
    Output& output = prediction.outputs[index];
    const Feature& feature = prediction.model->outputs[index];
    if (output.taken) {
      throw Failure("output " + feature.name + " was taken already");
    }
    MLMultiArray* got = [result featureValueForName:feature.key].multiArrayValue;
    if (!got) {
      throw Failure("Core ML returned no multi-array for output " + feature.name);
    }
    std::shared_ptr<Host> host;
    mlx_rt_copied copied = MLX_RT_COPIED_NO;
    // the documented test of whether Core ML used the backing: the output is the same object
    if (output.given && got == output.given) {
      host = output.host;
    } else {
      host = Host::make(feature.bytes(), 0);
      copy_out(got, feature, host->data);
      copied = MLX_RT_COPIED_COREML_ALLOCATED;
    }
    // the MLX array keeps the memory mapped for as long as it needs it
    auto release = std::make_shared<mlx_rt::ReleaseOnce>([host]() mutable { host.reset(); });
    bool refused = false;
    mlx_array array = mlx_rt::wrap(host->data, host->length, feature.shape, feature.dtype, release, &refused);
    if (refused && copied == MLX_RT_COPIED_NO) {
      copied = MLX_RT_COPIED_REFUSED;
    }
    output.taken = true;
    mlx_array_free(*res);
    *res = array;
    handover->copied = copied;
    handover->page_aligned = mlx_rt::page_aligned(host->data);
  });
}

extern "C" const void* _mlx_rt_coreml_prediction_backing(mlx_rt_coreml_prediction handle, size_t index) {
  if (!handle.ctx) {
    return nullptr;
  }
  Prediction& prediction = *prediction_of(handle);
  if (index >= prediction.outputs.size() || !prediction.outputs[index].host) {
    return nullptr;
  }
  return prediction.outputs[index].host->data;
}

extern "C" const void* _mlx_rt_coreml_prediction_input_data(mlx_rt_coreml_prediction handle, size_t index) {
  if (!handle.ctx) {
    return nullptr;
  }
  Prediction& prediction = *prediction_of(handle);
  return index < prediction.inputs.size() ? prediction.inputs[index].data : nullptr;
}
