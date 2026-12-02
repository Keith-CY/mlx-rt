// The Core AI bridge of the runtime layer: the C functions of mlx/rt/coreai.h, in Swift, since Core
// AI has no interface in C or Objective-C. Built by crates/mlx-rt-sys/build.rs into a static
// library of its own (`swiftc -parse-as-library -emit-library -static`), for macOS 14: every use
// of Core AI is behind `#available(macOS 27, *)`, and its symbols are imported weakly.
//
// No MLX type is seen here. An array arrives as the Metal buffer MLX's allocator made for it (in
// shared storage) and a byte offset; Core AI reads and writes that buffer through views. Views are
// non-escapable and borrow what they view, so they cannot be kept between two C calls: they are
// made inside the task that runs the inference, each in a frame of a recursion (`nest`) whose
// innermost frame runs it, so that every view lives as long as the call that uses it.
//
// What crosses into a task is a class of plain references (`Prediction`), handed over as
// `@unchecked Sendable`: the C side sets a prediction up on one thread, starts it once, and only
// reads what the task wrote after the task has said it ended (under a lock).
import Foundation
import Metal
@_weakLinked import CoreAI

public typealias Callback = @convention(c) (UnsafeMutableRawPointer?) -> Void

// mlx-c's error handler, through the runtime layer (array.cpp): the message of a failed call
@_silgen_name("mlx_rt_report_error")
func mlx_rt_report_error(_ message: UnsafePointer<CChar>)

/// A failure with a message for the caller.
struct Failure: Error, CustomStringConvertible {
  let description: String
  init(_ description: String) { self.description = description }
}

func text(_ error: any Error) -> String {
  if let failure = error as? Failure {
    return failure.description
  }
  if error is CancellationError {
    return "Core AI: the inference was cancelled (CancellationError)"
  }
  return "Core AI: \(String(describing: error))"
}

/// Runs `body`, turning a thrown error into a reported one: 0 on success, 1 on failure.
func guarded(_ body: () throws -> Void) -> Int32 {
  do {
    try body()
    return 0
  } catch {
    text(error).withCString { mlx_rt_report_error($0) }
    return 1
  }
}

/// For tests: whether the calling thread acts as on a system without Core AI. Per thread, so that a
/// test that sets it does not change what tests on other threads see.
let actUnavailableKey = "mlx_rt_coreai_act_unavailable"

var actUnavailable: Bool {
  get { Thread.current.threadDictionary[actUnavailableKey] as? Bool ?? false }
  set { Thread.current.threadDictionary[actUnavailableKey] = newValue }
}

func unavailable() -> Failure {
  Failure("Core AI is not available: it needs macOS 27 or later")
}

/// Waits on this thread for an asynchronous `body`. The threads that call in are the caller's (a
/// worker's), never Swift's own, so blocking one does not hold up the tasks it waits for.
func blocking<T>(_ body: @escaping @Sendable () async throws -> T) throws -> T {
  let box = Outcome<T>()
  let semaphore = DispatchSemaphore(value: 0)
  Task.detached {
    do {
      box.result = .success(try await body())
    } catch {
      box.result = .failure(error)
    }
    semaphore.signal()
  }
  semaphore.wait()
  return try box.result!.get()
}

final class Outcome<T>: @unchecked Sendable {
  var result: Result<T, any Error>?
}

/// A C string that lives as long as its owner.
final class CText {
  let pointer: UnsafeMutablePointer<CChar>
  init(_ string: String) { pointer = strdup(string)! }
  deinit { free(pointer) }
}

/// Int64 values at a stable address, for the C side to read.
final class CInts {
  let pointer: UnsafeMutablePointer<Int64>
  let count: Int
  init(_ values: [Int]) {
    count = values.count
    pointer = .allocate(capacity: max(count, 1))
    for (i, value) in values.enumerated() {
      pointer[i] = Int64(value)
    }
  }
  deinit { pointer.deallocate() }
}

// mlx_dtype's values (mlx/c/array.h)
let mlxDtypes: [(String, Int32)] = [
  ("bool", 0), ("uint8", 1), ("uint16", 2), ("uint32", 3), ("uint64", 4), ("int8", 5), ("int16", 6),
  ("int32", 7), ("int64", 8), ("float16", 9), ("float32", 10), ("float64", 11), ("bfloat16", 12),
  ("cfloat32", 13),
]

@available(macOS 27, *)
func mlxDtype(_ type: NDArray.ScalarType) -> Int32? {
  let name = String(describing: type)
  return mlxDtypes.first { $0.0 == name }?.1
}

/// One input, output or state of a function.
@available(macOS 27, *)
final class Value {
  let name: String
  let cName: CText
  let scalarType: NDArray.ScalarType
  let dtype: Int32
  let shape: [Int]
  let cShape: CInts
  let preferred: CInts?
  let descriptor: NDArrayDescriptor

  init(name: String, descriptor: InferenceValue.Descriptor?, kind: String) throws {
    guard case .ndArray(let array)? = descriptor else {
      throw Failure("\(kind) \(name) is not an array; only arrays are handled")
    }
    guard let code = mlxDtype(array.scalarType) else {
      throw Failure("\(kind) \(name) has an element type this library does not handle (\(array.scalarType))")
    }
    if array.interleaveLayout != nil {
      throw Failure("\(kind) \(name) has an interleaved layout, which this library does not handle")
    }
    self.name = name
    cName = CText(name)
    scalarType = array.scalarType
    dtype = code
    shape = array.shape.map { array.hasDynamicShape && $0 < 0 ? -1 : $0 }
    cShape = CInts(shape)
    let strides = array.preferredStrides
    preferred = strides.count == array.shape.count ? CInts(strides) : nil
    self.descriptor = array
  }
}

@available(macOS 27, *)
final class Model {
  let model: AIModel
  let names: [String]
  let cNames: [CText]
  /// Loaded with a preferred unit: run only through mlx_rt_coreai_prediction_encode
  let encodedOnly: Bool
  init(_ model: AIModel, encodedOnly: Bool) {
    self.model = model
    self.encodedOnly = encodedOnly
    names = model.functionNames.sorted { Array($0.utf8).lexicographicallyPrecedes(Array($1.utf8)) }
    cNames = names.map(CText.init)
  }
}

@available(macOS 27, *)
final class Function: @unchecked Sendable {
  let function: InferenceFunction
  // inputs, outputs, states, each by name in byte order
  let values: [[Value]]
  let encodedOnly: Bool

  init(_ function: InferenceFunction, encodedOnly: Bool) throws {
    self.function = function
    self.encodedOnly = encodedOnly
    let descriptor = function.descriptor
    let byBytes = { (names: [String]) in names.sorted { Array($0.utf8).lexicographicallyPrecedes(Array($1.utf8)) } }
    values = [
      try byBytes(descriptor.inputNames).map { try Value(name: $0, descriptor: descriptor.inputDescriptor(of: $0), kind: "input") },
      try byBytes(descriptor.outputNames).map { try Value(name: $0, descriptor: descriptor.outputDescriptor(of: $0), kind: "output") },
      try byBytes(descriptor.stateNames).map { try Value(name: $0, descriptor: descriptor.stateDescriptor(of: $0), kind: "state") },
    ]
  }
}

/// The memory given for one value, and the caller's hold on it.
final class Given: @unchecked Sendable {
  let buffer: any MTLBuffer
  let offset: Int
  let shape: [Int]
  let pin: UnsafeMutableRawPointer?
  let release: Callback?
  var released = false

  init(buffer: any MTLBuffer, offset: Int, shape: [Int], pin: UnsafeMutableRawPointer?, release: Callback?) {
    self.buffer = buffer
    self.offset = offset
    self.shape = shape
    self.pin = pin
    self.release = release
  }

  func letGo() {
    if !released {
      released = true
      release?(pin)
    }
  }

  deinit { letGo() }
}

/// One spot to fill in the views: a value and the memory given for it.
@available(macOS 27, *)
struct Slot: @unchecked Sendable {
  let kind: Int
  let value: Value
  let given: Given
}

@available(macOS 27, *)
final class Prediction: @unchecked Sendable {
  let function: Function
  var given: [[Given?]]
  var started = false

  let lock = NSLock()
  var done = false
  var error: String?
  // per output: Core AI returned memory of its own, copied into the given buffer
  var copied: [Bool]
  var task: Task<Void, Never>?
  var stream: ComputeStream?

  init(_ function: Function) {
    self.function = function
    given = function.values.map { Array(repeating: nil, count: $0.count) }
    copied = Array(repeating: false, count: function.values[1].count)
  }

  /// The values with their memory, once: every one must have been given.
  func begin() throws -> [Slot] {
    if started {
      throw Failure("a prediction runs once")
    }
    var slots: [Slot] = []
    for kind in 0..<3 {
      for (index, value) in function.values[kind].enumerated() {
        guard let memory = given[kind][index] else {
          throw Failure("\(["input", "output", "state"][kind]) \(value.name) was not given")
        }
        slots.append(Slot(kind: kind, value: value, given: memory))
      }
    }
    started = true
    return slots
  }

  /// Lets go of every pin: Core AI is done with the memory.
  func letGo() {
    for list in given {
      for memory in list {
        memory?.letGo()
      }
    }
  }

  func end(_ failure: String?) {
    lock.lock()
    error = failure
    done = true
    lock.unlock()
  }
}

/// What a recursion frame passes on: the three sets of views being built.
@available(macOS 27, *)
func nest<R>(
  _ slots: ArraySlice<Slot>,
  _ inputs: consuming InferenceFunction.Inputs,
  _ states: consuming InferenceFunction.MutableViews,
  _ outputs: consuming InferenceFunction.MutableViews,
  _ then: (borrowing InferenceFunction.Inputs, consuming InferenceFunction.MutableViews, consuming InferenceFunction.MutableViews) async throws -> R
) async throws -> R {
  guard let slot = slots.first else {
    return try await then(inputs, states, outputs)
  }
  let buffer = slot.given.buffer
  let value = slot.value
  let rest = slots.dropFirst()
  switch slot.kind {
  case 0:
    var inputs = inputs
    inputs.insert(
      NDArray.RawView(metalBuffer: buffer, byteOffset: slot.given.offset, scalarType: value.scalarType, shape: slot.given.shape),
      for: value.name)
    return try await nest(rest, inputs, states, outputs, then)
  case 2:
    var states = states
    states.insert(
      NDArray.MutableRawView(metalBuffer: buffer, byteOffset: slot.given.offset, scalarType: value.scalarType, shape: slot.given.shape),
      for: value.name)
    return try await nest(rest, inputs, states, outputs, then)
  default:
    var outputs = outputs
    outputs.insert(
      NDArray.MutableRawView(metalBuffer: buffer, byteOffset: slot.given.offset, scalarType: value.scalarType, shape: slot.given.shape),
      for: value.name)
    return try await nest(rest, inputs, states, outputs, then)
  }
}

/// The same for the ordered path: values on a compute stream.
@available(macOS 27, *)
func nestEncoded<R>(
  _ slots: ArraySlice<Slot>,
  _ states: consuming InferenceFunction.AsyncMutableViews,
  _ outputs: consuming InferenceFunction.AsyncMutableViews,
  _ then: (consuming InferenceFunction.AsyncMutableViews, consuming InferenceFunction.AsyncMutableViews) throws -> R
) throws -> R {
  guard let slot = slots.first else {
    return try then(states, outputs)
  }
  let value = slot.value
  let rest = slots.dropFirst()
  var mutable = InferenceFunction.AsyncMutableValue(
    unsafeBuffer: slot.given.buffer, byteOffset: slot.given.offset, scalarType: value.scalarType, shape: slot.given.shape)
  if slot.kind == 2 {
    var states = states
    states.insert(&mutable, for: value.name)
    return try nestEncoded(rest, states, outputs, then)
  } else {
    var outputs = outputs
    outputs.insert(&mutable, for: value.name)
    return try nestEncoded(rest, states, outputs, then)
  }
}

/// Bytes per element of a value's type.
@available(macOS 27, *)
func itemSize(_ value: Value) -> Int {
  switch value.dtype {
  case 0, 1, 5: return 1
  case 2, 6, 9, 12: return 2
  case 3, 7, 10: return 4
  default: return 8
  }
}

/// Checks the outputs Core AI returned: an output it wrote into the view given for it comes back
/// in that memory or not at all; one in memory of its own is copied into the given buffer.
@available(macOS 27, *)
func settle(_ outputs: consuming InferenceFunction.Outputs, _ prediction: Prediction) throws {
  for (index, value) in prediction.function.values[1].enumerated() {
    guard let memory = prediction.given[1][index], let returned = outputs.remove(value.name) else {
      continue
    }
    guard let array = returned.ndArray else {
      throw Failure("Core AI returned output \(value.name) as something other than an array")
    }
    let target = memory.buffer.contents() + memory.offset
    let count = memory.shape.reduce(1, *)
    let item = itemSize(value)
    let same = array.rawView().withUnsafeBytes { start, _, _ in UnsafeRawPointer(target) == start }
    if same {
      continue
    }
    try array.rawView().withUnsafeBytes { start, shape, strides in
      var sizes: [Int] = []
      var steps: [Int] = []
      for d in 0..<shape.count {
        sizes.append(shape[d])
        steps.append(strides[d])
      }
      guard sizes.reduce(1, *) == count else {
        throw Failure("Core AI returned \(sizes.reduce(1, *)) values for output \(value.name), which has \(count)")
      }
      var packed = true
      var expected = 1
      for d in stride(from: sizes.count - 1, through: 0, by: -1) {
        packed = packed && (sizes[d] == 1 || steps[d] == expected)
        expected *= sizes[d]
      }
      if packed {
        target.copyMemory(from: start, byteCount: count * item)
        return
      }
      // strides in elements
      var position = Array(repeating: 0, count: sizes.count)
      for n in 0..<count {
        var offset = 0
        for d in 0..<sizes.count {
          offset += position[d] * steps[d]
        }
        (target + n * item).copyMemory(from: start + offset * item, byteCount: item)
        var d = sizes.count - 1
        while d >= 0 {
          position[d] += 1
          if position[d] < sizes[d] { break }
          position[d] = 0
          d -= 1
        }
      }
    }
    prediction.copied[index] = true
  }
}

// MARK: the C functions

func isAvailable() -> Bool {
  if actUnavailable {
    return false
  }
  if #available(macOS 27, *) {
    return true
  }
  return false
}

@_cdecl("mlx_rt_coreai_available")
public func mlx_rt_coreai_available() -> Bool {
  isAvailable()
}

@_cdecl("_mlx_rt_coreai_act_unavailable")
public func _mlx_rt_coreai_act_unavailable(_ unavailable: Bool) {
  actUnavailable = unavailable
}

@_cdecl("mlx_rt_coreai_available_units")
public func mlx_rt_coreai_available_units(_ res: UnsafeMutablePointer<Bool>) -> Int32 {
  guarded {
    guard isAvailable(), #available(macOS 27, *) else { throw unavailable() }
    let kinds = ComputeUnitKind.availableKinds
    res[0] = kinds.contains(.cpu)
    res[1] = kinds.contains(.gpu)
    res[2] = kinds.contains(.neuralEngine)
  }
}

@_cdecl("mlx_rt_coreai_model_load")
public func mlx_rt_coreai_model_load(
  _ res: UnsafeMutablePointer<UnsafeMutableRawPointer?>,
  _ path: UnsafePointer<CChar>,
  _ units: Int32,
  _ cacheDirectory: UnsafePointer<CChar>?
) -> Int32 {
  guarded {
    guard isAvailable(), #available(macOS 27, *) else { throw unavailable() }
    if cacheDirectory != nil {
      throw Failure("a cache directory of its own is not supported: Core AI caches in its shared cache")
    }
    let file = String(cString: path)
    let options: SpecializationOptions
    switch units {
    case 0: options = .cpuOnly
    case 2: options = SpecializationOptions(preferredComputeUnitKind: .gpu)
    case 3: options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
    default: throw Failure("unknown compute units \(units)")
    }
    let url = URL(fileURLWithPath: file)
    let loaded: AIModel
    do {
      loaded = try blocking { try await AIModel(contentsOf: url, options: options) }
    } catch {
      throw Failure("loading \(file): \(text(error))")
    }
    res.pointee = Unmanaged.passRetained(Model(loaded, encodedOnly: units != 0)).toOpaque()
  }
}

@_cdecl("mlx_rt_coreai_model_free")
public func mlx_rt_coreai_model_free(_ model: UnsafeMutableRawPointer?) {
  if let model {
    Unmanaged<AnyObject>.fromOpaque(model).release()
  }
}

@available(macOS 27, *)
func modelOf(_ pointer: UnsafeMutableRawPointer?) throws -> Model {
  guard let pointer else { throw Failure("an empty Core AI model handle") }
  return Unmanaged<Model>.fromOpaque(pointer).takeUnretainedValue()
}

@available(macOS 27, *)
func functionOf(_ pointer: UnsafeMutableRawPointer?) throws -> Function {
  guard let pointer else { throw Failure("an empty Core AI function handle") }
  return Unmanaged<Function>.fromOpaque(pointer).takeUnretainedValue()
}

@available(macOS 27, *)
func predictionOf(_ pointer: UnsafeMutableRawPointer?) throws -> Prediction {
  guard let pointer else { throw Failure("an empty Core AI prediction handle") }
  return Unmanaged<Prediction>.fromOpaque(pointer).takeUnretainedValue()
}

@_cdecl("mlx_rt_coreai_model_functions")
public func mlx_rt_coreai_model_functions(_ model: UnsafeMutableRawPointer?) -> Int {
  guard #available(macOS 27, *), let model = try? modelOf(model) else { return 0 }
  return model.names.count
}

@_cdecl("mlx_rt_coreai_model_function_name")
public func mlx_rt_coreai_model_function_name(_ model: UnsafeMutableRawPointer?, _ index: Int) -> UnsafePointer<CChar>? {
  guard #available(macOS 27, *), let model = try? modelOf(model), index >= 0, index < model.cNames.count else {
    return nil
  }
  return UnsafePointer(model.cNames[index].pointer)
}

@_cdecl("mlx_rt_coreai_function_load")
public func mlx_rt_coreai_function_load(
  _ res: UnsafeMutablePointer<UnsafeMutableRawPointer?>,
  _ model: UnsafeMutableRawPointer?,
  _ name: UnsafePointer<CChar>
) -> Int32 {
  guarded {
    guard isAvailable(), #available(macOS 27, *) else { throw unavailable() }
    let model = try modelOf(model)
    let wanted = String(cString: name)
    guard let function = try model.model.loadFunction(named: wanted) else {
      throw Failure("the model has no function \(wanted) (it has \(model.names.joined(separator: ", ")))")
    }
    res.pointee = Unmanaged.passRetained(try Function(function, encodedOnly: model.encodedOnly)).toOpaque()
  }
}

@_cdecl("mlx_rt_coreai_function_free")
public func mlx_rt_coreai_function_free(_ function: UnsafeMutableRawPointer?) {
  if let function {
    Unmanaged<AnyObject>.fromOpaque(function).release()
  }
}

@_cdecl("mlx_rt_coreai_function_count")
public func mlx_rt_coreai_function_count(_ function: UnsafeMutableRawPointer?, _ kind: Int32) -> Int {
  guard #available(macOS 27, *), let function = try? functionOf(function), kind >= 0, kind < 3 else { return 0 }
  return function.values[Int(kind)].count
}

// mlx_rt_coreai_value: name, dtype, dim, shape, preferred_strides
@_cdecl("mlx_rt_coreai_function_value")
public func mlx_rt_coreai_function_value(
  _ res: UnsafeMutableRawPointer,
  _ function: UnsafeMutableRawPointer?,
  _ kind: Int32,
  _ index: Int
) -> Int32 {
  guarded {
    guard isAvailable(), #available(macOS 27, *) else { throw unavailable() }
    let function = try functionOf(function)
    guard kind >= 0, kind < 3 else { throw Failure("unknown kind \(kind)") }
    let values = function.values[Int(kind)]
    guard index >= 0, index < values.count else {
      throw Failure("the function has \(values.count) \(["inputs", "outputs", "states"][Int(kind)]), not \(index + 1)")
    }
    let value = values[index]
    // the layout of mlx_rt_coreai_value on arm64 and x86_64: pointer, int32, int32, pointer, pointer
    res.storeBytes(of: UnsafePointer(value.cName.pointer), toByteOffset: 0, as: UnsafePointer<CChar>.self)
    res.storeBytes(of: value.dtype, toByteOffset: 8, as: Int32.self)
    res.storeBytes(of: Int32(value.shape.count), toByteOffset: 12, as: Int32.self)
    res.storeBytes(of: UnsafePointer(value.cShape.pointer), toByteOffset: 16, as: UnsafePointer<Int64>.self)
    res.storeBytes(of: value.preferred.map { UnsafePointer($0.pointer) }, toByteOffset: 24, as: UnsafePointer<Int64>?.self)
  }
}

@_cdecl("mlx_rt_coreai_prediction_new")
public func mlx_rt_coreai_prediction_new(
  _ res: UnsafeMutablePointer<UnsafeMutableRawPointer?>,
  _ function: UnsafeMutableRawPointer?
) -> Int32 {
  guarded {
    guard isAvailable(), #available(macOS 27, *) else { throw unavailable() }
    res.pointee = Unmanaged.passRetained(Prediction(try functionOf(function))).toOpaque()
  }
}

@_cdecl("mlx_rt_coreai_prediction_free")
public func mlx_rt_coreai_prediction_free(_ prediction: UnsafeMutableRawPointer?) {
  if let prediction {
    Unmanaged<AnyObject>.fromOpaque(prediction).release()
  }
}

@_cdecl("mlx_rt_coreai_prediction_set")
public func mlx_rt_coreai_prediction_set(
  _ prediction: UnsafeMutableRawPointer?,
  _ kind: Int32,
  _ index: Int,
  _ buffer: UnsafeMutableRawPointer?,
  _ offset: Int,
  _ shape: UnsafePointer<Int32>?,
  _ dim: Int32,
  _ pin: UnsafeMutableRawPointer?,
  _ release: Callback?
) -> Int32 {
  // let go of the pin on every path that does not keep it
  var kept = false
  defer {
    if !kept {
      release?(pin)
    }
  }
  return guarded {
    guard isAvailable(), #available(macOS 27, *) else { throw unavailable() }
    let prediction = try predictionOf(prediction)
    if prediction.started {
      throw Failure("the prediction has started; what it was given cannot change")
    }
    guard kind >= 0, kind < 3 else { throw Failure("unknown kind \(kind)") }
    let what = ["input", "output", "state"][Int(kind)]
    let values = prediction.function.values[Int(kind)]
    guard index >= 0, index < values.count else {
      throw Failure("the function has \(values.count) \(what)s, not \(index + 1)")
    }
    let value = values[index]
    guard let buffer, let object = Unmanaged<AnyObject>.fromOpaque(buffer).takeUnretainedValue() as? any MTLBuffer else {
      throw Failure("\(what) \(value.name): no Metal buffer was given")
    }
    if object.storageMode != .shared {
      throw Failure("\(what) \(value.name): the Metal buffer is not in shared storage")
    }
    let sizes = (0..<Int(max(dim, 0))).map { Int(shape![$0]) }
    guard sizes.count == value.shape.count, zip(sizes, value.shape).allSatisfy({ $0 == $1 || $1 < 0 }) else {
      throw Failure("\(what) \(value.name) has shape \(value.shape), the array \(sizes)")
    }
    if offset < 0 || offset + sizes.reduce(1, *) * itemSize(value) > object.length {
      throw Failure("\(what) \(value.name): the array does not fit in its Metal buffer")
    }
    prediction.given[Int(kind)][index] = Given(buffer: object, offset: offset, shape: sizes, pin: pin, release: release)
    kept = true
  }
}

@_cdecl("mlx_rt_coreai_prediction_start")
public func mlx_rt_coreai_prediction_start(
  _ prediction: UnsafeMutableRawPointer?,
  _ done: Callback?,
  _ payload: UnsafeMutableRawPointer?
) -> Int32 {
  var started = false
  let status = guarded {
    guard isAvailable(), #available(macOS 27, *) else { throw unavailable() }
    let prediction = try predictionOf(prediction)
    if prediction.function.encodedOnly {
      // `run` with the GPU or the Neural Engine copies every value, and its GPU work goes to a
      // queue of Core AI's own
      throw Failure("a model loaded with a preferred unit runs only through mlx_rt_coreai_prediction_encode")
    }
    let slots = try prediction.begin()
    let payloadBits = UInt(bitPattern: payload)
    prediction.task = Task.detached {
      var failure: String?
      do {
        try await nest(slots[...], InferenceFunction.Inputs(), InferenceFunction.MutableViews(), InferenceFunction.MutableViews()) {
          inputs, states, outputs in
          let returned = try await prediction.function.function.run(inputs: inputs, states: states, outputViews: outputs)
          try settle(returned, prediction)
        }
      } catch {
        failure = text(error)
      }
      prediction.letGo()
      prediction.end(failure)
      done?(UnsafeMutableRawPointer(bitPattern: payloadBits))
    }
    started = true
  }
  if !started {
    done?(payload)
  }
  return status
}

@_cdecl("mlx_rt_coreai_prediction_encode")
public func mlx_rt_coreai_prediction_encode(
  _ prediction: UnsafeMutableRawPointer?,
  _ queue: UnsafeMutableRawPointer?,
  _ done: Callback?,
  _ payload: UnsafeMutableRawPointer?
) -> Int32 {
  var started = false
  let status = guarded {
    guard isAvailable(), #available(macOS 27, *) else { throw unavailable() }
    let prediction = try predictionOf(prediction)
    guard let queue, let commandQueue = Unmanaged<AnyObject>.fromOpaque(queue).takeUnretainedValue() as? any MTLCommandQueue else {
      throw Failure("no Metal command queue was given")
    }
    let slots = try prediction.begin()
    let stream = ComputeStream(commandQueue: commandQueue)
    prediction.stream = stream
    var inputs: [String: InferenceFunction.AsyncValue] = [:]
    for slot in slots where slot.kind == 0 {
      inputs[slot.value.name] = InferenceFunction.AsyncValue(
        unsafeBuffer: slot.given.buffer, byteOffset: slot.given.offset, scalarType: slot.value.scalarType,
        shape: slot.given.shape)
    }
    let mutable = slots.filter { $0.kind != 0 }
    let returned = try nestEncoded(mutable[...], InferenceFunction.AsyncMutableViews(), InferenceFunction.AsyncMutableViews()) {
      states, outputs in
      try prediction.function.function.encode(inputs: inputs, states: states, outputViews: outputs, to: stream)
    }
    let results = ResultsBox(returned)
    let payloadBits = UInt(bitPattern: payload)
    prediction.task = Task.detached {
      await stream.currentWorkCompleted()
      var failure: String?
      do {
        // an output returned besides the view given for it is read, which also reports an error
        for (index, value) in prediction.function.values[1].enumerated() {
          guard let result = results.values[value.name], let memory = prediction.given[1][index] else { continue }
          guard let array = try await result.ndArray else { continue }
          let target = memory.buffer.contents() + memory.offset
          let same = array.rawView().withUnsafeBytes { start, _, _ in UnsafeRawPointer(target) == start }
          if !same {
            array.rawView().withUnsafeBytes { start, _, _ in
              target.copyMemory(from: start, byteCount: memory.shape.reduce(1, *) * itemSize(value))
            }
            prediction.copied[index] = true
          }
        }
      } catch {
        failure = text(error)
      }
      prediction.letGo()
      prediction.end(failure)
      done?(UnsafeMutableRawPointer(bitPattern: payloadBits))
    }
    started = true
  }
  if !started {
    done?(payload)
  }
  return status
}

@available(macOS 27, *)
final class ResultsBox: @unchecked Sendable {
  let values: [String: InferenceFunction.AsyncValue]
  init(_ values: [String: InferenceFunction.AsyncValue]) { self.values = values }
}

@_cdecl("mlx_rt_coreai_prediction_done")
public func mlx_rt_coreai_prediction_done(_ prediction: UnsafeMutableRawPointer?) -> Bool {
  guard #available(macOS 27, *), let prediction = try? predictionOf(prediction) else { return false }
  prediction.lock.lock()
  defer { prediction.lock.unlock() }
  return prediction.done
}

@_cdecl("mlx_rt_coreai_prediction_finish")
public func mlx_rt_coreai_prediction_finish(
  _ prediction: UnsafeMutableRawPointer?,
  _ copied: UnsafeMutablePointer<Bool>?,
  _ outputs: Int
) -> Int32 {
  guarded {
    guard isAvailable(), #available(macOS 27, *) else { throw unavailable() }
    let prediction = try predictionOf(prediction)
    prediction.lock.lock()
    defer { prediction.lock.unlock() }
    if !prediction.done {
      throw Failure("the inference has not ended")
    }
    if let error = prediction.error {
      throw Failure(error)
    }
    if let copied {
      for index in 0..<min(outputs, prediction.copied.count) {
        copied[index] = prediction.copied[index]
      }
    }
  }
}

/// For tests: cancels the Swift task that runs a started inference (what cancelling it does is one
/// of the open questions).
@_cdecl("_mlx_rt_coreai_prediction_cancel_task")
public func _mlx_rt_coreai_prediction_cancel_task(_ prediction: UnsafeMutableRawPointer?) {
  guard #available(macOS 27, *), let prediction = try? predictionOf(prediction) else { return }
  prediction.task?.cancel()
}
