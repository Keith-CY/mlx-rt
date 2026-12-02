// Probes of Core AI for the open questions of docs/design.md, milestone 7, run by hand on a Mac
// with macOS 27 and a Neural Engine. No MLX here: Core AI alone, on Metal buffers and NDArrays.
//
//     xcrun swiftc -O -parse-as-library tools/coreai_probe.swift -o target/coreai_probe
//     ca/bin/python tools/make_coreai_probe_models.py target/probe   # and tools/make_coreai_model.py
//     P=target/coreai_probe
//     $P strides <model.aimodel>...            preferred strides and minimum sizes, per unit
//     $P copies <sum.aimodel> <unit> [reps]    run: an input as an NDArray or as views of each kind
//     $P outcopies <scale.aimodel> <unit>      run: an output returned or written into a view
//     $P encout <scale.aimodel> <unit>         encode against run, input and output over MTLBuffers
//     $P enccopies <sum.aimodel> <unit>        encode: an input over an MTLBuffer or an NDArray
//     $P queue <model.aimodel> <unit>          the Metal queues Core AI commits to, with run and
//                                              with encode on a ComputeStream; the order of its work
//                                              against GPU work before and after it on that queue
//     $P cancel <model.aimodel> <unit>         cancelling the task that awaits a long run
//     $P load <model.aimodel|.aimodelc> <unit> first and later loads, and the cache
//     $P minbytes <tiny.aimodel> <unit>        bytes written past an output's logical size
//
// <unit> is cpu (.cpuOnly), all (.default), gpu or ane (the unit preferred). `queue` replaces the
// implementations of the Metal command buffer's commit and event methods with logging ones, so it
// sees every command buffer of the process, Core AI's included; it is a probe, not a pattern.
import CoreAI
import Foundation
import Metal
import ObjectiveC

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }
func median(_ xs: [Double]) -> Double { let s = xs.sorted(); return s.isEmpty ? .nan : s[s.count / 2] }
func fmt(_ x: Double) -> String { String(format: "%.3f", x) }

// MARK: Metal commits, by queue

final class Log: @unchecked Sendable {
  let lock = NSLock()
  var lines: [String] = []
  func add(_ s: String) { lock.lock(); lines.append(s); lock.unlock() }
  func take() -> [String] { lock.lock(); defer { lines = []; lock.unlock() }; return lines }
}
let metalLog = Log()

func queueName(_ q: AnyObject?) -> String {
  guard let q else { return "nil" }
  let label = (q as? MTLCommandQueue)?.label ?? (q.value(forKey: "label") as? String) ?? "?"
  return "\(type(of: q))@\(String(UInt(bitPattern: ObjectIdentifier(q).hashValue), radix: 16)) '\(label)'"
}

func swizzle0(_ cls: AnyClass, _ name: String, _ tag: String, _ describe: @escaping (AnyObject) -> String) {
  let sel = NSSelectorFromString(name)
  guard let m = class_getInstanceMethod(cls, sel) else { print("no \(name) on \(cls)"); return }
  typealias F = @convention(c) (AnyObject, Selector) -> Void
  let orig = unsafeBitCast(method_getImplementation(m), to: F.self)
  let block: @convention(block) (AnyObject) -> Void = { obj in
    metalLog.add("\(tag) \(describe(obj)) thread=\(Thread.isMainThread ? "main" : String(describing: pthread_self()))")
    orig(obj, sel)
  }
  method_setImplementation(m, imp_implementationWithBlock(block))
}

func swizzle2(_ cls: AnyClass, _ name: String, _ tag: String, _ describe: @escaping (AnyObject, AnyObject?, UInt64) -> String) {
  let sel = NSSelectorFromString(name)
  guard let m = class_getInstanceMethod(cls, sel) else { print("no \(name) on \(cls)"); return }
  typealias F = @convention(c) (AnyObject, Selector, AnyObject?, UInt64) -> Void
  let orig = unsafeBitCast(method_getImplementation(m), to: F.self)
  let block: @convention(block) (AnyObject, AnyObject?, UInt64) -> Void = { obj, a, v in
    metalLog.add("\(tag) \(describe(obj, a, v))")
    orig(obj, sel, a, v)
  }
  method_setImplementation(m, imp_implementationWithBlock(block))
}

func swizzleMTL4Commit(_ cls: AnyClass, _ name: String) {
  let sel = NSSelectorFromString(name)
  guard let m = class_getInstanceMethod(cls, sel) else { print("no \(name) on \(cls)"); return }
  if name == "commit:count:" {
    typealias F = @convention(c) (AnyObject, Selector, UnsafeRawPointer?, Int) -> Void
    let orig = unsafeBitCast(method_getImplementation(m), to: F.self)
    let block: @convention(block) (AnyObject, UnsafeRawPointer?, Int) -> Void = { obj, p, n in
      metalLog.add("mtl4-commit queue=\(queueName(obj)) n=\(n)")
      orig(obj, sel, p, n)
    }
    method_setImplementation(m, imp_implementationWithBlock(block))
  } else {
    typealias F = @convention(c) (AnyObject, Selector, UnsafeRawPointer?, Int, AnyObject?) -> Void
    let orig = unsafeBitCast(method_getImplementation(m), to: F.self)
    let block: @convention(block) (AnyObject, UnsafeRawPointer?, Int, AnyObject?) -> Void = { obj, p, n, o in
      metalLog.add("mtl4-commit+opts queue=\(queueName(obj)) n=\(n)")
      orig(obj, sel, p, n, o)
    }
    method_setImplementation(m, imp_implementationWithBlock(block))
  }
}

var hooked = false
func hookMetal(_ device: MTLDevice) {
  if hooked { return }
  hooked = true
  let q = device.makeCommandQueue()!
  let cb = q.makeCommandBuffer()!
  let cbClass: AnyClass = type(of: cb)
  print("command buffer class: \(cbClass)")
  swizzle0(cbClass, "commit", "commit") { "queue=\(queueName(($0 as? MTLCommandBuffer)?.commandQueue))" }
  swizzle2(cbClass, "encodeWaitForEvent:value:", "wait-event") { cb, e, v in
    "queue=\(queueName((cb as? MTLCommandBuffer)?.commandQueue)) event=\(e.map { String(describing: type(of: $0)) } ?? "nil") value=\(v)"
  }
  swizzle2(cbClass, "encodeSignalEvent:value:", "signal-event") { cb, e, v in
    "queue=\(queueName((cb as? MTLCommandBuffer)?.commandQueue)) event=\(e.map { String(describing: type(of: $0)) } ?? "nil") value=\(v)"
  }
  if let q4 = device.makeMTL4CommandQueue() {
    let c4: AnyClass = type(of: q4)
    print("MTL4 queue class: \(c4)")
    swizzleMTL4Commit(c4, "commit:count:")
    swizzleMTL4Commit(c4, "commit:count:options:")
    swizzle2(c4, "waitForEvent:value:", "mtl4-wait-event") { q, e, v in "queue=\(queueName(q)) value=\(v)" }
    swizzle2(c4, "signalEvent:value:", "mtl4-signal-event") { q, e, v in "queue=\(queueName(q)) value=\(v)" }
  }
}

func dumpLog(_ title: String) {
  var counts: [String: Int] = [:]
  for l in metalLog.take() {
    let key = l.replacingOccurrences(of: #" thread=.*$"#, with: "", options: .regularExpression)
      .replacingOccurrences(of: #"value=\d+"#, with: "value=N", options: .regularExpression)
    counts[key, default: 0] += 1
  }
  print("[\(title)] metal calls:")
  if counts.isEmpty { print("  (none)") }
  for (k, n) in counts.sorted(by: { $0.key < $1.key }) { print("  \(n)x \(k)") }
}

// MARK: models

func options(_ name: String) -> SpecializationOptions {
  switch name {
  case "cpu": return .cpuOnly
  case "gpu": return SpecializationOptions(preferredComputeUnitKind: .gpu)
  case "ane": return SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
  default: return .default
  }
}

func ndDesc(_ d: InferenceValue.Descriptor?) -> NDArrayDescriptor? {
  if case .ndArray(let n)? = d { return n }
  return nil
}

func load(_ path: String, _ unit: String) async throws -> (AIModel, InferenceFunction, Double) {
  let t = now()
  let model = try await AIModel(contentsOf: URL(fileURLWithPath: path), options: options(unit))
  let f = try model.loadFunction(named: model.functionNames.contains("main") ? "main" : model.functionNames[0])!
  return (model, f, now() - t)
}

func rowMajor(_ shape: [Int]) -> [Int] {
  var s = [Int](repeating: 1, count: shape.count)
  var acc = 1
  for i in stride(from: shape.count - 1, through: 0, by: -1) { s[i] = acc; acc *= shape[i] }
  return s
}

func strides(_ paths: [String]) async throws {
  print("available kinds: \(ComputeUnitKind.availableKinds), architecture: \(AIModel.deviceArchitectureName)")
  for path in paths {
    for unit in ["cpu", "all", "gpu", "ane"] {
      do {
        let (_, f, ms) = try await load(path, unit)
        print("\(URL(fileURLWithPath: path).lastPathComponent) \(unit) allowed=\(options(unit).allowedComputeUnitKinds) load=\(fmt(ms)) ms")
        let d = f.descriptor
        for (kind, names, get) in [("in", d.inputNames, d.inputDescriptor(of:)), ("out", d.outputNames, d.outputDescriptor(of:))] as [(String, [String], (String) -> InferenceValue.Descriptor?)] {
          for n in names {
            guard let nd = ndDesc(get(n)) else { continue }
            let rm = rowMajor(nd.shape)
            print("  \(kind) \(n) \(nd.scalarType) shape=\(nd.shape) preferred=\(nd.preferredStrides) rowMajor=\(nd.preferredStrides == rm) minBytes=\(nd.minimumByteCount)")
          }
        }
      } catch {
        print("\(path) \(unit): \(error)")
      }
    }
  }
}

// MARK: copies (timing)

func copies(_ path: String, _ unit: String, _ reps: Int) async throws {
  let device = MTLCreateSystemDefaultDevice()!
  let (_, f, ms) = try await load(path, unit)
  let nd = ndDesc(f.descriptor.inputDescriptor(of: "x"))!
  let shape = nd.shape
  let bytes = shape.reduce(1, *) * 2
  print("copies \(URL(fileURLWithPath: path).lastPathComponent) unit=\(unit) load=\(fmt(ms)) ms input=\(bytes >> 20) MB preferred=\(nd.preferredStrides) rowMajor=\(nd.preferredStrides == rowMajor(shape))")
  // memcpy baseline
  let a = UnsafeMutableRawPointer.allocate(byteCount: bytes + 16384, alignment: 16384)
  let b = UnsafeMutableRawPointer.allocate(byteCount: bytes + 16384, alignment: 16384)
  memset(a, 0, bytes + 16384); memset(b, 0, bytes + 16384)
  var mc: [Double] = []
  for _ in 0..<reps { let t = now(); memcpy(b, a, bytes); mc.append(now() - t) }
  print("  memcpy \(bytes >> 20) MB: \(fmt(median(mc))) ms")
  let buffer = device.makeBuffer(length: bytes, options: .storageModeShared)!
  memset(buffer.contents(), 0, bytes)
  let owned = NDArray(shape: shape, scalarType: .float16)
  // warm up
  _ = try await f.run(inputs: ["x": owned])
  var times: [String: [Double]] = [:]
  for _ in 0..<reps {
    do {
      let t = now()
      _ = try await f.run(inputs: ["x": owned])
      times["ndarray (Core AI's own memory)", default: []].append(now() - t)
    }
    do {
      var inputs = InferenceFunction.Inputs()
      inputs.insert(NDArray.RawView(metalBuffer: buffer, byteOffset: 0, scalarType: .float16, shape: shape), for: "x")
      let t = now()
      _ = try await f.run(inputs: inputs)
      times["view over shared MTLBuffer", default: []].append(now() - t)
    }
    do {
      let raw = UnsafeRawBufferPointer(start: a, count: bytes)
      var inputs = InferenceFunction.Inputs()
      inputs.insert(NDArray.RawView(bytes: raw.bytes, byteOffset: 0, scalarType: .float16, shape: shape), for: "x")
      let t = now()
      _ = try await f.run(inputs: inputs)
      times["view over page-aligned malloc", default: []].append(now() - t)
    }
    do {
      let raw = UnsafeRawBufferPointer(start: a + 2, count: bytes)
      var inputs = InferenceFunction.Inputs()
      inputs.insert(NDArray.RawView(bytes: raw.bytes, byteOffset: 0, scalarType: .float16, shape: shape), for: "x")
      let t = now()
      _ = try await f.run(inputs: inputs)
      times["view over malloc +2 bytes", default: []].append(now() - t)
    }
  }
  for (k, v) in times.sorted(by: { $0.key < $1.key }) { print("  \(k): median \(fmt(median(v))) ms (n=\(v.count))") }
}

// MARK: queue and ordering

func fill(_ buffer: MTLBuffer, _ value: UInt16) {
  let p = buffer.contents().bindMemory(to: UInt16.self, capacity: buffer.length / 2)
  for i in 0..<(buffer.length / 2) { p[i] = value }
}

func f16(_ buffer: MTLBuffer, _ i: Int) -> Float {
  Float(Float16(bitPattern: buffer.contents().load(fromByteOffset: i * 2, as: UInt16.self)))
}

func queue(_ path: String, _ unit: String) async throws {
  let device = MTLCreateSystemDefaultDevice()!
  hookMetal(device)
  _ = metalLog.take()
  let (_, f, ms) = try await load(path, unit)
  dumpLog("load \(unit) \(fmt(ms)) ms")
  let inName = f.descriptor.inputNames[0], outName = f.descriptor.outputNames[0]
  let ind = ndDesc(f.descriptor.inputDescriptor(of: inName))!, outd = ndDesc(f.descriptor.outputDescriptor(of: outName))!
  let inBytes = ind.shape.reduce(1, *) * 2, outBytes = outd.shape.reduce(1, *) * 2
  let x = device.makeBuffer(length: inBytes, options: .storageModeShared)!
  let ref = device.makeBuffer(length: outBytes, options: .storageModeShared)!
  let y = device.makeBuffer(length: outBytes, options: .storageModeShared)!
  let check = device.makeBuffer(length: outBytes, options: .storageModeShared)!
  // reference: run without a stream, input all 0x3C00 (1.0)
  fill(x, 0x3C00)
  for i in 0..<3 {
    var inputs = InferenceFunction.Inputs()
    inputs.insert(NDArray.RawView(metalBuffer: x, byteOffset: 0, scalarType: .float16, shape: ind.shape), for: inName)
    var outs = InferenceFunction.MutableViews()
    outs.insert(NDArray.MutableRawView(metalBuffer: ref, byteOffset: 0, scalarType: .float16, shape: outd.shape), for: outName)
    let t = now()
    _ = try await f.run(inputs: inputs, outputViews: outs)
    dumpLog("run (no stream) #\(i) \(fmt(now() - t)) ms")
  }
  print("reference out[0..3] = \(f16(ref, 0)) \(f16(ref, 1)) \(f16(ref, 2))")

  let q = device.makeCommandQueue()!
  q.label = "probe-queue"
  // 1. GPU work encoded after the inference on the same queue: does it see the output?
  for i in 0..<3 {
    fill(y, 0x7E00)  // NaN
    fill(check, 0x7E00)
    let stream = ComputeStream(commandQueue: q)
    var mv = InferenceFunction.AsyncMutableValue(unsafeBuffer: y, byteOffset: 0, scalarType: .float16, shape: outd.shape)
    var outs = InferenceFunction.AsyncMutableViews()
    outs.insert(&mv, for: outName)
    let t0 = now()
    _ = try f.encode(inputs: [inName: InferenceFunction.AsyncValue(unsafeBuffer: x, byteOffset: 0, scalarType: .float16, shape: ind.shape)], outputViews: outs, to: stream)
    let tEnc = now() - t0
    let cb = q.makeCommandBuffer()!
    let blit = cb.makeBlitCommandEncoder()!
    blit.copy(from: y, sourceOffset: 0, to: check, destinationOffset: 0, size: outBytes)
    blit.endEncoding()
    cb.commit()
    await cb.completed()
    let tBlit = now() - t0
    await stream.currentWorkCompleted()
    let tDone = now() - t0
    let same = memcmp(check.contents(), ref.contents(), outBytes) == 0
    let finalSame = memcmp(y.contents(), ref.contents(), outBytes) == 0
    print("after-encode #\(i): encode() returned in \(fmt(tEnc)) ms, blit after it done at \(fmt(tBlit)) ms, currentWorkCompleted at \(fmt(tDone)) ms; blit saw final output: \(same); output right: \(finalSame); blit[0]=\(f16(check, 0))")
    dumpLog("encode on probe-queue + blit after, #\(i)")
  }
  // 2. GPU work committed before the inference on the same queue writes its input: does the inference wait?
  let big = device.makeBuffer(length: 512 << 20, options: .storageModePrivate)!
  let big2 = device.makeBuffer(length: 512 << 20, options: .storageModePrivate)!
  for i in 0..<3 {
    fill(x, 0)  // zeros; the GPU fills 1.0 later
    fill(y, 0x7E00)
    let cb = q.makeCommandBuffer()!
    let blit = cb.makeBlitCommandEncoder()!
    for _ in 0..<8 { blit.copy(from: big, sourceOffset: 0, to: big2, destinationOffset: 0, size: 512 << 20) }
    blit.endEncoding()
    let fillEnc = cb.makeBlitCommandEncoder()!
    fillEnc.fill(buffer: x, range: 0..<inBytes, value: 0x3C)  // bytes 0x3C3C = 1.0586 in Float16
    fillEnc.endEncoding()
    let t0 = now()
    var gpuDone = 0.0
    cb.addCompletedHandler { _ in gpuDone = now() - t0 }
    cb.commit()
    let stream = ComputeStream(commandQueue: q)
    var mv = InferenceFunction.AsyncMutableValue(unsafeBuffer: y, byteOffset: 0, scalarType: .float16, shape: outd.shape)
    var outs = InferenceFunction.AsyncMutableViews()
    outs.insert(&mv, for: outName)
    _ = try f.encode(inputs: [inName: InferenceFunction.AsyncValue(unsafeBuffer: x, byteOffset: 0, scalarType: .float16, shape: ind.shape)], outputViews: outs, to: stream)
    let tEnc = now() - t0
    let gpuAtEnc = gpuDone
    await stream.currentWorkCompleted()
    let tDone = now() - t0
    print("  encode() returned at \(fmt(tEnc)) ms (slow GPU work \(gpuAtEnc > 0 ? "already done" : "still running") then)")
    let p = x.contents().load(as: UInt16.self)
    // the output for input 0x3C3C (≠ the reference of 1.0), and for zeros
    print("before-encode #\(i): slow GPU work done at \(fmt(gpuDone)) ms, inference done at \(fmt(tDone)) ms; input now 0x\(String(p, radix: 16)); out[0..3] = \(f16(y, 0)) \(f16(y, 1)) \(f16(y, 2))")
    dumpLog("slow blit then encode on probe-queue #\(i)")
  }
  // what zeros and 0x3C3C give, without a stream
  for (label, v) in [("zeros", UInt16(0)), ("0x3C3C", UInt16(0x3C3C))] {
    fill(x, v)
    var inputs = InferenceFunction.Inputs()
    inputs.insert(NDArray.RawView(metalBuffer: x, byteOffset: 0, scalarType: .float16, shape: ind.shape), for: inName)
    var outs = InferenceFunction.MutableViews()
    outs.insert(NDArray.MutableRawView(metalBuffer: y, byteOffset: 0, scalarType: .float16, shape: outd.shape), for: outName)
    _ = try await f.run(inputs: inputs, outputViews: outs)
    print("run with \(label): out[0..3] = \(f16(y, 0)) \(f16(y, 1)) \(f16(y, 2))")
  }
  _ = metalLog.take()
}

// MARK: cancel

final class Box: @unchecked Sendable { var v: Double = 0; var e: String = "" }

func cancel(_ path: String, _ unit: String) async throws {
  let (_, f, ms) = try await load(path, unit)
  let n = f.descriptor.inputNames[0]
  let d = ndDesc(f.descriptor.inputDescriptor(of: n))!
  let x = NDArray(shape: d.shape, scalarType: .float16)
  print("cancel \(URL(fileURLWithPath: path).lastPathComponent) \(unit): load \(fmt(ms)) ms")
  _ = try await f.run(inputs: [n: x])
  var full: [Double] = []
  for _ in 0..<3 { let t = now(); _ = try await f.run(inputs: [n: x]); full.append(now() - t) }
  print("  uncancelled: \(full.map(fmt)) ms")
  for after in [1.0, 10.0, 0.25 * median(full)] {
    let box = Box()
    let t0 = now()
    let task = Task.detached {
      do { let o = try await f.run(inputs: [n: x]); box.e = "finished, \(o.count) outputs" } catch { box.e = "threw \(error)" }
      box.v = now() - t0
    }
    try await Task.sleep(nanoseconds: UInt64(after * 1e6))
    task.cancel()
    let tc = now() - t0
    await task.value
    // how long the next inference takes (is the unit still busy?)
    let t1 = now(); _ = try await f.run(inputs: [n: x]); let next = now() - t1
    print("  cancel at \(fmt(tc)) ms: returned at \(fmt(box.v)) ms: \(box.e); next inference \(fmt(next)) ms")
  }
}

// MARK: load and cache

func loads(_ path: String, _ unit: String) async throws {
  let url = URL(fileURLWithPath: path)
  let o = options(unit)
  let t0 = now()
  let hit = try AIModelCache.default.model(for: url, options: o)
  print("cache lookup before: \(hit != nil ? "hit" : "miss") (\(fmt(now() - t0)) ms)")
  let (_, _, first) = try await load(path, unit)
  var again: [Double] = []
  for _ in 0..<5 { let (_, _, t) = try await load(path, unit); again.append(t) }
  let t1 = now()
  let hit2 = try AIModelCache.default.model(for: url, options: o)
  print("\(url.lastPathComponent) \(unit): first load \(fmt(first)) ms, later loads \(again.map(fmt)) ms; cache lookup after: \(hit2 != nil ? "hit" : "miss") (\(fmt(now() - t1)) ms)")
}

// Outputs: written into a view over a shared MTLBuffer, or returned (Core AI's memory)
func outcopies(_ path: String, _ unit: String, _ reps: Int) async throws {
  let device = MTLCreateSystemDefaultDevice()!
  let (_, f, ms) = try await load(path, unit)
  let shape = ndDesc(f.descriptor.inputDescriptor(of: "x"))!.shape
  let bytes = shape.reduce(1, *) * 2
  print("outcopies \(URL(fileURLWithPath: path).lastPathComponent) unit=\(unit) load=\(fmt(ms)) ms, \(bytes >> 20) MB in and out")
  let owned = NDArray(shape: shape, scalarType: .float16)
  let out = device.makeBuffer(length: bytes, options: .storageModeShared)!
  _ = try await f.run(inputs: ["x": owned])
  var t1: [Double] = [], t2: [Double] = []
  for _ in 0..<reps {
    var t = now()
    _ = try await f.run(inputs: ["x": owned])
    t1.append(now() - t)
    var outs = InferenceFunction.MutableViews()
    outs.insert(NDArray.MutableRawView(metalBuffer: out, byteOffset: 0, scalarType: .float16, shape: shape), for: "y")
    t = now()
    _ = try await f.run(inputs: ["x": owned], outputViews: outs)
    t2.append(now() - t)
  }
  print("  input NDArray, output returned: \(fmt(median(t1))) ms; output into view over shared MTLBuffer: \(fmt(median(t2))) ms")
}

// The ordered path: inputs as AsyncValue over a shared MTLBuffer, or over an NDArray
func enccopies(_ path: String, _ unit: String, _ reps: Int) async throws {
  let device = MTLCreateSystemDefaultDevice()!
  let (_, f, ms) = try await load(path, unit)
  let shape = ndDesc(f.descriptor.inputDescriptor(of: "x"))!.shape
  let bytes = shape.reduce(1, *) * 2
  print("enccopies \(URL(fileURLWithPath: path).lastPathComponent) unit=\(unit) load=\(fmt(ms)) ms, \(bytes >> 20) MB in")
  let q = device.makeCommandQueue()!
  let buffer = device.makeBuffer(length: bytes, options: .storageModeShared)!
  memset(buffer.contents(), 0, bytes)
  var tb: [Double] = [], tn: [Double] = []
  for i in 0...reps {
    let stream = ComputeStream(commandQueue: q)
    var t = now()
    _ = try f.encode(inputs: ["x": InferenceFunction.AsyncValue(unsafeBuffer: buffer, byteOffset: 0, scalarType: .float16, shape: shape)], to: stream)
    await stream.currentWorkCompleted()
    if i > 0 { tb.append(now() - t) }
    let stream2 = ComputeStream(commandQueue: q)
    let owned = NDArray(shape: shape, scalarType: .float16)
    t = now()
    _ = try f.encode(inputs: ["x": InferenceFunction.AsyncValue(owned)], to: stream2)
    await stream2.currentWorkCompleted()
    if i > 0 { tn.append(now() - t) }
  }
  print("  encode, input over shared MTLBuffer: \(fmt(median(tb))) ms; over an NDArray: \(fmt(median(tn))) ms")
}

// The ordered path with input and output over shared MTLBuffers (scale model), against run with views
func encout(_ path: String, _ unit: String, _ reps: Int) async throws {
  let device = MTLCreateSystemDefaultDevice()!
  let (_, f, ms) = try await load(path, unit)
  let shape = ndDesc(f.descriptor.inputDescriptor(of: "x"))!.shape
  let bytes = shape.reduce(1, *) * 2
  print("encout \(URL(fileURLWithPath: path).lastPathComponent) unit=\(unit) load=\(fmt(ms)) ms, \(bytes >> 20) MB in and out")
  let q = device.makeCommandQueue()!
  let x = device.makeBuffer(length: bytes, options: .storageModeShared)!
  let y = device.makeBuffer(length: bytes, options: .storageModeShared)!
  fill(x, 0x3C00)
  var te: [Double] = [], tr: [Double] = []
  for i in 0...reps {
    memset(y.contents(), 0, 64)
    let stream = ComputeStream(commandQueue: q)
    var mv = InferenceFunction.AsyncMutableValue(unsafeBuffer: y, byteOffset: 0, scalarType: .float16, shape: shape)
    var outs = InferenceFunction.AsyncMutableViews()
    outs.insert(&mv, for: "y")
    var t = now()
    _ = try f.encode(inputs: ["x": InferenceFunction.AsyncValue(unsafeBuffer: x, byteOffset: 0, scalarType: .float16, shape: shape)], outputViews: outs, to: stream)
    await stream.currentWorkCompleted()
    if i > 0 { te.append(now() - t) }
    if i == 0 { print("  encode wrote y[0] = \(f16(y, 0)), y[last] = \(f16(y, bytes / 2 - 1))") }
    if ProcessInfo.processInfo.environment["ENC_ONLY"] != nil {
      let s2 = ComputeStream(commandQueue: q)
      t = now()
      _ = try f.encode(inputs: ["x": InferenceFunction.AsyncValue(unsafeBuffer: x, byteOffset: 0, scalarType: .float16, shape: shape)], to: s2)
      await s2.currentWorkCompleted()
      if i > 0 { tr.append(now() - t) }
      continue
    }
    var inputs = InferenceFunction.Inputs()
    inputs.insert(NDArray.RawView(metalBuffer: x, byteOffset: 0, scalarType: .float16, shape: shape), for: "x")
    var routs = InferenceFunction.MutableViews()
    routs.insert(NDArray.MutableRawView(metalBuffer: y, byteOffset: 0, scalarType: .float16, shape: shape), for: "y")
    t = now()
    _ = try await f.run(inputs: inputs, outputViews: routs)
    if i > 0 { tr.append(now() - t) }
  }
  print("  encode, in and out over shared MTLBuffers: \(fmt(median(te))) ms; run, in and out as views over the same: \(fmt(median(tr))) ms")
}

// Does Core AI write past the logical size of an output view when minimumByteCount is larger?
func minbytes(_ path: String, _ unit: String) async throws {
  let device = MTLCreateSystemDefaultDevice()!
  let (_, f, _) = try await load(path, unit)
  let d = f.descriptor
  var bufs: [String: MTLBuffer] = [:]
  for n in d.inputNames {
    let nd = ndDesc(d.inputDescriptor(of: n))!
    let b = device.makeBuffer(length: 4096, options: .storageModeShared)!
    memset(b.contents(), 0, 4096)
    bufs[n] = b
    print("in \(n) shape=\(nd.shape) preferred=\(nd.preferredStrides) minBytes=\(nd.minimumByteCount)")
  }
  let outName = d.outputNames.sorted()[0]
  let od = ndDesc(d.outputDescriptor(of: outName))!
  let logical = od.shape.reduce(1, *) * (od.scalarType == .float32 ? 4 : 2)
  let out = device.makeBuffer(length: 4096, options: .storageModeShared)!
  memset(out.contents(), 0xAB, 4096)
  print("out \(outName) shape=\(od.shape) preferred=\(od.preferredStrides) minBytes=\(od.minimumByteCount) logical=\(logical)")
  // inputs: the whole function's, in 4 KB buffers of zeros; g = ones
  if let g = bufs["g"] { let p = g.contents().bindMemory(to: Float.self, capacity: 4); for i in 0..<4 { p[i] = 1 } }
  // the tiny model: inputs g [1, 4] Float32 and x [1, 4, 64] Float16
  let gb = bufs["g"]!, xb = bufs["x"]!
  var inputs = InferenceFunction.Inputs()
  inputs.insert(NDArray.RawView(metalBuffer: gb, byteOffset: 0, scalarType: .float32, shape: [1, 4]), for: "g")
  inputs.insert(NDArray.RawView(metalBuffer: xb, byteOffset: 0, scalarType: .float16, shape: [1, 4, 64]), for: "x")
  var outs = InferenceFunction.MutableViews()
  outs.insert(NDArray.MutableRawView(metalBuffer: out, byteOffset: 0, scalarType: od.scalarType, shape: od.shape), for: outName)
  _ = try await f.run(inputs: inputs, outputViews: outs)
  let bytes = out.contents().bindMemory(to: UInt8.self, capacity: 4096)
  var touched: [Int] = []
  for i in logical..<4096 where bytes[i] != 0xAB { touched.append(i) }
  print("bytes past the logical size written: \(touched.count) (first \(touched.first.map(String.init) ?? "-"), last \(touched.last.map(String.init) ?? "-"))")
  // an output buffer exactly the logical size
  let exact = device.makeBuffer(length: logical, options: .storageModeShared)!
  var outs2 = InferenceFunction.MutableViews()
  outs2.insert(NDArray.MutableRawView(metalBuffer: exact, byteOffset: 0, scalarType: od.scalarType, shape: od.shape), for: outName)
  var inputs2 = InferenceFunction.Inputs()
  inputs2.insert(NDArray.RawView(metalBuffer: gb, byteOffset: 0, scalarType: .float32, shape: [1, 4]), for: "g")
  inputs2.insert(NDArray.RawView(metalBuffer: xb, byteOffset: 0, scalarType: .float16, shape: [1, 4, 64]), for: "x")
  do {
    var o = try await f.run(inputs: inputs2, outputViews: outs2)
    print("exact-size output buffer: ran, \(o.count) outputs returned besides the views: \(Array(o.names))")
    _ = o.remove(outName)
  } catch { print("exact-size output buffer: \(error)") }
}

@main
struct Probe {
  static func main() async {
    let a = CommandLine.arguments
    do {
      switch a[1] {
      case "strides": try await strides(Array(a[2...]))
      case "copies": try await copies(a[2], a[3], Int(a[4]) ?? 10)
      case "queue": try await queue(a[2], a[3])
      case "cancel": try await cancel(a[2], a[3])
      case "load": try await loads(a[2], a[3])
      case "minbytes": try await minbytes(a[2], a[3])
      case "outcopies": try await outcopies(a[2], a[3], Int(a[4]) ?? 10)
      case "encout": try await encout(a[2], a[3], Int(a[4]) ?? 10)
      case "enccopies": try await enccopies(a[2], a[3], Int(a[4]) ?? 10)
      default: print("unknown")
      }
    } catch {
      print("error: \(error)")
      exit(1)
    }
  }
}
