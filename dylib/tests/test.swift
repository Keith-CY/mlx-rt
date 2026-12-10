// The dynamic library from Swift, through the module map shipped with it (`import MlxRt`):
// what test.c does, with the same numbers.
//
//   swiftc -I <package>/include -L <package>/lib -Xlinker -rpath -Xlinker @executable_path \
//       test.swift -o test_swift
//   ./test_swift weights.safetensors <a file name to write the exported function to>
import Foundation
import MlxRt

var lastError = ""

func fail(_ message: String) -> Never {
  print("FAILED: \(message)")
  exit(1)
}

func ok(_ status: Int32, _ what: String) {
  if status != 0 { fail("\(what): \(lastError)") }
}

func vector3(_ values: [Float]) -> mlx_array {
  let shape: [Int32] = [3]
  return mlx_array_new_data(values, shape, 1, MLX_FLOAT32)
}

func expect(_ what: String, _ array: mlx_array, _ want: [Float]) {
  ok(mlx_array_eval(array), what)
  guard mlx_array_dtype(array) == MLX_FLOAT32, mlx_array_size(array) == want.count,
    let data = mlx_array_data_float32(array)
  else { fail("\(what): not \(want.count) float32 values") }
  let got = Array(UnsafeBufferPointer(start: data, count: want.count))
  for (g, w) in zip(got, want) where abs(g - w) > 1e-5 {
    fail("\(what): \(got), not \(want)")
  }
  print("ok: \(what)")
}

func origin() -> String {
  var text = mlx_string_new()
  ok(mlx_rt_metal_library_origin(&text), "mlx_rt_metal_library_origin")
  defer { mlx_string_free(text) }
  return String(cString: mlx_string_data(text))
}

// f(x, y) = x * x + y
let squarePlus: @convention(c) (UnsafeMutablePointer<mlx_vector_array>?, mlx_vector_array) -> Int32 = { result, input in
  let gpu = mlx_default_gpu_stream_new()
  var x = mlx_array_new(), y = mlx_array_new(), squared = mlx_array_new(), out = mlx_array_new()
  defer {
    mlx_array_free(x)
    mlx_array_free(y)
    mlx_array_free(squared)
    mlx_array_free(out)
    mlx_stream_free(gpu)
  }
  if mlx_vector_array_get(&x, input, 0) != 0 || mlx_vector_array_get(&y, input, 1) != 0 { return 1 }
  if mlx_multiply(&squared, x, x, gpu) != 0 || mlx_add(&out, squared, y, gpu) != 0 { return 1 }
  return mlx_vector_array_set_value(result, out)
}

func arguments(_ x: [Float], _ y: [Float]) -> mlx_vector_array {
  let pair = [vector3(x), vector3(y)]
  defer { pair.forEach { mlx_array_free($0) } }
  return mlx_vector_array_new_data(pair, 2)
}

func first(_ results: mlx_vector_array) -> mlx_array {
  var out = mlx_array_new()
  ok(mlx_vector_array_get(&out, results, 0), "the function's result")
  return out
}

guard CommandLine.arguments.count == 3 else {
  print("usage: test_swift <weights.safetensors> <file to export a function to>")
  exit(2)
}
let weightsFile = CommandLine.arguments[1]
let exportFile = CommandLine.arguments[2]

// mlx-c's own handler prints the message and exits; this one keeps it
mlx_set_error_handler({ message, _ in lastError = message.map { String(cString: $0) } ?? "" }, nil, nil)

var text = mlx_string_new()
ok(mlx_version(&text), "mlx_version")
print("libmlxrt \(MLXRT_VERSION), MLX \(String(cString: mlx_string_data(text)))")
mlx_string_free(text)

// the default device is the GPU, and nothing has loaded the shader library yet
var device = mlx_device_new()
var kind = MLX_CPU
ok(mlx_get_default_device(&device), "mlx_get_default_device")
ok(mlx_device_get_type(&kind, device), "mlx_device_get_type")
mlx_device_free(device)
if kind != MLX_GPU || origin() != "" {
  fail("the default device is not the GPU, or the shader library is loaded already")
}
let gpu = mlx_default_gpu_stream_new()

// arrays and operations: a (2x3) times its transpose, and the sum of that
let values: [Float] = [1, 2, 3, 4, 5, 6]
let shape: [Int32] = [2, 3]
let a = mlx_array_new_data(values, shape, 2, MLX_FLOAT32)
var at = mlx_array_new(), gram = mlx_array_new(), total = mlx_array_new()
ok(mlx_transpose(&at, a, gpu), "mlx_transpose")
ok(mlx_matmul(&gram, a, at, gpu), "mlx_matmul")
ok(mlx_sum(&total, gram, false, gpu), "mlx_sum")
expect("a times its transpose, on the GPU", gram, [14, 32, 32, 77])
expect("the sum of it", total, [155])
if origin() != "data" {
  fail("the shader library came from `\(origin())`, not from the library's own bytes")
}
print("ok: the shader library from the dynamic library's own bytes")

// a safetensors file: y = w x + b
var weights = mlx_map_string_to_array_new()
var metadata = mlx_map_string_to_string_new()
let cpu = mlx_default_cpu_stream_new()
ok(mlx_load_safetensors(&weights, &metadata, weightsFile, cpu), "mlx_load_safetensors")
var w = mlx_array_new(), b = mlx_array_new(), ids = mlx_array_new()
var wx = mlx_array_new(), y = mlx_array_new(), idSum = mlx_array_new()
ok(mlx_map_string_to_array_get(&w, weights, "w"), "the tensor w")
ok(mlx_map_string_to_array_get(&b, weights, "b"), "the tensor b")
ok(mlx_map_string_to_array_get(&ids, weights, "ids"), "the tensor ids")
let x = vector3([1, 2, 3])
ok(mlx_matmul(&wx, w, x, gpu), "mlx_matmul")
ok(mlx_add(&y, wx, b, gpu), "mlx_add")
expect("w x + b with w and b from the safetensors file", y, [4.75, -0.75])
var idTotal: Int32 = 0
var madeBy: UnsafePointer<CChar>? = nil
ok(mlx_sum(&idSum, ids, false, gpu), "mlx_sum")
ok(mlx_array_item_int32(&idTotal, idSum), "mlx_array_item_int32")
ok(mlx_map_string_to_string_get(&madeBy, metadata, "made_by"), "the metadata")
if idTotal != 24 || mlx_array_dtype(ids) != MLX_INT32 || madeBy.map({ String(cString: $0) }) != "mlx-rt dylib tests" {
  fail("the file's int32 tensor or its metadata")
}
print("ok: the file's int32 tensor and its metadata")

// a compiled function (mx.compile), called twice
let function = mlx_closure_new_func(squarePlus)
var compiled = mlx_closure_new()
ok(mlx_compile(&compiled, function, false), "mlx_compile")
for (xs, ys, want, what) in [
  ([1, 2, 3], [10, 20, 30], [11, 24, 39], "a compiled function"),
  ([2, 2, 2], [0, 0, 1], [4, 4, 5], "the compiled function again"),
] as [([Float], [Float], [Float], String)] {
  let args = arguments(xs, ys)
  var results = mlx_vector_array_new()
  ok(mlx_closure_apply(&results, compiled, args), what)
  let out = first(results)
  expect(what, out, want)
  mlx_array_free(out)
  mlx_vector_array_free(results)
  mlx_vector_array_free(args)
}

// the function exported to a file, imported and called
let example = arguments([0, 0, 0], [0, 0, 0])
ok(mlx_export_function(exportFile, function, example, false), "mlx_export_function")
let imported = mlx_imported_function_new(exportFile)
if imported.ctx == nil { fail("importing \(exportFile): \(lastError)") }
let args = arguments([3, 4, 5], [1, 1, 1])
var results = mlx_vector_array_new()
ok(mlx_imported_function_apply(&results, imported, args), "mlx_imported_function_apply")
let out = first(results)
expect("a function exported to a file and imported", out, [10, 17, 26])

// an error is a value: a 2x3 matrix times a 2x3 matrix
var wrong = mlx_array_new()
lastError = ""
if mlx_matmul(&wrong, a, a, gpu) == 0 || lastError.isEmpty {
  fail("a product of mismatched shapes did not fail")
}
print("ok: an error came back as a value: \(lastError.prefix(60))...")

// the runtime layer's functions are there too
if mlx_rt_page_size() != 16384 { fail("mlx_rt_page_size() is \(mlx_rt_page_size())") }
print("ok: the runtime layer")

for array in [wrong, out, idSum, y, wx, x, ids, b, w, total, gram, at, a] { mlx_array_free(array) }
mlx_vector_array_free(results)
mlx_vector_array_free(args)
mlx_imported_function_free(imported)
mlx_vector_array_free(example)
mlx_closure_free(compiled)
mlx_closure_free(function)
mlx_map_string_to_string_free(metadata)
mlx_map_string_to_array_free(weights)
mlx_stream_free(cpu)
mlx_stream_free(gpu)
print("passed: Swift")
