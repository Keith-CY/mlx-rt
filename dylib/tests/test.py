#!/usr/bin/env python3
"""The dynamic library from Python, with `ctypes` of the standard library and nothing else:
what test.c does, with the same numbers.

    python3 test.py <libmlxrt.dylib> <weights.safetensors> <a file name to export a function to>

Every handle of the C interface (mlx_array, mlx_stream, mlx_closure, ...) is a struct of one
pointer passed by value, so each function used here is given its argument and result types
first: ctypes would otherwise pass and return `int`.
"""

import ctypes
import sys
from ctypes import POINTER, c_bool, c_char_p, c_float, c_int, c_int32, c_size_t, c_void_p

lib = ctypes.CDLL(sys.argv[1])


class Handle(ctypes.Structure):
    """mlx_array and the other handles: `struct { void* ctx; }`"""

    _fields_ = [("ctx", c_void_p)]


MLX_INT32, MLX_FLOAT32 = 7, 10  # mlx_dtype
MLX_GPU = 1  # mlx_device_type
ErrorHandler = ctypes.CFUNCTYPE(None, c_char_p, c_void_p)
Function = ctypes.CFUNCTYPE(c_int, POINTER(Handle), Handle)

SIGNATURES = {
    "mlx_set_error_handler": (None, ErrorHandler, c_void_p, c_void_p),
    "mlx_string_new": (Handle,),
    "mlx_string_data": (c_char_p, Handle),
    "mlx_string_free": (c_int, Handle),
    "mlx_version": (c_int, POINTER(Handle)),
    "mlx_device_new": (Handle,),
    "mlx_device_free": (c_int, Handle),
    "mlx_get_default_device": (c_int, POINTER(Handle)),
    "mlx_device_get_type": (c_int, POINTER(c_int), Handle),
    "mlx_default_gpu_stream_new": (Handle,),
    "mlx_default_cpu_stream_new": (Handle,),
    "mlx_stream_free": (c_int, Handle),
    "mlx_array_new": (Handle,),
    "mlx_array_new_data": (Handle, c_void_p, POINTER(c_int), c_int, c_int),
    "mlx_array_free": (c_int, Handle),
    "mlx_array_eval": (c_int, Handle),
    "mlx_array_size": (c_size_t, Handle),
    "mlx_array_dtype": (c_int, Handle),
    "mlx_array_data_float32": (POINTER(c_float), Handle),
    "mlx_array_item_int32": (c_int, POINTER(c_int32), Handle),
    "mlx_transpose": (c_int, POINTER(Handle), Handle, Handle),
    "mlx_matmul": (c_int, POINTER(Handle), Handle, Handle, Handle),
    "mlx_add": (c_int, POINTER(Handle), Handle, Handle, Handle),
    "mlx_multiply": (c_int, POINTER(Handle), Handle, Handle, Handle),
    "mlx_sum": (c_int, POINTER(Handle), Handle, c_bool, Handle),
    "mlx_map_string_to_array_new": (Handle,),
    "mlx_map_string_to_array_free": (c_int, Handle),
    "mlx_map_string_to_array_get": (c_int, POINTER(Handle), Handle, c_char_p),
    "mlx_map_string_to_string_new": (Handle,),
    "mlx_map_string_to_string_free": (c_int, Handle),
    "mlx_map_string_to_string_get": (c_int, POINTER(c_char_p), Handle, c_char_p),
    "mlx_load_safetensors": (c_int, POINTER(Handle), POINTER(Handle), c_char_p, Handle),
    "mlx_vector_array_new": (Handle,),
    "mlx_vector_array_new_data": (Handle, POINTER(Handle), c_size_t),
    "mlx_vector_array_free": (c_int, Handle),
    "mlx_vector_array_get": (c_int, POINTER(Handle), Handle, c_size_t),
    "mlx_vector_array_set_value": (c_int, POINTER(Handle), Handle),
    "mlx_closure_new": (Handle,),
    "mlx_closure_new_func": (Handle, Function),
    "mlx_closure_free": (c_int, Handle),
    "mlx_closure_apply": (c_int, POINTER(Handle), Handle, Handle),
    "mlx_compile": (c_int, POINTER(Handle), Handle, c_bool),
    "mlx_export_function": (c_int, c_char_p, Handle, Handle, c_bool),
    "mlx_imported_function_new": (Handle, c_char_p),
    "mlx_imported_function_free": (c_int, Handle),
    "mlx_imported_function_apply": (c_int, POINTER(Handle), Handle, Handle),
    "mlx_rt_metal_library_origin": (c_int, POINTER(Handle)),
    "mlx_rt_page_size": (c_size_t,),
}
for name, (result, *arguments) in SIGNATURES.items():
    function = getattr(lib, name)
    function.restype = result
    function.argtypes = arguments

last_error = []


@ErrorHandler
def on_error(message, _data):
    # mlx-c's own handler prints the message and exits; this one keeps it
    last_error.append(message.decode())


def ok(status, what):
    if status != 0:
        sys.exit(f"FAILED: {what}: {last_error[-1] if last_error else 'no message'}")


def array(values, shape, kind=c_float, dtype=MLX_FLOAT32):
    data = (kind * len(values))(*values)
    return lib.mlx_array_new_data(data, (c_int * len(shape))(*shape), len(shape), dtype)


def expect(what, handle, want):
    ok(lib.mlx_array_eval(handle), what)
    if lib.mlx_array_dtype(handle) != MLX_FLOAT32 or lib.mlx_array_size(handle) != len(want):
        sys.exit(f"FAILED: {what}: not {len(want)} float32 values")
    got = lib.mlx_array_data_float32(handle)[: len(want)]
    if any(abs(g - w) > 1e-5 for g, w in zip(got, want)):
        sys.exit(f"FAILED: {what}: {got}, not {want}")
    print(f"ok: {what}")


def origin():
    text = lib.mlx_string_new()
    ok(lib.mlx_rt_metal_library_origin(ctypes.byref(text)), "mlx_rt_metal_library_origin")
    value = lib.mlx_string_data(text).decode()
    lib.mlx_string_free(text)
    return value


@Function
def square_plus(result, arguments):
    """f(x, y) = x * x + y"""
    gpu = lib.mlx_default_gpu_stream_new()
    x, y, squared, out = (lib.mlx_array_new() for _ in range(4))
    failed = (
        lib.mlx_vector_array_get(ctypes.byref(x), arguments, 0)
        or lib.mlx_vector_array_get(ctypes.byref(y), arguments, 1)
        or lib.mlx_multiply(ctypes.byref(squared), x, x, gpu)
        or lib.mlx_add(ctypes.byref(out), squared, y, gpu)
        or lib.mlx_vector_array_set_value(result, out)
    )
    for handle in (x, y, squared, out):
        lib.mlx_array_free(handle)
    lib.mlx_stream_free(gpu)
    return failed


def call(apply, function, x, y):
    """`function` of the two vectors, as a new array."""
    pair = (Handle * 2)(array(x, [3]), array(y, [3]))
    arguments = lib.mlx_vector_array_new_data(pair, 2)
    results = lib.mlx_vector_array_new()
    out = lib.mlx_array_new()
    ok(apply(ctypes.byref(results), function, arguments), "calling a function")
    ok(lib.mlx_vector_array_get(ctypes.byref(out), results, 0), "its result")
    lib.mlx_vector_array_free(arguments)
    lib.mlx_vector_array_free(results)
    for handle in pair:
        lib.mlx_array_free(handle)
    return out


def main():
    weights_file, export_file = sys.argv[2].encode(), sys.argv[3].encode()
    lib.mlx_set_error_handler(on_error, None, None)

    text = lib.mlx_string_new()
    ok(lib.mlx_version(ctypes.byref(text)), "mlx_version")
    print(f"MLX {lib.mlx_string_data(text).decode()}, Python {sys.version.split()[0]}")
    lib.mlx_string_free(text)

    # the default device is the GPU, and nothing has loaded the shader library yet
    device = lib.mlx_device_new()
    kind = c_int(-1)
    ok(lib.mlx_get_default_device(ctypes.byref(device)), "mlx_get_default_device")
    ok(lib.mlx_device_get_type(ctypes.byref(kind), device), "mlx_device_get_type")
    lib.mlx_device_free(device)
    if kind.value != MLX_GPU or origin() != "":
        sys.exit("FAILED: the default device is not the GPU, or the shader library is loaded already")
    gpu = lib.mlx_default_gpu_stream_new()

    # arrays and operations: a (2x3) times its transpose, and the sum of that
    a = array([1, 2, 3, 4, 5, 6], [2, 3])
    at, gram, total = (lib.mlx_array_new() for _ in range(3))
    ok(lib.mlx_transpose(ctypes.byref(at), a, gpu), "mlx_transpose")
    ok(lib.mlx_matmul(ctypes.byref(gram), a, at, gpu), "mlx_matmul")
    ok(lib.mlx_sum(ctypes.byref(total), gram, False, gpu), "mlx_sum")
    expect("a times its transpose, on the GPU", gram, [14, 32, 32, 77])
    expect("the sum of it", total, [155])
    if origin() != "data":
        sys.exit(f"FAILED: the shader library came from `{origin()}`, not from the library's own bytes")
    print("ok: the shader library from the dynamic library's own bytes")

    # a safetensors file: y = w x + b
    weights = lib.mlx_map_string_to_array_new()
    metadata = lib.mlx_map_string_to_string_new()
    cpu = lib.mlx_default_cpu_stream_new()
    ok(lib.mlx_load_safetensors(ctypes.byref(weights), ctypes.byref(metadata), weights_file, cpu), "mlx_load_safetensors")
    w, b, ids, wx, y, id_sum = (lib.mlx_array_new() for _ in range(6))
    for handle, key in ((w, b"w"), (b, b"b"), (ids, b"ids")):
        ok(lib.mlx_map_string_to_array_get(ctypes.byref(handle), weights, key), f"the tensor {key.decode()}")
    x = array([1, 2, 3], [3])
    ok(lib.mlx_matmul(ctypes.byref(wx), w, x, gpu), "mlx_matmul")
    ok(lib.mlx_add(ctypes.byref(y), wx, b, gpu), "mlx_add")
    expect("w x + b with w and b from the safetensors file", y, [4.75, -0.75])
    id_total = c_int32(0)
    made_by = c_char_p()
    ok(lib.mlx_sum(ctypes.byref(id_sum), ids, False, gpu), "mlx_sum")
    ok(lib.mlx_array_item_int32(ctypes.byref(id_total), id_sum), "mlx_array_item_int32")
    ok(lib.mlx_map_string_to_string_get(ctypes.byref(made_by), metadata, b"made_by"), "the metadata")
    if id_total.value != 24 or lib.mlx_array_dtype(ids) != MLX_INT32 or made_by.value != b"mlx-rt dylib tests":
        sys.exit("FAILED: the file's int32 tensor or its metadata")
    print("ok: the file's int32 tensor and its metadata")

    # a compiled function (mx.compile), called twice
    function = lib.mlx_closure_new_func(square_plus)
    compiled = lib.mlx_closure_new()
    ok(lib.mlx_compile(ctypes.byref(compiled), function, False), "mlx_compile")
    out = call(lib.mlx_closure_apply, compiled, [1, 2, 3], [10, 20, 30])
    expect("a compiled function", out, [11, 24, 39])
    lib.mlx_array_free(out)
    out = call(lib.mlx_closure_apply, compiled, [2, 2, 2], [0, 0, 1])
    expect("the compiled function again", out, [4, 4, 5])
    lib.mlx_array_free(out)

    # the function exported to a file, imported and called
    pair = (Handle * 2)(array([0, 0, 0], [3]), array([0, 0, 0], [3]))
    example = lib.mlx_vector_array_new_data(pair, 2)
    ok(lib.mlx_export_function(export_file, function, example, False), "mlx_export_function")
    imported = lib.mlx_imported_function_new(export_file)
    if not imported.ctx:
        sys.exit(f"FAILED: importing the function: {last_error[-1] if last_error else 'no message'}")
    out = call(lib.mlx_imported_function_apply, imported, [3, 4, 5], [1, 1, 1])
    expect("a function exported to a file and imported", out, [10, 17, 26])

    # an error is a value: a 2x3 matrix times a 2x3 matrix
    wrong = lib.mlx_array_new()
    del last_error[:]
    if lib.mlx_matmul(ctypes.byref(wrong), a, a, gpu) == 0 or not last_error:
        sys.exit("FAILED: a product of mismatched shapes did not fail")
    print(f"ok: an error came back as a value: {last_error[-1][:60]}...")

    # the runtime layer's functions are there too
    if lib.mlx_rt_page_size() != 16384:
        sys.exit(f"FAILED: mlx_rt_page_size() is {lib.mlx_rt_page_size()}")
    print("ok: the runtime layer")

    for handle in (wrong, out, pair[0], pair[1], id_sum, y, wx, x, ids, b, w, total, gram, at, a):
        lib.mlx_array_free(handle)
    lib.mlx_imported_function_free(imported)
    lib.mlx_vector_array_free(example)
    lib.mlx_closure_free(compiled)
    lib.mlx_closure_free(function)
    lib.mlx_map_string_to_string_free(metadata)
    lib.mlx_map_string_to_array_free(weights)
    lib.mlx_stream_free(cpu)
    lib.mlx_stream_free(gpu)
    print("passed: Python")


if __name__ == "__main__":
    main()
