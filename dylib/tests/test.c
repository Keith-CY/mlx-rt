/*
 * The dynamic library from C: arrays, operations on the GPU, a safetensors file, a compiled
 * function, a function exported and imported again, an error as a value, and the runtime
 * layer. Every number is checked against the value worked out by hand.
 *
 *   cc test.c $(pkg-config --cflags --libs mlxrt) -Wl,-rpath,@executable_path -o test_c
 *   ./test_c weights.safetensors <a file name to write the exported function to>
 *
 * dylib/tests/make_weights.py writes the safetensors file. test.py and test.swift do the same
 * from Python and Swift.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mlxrt.h"

static char last_error[1024];

/* mlx-c's own handler prints the message and exits; this one keeps it */
static void on_error(const char* message, void* data) {
  (void)data;
  snprintf(last_error, sizeof last_error, "%s", message);
}

#define OK(call)                                              \
  do {                                                        \
    if ((call) != 0) {                                        \
      printf("FAILED: %s: %s\n", #call, last_error);          \
      exit(1);                                                \
    }                                                         \
  } while (0)

static void expect(const char* what, mlx_array array, const float* want, size_t count) {
  OK(mlx_array_eval(array));
  if (mlx_array_dtype(array) != MLX_FLOAT32 || mlx_array_size(array) != count) {
    printf("FAILED: %s: not %zu float32 values\n", what, count);
    exit(1);
  }
  const float* got = mlx_array_data_float32(array);
  for (size_t i = 0; i < count; i++) {
    if (fabsf(got[i] - want[i]) > 1e-5f) {
      printf("FAILED: %s: value %zu is %g, not %g\n", what, i, got[i], want[i]);
      exit(1);
    }
  }
  printf("ok: %s\n", what);
}

static mlx_array vector3(float a, float b, float c) {
  float data[3] = {a, b, c};
  int shape[1] = {3};
  return mlx_array_new_data(data, shape, 1, MLX_FLOAT32);
}

/* f(x, y) = x * x + y */
static int square_plus(mlx_vector_array* res, const mlx_vector_array input) {
  mlx_stream gpu = mlx_default_gpu_stream_new();
  mlx_array x = mlx_array_new(), y = mlx_array_new(), squared = mlx_array_new(), out = mlx_array_new();
  int failed = mlx_vector_array_get(&x, input, 0) || mlx_vector_array_get(&y, input, 1) ||
               mlx_multiply(&squared, x, x, gpu) || mlx_add(&out, squared, y, gpu) ||
               mlx_vector_array_set_value(res, out);
  mlx_array_free(x);
  mlx_array_free(y);
  mlx_array_free(squared);
  mlx_array_free(out);
  mlx_stream_free(gpu);
  return failed;
}

static mlx_array apply(mlx_closure function, mlx_array x, mlx_array y) {
  mlx_array pair[2] = {x, y};
  mlx_vector_array args = mlx_vector_array_new_data(pair, 2);
  mlx_vector_array results = mlx_vector_array_new();
  mlx_array out = mlx_array_new();
  OK(mlx_closure_apply(&results, function, args));
  OK(mlx_vector_array_get(&out, results, 0));
  mlx_vector_array_free(args);
  mlx_vector_array_free(results);
  mlx_array_free(x);
  mlx_array_free(y);
  return out;
}

int main(int argc, char** argv) {
  if (argc != 3) {
    printf("usage: %s <weights.safetensors> <file to export a function to>\n", argv[0]);
    return 2;
  }
  mlx_set_error_handler(on_error, NULL, NULL);

  mlx_string text = mlx_string_new();
  OK(mlx_version(&text));
  printf("libmlxrt %s, MLX %s\n", MLXRT_VERSION, mlx_string_data(text));

  /* the default device is the GPU, and nothing has loaded the shader library yet */
  mlx_device device = mlx_device_new();
  mlx_device_type type;
  OK(mlx_get_default_device(&device));
  OK(mlx_device_get_type(&type, device));
  OK(mlx_rt_metal_library_origin(&text));
  if (type != MLX_GPU || strcmp(mlx_string_data(text), "") != 0) {
    printf("FAILED: the default device is not the GPU, or the shader library is loaded already\n");
    return 1;
  }
  mlx_device_free(device);
  mlx_stream gpu = mlx_default_gpu_stream_new();

  /* arrays and operations: a (2x3) times its transpose, and the sum of that */
  float values[6] = {1, 2, 3, 4, 5, 6};
  int shape[2] = {2, 3};
  mlx_array a = mlx_array_new_data(values, shape, 2, MLX_FLOAT32);
  mlx_array at = mlx_array_new(), gram = mlx_array_new(), total = mlx_array_new();
  OK(mlx_transpose(&at, a, gpu));
  OK(mlx_matmul(&gram, a, at, gpu));
  OK(mlx_sum(&total, gram, false, gpu));
  expect("a times its transpose, on the GPU", gram, (float[]){14, 32, 32, 77}, 4);
  expect("the sum of it", total, (float[]){155}, 1);

  /* the GPU has computed: the shader library came from the bytes inside the dynamic library */
  OK(mlx_rt_metal_library_origin(&text));
  if (strcmp(mlx_string_data(text), "data") != 0) {
    printf("FAILED: the shader library came from `%s`, not from the library's own bytes\n", mlx_string_data(text));
    return 1;
  }
  printf("ok: the shader library from the dynamic library's own bytes\n");

  /* a safetensors file: y = w x + b */
  mlx_map_string_to_array weights = mlx_map_string_to_array_new();
  mlx_map_string_to_string metadata = mlx_map_string_to_string_new();
  mlx_stream cpu = mlx_default_cpu_stream_new();
  OK(mlx_load_safetensors(&weights, &metadata, argv[1], cpu));
  mlx_array w = mlx_array_new(), b = mlx_array_new(), ids = mlx_array_new();
  mlx_array x = vector3(1, 2, 3), wx = mlx_array_new(), y = mlx_array_new(), id_sum = mlx_array_new();
  OK(mlx_map_string_to_array_get(&w, weights, "w"));
  OK(mlx_map_string_to_array_get(&b, weights, "b"));
  OK(mlx_map_string_to_array_get(&ids, weights, "ids"));
  OK(mlx_matmul(&wx, w, x, gpu));
  OK(mlx_add(&y, wx, b, gpu));
  expect("w x + b with w and b from the safetensors file", y, (float[]){4.75f, -0.75f}, 2);
  int32_t id_total = 0;
  OK(mlx_sum(&id_sum, ids, false, gpu));
  OK(mlx_array_item_int32(&id_total, id_sum));
  const char* made_by = NULL;
  OK(mlx_map_string_to_string_get(&made_by, metadata, "made_by"));
  if (id_total != 24 || mlx_array_dtype(ids) != MLX_INT32 || strcmp(made_by, "mlx-rt dylib tests") != 0) {
    printf("FAILED: the file's int32 tensor or its metadata\n");
    return 1;
  }
  printf("ok: the file's int32 tensor and its metadata\n");

  /* a compiled function (mx.compile), called twice */
  mlx_closure function = mlx_closure_new_func(square_plus);
  mlx_closure compiled = mlx_closure_new();
  OK(mlx_compile(&compiled, function, false));
  mlx_array out = apply(compiled, vector3(1, 2, 3), vector3(10, 20, 30));
  expect("a compiled function", out, (float[]){11, 24, 39}, 3);
  mlx_array_free(out);
  out = apply(compiled, vector3(2, 2, 2), vector3(0, 0, 1));
  expect("the compiled function again", out, (float[]){4, 4, 5}, 3);
  mlx_array_free(out);

  /* the function exported to a file, imported and called */
  mlx_array pair[2] = {vector3(0, 0, 0), vector3(0, 0, 0)};
  mlx_vector_array example = mlx_vector_array_new_data(pair, 2);
  OK(mlx_export_function(argv[2], function, example, false));
  mlx_imported_function imported = mlx_imported_function_new(argv[2]);
  if (imported.ctx == NULL) {
    printf("FAILED: importing %s: %s\n", argv[2], last_error);
    return 1;
  }
  mlx_array call[2] = {vector3(3, 4, 5), vector3(1, 1, 1)};
  mlx_vector_array args = mlx_vector_array_new_data(call, 2);
  mlx_vector_array results = mlx_vector_array_new();
  out = mlx_array_new();
  OK(mlx_imported_function_apply(&results, imported, args));
  OK(mlx_vector_array_get(&out, results, 0));
  expect("a function exported to a file and imported", out, (float[]){10, 17, 26}, 3);

  /* an error is a value: a 2x3 matrix times a 2x3 matrix */
  mlx_array wrong = mlx_array_new();
  last_error[0] = 0;
  if (mlx_matmul(&wrong, a, a, gpu) == 0 || last_error[0] == 0) {
    printf("FAILED: a product of mismatched shapes did not fail\n");
    return 1;
  }
  printf("ok: an error came back as a value: %.60s...\n", last_error);

  /* the runtime layer's functions are there too */
  if (mlx_rt_page_size() != 16384) {
    printf("FAILED: mlx_rt_page_size() is %zu\n", mlx_rt_page_size());
    return 1;
  }
  printf("ok: the runtime layer\n");

  mlx_array_free(wrong);
  mlx_array_free(out);
  mlx_vector_array_free(results);
  mlx_vector_array_free(args);
  mlx_array_free(call[0]);
  mlx_array_free(call[1]);
  mlx_imported_function_free(imported);
  mlx_vector_array_free(example);
  mlx_array_free(pair[0]);
  mlx_array_free(pair[1]);
  mlx_closure_free(compiled);
  mlx_closure_free(function);
  mlx_array_free(id_sum);
  mlx_array_free(y);
  mlx_array_free(wx);
  mlx_array_free(x);
  mlx_array_free(ids);
  mlx_array_free(b);
  mlx_array_free(w);
  mlx_stream_free(cpu);
  mlx_map_string_to_string_free(metadata);
  mlx_map_string_to_array_free(weights);
  mlx_array_free(total);
  mlx_array_free(gram);
  mlx_array_free(at);
  mlx_array_free(a);
  mlx_stream_free(gpu);
  mlx_string_free(text);
  printf("passed: C\n");
  return 0;
}
