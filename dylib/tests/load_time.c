/*
 * How long a program waits for the dynamic library: from dlopen to the first array computed on
 * the GPU, in milliseconds. The library is not linked: it is opened by path, as Python does.
 *
 *   cc -I <package>/include load_time.c -o load_time
 *   ./load_time <libmlxrt.dylib>
 *
 * One line: the time in dlopen (dyld maps the library and runs its initializers); the first
 * evaluation (MLX makes its Metal device, loads the shader library from the image's bytes and
 * compiles the one kernel, or finds it in Metal's cache); the same evaluation once more; and
 * the sum of the first two.
 */
#include <dlfcn.h>
#include <stdio.h>
#include <time.h>

#include "mlxrt.h"

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

#define FIND(name) __typeof__(&name) name##_ = (__typeof__(&name))dlsym(lib, #name)

int main(int argc, char** argv) {
  if (argc != 2) {
    printf("usage: %s <libmlxrt.dylib>\n", argv[0]);
    return 2;
  }
  double start = now_ms();
  void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  double opened = now_ms();
  if (lib == NULL) {
    printf("FAILED: %s\n", dlerror());
    return 1;
  }
  FIND(mlx_array_new_data);
  FIND(mlx_array_new);
  FIND(mlx_default_gpu_stream_new);
  FIND(mlx_add);
  FIND(mlx_array_eval);
  FIND(mlx_array_data_float32);
  if (!mlx_array_new_data_ || !mlx_array_new_ || !mlx_default_gpu_stream_new_ || !mlx_add_ || !mlx_array_eval_ ||
      !mlx_array_data_float32_) {
    printf("FAILED: a function is missing: %s\n", dlerror());
    return 1;
  }
  float values[4] = {1, 2, 3, 4};
  int shape[1] = {4};
  mlx_stream gpu = mlx_default_gpu_stream_new_();
  mlx_array a = mlx_array_new_data_(values, shape, 1, MLX_FLOAT32);
  mlx_array b = mlx_array_new_(), c = mlx_array_new_();
  double before = now_ms();
  if (mlx_add_(&b, a, a, gpu) != 0 || mlx_array_eval_(b) != 0) {
    return 1;
  }
  double first = now_ms();
  if (mlx_add_(&c, b, a, gpu) != 0 || mlx_array_eval_(c) != 0) {
    return 1;
  }
  double second = now_ms();
  const float* got = mlx_array_data_float32_(c);
  if (got[0] != 3 || got[3] != 12) {
    printf("FAILED: wrong values\n");
    return 1;
  }
  printf(
      "dlopen %.1f ms, first evaluation %.1f ms, second %.2f ms, dlopen to the first array %.1f ms\n",
      opened - start,
      first - before,
      second - first,
      (opened - start) + (first - before));
  return 0;
}
