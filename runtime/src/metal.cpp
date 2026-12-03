// MLX's shader library from memory. See mlx/rt/metal.h.
#include "mlx/rt/metal.h"

#include "mlx/backend/metal/metal.h"
#include "mlx/c/error.h"
#include "mlx/c/private/mlx.h"

extern "C" int mlx_rt_metal_set_library_data(const void* data, size_t size) {
  try {
    mlx::core::metal::set_metallib_data(data, size);
  } catch (std::exception& e) {
    mlx_error(e.what());
    return 1;
  }
  return 0;
}

extern "C" int mlx_rt_metal_library_origin(mlx_string* res) {
  try {
    mlx_string_set_(*res, mlx::core::metal::get_metallib_origin());
  } catch (std::exception& e) {
    mlx_error(e.what());
    return 1;
  }
  return 0;
}
