// MLX's shader library from memory, and the limits of its command buffers. See mlx/rt/metal.h.
#include "mlx/rt/metal.h"

#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/config.h"
#include "mlx/utils.h"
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

extern "C" int mlx_rt_metal_command_buffer_limits(int* ops, int* megabytes) {
  try {
    auto [default_ops, default_megabytes] =
        mlx::core::metal::device(mlx::core::Device::gpu).get_default_max_ops_mb_per_buffer();
    *ops = mlx::core::env::max_ops_per_buffer(default_ops);
    *megabytes = mlx::core::env::max_mb_per_buffer(default_megabytes);
  } catch (std::exception& e) {
    mlx_error(e.what());
    return 1;
  }
  return 0;
}

extern "C" int mlx_rt_metal_set_command_buffer_limits(int ops, int megabytes) {
  try {
    if (ops > 0) {
      mlx::core::config::update("MLX_MAX_OPS_PER_BUFFER", ops);
    }
    if (megabytes > 0) {
      mlx::core::config::update("MLX_MAX_MB_PER_BUFFER", megabytes);
    }
  } catch (std::exception& e) {
    mlx_error(e.what());
    return 1;
  }
  return 0;
}
