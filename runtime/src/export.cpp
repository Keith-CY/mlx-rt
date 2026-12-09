// An exporter for a function with keyword arguments. See mlx/rt/export.h.
#include "mlx/rt/export.h"

#include <string>

#include "mlx/c/error.h"
#include "mlx/c/private/closure.h"
#include "mlx/c/private/export.h"
#include "mlx/export.h"

extern "C" mlx_function_exporter mlx_rt_function_exporter_new_kwargs(
    const char* file,
    const mlx_closure_kwargs fun,
    bool shapeless) {
  try {
    return mlx_function_exporter_new_(
        mlx::core::exporter(
            std::string(file), mlx_closure_kwargs_get_(fun), shapeless));
  } catch (std::exception& e) {
    mlx_error(e.what());
    return {nullptr};
  }
}
