// The short-time Fourier transforms of MLX's core behind C functions. See mlx/rt/fft.h.
#include "mlx/rt/fft.h"

#include <optional>
#include <string>

#include "mlx/c/error.h"
#include "mlx/c/private/array.h"
#include "mlx/c/private/enums.h"
#include "mlx/c/private/stream.h"
#include "mlx/fft.h"

namespace mx = mlx::core;

namespace {

std::optional<int> optional(mlx_optional_int value) {
  return value.has_value ? std::make_optional(value.value) : std::nullopt;
}

std::optional<bool> optional(int flag) {
  return flag < 0 ? std::nullopt : std::make_optional(flag != 0);
}

std::optional<mx::array> optional(const mlx_array array) {
  return array.ctx ? std::make_optional(mlx_array_get_(array)) : std::nullopt;
}

}  // namespace

extern "C" int mlx_rt_fft_stft(
    mlx_array* res,
    const mlx_array x,
    int n_fft,
    mlx_optional_int hop_length,
    mlx_optional_int win_length,
    const mlx_array window,
    bool center,
    const char* pad_mode,
    mlx_fft_norm norm,
    int onesided,
    const mlx_stream s) {
  try {
    mlx_array_set_(
        *res,
        mx::fft::stft(
            mlx_array_get_(x),
            n_fft,
            optional(hop_length),
            optional(win_length),
            optional(window),
            center,
            std::string(pad_mode),
            mlx_fft_norm_to_cpp(norm),
            optional(onesided),
            mlx_stream_get_(s)));
  } catch (std::exception& e) {
    mlx_error(e.what());
    return 1;
  }
  return 0;
}

extern "C" int mlx_rt_fft_istft(
    mlx_array* res,
    const mlx_array stft_matrix,
    mlx_optional_int n_fft,
    mlx_optional_int hop_length,
    mlx_optional_int win_length,
    const mlx_array window,
    bool center,
    mlx_fft_norm norm,
    int onesided,
    mlx_optional_int length,
    const mlx_stream s) {
  try {
    mlx_array_set_(
        *res,
        mx::fft::istft(
            mlx_array_get_(stft_matrix),
            optional(n_fft),
            optional(hop_length),
            optional(win_length),
            optional(window),
            center,
            mlx_fft_norm_to_cpp(norm),
            optional(onesided),
            optional(length),
            mlx_stream_get_(s)));
  } catch (std::exception& e) {
    mlx_error(e.what());
    return 1;
  }
  return 0;
}
