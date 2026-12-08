/*
 * mlx-rt runtime layer: the short-time Fourier transforms of MLX's core (`mlx::core::fft::stft`
 * and `istft`), which mlx-c 0.8.0 does not offer.
 */
#ifndef MLX_RT_FFT_H
#define MLX_RT_FFT_H

#include <stdbool.h>

#include "mlx/c/array.h"
#include "mlx/c/fft.h"
#include "mlx/c/optional.h"
#include "mlx/c/stream.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * `mlx::core::fft::stft`: the short-time Fourier transform of the last axis of `x`, as an array
 * of shape (..., frequencies, frames).
 *
 * `hop_length` without a value is `n_fft / 4`, `win_length` without one `n_fft`. `window` may be
 * the null array (a window of ones of `win_length` points). `pad_mode` is what `mlx_pad` takes.
 * `onesided` is 1 for the `n_fft / 2 + 1` frequencies of a real signal, 0 for all `n_fft`, and
 * negative for MLX's default (one-sided unless `x` is complex).
 */
int mlx_rt_fft_stft(
    mlx_array* res,
    const mlx_array x,
    int n_fft,
    mlx_optional_int hop_length,
    mlx_optional_int win_length,
    const mlx_array window /* may be null */,
    bool center,
    const char* pad_mode,
    mlx_fft_norm norm,
    int onesided,
    const mlx_stream s);

/**
 * `mlx::core::fft::istft`: the signal whose short-time Fourier transform is `stft_matrix`, of
 * shape (..., frequencies, frames), by overlap and add.
 *
 * `n_fft` without a value is `2 * (frequencies - 1)` for a one-sided transform and `frequencies`
 * otherwise; `hop_length`, `win_length`, `window` and `onesided` as for `mlx_rt_fft_stft`
 * (MLX's default for `onesided` is true here). With `length` the signal is cut or padded with
 * zeros to that many samples.
 */
int mlx_rt_fft_istft(
    mlx_array* res,
    const mlx_array stft_matrix,
    mlx_optional_int n_fft,
    mlx_optional_int hop_length,
    mlx_optional_int win_length,
    const mlx_array window /* may be null */,
    bool center,
    mlx_fft_norm norm,
    int onesided,
    mlx_optional_int length,
    const mlx_stream s);

#ifdef __cplusplus
}
#endif

#endif
