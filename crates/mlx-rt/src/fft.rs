//! Discrete Fourier transforms along one axis, and the windows an audio front end multiplies its
//! frames by first.
//!
//! The transforms give and take [`Dtype::Complex64`](crate::Dtype::Complex64) arrays; their
//! parts are read with [`Array::real`] and [`Array::imag`]. A spectrogram is the squared magnitude
//! of [`rfft`] over windowed frames: `re * re + im * im`.
use mlx_rt_sys as sys;

use crate::array::Array;
use crate::error::{Error, Result};

/// How a transform and its inverse share the factor `1 / n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Norm {
    /// The inverse divides by `n`, the forward transform does not (NumPy's default)
    #[default]
    Backward,
    /// Both divide by `sqrt(n)`
    Ortho,
    /// The forward transform divides by `n`
    Forward,
}

impl Norm {
    fn raw(self) -> sys::mlx_fft_norm {
        match self {
            Norm::Backward => sys::mlx_fft_norm::MLX_FFT_NORM_BACKWARD,
            Norm::Ortho => sys::mlx_fft_norm::MLX_FFT_NORM_ORTHO,
            Norm::Forward => sys::mlx_fft_norm::MLX_FFT_NORM_FORWARD,
        }
    }
}

type Transform =
    unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, i32, i32, sys::mlx_fft_norm, sys::mlx_stream) -> i32;

fn length(x: &Array, axis: i32) -> Result<i32> {
    let shape = x.shape();
    let rank = shape.len() as i32;
    let index = if axis < 0 { axis + rank } else { axis };
    if !(0..rank).contains(&index) {
        return Err(Error::new(format!("axis {axis} of an array of {rank} dimensions")));
    }
    Ok(shape[index as usize])
}

fn transform(x: &Array, n: i32, axis: i32, norm: Norm, op: Transform) -> Result<Array> {
    Array::build(|res, s| unsafe { op(res, x.raw, n, axis, norm.raw(), s) })
}

/// The Fourier transform of `x` along `axis`, as complex64. With `n`, the axis is first cut or
/// padded with zeros to that length.
pub fn fft(x: &Array, n: Option<i32>, axis: i32, norm: Norm) -> Result<Array> {
    let n = match n {
        Some(n) => n,
        None => length(x, axis)?,
    };
    transform(x, n, axis, norm, sys::mlx_fft_fft)
}

/// The inverse of [`fft`].
pub fn ifft(x: &Array, n: Option<i32>, axis: i32, norm: Norm) -> Result<Array> {
    let n = match n {
        Some(n) => n,
        None => length(x, axis)?,
    };
    transform(x, n, axis, norm, sys::mlx_fft_ifft)
}

/// The Fourier transform of a real `x` along `axis`: the `n / 2 + 1` frequencies from zero up,
/// the others being their conjugates. With `n`, the axis is first cut or padded with zeros to
/// that length.
pub fn rfft(x: &Array, n: Option<i32>, axis: i32, norm: Norm) -> Result<Array> {
    let n = match n {
        Some(n) => n,
        None => length(x, axis)?,
    };
    transform(x, n, axis, norm, sys::mlx_fft_rfft)
}

/// The inverse of [`rfft`]: from `n / 2 + 1` frequencies to `n` real values, `n` being
/// `2 * (length - 1)` when not given (the length of an even signal).
pub fn irfft(x: &Array, n: Option<i32>, axis: i32, norm: Norm) -> Result<Array> {
    let n = match n {
        Some(n) => n,
        None => 2 * (length(x, axis)? - 1),
    };
    transform(x, n, axis, norm, sys::mlx_fft_irfft)
}

/// The Hann window of `length` points, float32: `0.5 - 0.5 * cos(2 pi i / d)`. A symmetric window
/// (`periodic` false, NumPy's `hanning`) has `d = length - 1`; a periodic one (`d = length`,
/// PyTorch's `hann_window` by default) is what short-time transforms over overlapping frames use.
pub fn hanning(length: i32, periodic: bool) -> Result<Array> {
    cosine_window(length, periodic, 0.5, 0.5)
}

/// The Hamming window: `0.54 - 0.46 * cos(2 pi i / d)`, with `d` as in [`hanning`].
pub fn hamming(length: i32, periodic: bool) -> Result<Array> {
    cosine_window(length, periodic, 0.54, 0.46)
}

/// Computed in double precision on the CPU and rounded once, as NumPy does.
fn cosine_window(length: i32, periodic: bool, a: f64, b: f64) -> Result<Array> {
    if length < 1 {
        return Err(Error::new(format!("a window of {length} points")));
    }
    if length == 1 {
        return Array::from_slice(&[1.0f32], &[1]);
    }
    let d = if periodic { length } else { length - 1 } as f64;
    let values: Vec<f32> =
        (0..length).map(|i| (a - b * (2.0 * std::f64::consts::PI * i as f64 / d).cos()) as f32).collect();
    Array::from_slice(&values, &[length])
}
