//! Discrete Fourier transforms along one axis, two or several, the short-time transform of an
//! audio front end and its inverse, and the windows such a front end multiplies its frames by.
//!
//! The transforms give and take [`Dtype::Complex64`](crate::Dtype::Complex64) arrays; their
//! parts are read with [`Array::real`] and [`Array::imag`]. A spectrogram is the squared magnitude
//! of [`stft`] (or of [`rfft`] over windowed frames): `re * re + im * im`.
use mlx_rt_sys as sys;

use crate::array::Array;
use crate::error::{Error, Result};
use crate::shape::Pad;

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

/// The Bartlett (triangular) window of `length` points, float32: `1 - |2 i / d - 1|`, with `d` as
/// in [`hanning`]. MLX's `bartlett`, computed in float32.
pub fn bartlett(length: i32, periodic: bool) -> Result<Array> {
    mlx_window(length, periodic, sys::mlx_bartlett)
}

/// The Blackman window: `0.42 - 0.5 * cos(2 pi i / d) + 0.08 * cos(4 pi i / d)`, with `d` as in
/// [`hanning`]. MLX's `blackman`, computed in float32.
pub fn blackman(length: i32, periodic: bool) -> Result<Array> {
    mlx_window(length, periodic, sys::mlx_blackman)
}

/// One of MLX's symmetric windows; a periodic one is the symmetric window of one more point
/// without its last.
fn mlx_window(
    length: i32,
    periodic: bool,
    op: unsafe extern "C" fn(*mut sys::mlx_array, i32, sys::mlx_stream) -> i32,
) -> Result<Array> {
    if length < 1 {
        return Err(Error::new(format!("a window of {length} points")));
    }
    if !periodic {
        return Array::build(|res, s| unsafe { op(res, length, s) });
    }
    let longer = length.checked_add(1).ok_or_else(|| Error::new(format!("a window of {length} points")))?;
    Array::build(|res, s| unsafe { op(res, longer, s) })?.slice(&[0], &[length], &[1])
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

type TransformN = unsafe extern "C" fn(
    *mut sys::mlx_array,
    sys::mlx_array,
    *const i32,
    usize,
    *const i32,
    usize,
    sys::mlx_fft_norm,
    sys::mlx_stream,
) -> i32;

/// The axes and lengths a transform over several axes works on, as Python MLX chooses them:
/// without `axes`, all of them (and then `n` cannot be given: lengths without their axes are an
/// error in MLX, where NumPy takes the last axes); without `n`, the lengths the axes have, and
/// for a transform back to real values (`to_real`) `2 * (length - 1)` on the last of them.
fn sizes(x: &Array, n: Option<&[i32]>, axes: Option<&[i32]>, to_real: bool) -> Result<(Vec<i32>, Vec<i32>)> {
    let rank = x.ndim() as i32;
    let axes: Vec<i32> = match (axes, n) {
        (Some(axes), _) => axes.to_vec(),
        (None, Some(_)) => return Err(Error::new("lengths without the axes they are for")),
        (None, None) => (0..rank).collect(),
    };
    let n = match n {
        Some(n) => n.to_vec(),
        None => {
            let mut n = axes.iter().map(|&axis| length(x, axis)).collect::<Result<Vec<i32>>>()?;
            if let (true, Some(last)) = (to_real, n.last_mut()) {
                *last = 2 * (*last - 1);
            }
            n
        }
    };
    if n.len() != axes.len() {
        return Err(Error::new(format!("{} lengths for {} axes", n.len(), axes.len())));
    }
    Ok((n, axes))
}

fn transform_n(
    x: &Array,
    n: Option<&[i32]>,
    axes: Option<&[i32]>,
    norm: Norm,
    to_real: bool,
    op: TransformN,
) -> Result<Array> {
    let (n, axes) = sizes(x, n, axes, to_real)?;
    Array::build(|res, s| unsafe { op(res, x.raw, n.as_ptr(), n.len(), axes.as_ptr(), axes.len(), norm.raw(), s) })
}

/// The Fourier transform of `x` over several axes, as complex64: `mx.fft.fftn`. Without `axes`,
/// over all of them. With `n`, which needs `axes`, each axis is first cut or padded with zeros to
/// its length.
pub fn fftn(x: &Array, n: Option<&[i32]>, axes: Option<&[i32]>, norm: Norm) -> Result<Array> {
    transform_n(x, n, axes, norm, false, sys::mlx_fft_fftn)
}

/// The inverse of [`fftn`].
pub fn ifftn(x: &Array, n: Option<&[i32]>, axes: Option<&[i32]>, norm: Norm) -> Result<Array> {
    transform_n(x, n, axes, norm, false, sys::mlx_fft_ifftn)
}

/// The Fourier transform of a real `x` over several axes: [`rfft`] along the last of them, the
/// full transform along the others. `n` and `axes` as for [`fftn`].
pub fn rfftn(x: &Array, n: Option<&[i32]>, axes: Option<&[i32]>, norm: Norm) -> Result<Array> {
    transform_n(x, n, axes, norm, false, sys::mlx_fft_rfftn)
}

/// The inverse of [`rfftn`], real values. `n` has the lengths of the result; without it the last
/// axis gets `2 * (length - 1)` values, the length of an even signal.
pub fn irfftn(x: &Array, n: Option<&[i32]>, axes: Option<&[i32]>, norm: Norm) -> Result<Array> {
    transform_n(x, n, axes, norm, true, sys::mlx_fft_irfftn)
}

/// The Fourier transform of `x` over two axes (`[-2, -1]` for the last two, Python's default), as
/// complex64. With `n`, the axes are first cut or padded with zeros to those lengths.
pub fn fft2(x: &Array, n: Option<[i32; 2]>, axes: [i32; 2], norm: Norm) -> Result<Array> {
    transform_n(x, n.as_ref().map(|n| &n[..]), Some(&axes), norm, false, sys::mlx_fft_fft2)
}

/// The inverse of [`fft2`].
pub fn ifft2(x: &Array, n: Option<[i32; 2]>, axes: [i32; 2], norm: Norm) -> Result<Array> {
    transform_n(x, n.as_ref().map(|n| &n[..]), Some(&axes), norm, false, sys::mlx_fft_ifft2)
}

/// The Fourier transform of a real `x` over two axes: [`rfft`] along the second, the full
/// transform along the first.
pub fn rfft2(x: &Array, n: Option<[i32; 2]>, axes: [i32; 2], norm: Norm) -> Result<Array> {
    transform_n(x, n.as_ref().map(|n| &n[..]), Some(&axes), norm, false, sys::mlx_fft_rfft2)
}

/// The inverse of [`rfft2`], real values; `n` as for [`irfftn`].
pub fn irfft2(x: &Array, n: Option<[i32; 2]>, axes: [i32; 2], norm: Norm) -> Result<Array> {
    transform_n(x, n.as_ref().map(|n| &n[..]), Some(&axes), norm, true, sys::mlx_fft_irfft2)
}

type Shift = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, *const i32, usize, sys::mlx_stream) -> i32;

fn shift(x: &Array, axes: Option<&[i32]>, op: Shift) -> Result<Array> {
    let all: Vec<i32>;
    let axes = match axes {
        Some(axes) => axes,
        None => {
            all = (0..x.ndim() as i32).collect();
            &all
        }
    };
    Array::build(|res, s| unsafe { op(res, x.raw, axes.as_ptr(), axes.len(), s) })
}

/// The zero frequency moved to the middle of each of `axes` (all axes when `None`): what
/// [`fft`] gives, reordered from the most negative frequency to the most positive.
pub fn fftshift(x: &Array, axes: Option<&[i32]>) -> Result<Array> {
    shift(x, axes, sys::mlx_fft_fftshift)
}

/// The inverse of [`fftshift`]; the two differ for axes of odd length.
pub fn ifftshift(x: &Array, axes: Option<&[i32]>) -> Result<Array> {
    shift(x, axes, sys::mlx_fft_ifftshift)
}

/// The frequencies of the `n` values [`fft`] gives for samples `d` apart, float32, in its order:
/// zero, the positive ones, then the negative ones. In cycles per unit of `d`.
pub fn fftfreq(n: i32, d: f64) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_fft_fftfreq(res, n, d, s) })
}

/// The frequencies of the `n / 2 + 1` values [`rfft`] gives for `n` samples `d` apart, float32.
pub fn rfftfreq(n: i32, d: f64) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_fft_rfftfreq(res, n, d, s) })
}

/// The frames of a short-time Fourier transform: [`stft`] and [`istft`]. The defaults are those
/// of `mx.fft.stft` and `mx.fft.istft` (and of PyTorch and librosa).
#[derive(Debug, Clone, Copy)]
pub struct Stft<'a> {
    /// Samples a frame is transformed over; a shorter window is centered in it. [`istft`] works
    /// it out from the number of frequencies when `None` (which gives an even number); [`stft`]
    /// uses 2048.
    pub n_fft: Option<i32>,
    /// Samples from one frame to the next: a quarter of `n_fft` when `None`
    pub hop_length: Option<i32>,
    /// Points of the window when none is given (ones): `n_fft` when `None`
    pub win_length: Option<i32>,
    /// The window each frame is multiplied by, one-dimensional and no longer than `n_fft`; ones
    /// when `None`
    pub window: Option<&'a Array>,
    /// Frame `t` is centered on sample `t * hop_length`: the signal is padded by half of `n_fft`
    /// at both ends first, and [`istft`] cuts that off again
    pub center: bool,
    /// What that padding holds ([`stft`] only)
    pub pad_mode: Pad,
    pub norm: Norm,
    /// The `n_fft / 2 + 1` frequencies from zero up, or all `n_fft`. When `None`: one-sided for
    /// [`stft`] of a real signal and for [`istft`]
    pub onesided: Option<bool>,
}

impl Default for Stft<'_> {
    fn default() -> Self {
        Stft {
            n_fft: None,
            hop_length: None,
            win_length: None,
            window: None,
            center: true,
            pad_mode: Pad::Reflect,
            norm: Norm::Backward,
            onesided: None,
        }
    }
}

fn optional(value: Option<i32>) -> sys::mlx_optional_int {
    sys::mlx_optional_int { value: value.unwrap_or(0), has_value: value.is_some() }
}

fn tri_state(flag: Option<bool>) -> i32 {
    match flag {
        Some(true) => 1,
        Some(false) => 0,
        None => -1,
    }
}

/// The short-time Fourier transform of the last axis of `x`: complex64 of shape `(...,
/// frequencies, frames)`, the layout of PyTorch and librosa. This is MLX's `mx.fft.stft`.
///
/// ```
/// use mlx_rt::fft::{self, Stft};
/// use mlx_rt::Array;
///
/// // one second at 16 kHz in frames of 400 samples every 160: Whisper's front end
/// let audio = Array::zeros(&[16000], mlx_rt::Dtype::Float32).unwrap();
/// let window = fft::hanning(400, true).unwrap();
/// let frames = Stft { n_fft: Some(400), hop_length: Some(160), window: Some(&window), ..Stft::default() };
/// let spectrum = fft::stft(&audio, &frames).unwrap();
/// assert_eq!(spectrum.shape(), vec![201, 101]);
/// ```
pub fn stft(x: &Array, frames: &Stft<'_>) -> Result<Array> {
    let pad_mode = match frames.pad_mode {
        Pad::Constant => c"constant",
        Pad::Edge => c"edge",
        Pad::Reflect => c"reflect",
        Pad::Symmetric => c"symmetric",
    };
    Array::build(|res, s| unsafe {
        sys::mlx_rt_fft_stft(
            res,
            x.raw,
            frames.n_fft.unwrap_or(2048),
            optional(frames.hop_length),
            optional(frames.win_length),
            Array::raw_or_null(frames.window),
            frames.center,
            pad_mode.as_ptr(),
            frames.norm.raw(),
            tri_state(frames.onesided),
            s,
        )
    })
}

/// The signal whose short-time Fourier transform is `spectrum`, of shape `(..., frequencies,
/// frames)`: the frames transformed back, multiplied by the window, added where they overlap and
/// divided by the sum of the squared windows there. With `length`, cut or padded with zeros to
/// that many samples. This is MLX's `mx.fft.istft`; `frames.pad_mode` has no part in it.
///
/// With the frames [`stft`] was given it returns the signal, except where the squared windows
/// sum to nothing (the ends of a signal that was not centered, under a window that starts at
/// zero). An odd `n_fft` has to be given, since the number of frequencies does not tell it from
/// the even one below it.
pub fn istft(spectrum: &Array, frames: &Stft<'_>, length: Option<i32>) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_rt_fft_istft(
            res,
            spectrum.raw,
            optional(frames.n_fft),
            optional(frames.hop_length),
            optional(frames.win_length),
            Array::raw_or_null(frames.window),
            frames.center,
            frames.norm.raw(),
            tri_state(frames.onesided),
            optional(length),
            s,
        )
    })
}
