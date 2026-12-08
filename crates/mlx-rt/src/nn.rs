//! The layers of vision and audio encoders that are not matrix products, as functions: the
//! activations, the normalizations other than [`fast::rms_norm`](crate::fast::rms_norm) and
//! [`fast::layer_norm`](crate::fast::layer_norm), pooling and upsampling; and the positional
//! encodings that are computed rather than learned.
//!
//! Each computes what the layer of the same name in MLX's Python `mlx.nn` does in inference, with
//! the same operations in the same order, so that a model ported from Python gives the same
//! numbers. Weights are arguments: a model keeps its own (milestone 4's division of labour).
//! Inputs are channels last, as everywhere in MLX: `[batch, ..., channels]`.
use std::cell::RefCell;
use std::collections::HashMap;

use crate::array::Array;
use crate::compile::Compiled;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::ops::where_;

thread_local! {
    /// The compiled activations of this thread, by name and, for those that take a number, by its
    /// bits; [`Compiled`] keeps its recordings per thread.
    static COMPILED: RefCell<HashMap<(&'static str, u32), Compiled>> = RefCell::new(HashMap::new());
}

/// `function` of `x`, through a [`Compiled::shapeless`] of it made once per thread: what
/// `@partial(mx.compile, shapeless=True)` does to the Python activations. Elementwise chains like
/// these become one kernel.
fn compiled(name: &'static str, function: fn(&Array) -> Result<Array>, x: &Array) -> Result<Array> {
    let compiled = recorded((name, 0), move || Compiled::shapeless(move |inputs| Ok(vec![function(&inputs[0])?])))?;
    let mut outputs = compiled.call(&[x])?;
    Ok(outputs.remove(0))
}

/// The compiled function filed under `key` on this thread, made at its first use.
fn recorded(key: (&'static str, u32), make: impl FnOnce() -> Result<Compiled>) -> Result<Compiled> {
    COMPILED.with(|table| {
        if let Some(compiled) = table.borrow().get(&key) {
            return Ok(compiled.clone());
        }
        let compiled = make()?;
        table.borrow_mut().insert(key, compiled.clone());
        Ok(compiled)
    })
}

/// [`compiled`] for a function of an array and a number, such as a slope. The number is part of
/// the recording, as a Python float is of `mx.compile`'s: a constant the kernel is built with,
/// so that the arithmetic is Python's to the last place (a division by a constant is not compiled
/// as a division by an input is). There is one recording per value used, as in Python; a model
/// has a handful.
fn compiled_with(
    name: &'static str,
    function: fn(&Array, f32) -> Result<Array>,
    x: &Array,
    number: f32,
) -> Result<Array> {
    let compiled = recorded((name, number.to_bits()), move || {
        Compiled::shapeless(move |inputs| Ok(vec![function(&inputs[0], number)?]))
    })?;
    let mut outputs = compiled.call(&[x])?;
    Ok(outputs.remove(0))
}

/// `value` as the scalar Python makes of a float next to `x`: of the element type of `x` when
/// that is a floating-point type, float32 otherwise.
fn float_like(x: &Array, value: f32) -> Result<Array> {
    match x.dtype() {
        Some(Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32 | Dtype::Float64 | Dtype::Complex64) => {
            x.scalar_like(value)
        }
        _ => Array::scalar(value),
    }
}

/// The Gaussian error linear unit, exact: `x * (1 + erf(x / sqrt(2))) / 2`.
pub fn gelu(x: &Array) -> Result<Array> {
    compiled(
        "gelu",
        |x| {
            x.mul(&x.div(&x.scalar_like(std::f32::consts::SQRT_2)?)?.erf()?.add_scalar(1.0)?)?.div(&x.scalar_like(2.0)?)
        },
        x,
    )
}

/// GELU through `tanh`: `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`, the
/// approximation many checkpoints were trained with (`gelu_pytorch_tanh`). Within 0.0005 of
/// [`gelu`] on `[-6, 6]`.
pub fn gelu_approx(x: &Array) -> Result<Array> {
    compiled(
        "gelu_approx",
        |x| {
            // as in Python, on x clipped to [-10, 10], where tanh is already +-1
            let t = x.clip(Some(&x.scalar_like(-10.0)?), Some(&x.scalar_like(10.0)?))?;
            let cubed = t.power(&t.scalar_like(3.0)?)?;
            let inner = t.add(&cubed.mul_scalar(0.044715)?)?.mul_scalar((2.0 / std::f64::consts::PI).sqrt() as f32)?;
            let u = inner.tanh()?.add_scalar(1.0)?;
            x.mul_scalar(0.5)?.mul(&u)
        },
        x,
    )
}

/// GELU as `x * sigmoid(1.702 * x)`: within 0.015 of [`gelu`] on `[-6, 6]`. This is also what
/// CLIP-style towers call quick GELU.
pub fn gelu_fast_approx(x: &Array) -> Result<Array> {
    compiled("gelu_fast_approx", |x| x.mul(&x.mul_scalar(1.702)?.sigmoid()?), x)
}

/// `x * sigmoid(x)`, also called swish.
pub fn silu(x: &Array) -> Result<Array> {
    compiled("silu", |x| x.mul(&x.sigmoid()?), x)
}

/// `max(x, 0)`.
pub fn relu(x: &Array) -> Result<Array> {
    compiled("relu", |x| x.maximum(&x.scalar_like(0.0)?), x)
}

/// `max(x, 0)^2` (`relu2` in Python).
pub fn relu_squared(x: &Array) -> Result<Array> {
    compiled("relu_squared", |x| x.maximum(&x.scalar_like(0.0)?)?.square(), x)
}

/// `log(1 + exp(x))`, computed as `logaddexp(x, 0)` so that it does not overflow.
pub fn softplus(x: &Array) -> Result<Array> {
    compiled("softplus", |x| x.logaddexp(&x.scalar_like(0.0)?), x)
}

/// `min(max(x, 0), 6)`.
pub fn relu6(x: &Array) -> Result<Array> {
    compiled("relu6", |x| x.maximum(&x.scalar_like(0.0)?)?.minimum(&float_like(x, 6.0)?), x)
}

/// `max(negative_slope * x, x)`; Python's default slope is 0.01.
pub fn leaky_relu(x: &Array, negative_slope: f32) -> Result<Array> {
    compiled_with("leaky_relu", |x, slope| float_like(x, slope)?.mul(x)?.maximum(x), x, negative_slope)
}

/// The exponential linear unit: `x` where it is positive, `alpha * (exp(x) - 1)` elsewhere;
/// Python's default `alpha` is 1.
pub fn elu(x: &Array, alpha: f32) -> Result<Array> {
    compiled_with("elu", elu_of, x, alpha)
}

fn elu_of(x: &Array, alpha: f32) -> Result<Array> {
    let below = float_like(x, alpha)?.mul(&x.exp()?.sub(&x.scalar_like(1.0)?)?)?;
    where_(&x.gt(&x.scalar_like(0.0)?)?, x, &below)
}

/// The scaled exponential linear unit: `1.0507 * elu(x, 1.67326)`.
pub fn selu(x: &Array) -> Result<Array> {
    compiled("selu", |x| elu_of(x, 1.67326)?.mul(&float_like(x, 1.0507)?), x)
}

/// The continuously differentiable exponential linear unit:
/// `max(x, 0) + alpha * (exp(min(x, 0) / alpha) - 1)`; Python's default `alpha` is 1.
pub fn celu(x: &Array, alpha: f32) -> Result<Array> {
    compiled_with(
        "celu",
        |x, alpha| {
            let (zero, alpha) = (float_like(x, 0.0)?, float_like(x, alpha)?);
            let below = x.minimum(&zero)?.div(&alpha)?.exp()?;
            x.maximum(&zero)?.add(&alpha.mul(&below.sub(&below.scalar_like(1.0)?)?)?)
        },
        x,
        alpha,
    )
}

/// The parametric rectified linear unit: `max(0, x) + alpha * min(0, x)`, with `alpha` an array
/// that broadcasts against `x`: one learned slope, or one per channel.
pub fn prelu(x: &Array, alpha: &Array) -> Result<Array> {
    let compiled = recorded(("prelu", 0), || {
        Compiled::shapeless(|inputs| {
            let (x, alpha) = (&inputs[0], &inputs[1]);
            let zero = x.scalar_like(0.0)?;
            Ok(vec![zero.maximum(x)?.add(&alpha.mul(&zero.minimum(x)?)?)?])
        })
    })?;
    let mut outputs = compiled.call(&[x, alpha])?;
    Ok(outputs.remove(0))
}

/// `x * tanh(softplus(x))`.
pub fn mish(x: &Array) -> Result<Array> {
    compiled("mish", |x| x.mul(&x.logaddexp(&x.scalar_like(0.0)?)?.tanh()?), x)
}

/// `x * min(max(x + 3, 0), 6) / 6`.
pub fn hardswish(x: &Array) -> Result<Array> {
    compiled(
        "hardswish",
        |x| {
            let shifted = x.add(&x.scalar_like(3.0)?)?.maximum(&x.scalar_like(0.0)?)?;
            x.mul(&shifted.minimum(&shifted.scalar_like(6.0)?)?)?.div(&x.scalar_like(6.0)?)
        },
        x,
    )
}

/// `max(min(x, max_val), min_val)`; Python's defaults are -1 and 1.
pub fn hard_tanh(x: &Array, min_val: f32, max_val: f32) -> Result<Array> {
    x.maximum(&float_like(x, min_val)?)?.minimum(&float_like(x, max_val)?)
}

/// `x` where its magnitude is above `lambd`, 0 elsewhere; Python's default `lambd` is 0.5.
pub fn hard_shrink(x: &Array, lambd: f32) -> Result<Array> {
    compiled_with(
        "hard_shrink",
        |x, lambd| where_(&x.abs()?.gt(&float_like(x, lambd)?)?, x, &x.scalar_like(0.0)?),
        x,
        lambd,
    )
}

/// `x` moved towards zero by `lambd` where its magnitude is above `lambd`, 0 elsewhere; Python's
/// default `lambd` is 0.5.
pub fn softshrink(x: &Array, lambd: f32) -> Result<Array> {
    compiled_with(
        "softshrink",
        |x, lambd| {
            let lambd = float_like(x, lambd)?;
            let moved = x.sub(&x.sign()?.mul(&lambd)?)?;
            where_(&x.abs()?.gt(&lambd)?, &moved, &moved.scalar_like(0.0)?)
        },
        x,
        lambd,
    )
}

/// `x / (1 + |x|)`.
pub fn softsign(x: &Array) -> Result<Array> {
    compiled(
        "softsign",
        |x| {
            let magnitude = x.abs()?;
            x.div(&magnitude.scalar_like(1.0)?.add(&magnitude)?)
        },
        x,
    )
}

/// `log(sigmoid(x))`, computed as `-softplus(-x)` so that it does not overflow.
pub fn log_sigmoid(x: &Array) -> Result<Array> {
    compiled(
        "log_sigmoid",
        |x| {
            let negated = x.neg()?;
            negated.logaddexp(&negated.scalar_like(0.0)?)?.neg()
        },
        x,
    )
}

/// The logarithm of the softmax along `axis`: `x - logsumexp(x)`, with the largest element taken
/// off first, as Python does, so that the normalizer is not rounded away next to a large value.
pub fn log_softmax(x: &Array, axis: i32) -> Result<Array> {
    let shifted = x.sub(&x.max(Some(axis), true)?)?;
    shifted.sub(&shifted.logsumexp(Some(axis), true)?)
}

/// The softmax of `-x` along `axis`.
pub fn softmin(x: &Array, axis: i32) -> Result<Array> {
    x.neg()?.softmax(axis)
}

/// 1 where `x` is at least `threshold` and 0 elsewhere, as int32; Python's default threshold
/// is 0.
pub fn step(x: &Array, threshold: f32) -> Result<Array> {
    where_(&x.ge(&float_like(x, threshold)?)?, &Array::scalar(1i32)?, &Array::scalar(0i32)?)
}

/// The gated linear unit: `x` split in two halves `a` and `b` along `axis`, then
/// `a * sigmoid(b)`.
pub fn glu(x: &Array, axis: i32) -> Result<Array> {
    let halves = x.split(2, axis)?;
    halves[0].mul(&halves[1].sigmoid()?)
}

/// `weight * x + bias`, for those that are given.
fn affine(x: Array, weight: Option<&Array>, bias: Option<&Array>) -> Result<Array> {
    let x = match weight {
        Some(weight) => weight.mul(&x)?,
        None => x,
    };
    match bias {
        Some(bias) => x.add(bias),
        None => Ok(x),
    }
}

/// Group normalization: the channels of `x`, `[batch, ..., channels]`, in `groups` groups, each
/// normalized to zero mean and unit variance over its channels and all the positions, then
/// `weight * x + bias` per channel when they are given.
///
/// `pytorch_compatible` chooses which channels form a group: runs of `channels / groups`
/// neighbouring channels, as PyTorch's `GroupNorm` (and checkpoints converted from it) has them;
/// or, without it, every `groups`-th channel, MLX's own default.
pub fn group_norm(
    x: &Array,
    groups: i32,
    weight: Option<&Array>,
    bias: Option<&Array>,
    eps: f32,
    pytorch_compatible: bool,
) -> Result<Array> {
    let shape = x.shape();
    if shape.len() < 2 {
        return Err(Error::new("group_norm needs an array of at least two dimensions"));
    }
    let (batch, dims) = (shape[0], shape[shape.len() - 1]);
    if groups < 1 || dims % groups != 0 {
        return Err(Error::new(format!("{dims} channels do not split into {groups} groups")));
    }
    let normalized = if pytorch_compatible {
        let size = dims / groups;
        let x = x.reshape(&[batch, -1, groups, size])?.transpose_axes(&[0, 2, 1, 3])?.reshape(&[batch, groups, -1])?;
        let x = crate::fast::layer_norm(&x, None, None, eps)?;
        x.reshape(&[batch, groups, -1, size])?.transpose_axes(&[0, 2, 1, 3])?.reshape(&shape)?
    } else {
        let x = x.reshape(&[batch, -1, groups])?;
        let means = x.mean(Some(1), true)?;
        let var = x.var(Some(1), true, 0)?;
        x.sub(&means)?.mul(&var.add_scalar(eps)?.rsqrt()?)?.reshape(&shape)?
    };
    affine(normalized, weight, bias)
}

/// Instance normalization: each channel of each element of the batch normalized over all
/// positions, then `weight * x + bias` per channel when they are given. `x` is
/// `[batch, ..., channels]` with at least one axis of positions.
pub fn instance_norm(x: &Array, weight: Option<&Array>, bias: Option<&Array>, eps: f32) -> Result<Array> {
    let shape = x.shape();
    let rank = shape.len() as i32;
    if rank < 3 {
        return Err(Error::new(format!("instance_norm needs at least three dimensions, not {rank}")));
    }
    let (batch, features) = (shape[0], shape[shape.len() - 1]);
    let first: Vec<i32> = [0, rank - 1].into_iter().chain(1..rank - 1).collect();
    let channels_first = x.transpose_axes(&first)?;
    let normalized = crate::fast::layer_norm(&channels_first.reshape(&[batch, features, -1])?, None, None, eps)?;
    let mut spread = vec![batch, features];
    spread.extend_from_slice(&shape[1..shape.len() - 1]);
    let last: Vec<i32> = [0].into_iter().chain(2..rank).chain([1]).collect();
    affine(normalized.reshape(&spread)?.transpose_axes(&last)?, weight, bias)
}

/// Batch normalization in inference: `(x - mean) / sqrt(var + eps)` with the statistics the model
/// was trained to (`running_mean` and `running_var` of a checkpoint), then `weight * x + bias`
/// when they are given. All are per channel, the last axis of `x`.
pub fn batch_norm(
    x: &Array,
    mean: &Array,
    var: &Array,
    weight: Option<&Array>,
    bias: Option<&Array>,
    eps: f32,
) -> Result<Array> {
    let x = x.sub(mean)?.mul(&var.add_scalar(eps)?.rsqrt()?)?;
    affine(x, weight, bias)
}

/// Max pooling over the positions of `x`, `[batch, positions..., channels]`, one kernel size per
/// axis of positions (1, 2 or 3 of them, or more). `stride` is the kernel size when empty;
/// `padding`, positions added on both sides of each axis (filled with minus infinity), none when
/// empty.
pub fn max_pool(x: &Array, kernel: &[i32], stride: &[i32], padding: &[i32]) -> Result<Array> {
    pool(x, kernel, stride, padding, f32::NEG_INFINITY, |windows, axes| windows.max_axes(axes, false))
}

/// Average pooling; see [`max_pool`]. The padding is zeros, and counts in the average.
pub fn avg_pool(x: &Array, kernel: &[i32], stride: &[i32], padding: &[i32]) -> Result<Array> {
    pool(x, kernel, stride, padding, 0.0, |windows, axes| windows.mean_axes(axes, false))
}

fn pool(
    x: &Array,
    kernel: &[i32],
    stride: &[i32],
    padding: &[i32],
    fill: f32,
    reduce: fn(&Array, &[i32]) -> Result<Array>,
) -> Result<Array> {
    let n = kernel.len();
    let stride = if stride.is_empty() { kernel } else { stride };
    let padding = if padding.is_empty() { vec![0; n] } else { padding.to_vec() };
    if n == 0 || stride.len() != n || padding.len() != n {
        return Err(Error::new(format!(
            "pooling with {} kernel sizes, {} strides and {} paddings",
            n,
            stride.len(),
            padding.len()
        )));
    }
    if kernel.iter().chain(stride).any(|&v| v < 1) || padding.iter().any(|&p| p < 0) {
        return Err(Error::new("pooling needs kernel sizes and strides of at least 1 and padding of at least 0"));
    }
    let x = if padding.iter().any(|&p| p > 0) {
        let mut widths = vec![(0, 0)];
        widths.extend(padding.iter().map(|&p| (p, p)));
        widths.push((0, 0));
        x.pad(&widths, &x.scalar_like(fill)?)?
    } else {
        x.clone()
    };
    let windows = sliding_windows(&x, kernel, stride)?;
    let axes: Vec<i32> = (-(n as i32) - 1..-1).collect();
    reduce(&windows, &axes)
}

/// `x` seen as `[batch, windows..., kernel..., channels]`: a reshape when the windows tile the
/// positions exactly, a strided view otherwise.
fn sliding_windows(x: &Array, window: &[i32], stride: &[i32]) -> Result<Array> {
    let shape = x.shape();
    if shape.len() < 3 {
        return Err(Error::new(format!("pooling needs at least three dimensions, not {}", shape.len())));
    }
    let spatial = &shape[1..shape.len() - 1];
    if spatial.len() != window.len() {
        return Err(Error::new(format!(
            "{} kernel sizes for an array with {} axes of positions",
            window.len(),
            spatial.len()
        )));
    }
    if spatial.iter().zip(window).any(|(&size, &w)| size < w) {
        return Err(Error::new(format!("a pooling kernel of {window:?} over positions {spatial:?}")));
    }
    if spatial.iter().zip(window).zip(stride).all(|((&size, &w), &s)| w == s && size % w == 0) {
        let mut split = vec![shape[0]];
        for (&size, &w) in spatial.iter().zip(window) {
            split.push(size / w);
            split.push(w);
        }
        split.push(shape[shape.len() - 1]);
        let last = split.len() as i32 - 1;
        let order: Vec<i32> =
            [0].into_iter().chain((1..last).step_by(2)).chain((2..last).step_by(2)).chain([last]).collect();
        return x.reshape(&split)?.transpose_axes(&order);
    }
    // strides of the row-major layout, in elements
    let mut strides = vec![1i64; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as i64;
    }
    let mut final_shape = vec![shape[0]];
    final_shape.extend(spatial.iter().zip(window).zip(stride).map(|((&size, &w), &s)| (size - w) / s + 1));
    final_shape.extend_from_slice(window);
    final_shape.push(shape[shape.len() - 1]);
    let inner = &strides[1..strides.len() - 1];
    let mut final_strides = vec![strides[0]];
    final_strides.extend(inner.iter().zip(stride).map(|(&og, &s)| og * s as i64));
    final_strides.extend_from_slice(inner);
    final_strides.push(strides[strides.len() - 1]);
    x.as_strided(&final_shape, &final_strides, 0)
}

/// Upsampling by repeating the nearest position: `x` is `[batch, positions..., channels]`, with
/// one scale per axis of positions; each axis goes from `n` to `floor(scale * n)` positions.
/// Integer scales repeat every position that many times; other scales pick positions as MLX's
/// `nn.Upsample(mode="nearest")` does. A scale below 1 downsamples.
pub fn upsample_nearest(x: &Array, scale: &[f64]) -> Result<Array> {
    let (shape, dims) = spatial(x, scale)?;
    if scale.iter().all(|s| s.fract() == 0.0) {
        let mut expanded = shape.clone();
        for d in 0..dims {
            expanded.insert(2 + 2 * d, 1);
        }
        let x = x.reshape(&expanded)?;
        for d in 0..dims {
            expanded[2 + 2 * d] = scale[d] as i32;
        }
        let x = x.broadcast_to(&expanded)?;
        for d in 0..dims {
            expanded[d + 1] *= expanded[d + 2];
            expanded.remove(d + 2);
        }
        return x.reshape(&expanded);
    }
    let mut out = x.clone();
    for (d, &s) in scale.iter().enumerate() {
        let n = shape[d + 1];
        let m = (s * n as f64) as i32;
        let mut indices = Array::arange(0.0, m as f64, 1.0, Dtype::Float32)?;
        indices = if m > n {
            indices.add_scalar(0.5)?.mul_scalar((n as f64 / m as f64) as f32)?.add_scalar(-0.5)?.round(0)?
        } else {
            indices.mul_scalar((n as f64 / m as f64) as f32)?
        };
        out = out.take(&indices.astype(Dtype::Uint32)?, d as i32 + 1)?;
    }
    Ok(out)
}

/// Linear interpolation (bilinear over two axes, trilinear over three) to `floor(scale * n)`
/// positions per axis; see [`upsample_nearest`] for the shapes. With `align_corners` the first
/// and last positions of input and output coincide; without, the positions are the centres of
/// equal cells, as in PyTorch's default. `antialias` widens the filter when downsampling, as
/// `antialias=True` does in PyTorch and MLX; it cannot go with `align_corners`. The result is
/// float32 for float16 and bfloat16 inputs, as in Python, since the weights are float32.
pub fn upsample_linear(x: &Array, scale: &[f64], align_corners: bool, antialias: bool) -> Result<Array> {
    let (shape, dims) = spatial(x, scale)?;
    no_antialias_with_corners(align_corners, antialias)?;
    let taps = |d: usize, s: f64| match antialias {
        true => antialiased_taps(shape[d + 1], s, align_corners, d, dims, Kernel::Triangle),
        false => linear_taps(shape[d + 1], s, align_corners, d, dims),
    };
    if antialias || !align_corners {
        separable(x, scale, taps)
    } else {
        product(x, scale, taps)
    }
}

/// Cubic interpolation (bicubic over two axes), the Keys kernel with `a = -0.75` as OpenCV and
/// PyTorch use it, or `a = -0.5` (Pillow's) with `antialias`; see [`upsample_linear`].
pub fn upsample_cubic(x: &Array, scale: &[f64], align_corners: bool, antialias: bool) -> Result<Array> {
    let (shape, dims) = spatial(x, scale)?;
    no_antialias_with_corners(align_corners, antialias)?;
    if antialias {
        separable(x, scale, |d, s| antialiased_taps(shape[d + 1], s, align_corners, d, dims, Kernel::Cubic))
    } else {
        product(x, scale, |d, s| cubic_taps(shape[d + 1], s, align_corners, d, dims))
    }
}

fn spatial(x: &Array, scale: &[f64]) -> Result<(Vec<i32>, usize)> {
    let shape = x.shape();
    if shape.len() < 3 {
        return Err(Error::new(format!("upsampling needs at least three dimensions, not {}", shape.len())));
    }
    let dims = shape.len() - 2;
    if scale.len() != dims {
        return Err(Error::new(format!("{} scales for {dims} axes of positions", scale.len())));
    }
    if scale.iter().any(|&s| s <= 0.0 || !s.is_finite()) {
        return Err(Error::new(format!("upsampling scales {scale:?}")));
    }
    Ok((shape, dims))
}

fn no_antialias_with_corners(align_corners: bool, antialias: bool) -> Result<()> {
    match antialias && align_corners {
        true => Err(Error::new("antialiased upsampling does not go with aligned corners")),
        false => Ok(()),
    }
}

/// Positions to take along one axis and their weights: indices `[.., m, ..]` (the axis's own
/// place among `dims`, ones elsewhere) and weights of the same shape with one more axis.
type Taps = Vec<(Array, Array)>;

/// Where each output position falls in the input, as float32 of shape `[.., m, ..]`.
fn scaled_indices(n: i32, scale: f64, align_corners: bool, dim: usize, dims: usize) -> Result<Array> {
    let m = (scale * n as f64) as i32;
    let indices = Array::arange(0.0, m as f64, 1.0, Dtype::Float32)?;
    let indices = if align_corners {
        indices.mul_scalar(((n - 1) as f64 / (m - 1).max(1) as f64) as f32)?
    } else {
        let step = 1.0 / scale;
        let start = ((m - 1) as f64 * step - n as f64 + 1.0) / 2.0;
        indices.mul_scalar(step as f32)?.sub(&Array::scalar(start as f32)?)?
    };
    let mut shape = vec![1; dims];
    shape[dim] = -1;
    indices.reshape(&shape)
}

fn clip_to(indices: &Array, n: i32) -> Result<Array> {
    indices.clip(Some(&Array::scalar(0.0f32)?), Some(&Array::scalar((n - 1) as f32)?))
}

fn linear_taps(n: i32, scale: f64, align_corners: bool, dim: usize, dims: usize) -> Result<Taps> {
    let indices = clip_to(&scaled_indices(n, scale, align_corners, dim, dims)?, n)?;
    let left = indices.floor()?;
    let right = indices.ceil()?;
    let weight = indices.sub(&left)?.expand_dims(-1)?;
    Ok(vec![(left.astype(Dtype::Uint32)?, weight.neg()?.add_scalar(1.0)?), (right.astype(Dtype::Uint32)?, weight)])
}

/// The Keys cubic weight for a tap at distance `x` from the sampled point, `a = -0.75`: `near` for
/// the two taps within one position, the outer form for the two beyond.
fn keys_weight(x: &Array, near: bool) -> Result<Array> {
    let a = -0.75f32;
    if near {
        x.mul_scalar(a + 2.0)?.add_scalar(-(a + 3.0))?.mul(x)?.mul(x)?.add_scalar(1.0)
    } else {
        x.add_scalar(-5.0)?.mul(x)?.add_scalar(8.0)?.mul(x)?.add_scalar(-4.0)?.mul_scalar(a)
    }
}

fn cubic_taps(n: i32, scale: f64, align_corners: bool, dim: usize, dims: usize) -> Result<Taps> {
    let indices = scaled_indices(n, scale, align_corners, dim, dims)?;
    let l1 = indices.floor()?;
    let r1 = indices.add_scalar(1.0)?.floor()?;
    let l2 = l1.add_scalar(-1.0)?;
    let r2 = r1.add_scalar(1.0)?;
    let weight = |grid: &Array, near: bool| -> Result<Array> {
        let name = if near { "keys_near" } else { "keys_far" };
        let function: fn(&Array) -> Result<Array> =
            if near { |x| keys_weight(x, true) } else { |x| keys_weight(x, false) };
        compiled(name, function, &indices.sub(grid)?.abs()?)?.expand_dims(-1)
    };
    let taps = [(&l1, true), (&r1, true), (&l2, false), (&r2, false)];
    taps.into_iter().map(|(grid, near)| Ok((clip_to(grid, n)?.astype(Dtype::Uint32)?, weight(grid, near)?))).collect()
}

#[derive(Clone, Copy)]
enum Kernel {
    /// `max(1 - x, 0)`, support 1
    Triangle,
    /// Keys with `a = -0.5`, support 2
    Cubic,
}

impl Kernel {
    fn radius(self) -> f64 {
        match self {
            Kernel::Triangle => 1.0,
            Kernel::Cubic => 2.0,
        }
    }

    fn weight(self, x: &Array) -> Result<Array> {
        match self {
            Kernel::Triangle => x.neg()?.add_scalar(1.0)?.maximum(&Array::scalar(0.0f32)?),
            Kernel::Cubic => {
                let a = -0.5f32;
                let inner = x.mul_scalar(a + 2.0)?.add_scalar(-(a + 3.0))?.mul(x)?.mul(x)?.add_scalar(1.0)?;
                let outer = x.add_scalar(-5.0)?.mul(x)?.add_scalar(8.0)?.mul(x)?.add_scalar(-4.0)?.mul_scalar(a)?;
                let zero = Array::scalar(0.0f32)?;
                let beyond = where_(&x.le(&Array::scalar(2.0f32)?)?, &outer, &zero)?;
                where_(&x.le(&Array::scalar(1.0f32)?)?, &inner, &beyond)
            }
        }
    }
}

fn antialiased_taps(n: i32, scale: f64, align_corners: bool, dim: usize, dims: usize, kernel: Kernel) -> Result<Taps> {
    let indices = scaled_indices(n, scale, align_corners, dim, dims)?;
    let inverse = if scale < 1.0 { 1.0 / scale } else { 1.0 };
    let support = kernel.radius() * inverse;
    let count = support.ceil() as i32 + 1;
    let floor = indices.floor()?;
    let zero = Array::scalar(0.0f32)?;
    let (lowest, past) = (Array::scalar(0.0f32)?, Array::scalar(n as f32)?);
    let mut taps = Vec::new();
    for k in -count + 1..count {
        let index = floor.add_scalar(k as f32)?;
        let distance = indices.sub(&index)?.abs()?.div(&Array::scalar(inverse as f32)?)?;
        let inside = index.ge(&lowest)?.logical_and(&index.lt(&past)?)?;
        taps.push((index, where_(&inside, &kernel.weight(&distance)?, &zero)?));
    }
    // Python's sum(): 0 + w0 + w1 + ...
    let mut total = taps[0].1.clone();
    for (_, w) in &taps[1..] {
        total = total.add(w)?;
    }
    let total = where_(&total.gt(&zero)?, &total, &Array::scalar(1.0f32)?)?;
    taps.into_iter()
        .map(|(index, w)| Ok((clip_to(&index, n)?.astype(Dtype::Uint32)?, w.div(&total)?.expand_dims(-1)?)))
        .collect()
}

/// One axis after another: along each, the weighted sum of the taken positions.
fn separable(x: &Array, scale: &[f64], taps: impl Fn(usize, f64) -> Result<Taps>) -> Result<Array> {
    let mut out = x.clone();
    for (d, &s) in scale.iter().enumerate() {
        let mut sum: Option<Array> = None;
        for (index, weight) in taps(d, s)? {
            let sample = out.take(&index.reshape(&[-1])?, d as i32 + 1)?.mul(&weight)?;
            sum = Some(match sum {
                Some(sum) => sum.add(&sample)?,
                None => sample,
            });
        }
        out = sum.expect("at least one tap");
    }
    Ok(out)
}

/// All axes at once: the weighted sum over every combination of taps, the weight of a
/// combination being the product of its taps' weights.
fn product(x: &Array, scale: &[f64], taps: impl Fn(usize, f64) -> Result<Taps>) -> Result<Array> {
    let per_axis = scale.iter().enumerate().map(|(d, &s)| taps(d, s)).collect::<Result<Vec<_>>>()?;
    let mut choice = vec![0usize; per_axis.len()];
    let mut sum: Option<Array> = None;
    loop {
        let mut sample = x.clone();
        let mut weight: Option<Array> = None;
        for (d, &c) in choice.iter().enumerate() {
            let (index, w) = &per_axis[d][c];
            // a gather over all axes at once, as x[:, i0, i1, ...] in Python, takes the same values
            sample = sample.take(&index.reshape(&[-1])?, d as i32 + 1)?;
            weight = Some(match weight {
                Some(weight) => weight.mul(w)?,
                None => w.clone(),
            });
        }
        let term = weight.expect("at least one axis").mul(&sample)?;
        sum = Some(match sum {
            Some(sum) => sum.add(&term)?,
            None => term,
        });
        // the next combination, the last axis fastest (itertools.product)
        let mut d = per_axis.len();
        loop {
            if d == 0 {
                return Ok(sum.expect("at least one combination"));
            }
            d -= 1;
            choice[d] += 1;
            if choice[d] < per_axis[d].len() {
                break;
            }
            choice[d] = 0;
        }
    }
}

/// What [`sinusoidal_positional_encoding`] takes besides the positions. The defaults are those of
/// `nn.SinusoidalPositionalEncoding` in Python.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SinusoidalOptions {
    /// The lowest frequency: 0.0001 by default
    pub min_freq: f64,
    /// The highest frequency: 1 by default
    pub max_freq: f64,
    /// What the result is multiplied by; `sqrt(2 / dims)` when `None`
    pub scale: Option<f64>,
    /// `[cos, sin]` rather than `[sin, cos]`
    pub cos_first: bool,
    /// The frequencies multiplied by 2 pi, for positions counted in turns
    pub full_turns: bool,
}

impl Default for SinusoidalOptions {
    fn default() -> Self {
        SinusoidalOptions { min_freq: 0.0001, max_freq: 1.0, scale: None, cos_first: false, full_turns: false }
    }
}

/// Sinusoidal positional encoding: for every element of `x` (positions, or times of a diffusion
/// step), `dims` values, the sines of the element times `dims / 2` frequencies followed by the
/// cosines. The frequencies run geometrically from `max_freq` down to `min_freq`. The result has
/// the shape of `x` with one more axis of length `dims` at the end, and is float32.
///
/// This is what `nn.SinusoidalPositionalEncoding(dims, ...)` computes in Python, without the
/// layer: the frequencies are made anew on every call, which is a handful of operations on
/// `dims / 2` numbers.
pub fn sinusoidal_positional_encoding(x: &Array, dims: i32, options: &SinusoidalOptions) -> Result<Array> {
    if dims <= 0 || dims % 2 != 0 {
        return Err(Error::new(format!("sinusoidal positional encoding needs positive, even dims, not {dims}")));
    }
    let half = dims / 2;
    let one_zero = if dims == 2 {
        Array::from_f32(&[1.0], &[1])?
    } else {
        let steps = Array::arange(0.0, half as f64, 1.0, Dtype::Int32)?.div(&Array::scalar(half - 1)?)?;
        Array::scalar(1i32)?.sub(&steps)?
    };
    let (low, high) = (options.min_freq.ln(), options.max_freq.ln());
    let mut sigmas = one_zero.mul(&Array::scalar((high - low) as f32)?)?.add(&Array::scalar(low as f32)?)?.exp()?;
    if options.full_turns {
        sigmas = sigmas.mul(&Array::scalar((2.0 * std::f64::consts::PI) as f32)?)?;
    }
    let y = x.expand_dims(-1)?.mul(&sigmas)?;
    let (cos, sin) = (y.cos()?, y.sin()?);
    let y =
        if options.cos_first { crate::concatenate(&[&cos, &sin], -1)? } else { crate::concatenate(&[&sin, &cos], -1)? };
    let scale = options.scale.unwrap_or_else(|| (2.0 / dims as f64).sqrt());
    if scale != 1.0 {
        y.mul(&float_like(&y, scale as f32)?)
    } else {
        Ok(y)
    }
}

/// The slopes of attention with linear biases (ALiBi), one per head: a geometric sequence that
/// starts at `2^(-8 / heads)` when `heads` is a power of two, and is put together from the
/// sequences of the neighbouring powers of two otherwise.
fn alibi_slopes(heads: usize) -> Vec<f64> {
    let log = (heads as f64).log2();
    if log.fract() == 0.0 {
        let start = 2f64.powf(-(2f64.powf(-(log - 3.0))));
        (0..heads).map(|i| start * start.powf(i as f64)).collect()
    } else {
        let below = 1usize << (log.floor() as u32);
        let mut slopes = alibi_slopes(below);
        slopes.extend(alibi_slopes(2 * below).into_iter().step_by(2).take(heads - below));
        slopes
    }
}

/// The bias that attention with linear biases (ALiBi) adds to the attention scores: for every
/// head, minus its slope times the distance between the query and the key position.
///
/// The result is `[1, heads, queries - offset, keys]` in `dtype`, for the query positions from
/// `offset` up to `queries` and the key positions from 0: with a cache, `offset` is the number of
/// positions already read and `queries` the total after this step. It is added to the scores, or
/// to a mask given as numbers ([`fast::Mask::Array`](crate::fast::Mask)). This is
/// `nn.ALiBi.create_alibi_matrix` in Python.
pub fn alibi_bias(queries: i32, keys: i32, heads: i32, offset: i32, dtype: Dtype) -> Result<Array> {
    if heads < 1 {
        return Err(Error::new(format!("an ALiBi bias for {heads} heads")));
    }
    let x1 = Array::arange(offset as f64, queries as f64, 1.0, Dtype::Int32)?.reshape(&[-1, 1])?;
    let x2 = Array::arange(0.0, keys as f64, 1.0, Dtype::Int32)?.reshape(&[1, -1])?;
    let distance = x1.sub(&x2)?.expand_dims(0)?.expand_dims(0)?.abs()?.neg()?;
    let slopes: Vec<f32> = alibi_slopes(heads as usize).into_iter().map(|slope| slope as f32).collect();
    let slopes = Array::from_f32(&slopes, &[heads, 1, 1])?.astype(dtype)?;
    distance.mul(&slopes)?.astype(dtype)
}
