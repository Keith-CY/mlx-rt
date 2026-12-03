//! The layers of vision and audio encoders that are not matrix products, as functions: the
//! activations, the normalizations other than [`fast::rms_norm`](crate::fast::rms_norm) and
//! [`fast::layer_norm`](crate::fast::layer_norm), pooling and upsampling.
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
    /// The compiled activations of this thread; [`Compiled`] keeps its recordings per thread.
    static COMPILED: RefCell<HashMap<&'static str, Compiled>> = RefCell::new(HashMap::new());
}

/// `function` of `x`, through a [`Compiled::shapeless`] of it made once per thread: what
/// `@partial(mx.compile, shapeless=True)` does to the Python activations. Elementwise chains like
/// these become one kernel.
fn compiled(name: &'static str, function: fn(&Array) -> Result<Array>, x: &Array) -> Result<Array> {
    let compiled = COMPILED.with(|table| -> Result<Compiled> {
        if let Some(compiled) = table.borrow().get(name) {
            return Ok(compiled.clone());
        }
        let compiled = Compiled::shapeless(move |inputs| Ok(vec![function(&inputs[0])?]))?;
        table.borrow_mut().insert(name, compiled.clone());
        Ok(compiled)
    })?;
    let mut outputs = compiled.call(&[x])?;
    Ok(outputs.remove(0))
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
