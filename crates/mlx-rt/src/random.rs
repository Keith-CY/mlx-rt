//! Random numbers, as sampling the next token needs them.
//!
//! Every function takes an optional key. With a key the result is a function of the key alone:
//! the same key gives the same numbers, on any thread. Without one, MLX draws from a sequence it
//! keeps for the calling thread, which [`seed`] restarts; each thread has its own sequence, so
//! seeding on one thread does not make another repeatable.
use mlx_rt_sys as sys;

use crate::array::{Array, Stream};
use crate::dtype::Dtype;
use crate::error::{check, install_handler, Result};

/// Restarts the calling thread's sequence, which the functions here draw from when no key is
/// given.
pub fn seed(seed: u64) -> Result<()> {
    install_handler();
    check(unsafe { sys::mlx_random_seed(seed) })
}

/// A key made from a seed: two uint32 values.
pub fn key(seed: u64) -> Result<Array> {
    let mut out = Array::empty();
    check(unsafe { sys::mlx_random_key(&mut out.raw, seed) })?;
    Ok(out)
}

/// Two new keys from one, for drawing more than once: a key should be used for one draw.
pub fn split(key: &Array) -> Result<(Array, Array)> {
    let (mut first, mut second) = (Array::empty(), Array::empty());
    let stream = Stream::default_gpu();
    check(unsafe { sys::mlx_random_split(&mut first.raw, &mut second.raw, key.raw, stream.raw) })?;
    Ok((first, second))
}

/// Values from the normal distribution with mean `loc` and standard deviation `scale`, of a
/// floating-point element type.
pub fn normal(shape: &[i32], dtype: Dtype, loc: f32, scale: f32, key: Option<&Array>) -> Result<Array> {
    install_handler();
    Array::build(|res, s| unsafe {
        sys::mlx_random_normal(res, shape.as_ptr(), shape.len(), dtype.raw(), loc, scale, Array::raw_or_null(key), s)
    })
}

/// Values spread evenly from `low` up to but not including `high`, of a floating-point element
/// type.
pub fn uniform(shape: &[i32], dtype: Dtype, low: f32, high: f32, key: Option<&Array>) -> Result<Array> {
    let low = Array::scalar(low)?;
    let high = Array::scalar(high)?;
    Array::build(|res, s| unsafe {
        sys::mlx_random_uniform(
            res,
            low.raw,
            high.raw,
            shape.as_ptr(),
            shape.len(),
            dtype.raw(),
            Array::raw_or_null(key),
            s,
        )
    })
}

/// One index along `axis` for every distribution in `logits`, as uint32; index `i` is drawn with
/// probability `softmax(logits)[i]`. The result has the shape of `logits` without that axis.
pub fn categorical(logits: &Array, axis: i32, key: Option<&Array>) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_random_categorical(res, logits.raw, axis, Array::raw_or_null(key), s) })
}

/// [`categorical`] drawn `count` times: the result has the shape of `logits` without `axis`, and
/// one more axis of length `count` at the end.
pub fn categorical_samples(logits: &Array, axis: i32, count: i32, key: Option<&Array>) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_random_categorical_num_samples(res, logits.raw, axis, count, Array::raw_or_null(key), s)
    })
}

/// Values from the standard Gumbel distribution, `-log(-log(u))` for uniform `u`, of a
/// floating-point element type. Adding them to logits and taking the largest draws from the
/// distribution the logits describe.
pub fn gumbel(shape: &[i32], dtype: Dtype, key: Option<&Array>) -> Result<Array> {
    install_handler();
    Array::build(|res, s| unsafe {
        sys::mlx_random_gumbel(res, shape.as_ptr(), shape.len(), dtype.raw(), Array::raw_or_null(key), s)
    })
}

/// A bool array of `shape`, each element true with probability `p`. A `p` of 1 or more gives all
/// true, of 0 or less all false.
pub fn bernoulli(shape: &[i32], p: f32, key: Option<&Array>) -> Result<Array> {
    let p = Array::scalar(p)?;
    Array::build(|res, s| unsafe {
        sys::mlx_random_bernoulli(res, p.raw, shape.as_ptr(), shape.len(), Array::raw_or_null(key), s)
    })
}

/// [`bernoulli`] with a probability per element: a bool array in the shape of `p`, a
/// floating-point array, each element true with the probability at its position.
pub fn bernoulli_each(p: &Array, key: Option<&Array>) -> Result<Array> {
    let shape = p.shape();
    Array::build(|res, s| unsafe {
        sys::mlx_random_bernoulli(res, p.raw, shape.as_ptr(), shape.len(), Array::raw_or_null(key), s)
    })
}

/// Integers spread evenly from `low` up to but not including `high`, of an integer element type.
/// MLX draws them as float32 values rounded down, so ranges wider than 2^24 are not covered
/// evenly.
pub fn randint(shape: &[i32], dtype: Dtype, low: i32, high: i32, key: Option<&Array>) -> Result<Array> {
    let low = Array::scalar(low)?;
    let high = Array::scalar(high)?;
    Array::build(|res, s| unsafe {
        sys::mlx_random_randint(
            res,
            low.raw,
            high.raw,
            shape.as_ptr(),
            shape.len(),
            dtype.raw(),
            Array::raw_or_null(key),
            s,
        )
    })
}

/// The numbers `0..count` in a random order, as uint32.
pub fn permutation(count: i32, key: Option<&Array>) -> Result<Array> {
    install_handler();
    Array::build(|res, s| unsafe { sys::mlx_random_permutation_arange(res, count, Array::raw_or_null(key), s) })
}

/// The entries of `x` along `axis` in a random order: `x.take(permutation(n), axis)`.
pub fn shuffle(x: &Array, axis: i32, key: Option<&Array>) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_random_permutation(res, x.raw, axis, Array::raw_or_null(key), s) })
}

/// Values from the standard normal distribution cut to the range from `lower` to `upper`, of a
/// floating-point element type: no value falls outside, and inside the density keeps its shape.
pub fn truncated_normal(shape: &[i32], dtype: Dtype, lower: f32, upper: f32, key: Option<&Array>) -> Result<Array> {
    let lower = Array::scalar(lower)?;
    let upper = Array::scalar(upper)?;
    Array::build(|res, s| unsafe {
        sys::mlx_random_truncated_normal(
            res,
            lower.raw,
            upper.raw,
            shape.as_ptr(),
            shape.len(),
            dtype.raw(),
            Array::raw_or_null(key),
            s,
        )
    })
}
