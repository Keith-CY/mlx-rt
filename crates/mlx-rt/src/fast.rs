//! MLX's fused implementations of the pieces of a transformer layer. Each computes what a handful
//! of plain operations would, in one kernel. And kernels of one's own: [`MetalKernel`] runs a
//! kernel body written in Metal Shading Language on arrays, as one more operation.
use mlx_rt_sys as sys;

pub use crate::kernel::{KernelSource, Launch, MetalKernel, TemplateArg};

use crate::array::{Array, Stream};
use crate::error::{check, Error, Result};
use crate::shape::ArrayList;

/// Which positions attention may look at.
#[derive(Debug, Clone, Copy)]
pub enum Mask<'a> {
    /// Every query sees every key.
    None,
    /// Query `i` sees the keys up to and including its own position. With more keys than queries,
    /// the queries are taken to be the last positions.
    Causal,
    /// A bool array, true where a query may look, or a float array added to the scores before the
    /// softmax. It broadcasts against the scores, whose shape is `[..., heads, queries, keys]`.
    Array(&'a Array),
}

/// `softmax(scale * queries @ keys^T + mask) @ values` over the last two axes.
///
/// The three inputs have shape `[batch, heads, length, dims]`; queries and keys may differ in
/// length, and keys and values may have fewer heads than the queries as long as the number divides
/// (grouped-query attention). `scale` is usually `1 / sqrt(dims)`.
pub fn scaled_dot_product_attention(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: Mask<'_>,
) -> Result<Array> {
    let (mode, mask) = match mask {
        Mask::None => (c"", None),
        Mask::Causal => (c"causal", None),
        Mask::Array(mask) => (c"array", Some(mask)),
    };
    Array::build(|res, s| unsafe {
        sys::mlx_fast_scaled_dot_product_attention(
            res,
            queries.raw,
            keys.raw,
            values.raw,
            scale,
            mode.as_ptr(),
            Array::raw_or_null(mask),
            Array::raw_or_null(None), // no attention sinks
            false,                    // MLX picks the fused kernel when it applies
            s,
        )
    })
}

/// Root-mean-square normalization over the last axis: `x / sqrt(mean(x^2) + eps)`, times `weight`
/// when one is given. `weight` has one dimension, as long as the last axis of `x`.
pub fn rms_norm(x: &Array, weight: Option<&Array>, eps: f32) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_fast_rms_norm(res, x.raw, Array::raw_or_null(weight), eps, s) })
}

/// Layer normalization over the last axis: `(x - mean) / sqrt(variance + eps)`, then times `weight`
/// and plus `bias` for those that are given.
pub fn layer_norm(x: &Array, weight: Option<&Array>, bias: Option<&Array>, eps: f32) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_fast_layer_norm(res, x.raw, Array::raw_or_null(weight), Array::raw_or_null(bias), eps, s)
    })
}

/// Rotary position encoding of `x`, whose shape is `[..., length, dims]` with at least three
/// dimensions.
///
/// Pair `i` of the `dims` features at position `p` is turned by the angle
/// `(p + offset) * scale * base^(-2i / dims)`. `offset` is the position of the first element along
/// the length axis: the number of tokens already in the cache. With `traditional` the pairs are
/// neighbouring features, as in the original paper; without it feature `i` is paired with feature
/// `i + dims / 2`, which is faster and what most checkpoints trained with MLX expect.
pub fn rope(x: &Array, dims: i32, traditional: bool, base: f32, scale: f32, offset: i32) -> Result<Array> {
    let base = sys::mlx_optional_float { value: base, has_value: true };
    Array::build(|res, s| unsafe {
        sys::mlx_fast_rope(res, x.raw, dims, traditional, base, scale, offset, Array::raw_or_null(None), s)
    })
}

/// The gated delta rule over a run of positions: the recurrence of a gated delta network's linear
/// attention, as one kernel instead of a round of operations per position.
///
/// Every value head keeps a memory, a matrix of shape `[value_dim, key_dim]`. At each position
/// `t`, in order:
///
/// ```text
/// memory = memory * gates[t]
/// memory = memory + outer((values[t] - memory @ keys[t]) * beta[t], keys[t])
/// output[t] = memory @ queries[t]
/// ```
///
/// `queries` and `keys` have shape `[batch, length, key_heads, key_dim]` and `values`
/// `[batch, length, value_heads, value_dim]`; the number of value heads is a multiple of the
/// number of key heads, and each key head serves a run of value heads. `gates` is
/// `[batch, length, value_heads]`, or with one more axis of `key_dim` for a gate per key feature;
/// `beta` is `[batch, length, value_heads]`. `state` is the memory to start from,
/// `[batch, value_heads, value_dim, key_dim]`, zeros when `None`. `mask` is a bool array
/// `[batch, length]`: a position where it is false leaves the memory alone and gives zeros.
///
/// Returns the outputs, `[batch, length, value_heads, value_dim]` in the element type of the
/// queries and keys, and the memory after the last position, which is float32 whatever the inputs
/// are. Nothing is scaled or normalized here: a model normalizes its queries and keys first.
pub fn gated_delta_update(
    queries: &Array,
    keys: &Array,
    values: &Array,
    gates: &Array,
    beta: &Array,
    state: Option<&Array>,
    mask: Option<&Array>,
) -> Result<(Array, Array)> {
    // MLX reads the shapes as described and checks none of them; a wrong one would have the kernel
    // read past the end of an input
    let (q, v) = (queries.shape(), values.shape());
    if q.len() != 4 || v.len() != 4 {
        return Err(Error::new(format!("gated_delta_update: queries {q:?} and values {v:?} need four dimensions")));
    }
    let (batch, length, key_heads, key_dim) = (q[0], q[1], q[2], q[3]);
    let (value_heads, value_dim) = (v[2], v[3]);
    let expect = |what: &str, array: &Array, shapes: &[&[i32]]| match shapes.contains(&array.shape().as_slice()) {
        true => Ok(()),
        false => Err(Error::new(format!(
            "gated_delta_update: {what} have shape {:?}, expected {shapes:?} for queries {q:?} and values {v:?}",
            array.shape()
        ))),
    };
    if key_heads == 0 || value_heads % key_heads != 0 {
        return Err(Error::new(format!(
            "gated_delta_update: {value_heads} value heads are not a multiple of {key_heads} key heads"
        )));
    }
    expect("the keys", keys, &[q.as_slice()])?;
    expect("the values", values, &[&[batch, length, value_heads, value_dim]])?;
    expect("the gates", gates, &[&[batch, length, value_heads], &[batch, length, value_heads, key_dim]])?;
    expect("beta", beta, &[&[batch, length, value_heads]])?;
    if let Some(state) = state {
        expect("the state", state, &[&[batch, value_heads, value_dim, key_dim]])?;
    }
    if let Some(mask) = mask {
        expect("the mask", mask, &[&[batch, length]])?;
    }

    let mut out = ArrayList::empty();
    let stream = Stream::default_gpu();
    check(unsafe {
        sys::mlx_fast_gated_delta_update(
            &mut out.raw,
            queries.raw,
            keys.raw,
            values.raw,
            gates.raw,
            beta.raw,
            Array::raw_or_null(state),
            Array::raw_or_null(mask),
            stream.raw,
        )
    })?;
    let mut parts = out.arrays()?.into_iter();
    match (parts.next(), parts.next()) {
        (Some(output), Some(state)) => Ok((output, state)),
        _ => Err(Error::new("MLX returned fewer than two arrays from gated_delta_update")),
    }
}
