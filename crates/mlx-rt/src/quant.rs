//! Quantized weights: a matrix stored as a few bits per element, and multiplying by it without
//! unpacking it first.
use std::ffi::CStr;

use mlx_rt_sys as sys;

use crate::array::{Array, Stream};
use crate::dtype::Dtype;
use crate::error::{check, Error, Result};
use crate::shape::ArrayList;

/// How a matrix is packed. The same scheme has to be given when packing, unpacking and
/// multiplying.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantization {
    /// Each run of `group_size` elements along the last axis is stored as integers of `bits` bits
    /// with a scale and a bias for the run. What MLX's quantized checkpoints use, most often with
    /// a group size of 64 and 4 or 8 bits.
    Affine { group_size: i32, bits: i32 },
    /// The 4-bit microscaling float format: groups of 32 with a power-of-two scale, no biases.
    Mxfp4,
    /// The 8-bit microscaling float format: groups of 32, no biases.
    Mxfp8,
    /// NVIDIA's 4-bit float format: groups of 16, no biases.
    Nvfp4,
}

impl Quantization {
    /// How many elements along the last axis share a scale.
    pub fn group_size(self) -> i32 {
        match self {
            Quantization::Affine { group_size, .. } => group_size,
            Quantization::Mxfp4 | Quantization::Mxfp8 => 32,
            Quantization::Nvfp4 => 16,
        }
    }

    /// How many bits an element is stored in.
    pub fn bits(self) -> i32 {
        match self {
            Quantization::Affine { bits, .. } => bits,
            Quantization::Mxfp4 | Quantization::Nvfp4 => 4,
            Quantization::Mxfp8 => 8,
        }
    }

    /// The group size, bits and mode name as mlx-c takes them.
    fn raw(self) -> (sys::mlx_optional_int, sys::mlx_optional_int, &'static CStr) {
        let given = |value| sys::mlx_optional_int { value, has_value: true };
        let mode = match self {
            Quantization::Affine { .. } => c"affine",
            Quantization::Mxfp4 => c"mxfp4",
            Quantization::Mxfp8 => c"mxfp8",
            Quantization::Nvfp4 => c"nvfp4",
        };
        (given(self.group_size()), given(self.bits()), mode)
    }

    /// Why arrays of these element types and shapes cannot be a layer packed this way, or `None`
    /// when they can: `weight` and `scales` as a checkpoint stores them, and whether it stores
    /// `biases` beside them. These are the checks a quantized layer is loaded with
    /// ([`Linear::load`](crate::Linear::load)), on what a file's header says instead of on the
    /// arrays: packed elements are uint32; the affine scheme keeps its scales as floats and has
    /// biases, the float formats keep a byte for each scale and have none; and the two arrays
    /// give rows of the same length under the scheme's group size and bits.
    pub fn stored_fault(self, weight: (Dtype, &[u64]), scales: (Dtype, &[u64]), biases: bool) -> Option<String> {
        let signed = |shape: &[u64]| shape.iter().map(|&n| n as i64).collect::<Vec<_>>();
        self.fault((Some(weight.0), &signed(weight.1)), (Some(scales.0), &signed(scales.1)), biases)
    }

    /// [`Quantization::stored_fault`] for arrays, whose element type MLX may not know.
    pub(crate) fn fault(
        self,
        weight: (Option<Dtype>, &[i64]),
        scales: (Option<Dtype>, &[i64]),
        biases: bool,
    ) -> Option<String> {
        if weight.0 != Some(Dtype::Uint32) {
            return Some(format!("its weight has elements of {:?}, not packed uint32", weight.0));
        }
        let affine = matches!(self, Quantization::Affine { .. });
        // only the affine scheme keeps its scales as floats; the float formats keep one byte each
        let bytes = scales.0 == Some(Dtype::Uint8);
        if affine == bytes {
            return Some(format!("its scales have elements of {:?}", scales.0));
        }
        if affine != biases {
            return Some(String::from(if affine { "it has no biases" } else { "it has biases" }));
        }
        // Both arrays say how many elements a row has. A config entry that is missing or wrong
        // for this layer shows here, unless it is wrong by the same factor in both numbers.
        let last = |shape: &[i64]| shape.last().copied().unwrap_or(0);
        if last(weight.1) * 32 != last(scales.1) * self.group_size() as i64 * self.bits() as i64 {
            return Some(format!(
                "a weight of shape {:?} and scales of shape {:?} do not have rows of the same length under it; \
                 does config.json give this layer's group size and bits?",
                weight.1, scales.1
            ));
        }
        None
    }
}

/// Packs a floating-point matrix whose last axis is a multiple of the group size.
///
/// Returns the packed elements (uint32, the last axis shorter by a factor of `32 / bits`), the
/// scales, and for [`Quantization::Affine`] the biases; the other schemes have none.
pub fn quantize(w: &Array, scheme: Quantization) -> Result<(Array, Array, Option<Array>)> {
    let (group_size, bits, mode) = scheme.raw();
    let mut out = ArrayList::empty();
    let stream = Stream::current();
    check(unsafe {
        sys::mlx_quantize(&mut out.raw, w.raw, group_size, bits, mode.as_ptr(), Array::raw_or_null(None), stream.raw)
    })?;
    let mut parts = out.arrays()?.into_iter();
    match (parts.next(), parts.next(), parts.next()) {
        (Some(packed), Some(scales), biases) => Ok((packed, scales, biases)),
        _ => Err(Error::new("MLX returned fewer than two arrays from quantize")),
    }
}

/// Unpacks what [`quantize`] returned into the matrix it stands for, which is close to the one
/// that was packed but not equal to it. The result has the element type of the scales and biases
/// for [`Quantization::Affine`] and is bfloat16 for the other schemes.
pub fn dequantize(w: &Array, scales: &Array, biases: Option<&Array>, scheme: Quantization) -> Result<Array> {
    let (group_size, bits, mode) = scheme.raw();
    // no element type asked for: MLX picks the one described above
    let same_type = sys::mlx_optional_dtype { value: sys::mlx_dtype::MLX_FLOAT32, has_value: false };
    Array::build(|res, s| unsafe {
        sys::mlx_dequantize(
            res,
            w.raw,
            scales.raw,
            Array::raw_or_null(biases),
            group_size,
            bits,
            mode.as_ptr(),
            Array::raw_or_null(None),
            same_type,
            s,
        )
    })
}

/// `x` times the matrix that `w`, `scales` and `biases` stand for, without unpacking it.
///
/// With `transpose` the product is `x @ W^T`, the form a linear layer uses, where `W` has one row
/// per output feature; without it, `x @ W`.
pub fn quantized_matmul(
    x: &Array,
    w: &Array,
    scales: &Array,
    biases: Option<&Array>,
    transpose: bool,
    scheme: Quantization,
) -> Result<Array> {
    let (group_size, bits, mode) = scheme.raw();
    Array::build(|res, s| unsafe {
        sys::mlx_quantized_matmul(
            res,
            x.raw,
            w.raw,
            scales.raw,
            Array::raw_or_null(biases),
            transpose,
            group_size,
            bits,
            mode.as_ptr(),
            s,
        )
    })
}

/// [`gather_mm`](crate::gather_mm) with packed matrices: `x[lhs_indices] @ W[rhs_indices]` (with
/// `transpose`, `W^T`), where `w`, `scales` and `biases` hold a stack of matrices packed as
/// `scheme` says, as [`quantize`] packs an array of shape `[experts, out, in]`.
///
/// `x` is `[..., M, K]`; the batch axes of `x` and of `w` (all but the last two) are what the
/// indices pick from, and `None` stands for the batch positions in order. With `sorted_indices`,
/// `rhs_indices` is in ascending order and MLX reads each matrix once for all its rows.
#[allow(clippy::too_many_arguments)]
pub fn gather_qmm(
    x: &Array,
    w: &Array,
    scales: &Array,
    biases: Option<&Array>,
    lhs_indices: Option<&Array>,
    rhs_indices: Option<&Array>,
    transpose: bool,
    scheme: Quantization,
    sorted_indices: bool,
) -> Result<Array> {
    gather_qmm_scaled(x, w, scales, biases, None, lhs_indices, rhs_indices, transpose, scheme, sorted_indices)
}

/// [`gather_qmm`] for matrices that were each packed with a scale of their own for the whole
/// matrix, beside the scales of their groups: `global_scale` has one float32 element per matrix,
/// its shape the batch axes of `w`. Only [`Quantization::Nvfp4`] has such a scale, MLX computes
/// with it on the GPU only, and at least one of the two index arrays has to be given. `None` is
/// [`gather_qmm`].
#[allow(clippy::too_many_arguments)]
pub fn gather_qmm_scaled(
    x: &Array,
    w: &Array,
    scales: &Array,
    biases: Option<&Array>,
    global_scale: Option<&Array>,
    lhs_indices: Option<&Array>,
    rhs_indices: Option<&Array>,
    transpose: bool,
    scheme: Quantization,
    sorted_indices: bool,
) -> Result<Array> {
    let (group_size, bits, mode) = scheme.raw();
    Array::build(|res, s| unsafe {
        sys::mlx_gather_qmm(
            res,
            x.raw,
            w.raw,
            scales.raw,
            Array::raw_or_null(biases),
            Array::raw_or_null(lhs_indices),
            Array::raw_or_null(rhs_indices),
            transpose,
            group_size,
            bits,
            mode.as_ptr(),
            Array::raw_or_null(global_scale),
            sorted_indices,
            s,
        )
    })
}

/// `x @ W^T` with both sides quantized: `x` is packed on the fly, as `scheme` says, and multiplied
/// by a packed matrix, which is what a model with quantized activations computes.
///
/// `w` is either already packed (uint32, as [`quantize`] returns it, with its `scales`) or a
/// floating-point matrix `[out, in]` given with `scales` `None`, which is then packed on the fly
/// too. `x` is `[..., in]` in float32, float16 or bfloat16, and the result `[..., out]` has its
/// element type. The schemes are the float formats; [`Quantization::Affine`] is an error, since
/// its biases have no place here.
///
/// `global_scales` are the per-tensor scales of `x` and of `w` (float32 scalars) that
/// [`Quantization::Nvfp4`] can be used with, both or neither; a packed `w` has to have been packed
/// with the same one.
///
/// On the CPU (inside [`crate::on_cpu`]) MLX multiplies by a packed matrix only: a floating-point
/// `w` is an error when the result is evaluated.
pub fn qqmm(
    x: &Array,
    w: &Array,
    scales: Option<&Array>,
    scheme: Quantization,
    global_scales: Option<(&Array, &Array)>,
) -> Result<Array> {
    let (group_size, bits, mode) = scheme.raw();
    let (global_x, global_w) = (global_scales.map(|g| g.0), global_scales.map(|g| g.1));
    Array::build(|res, s| unsafe {
        sys::mlx_qqmm(
            res,
            x.raw,
            w.raw,
            Array::raw_or_null(scales),
            group_size,
            bits,
            mode.as_ptr(),
            Array::raw_or_null(global_x),
            Array::raw_or_null(global_w),
            s,
        )
    })
}

/// [`qqmm`] over matrices picked by index, as [`gather_qmm`] is to [`quantized_matmul`]:
/// `x[lhs_indices] @ W[rhs_indices]^T` with both sides quantized.
///
/// `x` is `[..., M, K]` and `w` a stack of matrices `[..., N, K]`, packed (with `scales`) or
/// floating-point (`scales` `None`); the result has the shape of the indices followed by
/// `[M, N]`. `None` for an index array stands for the batch positions in order. MLX computes this
/// on the GPU only: inside [`crate::on_cpu`] it is an error when the result is evaluated.
#[allow(clippy::too_many_arguments)]
pub fn gather_qqmm(
    x: &Array,
    w: &Array,
    scales: Option<&Array>,
    lhs_indices: Option<&Array>,
    rhs_indices: Option<&Array>,
    scheme: Quantization,
    global_scales: Option<(&Array, &Array)>,
    sorted_indices: bool,
) -> Result<Array> {
    let (group_size, bits, mode) = scheme.raw();
    let (global_x, global_w) = (global_scales.map(|g| g.0), global_scales.map(|g| g.1));
    Array::build(|res, s| unsafe {
        sys::mlx_gather_qqmm(
            res,
            x.raw,
            w.raw,
            Array::raw_or_null(scales),
            Array::raw_or_null(lhs_indices),
            Array::raw_or_null(rhs_indices),
            group_size,
            bits,
            mode.as_ptr(),
            Array::raw_or_null(global_x),
            Array::raw_or_null(global_w),
            sorted_indices,
            s,
        )
    })
}
