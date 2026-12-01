//! Quantized weights: a matrix stored as a few bits per element, and multiplying by it without
//! unpacking it first.
use std::ffi::CStr;

use mlx_rt_sys as sys;

use crate::array::{Array, Stream};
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
    /// The group size, bits and mode name as mlx-c takes them.
    fn raw(self) -> (sys::mlx_optional_int, sys::mlx_optional_int, &'static CStr) {
        let given = |value| sys::mlx_optional_int { value, has_value: true };
        match self {
            Quantization::Affine { group_size, bits } => (given(group_size), given(bits), c"affine"),
            Quantization::Mxfp4 => (given(32), given(4), c"mxfp4"),
            Quantization::Mxfp8 => (given(32), given(8), c"mxfp8"),
            Quantization::Nvfp4 => (given(16), given(4), c"nvfp4"),
        }
    }
}

/// Packs a floating-point matrix whose last axis is a multiple of the group size.
///
/// Returns the packed elements (uint32, the last axis shorter by a factor of `32 / bits`), the
/// scales, and for [`Quantization::Affine`] the biases; the other schemes have none.
pub fn quantize(w: &Array, scheme: Quantization) -> Result<(Array, Array, Option<Array>)> {
    let (group_size, bits, mode) = scheme.raw();
    let mut out = ArrayList::empty();
    let stream = Stream::default_gpu();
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
