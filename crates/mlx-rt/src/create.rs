//! Arrays made from a rule rather than from data: identity and triangle matrices, evenly spaced
//! values, coordinate grids, and arrays filled like another.
use std::ffi::CStr;

use mlx_rt_sys as sys;

use crate::array::{Array, Stream};
use crate::dtype::Dtype;
use crate::error::{check, Error, Result};
use crate::shape::ArrayList;

impl Array {
    /// A matrix of `n` rows and `m` columns with ones on diagonal `k` and zeros elsewhere; `k` is
    /// 0 for the main diagonal, positive above it.
    pub fn eye(n: i32, m: i32, k: i32, dtype: Dtype) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_eye(res, n, m, k, dtype.raw(), s) })
    }

    /// The square identity matrix of size `n`.
    pub fn identity(n: i32, dtype: Dtype) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_identity(res, n, dtype.raw(), s) })
    }

    /// `num` values spaced evenly from `start` to `stop`: with `endpoint` (Python's default) the
    /// last value is `stop`; without it the spacing is `(stop - start) / num` and `stop` would be
    /// the next value. The values are computed in float32 (float64 when that is the type asked
    /// for) and then converted to `dtype`.
    pub fn linspace(start: f64, stop: f64, num: i32, endpoint: bool, dtype: Dtype) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_linspace_endpoint(res, start, stop, num, endpoint, dtype.raw(), s) })
    }

    /// A matrix of `n` rows and `m` columns with ones on and below diagonal `k` and zeros above
    /// it.
    pub fn tri(n: i32, m: i32, k: i32, dtype: Dtype) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_tri(res, n, m, k, dtype.raw(), s) })
    }

    /// Zeros in the shape and element type of this array.
    pub fn zeros_like(&self) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_zeros_like(res, self.raw, s) })
    }

    /// Ones in the shape and element type of this array.
    pub fn ones_like(&self) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_ones_like(res, self.raw, s) })
    }

    /// `value` in the shape and element type of this array; `value` is a scalar or broadcasts to
    /// the shape, and is converted.
    pub fn full_like(&self, value: &Array) -> Result<Array> {
        let Some(dtype) = self.dtype() else {
            return Err(Error::new("full_like of an array of an element type that is not listed"));
        };
        Array::build(|res, s| unsafe { sys::mlx_full_like(res, self.raw, value.raw, dtype.raw(), s) })
    }
}

/// Which of the first two axes of [`meshgrid`]'s results follows the first input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Indexing {
    /// Cartesian: the first input runs along the second axis (the columns, x) and the second
    /// input along the first (the rows, y). NumPy's and Python MLX's default.
    Xy,
    /// Matrix: input `i` runs along axis `i`.
    Ij,
}

impl Indexing {
    fn name(self) -> &'static CStr {
        match self {
            Indexing::Xy => c"xy",
            Indexing::Ij => c"ij",
        }
    }
}

/// Coordinate grids from one-dimensional arrays: one array per input, each of as many dimensions
/// as there are inputs, in which input `i` varies along its own axis and is repeated along the
/// others. With `sparse` the repetition is left out: each result has length one along the axes
/// that are not its own, and broadcasts to the grid.
pub fn meshgrid(arrays: &[&Array], sparse: bool, indexing: Indexing) -> Result<Vec<Array>> {
    let list = ArrayList::of(arrays);
    let mut out = ArrayList::empty();
    let stream = Stream::default_gpu();
    check(unsafe { sys::mlx_meshgrid(&mut out.raw, list.raw, sparse, indexing.name().as_ptr(), stream.raw) })?;
    out.arrays()
}
