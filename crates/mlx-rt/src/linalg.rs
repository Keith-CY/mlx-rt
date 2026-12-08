//! Linear algebra on matrices: inverses, solving, decompositions, determinants. This is
//! `mx.linalg` of the Python API.
//!
//! A matrix is the last two axes of an array; the axes before them are a batch, and every
//! function works on each matrix of it. The inputs are float32 (or float64; the eigenvalue
//! functions and [`svd`] take complex64 too).
//!
//! MLX computes these on the CPU only, with LAPACK from the Accelerate framework, and so do the
//! functions here: they build on the calling thread's CPU stream whatever the thread is doing
//! otherwise, without [`on_cpu`](crate::on_cpu) around them. (Python MLX asks for
//! `stream=mx.cpu` on each call instead and fails without it.) What they take and give are
//! ordinary arrays: an input computed on the GPU is waited for, and a result is used on the GPU
//! like any other. The results are lazy like those of every operation; a matrix LAPACK cannot
//! decompose (a singular one given to [`inv`]) is an error when the result is evaluated.
//!
//! [`cross`], and [`matrix_norm`] for the norms that need no singular values, are ordinary
//! operations on the GPU.
//!
//! Without MLX's CPU backend (the `cpu` cargo feature, on by default) every function that needs
//! the CPU returns an error that says so.
//!
//! ```
//! use mlx_rt::{linalg, Array};
//!
//! # if mlx_rt::cpu::available() {
//! // 2 x + y = 3, x + 3 y = 5
//! let a = Array::from_f32(&[2.0, 1.0, 1.0, 3.0], &[2, 2]).unwrap();
//! let b = Array::from_f32(&[3.0, 5.0], &[2]).unwrap();
//! let x = linalg::solve(&a, &b).unwrap().to_vec_f32().unwrap();
//! assert!((x[0] - 0.8).abs() < 1e-6 && (x[1] - 1.4).abs() < 1e-6);
//! # }
//! ```
use std::ffi::CStr;

use mlx_rt_sys as sys;

use crate::array::{Array, Stream};
use crate::cpu::require;
use crate::error::{check, Error, Result};
use crate::shape::ArrayList;

/// Which triangle of a matrix a function reads or gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Triangle {
    /// The diagonal and what is below it (the default of NumPy and of Python MLX)
    #[default]
    Lower,
    /// The diagonal and what is above it
    Upper,
}

impl Triangle {
    fn upper(self) -> bool {
        self == Triangle::Upper
    }

    fn name(self) -> &'static CStr {
        match self {
            Triangle::Lower => c"L",
            Triangle::Upper => c"U",
        }
    }
}

/// One mlx-c operation with one result, on the calling thread's CPU stream.
fn one(what: &str, op: impl FnOnce(*mut sys::mlx_array, sys::mlx_stream) -> i32) -> Result<Array> {
    require(what)?;
    Array::build_on(Stream::default_cpu(), op)
}

/// One mlx-c operation with two results, on the calling thread's CPU stream.
fn two(
    what: &str,
    op: impl FnOnce(*mut sys::mlx_array, *mut sys::mlx_array, sys::mlx_stream) -> i32,
) -> Result<(Array, Array)> {
    require(what)?;
    let (mut first, mut second) = (Array::empty(), Array::empty());
    let stream = Stream::default_cpu();
    check(op(&mut first.raw, &mut second.raw, stream.raw))?;
    Ok((first, second))
}

/// One mlx-c operation with a list of results, on the calling thread's CPU stream.
fn several(
    what: &str,
    count: usize,
    op: impl FnOnce(*mut sys::mlx_vector_array, sys::mlx_stream) -> i32,
) -> Result<Vec<Array>> {
    require(what)?;
    let mut out = ArrayList::empty();
    let stream = Stream::default_cpu();
    check(op(&mut out.raw, stream.raw))?;
    let arrays = out.arrays()?;
    if arrays.len() != count {
        return Err(Error::new(format!("MLX returned {} arrays from {what}, not {count}", arrays.len())));
    }
    Ok(arrays)
}

/// The inverse of a square matrix. A singular matrix is an error when the result is evaluated.
pub fn inv(a: &Array) -> Result<Array> {
    one("linalg::inv", |res, s| unsafe { sys::mlx_linalg_inv(res, a.raw, s) })
}

/// The inverse of a triangular matrix, lower or upper as `triangle` says.
pub fn tri_inv(a: &Array, triangle: Triangle) -> Result<Array> {
    one("linalg::tri_inv", |res, s| unsafe { sys::mlx_linalg_tri_inv(res, a.raw, triangle.upper(), s) })
}

/// The Moore-Penrose pseudo-inverse of a matrix of any shape, from its singular values.
pub fn pinv(a: &Array) -> Result<Array> {
    one("linalg::pinv", |res, s| unsafe { sys::mlx_linalg_pinv(res, a.raw, s) })
}

/// The `x` of `a x = b` for a square `a`: `b` is a vector of as many values as `a` has rows, or
/// a matrix whose columns are solved for one by one. By an LU decomposition, as NumPy does.
pub fn solve(a: &Array, b: &Array) -> Result<Array> {
    one("linalg::solve", |res, s| unsafe { sys::mlx_linalg_solve(res, a.raw, b.raw, s) })
}

/// [`solve`] for a triangular `a`, lower or upper as `triangle` says.
pub fn solve_triangular(a: &Array, b: &Array, triangle: Triangle) -> Result<Array> {
    one("linalg::solve_triangular", |res, s| unsafe {
        sys::mlx_linalg_solve_triangular(res, a.raw, b.raw, triangle.upper(), s)
    })
}

/// The Cholesky factor of a symmetric positive definite matrix: the lower triangular `L` with
/// `L Lᵀ = a`, or the upper triangular `U` with `Uᵀ U = a`.
/// MLX does not check that the matrix is positive definite: for one that is not, the result is
/// not a factor of it.
pub fn cholesky(a: &Array, triangle: Triangle) -> Result<Array> {
    one("linalg::cholesky", |res, s| unsafe { sys::mlx_linalg_cholesky(res, a.raw, triangle.upper(), s) })
}

/// The inverse of a symmetric positive definite matrix from its Cholesky factor `factor`, as
/// [`cholesky`] gives it for the same `triangle`.
pub fn cholesky_inv(factor: &Array, triangle: Triangle) -> Result<Array> {
    one("linalg::cholesky_inv", |res, s| unsafe { sys::mlx_linalg_cholesky_inv(res, factor.raw, triangle.upper(), s) })
}

/// The QR decomposition `(Q, R)` of a matrix with `m` rows and `n` columns: `Q` with orthonormal
/// columns and `R` upper triangular, `Q R = a`, in the reduced form (`Q` is `m` by `min(m, n)`).
pub fn qr(a: &Array) -> Result<(Array, Array)> {
    two("linalg::qr", |q, r, s| unsafe { sys::mlx_linalg_qr(q, r, a.raw, s) })
}

/// The singular value decomposition `(U, S, Vᵀ)` of a matrix with `m` rows and `n` columns:
/// `U` is `m` by `m`, `Vᵀ` is `n` by `n`, and `S` has the `min(m, n)` singular values from the
/// largest down, so that `a = U[.., ..k] * S @ Vᵀ[..k, ..]` with `k = min(m, n)`.
pub fn svd(a: &Array) -> Result<(Array, Array, Array)> {
    let mut parts = several("linalg::svd", 3, |res, s| unsafe { sys::mlx_linalg_svd(res, a.raw, true, s) })?;
    let (vt, s, u) = (parts.remove(2), parts.remove(1), parts.remove(0));
    Ok((u, s, vt))
}

/// The singular values alone, from the largest down: [`svd`] without its matrices.
pub fn singular_values(a: &Array) -> Result<Array> {
    let mut parts =
        several("linalg::singular_values", 1, |res, s| unsafe { sys::mlx_linalg_svd(res, a.raw, false, s) })?;
    Ok(parts.remove(0))
}

/// The eigenvalues, in ascending order, and eigenvectors of a symmetric (or complex Hermitian)
/// matrix: `(w, v)` with `a v[.., i] = w[i] v[.., i]`. Only `triangle` of the matrix is read.
pub fn eigh(a: &Array, triangle: Triangle) -> Result<(Array, Array)> {
    two("linalg::eigh", |w, v, s| unsafe { sys::mlx_linalg_eigh(w, v, a.raw, triangle.name().as_ptr(), s) })
}

/// The eigenvalues of a symmetric (or complex Hermitian) matrix, in ascending order.
pub fn eigvalsh(a: &Array, triangle: Triangle) -> Result<Array> {
    one("linalg::eigvalsh", |res, s| unsafe { sys::mlx_linalg_eigvalsh(res, a.raw, triangle.name().as_ptr(), s) })
}

/// The eigenvalues and right eigenvectors of a square matrix, both complex64: `(w, v)` with
/// `a v[.., i] = w[i] v[.., i]`. The eigenvalues come in no particular order.
pub fn eig(a: &Array) -> Result<(Array, Array)> {
    two("linalg::eig", |w, v, s| unsafe { sys::mlx_linalg_eig(w, v, a.raw, s) })
}

/// The eigenvalues of a square matrix, complex64, in no particular order.
pub fn eigvals(a: &Array) -> Result<Array> {
    one("linalg::eigvals", |res, s| unsafe { sys::mlx_linalg_eigvals(res, a.raw, s) })
}

/// The LU decomposition with partial pivoting, taken apart: `(P, L, U)` with `L` lower
/// triangular with ones on its diagonal, `U` upper triangular, and `P` row indices (uint32)
/// such that `a = L[P] U`: the rows of `L` taken in the order `P` gives (`l.take(&p, -2)`), as
/// Python MLX returns them. SciPy's `lu` gives a permutation matrix instead.
pub fn lu(a: &Array) -> Result<(Array, Array, Array)> {
    let mut parts = several("linalg::lu", 3, |res, s| unsafe { sys::mlx_linalg_lu(res, a.raw, s) })?;
    let (u, l, p) = (parts.remove(2), parts.remove(1), parts.remove(0));
    Ok((p, l, u))
}

/// The LU decomposition as LAPACK keeps it: `(LU, pivots)`, with `L` below the diagonal of `LU`
/// (its ones not stored) and `U` on and above it, and `pivots` (uint32) the row that row `i` was
/// exchanged with, counted from zero.
pub fn lu_factor(a: &Array) -> Result<(Array, Array)> {
    two("linalg::lu_factor", |lu, pivots, s| unsafe { sys::mlx_linalg_lu_factor(lu, pivots, a.raw, s) })
}

/// The determinant of a square matrix.
pub fn det(a: &Array) -> Result<Array> {
    one("linalg::det", |res, s| unsafe { sys::mlx_linalg_det(res, a.raw, s) })
}

/// The sign and the logarithm of the absolute value of the determinant, `(sign, logabsdet)`:
/// `det = sign * exp(logabsdet)`, for matrices whose determinant itself would overflow. A
/// singular matrix gives a sign of 0 and negative infinity.
pub fn slogdet(a: &Array) -> Result<(Array, Array)> {
    two("linalg::slogdet", |sign, log, s| unsafe { sys::mlx_linalg_slogdet(sign, log, a.raw, s) })
}

/// The cross product of the vectors along `axis` of `a` and `b`, of two or three components
/// each (a missing third component is zero). Computed where the thread computes: on the GPU,
/// unless inside [`on_cpu`](crate::on_cpu).
pub fn cross(a: &Array, b: &Array, axis: i32) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_linalg_cross(res, a.raw, b.raw, axis, s) })
}

/// The norms of a matrix, for [`matrix_norm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MatrixNorm {
    /// The square root of the sum of the squared elements (`"fro"`)
    Frobenius,
    /// The sum of the singular values (`"nuc"`); computed on the CPU
    Nuclear,
    /// 1: the largest sum of absolute values down a column; `f64::INFINITY`: the largest along a
    /// row; -1 and negative infinity: the smallest of those; 2 and -2: the largest and the
    /// smallest singular value, computed on the CPU
    Order(f64),
}

/// The norm of the matrices that the two axes `axes` of `a` span (`[-2, -1]` for the last two),
/// as `mx.linalg.norm(a, ord, axis=axes)`. The norms that need singular values
/// ([`MatrixNorm::Nuclear`], orders 2 and -2) are computed on the CPU like the decompositions;
/// the others where the thread computes.
pub fn matrix_norm(a: &Array, norm: MatrixNorm, axes: [i32; 2], keep_dims: bool) -> Result<Array> {
    let by_name = |name: &'static CStr| {
        move |res: *mut sys::mlx_array, s: sys::mlx_stream| unsafe {
            sys::mlx_linalg_norm_matrix(res, a.raw, name.as_ptr(), axes.as_ptr(), axes.len(), keep_dims, s)
        }
    };
    match norm {
        MatrixNorm::Frobenius => Array::build(by_name(c"fro")),
        MatrixNorm::Nuclear => one("the nuclear norm", by_name(c"nuc")),
        MatrixNorm::Order(ord) => {
            let op = |res: *mut sys::mlx_array, s: sys::mlx_stream| unsafe {
                sys::mlx_linalg_norm(res, a.raw, ord, axes.as_ptr(), axes.len(), keep_dims, s)
            };
            match ord.abs() == 2.0 {
                true => one("the spectral norm", op),
                false => Array::build(op),
            }
        }
    }
}
