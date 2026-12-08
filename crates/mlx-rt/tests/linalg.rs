//! Linear algebra and the CPU stream against the Python MLX of the pinned version: the `linalg`
//! group of tools/make_reference.py, computed with `mx.linalg` on the CPU. What a decomposition
//! leaves open (the signs of vectors) is compared without it, and checked by putting the matrix
//! back together.
#![cfg(feature = "cpu")]

use std::sync::mpsc::channel;

use mlx_rt::linalg::{self, MatrixNorm, Triangle};
use mlx_rt::{on_cpu, version, Array, Dtype, Priority, Step, Worker};

mod support;

use support::{Case, Reference};

/// LAPACK on float32 matrices of a few rows with elements of the order of one.
const LAPACK: f32 = 2e-4;

fn reference() -> Reference {
    Reference::load("linalg")
}

fn triangle(case: &Case<'_>) -> Triangle {
    match case.flag("upper") {
        true => Triangle::Upper,
        false => Triangle::Lower,
    }
}

/// The largest absolute difference between two arrays of one shape.
fn apart(a: &Array, b: &Array) -> f32 {
    assert_eq!(a.shape(), b.shape());
    a.sub(b).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap()
}

fn transposed(a: &Array) -> Array {
    a.swap_axes(-1, -2).unwrap()
}

fn identity(n: i32) -> Array {
    let mut values = vec![0.0f32; (n * n) as usize];
    for i in 0..n {
        values[(i * n + i) as usize] = 1.0;
    }
    Array::from_f32(&values, &[n, n]).unwrap()
}

#[test]
fn the_linalg_reference_was_made_with_the_pinned_core() {
    assert_eq!(reference().listing["mlx_version"].as_str().unwrap(), version().unwrap());
}

#[test]
fn inverses_match_python() {
    let reference = reference();
    let case = &reference.cases("inv")[0];
    let a = case.array("a");
    let inverse = linalg::inv(a).unwrap();
    case.compare("output", &inverse, LAPACK);
    let product = a.matmul(&inverse).unwrap();
    assert!(apart(&product, &identity(4).broadcast_to(&[2, 4, 4]).unwrap()) <= LAPACK);

    let cases = reference.cases("pinv");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let a = case.array("a");
        let inverse = linalg::pinv(a).unwrap();
        case.compare("output", &inverse, LAPACK);
        // a a⁺ a = a
        assert!(apart(&a.matmul(&inverse).unwrap().matmul(a).unwrap(), a) <= LAPACK);
    }

    let cases = reference.cases("tri_inv");
    assert_eq!(cases.len(), 2);
    for case in cases {
        case.compare("output", &linalg::tri_inv(case.array("a"), triangle(&case)).unwrap(), LAPACK);
    }
}

#[test]
fn solving_matches_python() {
    let reference = reference();
    let cases = reference.cases("solve");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let (a, b) = (case.array("a"), case.array("b"));
        let x = linalg::solve(a, b).unwrap();
        case.compare("output", &x, LAPACK);
        let back = match b.ndim() {
            1 => a.matmul(&x.expand_dims(-1).unwrap()).unwrap().squeeze_axes(&[-1]).unwrap(),
            _ => a.matmul(&x).unwrap(),
        };
        assert!(apart(&back, b) <= LAPACK);
    }
    let cases = reference.cases("solve_triangular");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let (a, b) = (case.array("a"), case.array("b"));
        let x = linalg::solve_triangular(a, b, triangle(&case)).unwrap();
        case.compare("output", &x, LAPACK);
        assert!(apart(&a.matmul(&x).unwrap(), b) <= LAPACK);
    }
}

#[test]
fn cholesky_matches_python() {
    let reference = reference();
    let cases = reference.cases("cholesky");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let a = case.array("a");
        let factor = linalg::cholesky(a, triangle(&case)).unwrap();
        case.compare("output", &factor, LAPACK);
        let back = match triangle(&case) {
            Triangle::Lower => factor.matmul(&transposed(&factor)).unwrap(),
            Triangle::Upper => transposed(&factor).matmul(&factor).unwrap(),
        };
        assert!(apart(&back, a) <= 1e-3, "{}", apart(&back, a));
        let inverse = linalg::cholesky_inv(&factor, triangle(&case)).unwrap();
        case.compare("inverse", &inverse, LAPACK);
        case.compare("inverse", &linalg::inv(a).unwrap(), LAPACK);
    }
}

#[test]
fn qr_matches_python() {
    let reference = reference();
    let cases = reference.cases("qr");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let a = case.array("a");
        let (q, r) = linalg::qr(a).unwrap();
        case.compare("q", &q.abs().unwrap(), LAPACK);
        case.compare("r", &r.abs().unwrap(), LAPACK);
        assert!(apart(&q.matmul(&r).unwrap(), a) <= LAPACK);
        // R is upper triangular
        assert_eq!(apart(&r.tril(-1).unwrap(), &r.sub(&r).unwrap()), 0.0);
        // the columns of Q are orthonormal, when there are no more of them than rows
        let (rows, columns) = (q.shape()[q.ndim() - 2], q.shape()[q.ndim() - 1]);
        if columns <= rows {
            let gram = transposed(&q).matmul(&q).unwrap();
            assert!(apart(&gram, &identity(columns).broadcast_to(&gram.shape()).unwrap()) <= LAPACK);
        }
    }
}

#[test]
fn svd_matches_python() {
    let reference = reference();
    let cases = reference.cases("svd");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let a = case.array("a");
        let (u, s, vt) = linalg::svd(a).unwrap();
        case.compare("u", &u.abs().unwrap(), LAPACK);
        case.compare("s", &s, LAPACK);
        case.compare("vt", &vt.abs().unwrap(), LAPACK);
        case.compare("values_only", &linalg::singular_values(a).unwrap(), LAPACK);
        // a = U[.., ..k] * S @ Vt[..k, ..]
        let k = *s.shape().last().unwrap();
        let rank = a.ndim();
        let (mut u_stop, mut vt_stop) = (u.shape(), vt.shape());
        u_stop[rank - 1] = k;
        vt_stop[rank - 2] = k;
        let (zeros, ones) = (vec![0; rank], vec![1; rank]);
        let u_k = u.slice(&zeros, &u_stop, &ones).unwrap();
        let vt_k = vt.slice(&zeros, &vt_stop, &ones).unwrap();
        let back = u_k.mul(&s.expand_dims(-2).unwrap()).unwrap().matmul(&vt_k).unwrap();
        assert!(apart(&back, a) <= LAPACK, "{}: {}", case.name, apart(&back, a));
    }
}

#[test]
fn symmetric_eigenvalues_match_python() {
    let reference = reference();
    let cases = reference.cases("eigh");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let a = case.array("a");
        let (w, v) = linalg::eigh(a, triangle(&case)).unwrap();
        case.compare("values", &w, 1e-3);
        case.compare("vectors", &v.abs().unwrap(), 1e-3);
        case.compare("values_only", &linalg::eigvalsh(a, triangle(&case)).unwrap(), 1e-3);
        // a v = v w, and ascending
        let left = a.matmul(&v).unwrap();
        let right = v.mul(&w.expand_dims(-2).unwrap()).unwrap();
        assert!(apart(&left, &right) <= 1e-3, "{}", apart(&left, &right));
        let values = w.to_vec_f32().unwrap();
        assert!(values.chunks(4).all(|w| w.windows(2).all(|pair| pair[0] <= pair[1])), "{values:?}");
    }
}

#[test]
fn eigenvalues_of_a_matrix_that_is_not_symmetric_match_python() {
    let reference = reference();
    let case = &reference.cases("eig")[0];
    let a = case.array("a");
    let (w, v) = linalg::eig(a).unwrap();
    assert_eq!((w.dtype(), v.dtype()), (Some(Dtype::Complex64), Some(Dtype::Complex64)));
    let (wr, wi) = (w.real().unwrap(), w.imag().unwrap());
    case.compare("values_real", &wr, 1e-3);
    case.compare("values_imag", &wi, 1e-3);
    let only = linalg::eigvals(a).unwrap();
    case.compare("only_real", &only.real().unwrap(), 1e-3);
    case.compare("only_imag", &only.imag().unwrap(), 1e-3);
    // a v = v w, in real arithmetic: a (vr + i vi) = (vr wr - vi wi) + i (vr wi + vi wr)
    let (vr, vi) = (v.real().unwrap(), v.imag().unwrap());
    let real = vr.mul(&wr).unwrap().sub(&vi.mul(&wi).unwrap()).unwrap();
    let imag = vr.mul(&wi).unwrap().add(&vi.mul(&wr).unwrap()).unwrap();
    assert!(apart(&a.matmul(&vr).unwrap(), &real) <= 1e-3);
    assert!(apart(&a.matmul(&vi).unwrap(), &imag) <= 1e-3);
    // the matrix was made with these: 2, -1 and 0.5 ± 1.5i
    let mut values: Vec<(f32, f32)> = wr.to_vec_f32().unwrap().into_iter().zip(wi.to_vec_f32().unwrap()).collect();
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for (got, expected) in values.iter().zip([(-1.0, 0.0), (0.5, -1.5), (0.5, 1.5), (2.0, 0.0)]) {
        assert!((got.0 - expected.0).abs() <= 1e-3 && (got.1 - expected.1).abs() <= 1e-3, "{values:?}");
    }
}

#[test]
fn lu_matches_python() {
    let reference = reference();
    let cases = reference.cases("lu");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let a = case.array("a");
        let (p, l, u) = linalg::lu(a).unwrap();
        assert_eq!(p.dtype(), Some(Dtype::Uint32));
        case.compare("p", &p, 0.0);
        case.compare("l", &l, LAPACK);
        case.compare("u", &u, LAPACK);
        let (lu, pivots) = linalg::lu_factor(a).unwrap();
        assert_eq!(pivots.dtype(), Some(Dtype::Uint32));
        case.compare("lu", &lu, LAPACK);
        case.compare("pivots", &pivots, 0.0);
        // a = L[P] U
        if a.ndim() == 2 {
            let back = l.take(&p, 0).unwrap().matmul(&u).unwrap();
            assert!(apart(&back, a) <= LAPACK, "{}: {}", case.name, apart(&back, a));
        }
    }
}

#[test]
fn determinants_match_python() {
    let reference = reference();
    let cases = reference.cases("det");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let a = case.array("a");
        let det = linalg::det(a).unwrap();
        let expected = case.array("output");
        // relative: the determinant of the larger matrix is of the order of 1e10
        let scale = expected.abs().unwrap().max(None, false).unwrap().item_f32().unwrap().max(1.0);
        let worst = apart(&det, expected) / scale;
        println!("parity | {}.output | float32 | relative 1e-3 | {worst:e}", case.name);
        assert!(worst <= 1e-3, "{}: {worst}", case.name);
        let (sign, logabs) = linalg::slogdet(a).unwrap();
        case.compare("sign", &sign, 0.0);
        case.compare("logabs", &logabs, 1e-3);
        // det = sign * exp(logabs)
        let back = sign.mul(&logabs.exp().unwrap()).unwrap();
        assert!(apart(&back, &det) / scale <= 1e-3);
    }
    // a matrix of rank one
    let singular = Array::from_f32(&[1.0, 2.0, 2.0, 4.0], &[2, 2]).unwrap();
    assert_eq!(linalg::det(&singular).unwrap().item_f32().unwrap(), 0.0);
    let (sign, logabs) = linalg::slogdet(&singular).unwrap();
    assert_eq!(sign.item_f32().unwrap(), 0.0);
    assert_eq!(logabs.item_f32().unwrap(), f32::NEG_INFINITY);
}

#[test]
fn cross_products_match_python() {
    let reference = reference();
    let cases = reference.cases("cross");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let (a, b) = (case.array("a"), case.array("b"));
        // on the GPU, and on the CPU as the reference
        let out = linalg::cross(a, b, case.int("axis")).unwrap();
        case.compare("output", &out, 1e-5);
        case.compare("output", &on_cpu(|| linalg::cross(a, b, case.int("axis"))).unwrap(), 1e-6);
    }
    let x = Array::from_f32(&[1.0, 0.0, 0.0], &[3]).unwrap();
    let y = Array::from_f32(&[0.0, 1.0, 0.0], &[3]).unwrap();
    assert_eq!(linalg::cross(&x, &y, -1).unwrap().to_vec_f32().unwrap(), vec![0.0, 0.0, 1.0]);
    let four = Array::zeros(&[4], Dtype::Float32).unwrap();
    assert!(linalg::cross(&four, &four, -1).is_err());
    assert!(linalg::cross(&x, &y, 1).is_err());
}

#[test]
fn matrix_norms_match_python() {
    let reference = reference();
    let cases = reference.cases("matrix_norm");
    assert_eq!(cases.len(), 17);
    for case in cases {
        let a = case.array("a");
        let norm = match case.params["ord"].as_str().unwrap() {
            "fro" => MatrixNorm::Frobenius,
            "nuc" => MatrixNorm::Nuclear,
            "inf" => MatrixNorm::Order(f64::INFINITY),
            "-inf" => MatrixNorm::Order(f64::NEG_INFINITY),
            number => MatrixNorm::Order(number.parse().unwrap()),
        };
        let axes: Vec<i32> =
            case.params["axes"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
        let out = linalg::matrix_norm(a, norm, [axes[0], axes[1]], case.flag("keep_dims")).unwrap();
        case.compare("output", &out, 1e-4);
    }
    let a = Array::zeros(&[3, 3], Dtype::Float32).unwrap();
    assert!(linalg::matrix_norm(&a, MatrixNorm::Order(3.0), [-2, -1], false).is_err());
    assert!(linalg::matrix_norm(&a, MatrixNorm::Frobenius, [0, 2], false).is_err());
}

#[test]
fn float64_matrices_are_decomposed_in_double_precision() {
    let reference = reference();
    let case = &reference.cases("float64")[0];
    // float64 values are in the listing: a safetensors file is written through the GPU
    let doubles = |name: &str| -> Vec<f64> {
        case.params[name].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let a = Array::from_slice(&doubles("a"), &[3, 3]).unwrap();
    let close = |got: &Array, role: &str| {
        assert_eq!(got.dtype(), Some(Dtype::Float64));
        let (got, expected) = (got.to_vec::<f64>().unwrap(), doubles(role));
        assert_eq!(got.len(), expected.len());
        let worst = got.iter().zip(&expected).map(|(g, e)| (g - e).abs()).fold(0.0, f64::max);
        println!("parity | {}.{role} | float64 | 1e-12 | {worst:e}", case.name);
        assert!(worst <= 1e-12, "{role}: {worst}");
    };
    close(&linalg::inv(&a).unwrap(), "inverse");
    close(&linalg::det(&a).unwrap(), "det");
    close(&linalg::singular_values(&a).unwrap(), "s");
}

#[test]
fn linear_algebra_checks_its_arguments() {
    let vector = Array::from_f32(&[1.0, 2.0, 3.0], &[3]).unwrap();
    let tall = Array::zeros(&[3, 2], Dtype::Float32).unwrap();
    let square = Array::from_f32(&[2.0, 1.0, 1.0, 3.0], &[2, 2]).unwrap();
    let ints = Array::from_i32(&[2, 1, 1, 3], &[2, 2]).unwrap();
    let halves = square.astype(Dtype::Float16).unwrap();
    // not a matrix
    assert!(linalg::inv(&vector).is_err());
    assert!(linalg::svd(&vector).is_err());
    assert!(linalg::qr(&vector).is_err());
    assert!(linalg::det(&vector).is_err());
    assert!(linalg::lu(&vector).is_err());
    // not square
    assert!(linalg::inv(&tall).is_err());
    assert!(linalg::tri_inv(&tall, Triangle::Lower).is_err());
    assert!(linalg::cholesky(&tall, Triangle::Lower).is_err());
    assert!(linalg::cholesky_inv(&tall, Triangle::Upper).is_err());
    assert!(linalg::eigh(&tall, Triangle::Lower).is_err());
    assert!(linalg::eigvalsh(&tall, Triangle::Lower).is_err());
    assert!(linalg::eig(&tall).is_err());
    assert!(linalg::eigvals(&tall).is_err());
    assert!(linalg::det(&tall).is_err());
    assert!(linalg::slogdet(&tall).is_err());
    assert!(linalg::solve(&tall, &vector).is_err());
    // sizes that do not go together
    assert!(linalg::solve(&square, &vector).is_err());
    assert!(linalg::solve_triangular(&square, &vector, Triangle::Upper).is_err());
    // element types LAPACK is not called for
    assert!(linalg::inv(&ints).is_err());
    assert!(linalg::inv(&halves).is_err());
    assert!(linalg::qr(&ints).is_err());
    assert!(linalg::pinv(&halves).is_err());
    assert!(linalg::lu_factor(&ints).is_err());
    assert!(linalg::singular_values(&ints).is_err());
    // the errors leave the thread usable, on both streams
    assert!((linalg::det(&square).unwrap().item_f32().unwrap() - 5.0).abs() < 1e-5);
    assert_eq!(square.add(&square).unwrap().to_vec_f32().unwrap(), vec![4.0, 2.0, 2.0, 6.0]);
}

#[test]
fn a_singular_matrix_is_an_error_when_its_inverse_is_evaluated() {
    let singular = Array::from_f32(&[1.0, 2.0, 2.0, 4.0], &[2, 2]).unwrap();
    // building the inverse is not what fails
    let inverse = linalg::inv(&singular).unwrap();
    let failed = inverse.to_vec_f32();
    assert!(!failed.unwrap_err().message().is_empty());
    // and the next decomposition on this thread works
    let fine = Array::from_f32(&[2.0, 0.0, 0.0, 4.0], &[2, 2]).unwrap();
    assert_eq!(linalg::inv(&fine).unwrap().to_vec_f32().unwrap(), vec![0.5, 0.0, 0.0, 0.25]);
}

#[test]
fn results_go_on_to_the_gpu_and_inputs_come_from_it() {
    // an input the GPU computes, a decomposition on the CPU, and its result used on the GPU
    let a = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let gram = a.matmul(&transposed(&a)).unwrap();
    let inverse = linalg::inv(&gram).unwrap();
    let product = gram.matmul(&inverse).unwrap();
    assert!(apart(&product, &identity(2)) <= 1e-3);
    // on another thread too, each with its own CPU stream
    let other = std::thread::spawn(|| {
        let a = Array::from_f32(&[4.0, 0.0, 0.0, 2.0], &[2, 2]).unwrap();
        linalg::eigvalsh(&a, Triangle::Lower).unwrap().to_vec_f32().unwrap()
    });
    assert_eq!(other.join().unwrap(), vec![2.0, 4.0]);
    // and on a worker
    let worker = Worker::spawn("linalg").unwrap();
    let det = worker.run(|| linalg::det(&Array::from_f32(&[3.0, 0.0, 0.0, 2.0], &[2, 2])?)?.item_f32()).unwrap();
    assert!((det - 6.0).abs() < 1e-5);
}

fn doubles() -> Array {
    Array::from_slice(&[1.0f64, 2.5], &[2]).unwrap()
}

/// Whether float64 values are added where the calling thread computes now: only the CPU does.
fn adds_doubles() -> bool {
    let x = doubles();
    matches!(x.add(&x).and_then(|sum| sum.to_vec::<f64>()).as_deref(), Ok([2.0, 5.0]))
}

#[test]
fn operations_inside_on_cpu_run_on_the_cpu() {
    let reference = reference();
    let case = &reference.cases("on_cpu")[0];
    let (x, y) = (case.array("x"), case.array("y"));
    let product = on_cpu(|| x.matmul(y)).unwrap();
    case.compare("output", &product, 1e-6);
    // built inside, evaluated outside: still the CPU's
    let chain = on_cpu(|| x.matmul(y)?.mul_scalar(0.5)?.tanh()?.sum(Some(0), false)).unwrap();
    case.compare("chain", &chain, 1e-6);
    // and the GPU's result of the same is near it
    case.compare("output", &x.matmul(y).unwrap(), 1e-4);

    assert!(mlx_rt::cpu::available());
    assert!(!adds_doubles());
    assert!(on_cpu(|| Ok(adds_doubles())).unwrap());
    // the scope ends with the closure, also when it fails or panics
    assert!(!adds_doubles());
    assert!(on_cpu(|| doubles().reshape(&[3])).is_err());
    assert!(!adds_doubles());
    let panicked = std::panic::catch_unwind(|| on_cpu(|| -> mlx_rt::Result<()> { panic!("inside") }));
    assert!(panicked.is_err());
    assert!(!adds_doubles());
    // scopes nest, and the inner one's end does not end the outer one
    let nested = on_cpu(|| {
        let inner = on_cpu(|| Ok(adds_doubles()))?;
        Ok((inner, adds_doubles()))
    });
    assert_eq!(nested.unwrap(), (true, true));
    // another thread is not inside
    let elsewhere = on_cpu(|| Ok(std::thread::spawn(adds_doubles).join().unwrap())).unwrap();
    assert!(!elsewhere);
    // multi-output operations follow the scope too
    let w = Array::from_f32(&[0.5; 128], &[2, 64]).unwrap();
    let (packed, scales, _) =
        on_cpu(|| mlx_rt::quantize(&w, mlx_rt::Quantization::Affine { group_size: 64, bits: 4 })).unwrap();
    assert_eq!((packed.shape(), scales.shape()), (vec![2, 8], vec![2, 1]));
}

#[test]
fn a_step_let_in_at_a_yield_point_starts_on_the_gpu() {
    let worker = Worker::spawn("cpu scope").unwrap();
    let (there, reached) = channel();
    let (go, wait_for_go) = channel();
    let background = worker.spawn_task(Priority::Background, move |cx| {
        on_cpu(|| {
            there.send(()).unwrap();
            wait_for_go.recv().unwrap();
            cx.yield_point(&[])?;
            // still inside after the step that was let in has returned
            Ok(adds_doubles())
        })
        .map(Step::Done)
    });
    reached.recv().unwrap();
    let urgent = worker.spawn_task(Priority::Interactive, |_| Ok(Step::Done(adds_doubles())));
    go.send(()).unwrap();
    assert!(!urgent.wait().unwrap());
    assert!(background.wait().unwrap());
    // and the worker's next step is outside again
    assert!(!worker.run(|| Ok(adds_doubles())).unwrap());
}
