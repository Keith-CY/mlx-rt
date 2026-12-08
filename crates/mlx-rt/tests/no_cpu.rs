//! The library without MLX's CPU backend (`default-features = false`, without `cpu`): weights read
//! from a safetensors file (MLX reads files on a CPU stream, with no kernel) are computed with on
//! the GPU, on the thread that made the test and on another one, twice each (the second read
//! uses the thread's stream made at the first). CI runs it with
//! `cargo test -p mlx-rt --no-default-features --features embed-metallib --test no_cpu`.
#![cfg(not(feature = "cpu"))]

use std::collections::HashMap;
use std::path::Path;

use mlx_rt::linalg::{self, MatrixNorm, Triangle};
use mlx_rt::{load_safetensors, on_cpu, save_safetensors, Array, Dtype};

fn read_and_square(path: &Path) -> Vec<f32> {
    let (arrays, _) = load_safetensors(path).unwrap();
    let w = &arrays["w"];
    w.matmul(w).unwrap().astype(Dtype::Float32).unwrap().to_vec_f32().unwrap()
}

#[test]
fn weights_from_a_file_run_on_the_gpu() {
    let dir = std::env::temp_dir().join(format!("mlx-rt-no-cpu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("w.safetensors");
    let w = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap().astype(Dtype::Bfloat16).unwrap();
    save_safetensors(&path, &HashMap::from([("w".to_string(), w)]), &HashMap::new()).unwrap();

    let expected = vec![7.0, 10.0, 15.0, 22.0];
    assert_eq!(read_and_square(&path), expected);
    assert_eq!(read_and_square(&path), expected);
    let other = path.clone();
    let on_another_thread = std::thread::spawn(move || [read_and_square(&other), read_and_square(&other)]);
    assert_eq!(on_another_thread.join().unwrap(), [expected.clone(), expected]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn what_needs_the_cpu_backend_says_so() {
    assert!(!mlx_rt::cpu::available());
    let a = Array::from_f32(&[2.0, 1.0, 1.0, 3.0], &[2, 2]).unwrap();
    let ran = std::cell::Cell::new(false);
    let failed = on_cpu(|| {
        ran.set(true);
        a.add(&a)
    });
    assert!(failed.unwrap_err().message().contains("`cpu` cargo feature"));
    assert!(!ran.get());
    let said = |error: mlx_rt::Error| assert!(error.message().contains("`cpu` cargo feature"), "{error}");
    said(linalg::inv(&a).unwrap_err());
    said(linalg::pinv(&a).unwrap_err());
    said(linalg::tri_inv(&a, Triangle::Lower).unwrap_err());
    said(linalg::solve(&a, &a).unwrap_err());
    said(linalg::solve_triangular(&a, &a, Triangle::Upper).unwrap_err());
    said(linalg::cholesky(&a, Triangle::Lower).unwrap_err());
    said(linalg::cholesky_inv(&a, Triangle::Lower).unwrap_err());
    said(linalg::qr(&a).unwrap_err());
    said(linalg::svd(&a).unwrap_err());
    said(linalg::singular_values(&a).unwrap_err());
    said(linalg::eigh(&a, Triangle::Lower).unwrap_err());
    said(linalg::eigvalsh(&a, Triangle::Lower).unwrap_err());
    said(linalg::eig(&a).unwrap_err());
    said(linalg::eigvals(&a).unwrap_err());
    said(linalg::lu(&a).unwrap_err());
    said(linalg::lu_factor(&a).unwrap_err());
    said(linalg::det(&a).unwrap_err());
    said(linalg::slogdet(&a).unwrap_err());
    said(linalg::matrix_norm(&a, MatrixNorm::Nuclear, [-2, -1], false).unwrap_err());
    said(linalg::matrix_norm(&a, MatrixNorm::Order(2.0), [-2, -1], false).unwrap_err());
    // what the GPU computes is there all the same
    let x = Array::from_f32(&[1.0, 0.0, 0.0], &[3]).unwrap();
    let y = Array::from_f32(&[0.0, 1.0, 0.0], &[3]).unwrap();
    assert_eq!(linalg::cross(&x, &y, -1).unwrap().to_vec_f32().unwrap(), vec![0.0, 0.0, 1.0]);
    let frobenius = linalg::matrix_norm(&a, MatrixNorm::Frobenius, [-2, -1], false).unwrap().item_f32().unwrap();
    assert!((frobenius - 15f32.sqrt()).abs() < 1e-5);
    let largest = linalg::matrix_norm(&a, MatrixNorm::Order(1.0), [-2, -1], false).unwrap().item_f32().unwrap();
    assert_eq!(largest, 4.0);
    assert_eq!(a.add(&a).unwrap().to_vec_f32().unwrap(), vec![4.0, 2.0, 2.0, 6.0]);
}
