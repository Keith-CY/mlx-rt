//! The library without MLX's CPU backend (`default-features = false`, without `cpu`): weights read
//! from a safetensors file (MLX reads files on a CPU stream, with no kernel) are computed with on
//! the GPU, on the thread that made the test and on another one, twice each (the second read
//! uses the thread's stream made at the first). CI runs it with
//! `cargo test -p mlx-rt --no-default-features --features embed-metallib --test no_cpu`.
#![cfg(not(feature = "cpu"))]

use std::collections::HashMap;
use std::path::Path;

use mlx_rt::linalg::{self, MatrixNorm, Triangle};
use mlx_rt::{
    block_masked_mm, load_npy, load_npy_bytes, load_npz, load_npz_bytes, load_safetensors, load_safetensors_bytes,
    on_cpu, save_npy, save_npy_bytes, save_npz, save_npz_bytes, save_safetensors, save_safetensors_bytes, Array, Dtype,
    Exporter, ImportedFunction,
};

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
fn files_from_memory_and_npy_files_are_read_without_the_cpu_backend() {
    let dir = std::env::temp_dir().join(format!("mlx-rt-no-cpu-files-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let w = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let weights = dir.join("w.safetensors");
    save_safetensors(&weights, &HashMap::from([("w".to_string(), w.clone())]), &HashMap::new()).unwrap();
    let (arrays, _) = load_safetensors_bytes(std::fs::read(&weights).unwrap()).unwrap();
    assert_eq!(arrays["w"].matmul(&arrays["w"]).unwrap().to_vec_f32().unwrap(), vec![7.0, 10.0, 15.0, 22.0]);

    let array = dir.join("w.npy");
    save_npy(&array, &w).unwrap();
    assert_eq!(load_npy(&array).unwrap().to_vec_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    let from_bytes = load_npy_bytes(std::fs::read(&array).unwrap()).unwrap();
    assert_eq!(from_bytes.add(&w).unwrap().to_vec_f32().unwrap(), vec![2.0, 4.0, 6.0, 8.0]);
    let reference = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference/files/numpy.npz");
    let archive = load_npz(reference).unwrap();
    assert_eq!(archive["ids"].to_vec::<i64>().unwrap(), vec![0, 1, 2, 3, 4, 5, 6]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn files_are_written_to_memory_and_functions_exported_without_the_cpu_backend() {
    let dir = std::env::temp_dir().join(format!("mlx-rt-no-cpu-written-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let w = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let squared = HashMap::from([("w".to_string(), w.matmul(&w).unwrap())]);
    let expected = vec![7.0, 10.0, 15.0, 22.0];
    let back = load_npy_bytes(save_npy_bytes(&squared["w"]).unwrap()).unwrap();
    assert_eq!(back.to_vec_f32().unwrap(), expected);
    let (back, _) = load_safetensors_bytes(save_safetensors_bytes(&squared, &HashMap::new()).unwrap()).unwrap();
    assert_eq!(back["w"].to_vec_f32().unwrap(), expected);
    let archive = dir.join("w.npz");
    save_npz(&archive, &squared).unwrap();
    assert_eq!(load_npz(&archive).unwrap()["w"].to_vec_f32().unwrap(), expected);
    assert_eq!(load_npz_bytes(save_npz_bytes(&squared).unwrap()).unwrap()["w"].to_vec_f32().unwrap(), expected);

    let path = dir.join("square.mlxfn");
    let exporter = Exporter::new(&path, |inputs| Ok(vec![inputs[0].matmul(&inputs[0])?]), false).unwrap();
    exporter.trace(&[&w]).unwrap();
    exporter.trace(&[&Array::ones(&[3, 3], Dtype::Float32).unwrap()]).unwrap();
    drop(exporter);
    let square = ImportedFunction::load(&path).unwrap();
    assert_eq!(square.call(&[&w]).unwrap()[0].to_vec_f32().unwrap(), expected);

    // the products of 8g run on the GPU
    let ones = Array::ones(&[32, 32], Dtype::Float32).unwrap();
    let none = Array::from_slice(&[false], &[1, 1]).unwrap();
    let masked = block_masked_mm(&ones, &ones, 32, Some(&none), None, None).unwrap();
    assert_eq!(masked.sum(None, false).unwrap().item_f32().unwrap(), 0.0);
    let x = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
    assert_eq!(x.hadamard_transform(Some(1.0)).unwrap().to_vec_f32().unwrap(), vec![10.0, -2.0, -4.0, 0.0]);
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
