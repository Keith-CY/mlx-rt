//! The library without MLX's CPU backend (`default-features = false`, without `cpu`): weights read
//! from a safetensors file (MLX reads files on a CPU stream, with no kernel) are computed with on
//! the GPU, on the thread that made the test and on another one, twice each (the second read
//! uses the thread's stream made at the first). CI runs it with
//! `cargo test -p mlx-rt --no-default-features --features embed-metallib --test no_cpu`.
#![cfg(not(feature = "cpu"))]

use std::collections::HashMap;
use std::path::Path;

use mlx_rt::{load_safetensors, save_safetensors, Array, Dtype};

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
