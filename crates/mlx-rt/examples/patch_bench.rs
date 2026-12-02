//! How long a patch embedding takes as MLX's channels-last convolution, and as the reshape and
//! matrix product some ports write instead, at the sizes of public vision towers:
//!
//! - SigLIP-style: an image of 896 by 896, patches of 14, 1152 features (`conv2d`);
//! - Qwen-VL-style: two frames of 448 by 448, patches of 2 by 14 by 14, 1280 features (`conv3d`).
//!
//! ```sh
//! cargo run --release -p mlx-rt --example patch_bench
//! ```
//!
//! For each it prints the median of evaluated calls, in float32 and bfloat16, and the largest
//! difference between the two ways.
use std::time::{Duration, Instant};

use mlx_rt::{conv2d, conv3d, random, Array, Dtype, Result};

fn median(mut times: Vec<Duration>) -> f64 {
    times.sort();
    times[times.len() / 2].as_secs_f64() * 1e3
}

fn time(rounds: usize, f: &dyn Fn() -> Result<Array>) -> Result<f64> {
    for _ in 0..3 {
        f()?.eval()?;
    }
    let times = (0..rounds)
        .map(|_| {
            let start = Instant::now();
            f()?.eval()?;
            Ok(start.elapsed())
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(median(times))
}

/// `[1, positions..., channels]` cut into non-overlapping patches of `patch` and multiplied by the
/// convolution's weight flattened: the same numbers as the convolution of stride `patch`.
fn as_matmul(x: &Array, weight: &Array, patch: &[i32]) -> Result<Array> {
    let shape = x.shape();
    let channels = shape[shape.len() - 1];
    let mut split = vec![1];
    for (d, &p) in patch.iter().enumerate() {
        split.push(shape[d + 1] / p);
        split.push(p);
    }
    split.push(channels);
    let n = patch.len() as i32;
    let order: Vec<i32> =
        [0].into_iter().chain((0..n).map(|d| 1 + 2 * d)).chain((0..n).map(|d| 2 + 2 * d)).chain([2 * n + 1]).collect();
    let grid: Vec<i32> = patch.iter().enumerate().map(|(d, &p)| shape[d + 1] / p).collect();
    let patches = x.reshape(&split)?.transpose_axes(&order)?;
    let count: i32 = grid.iter().product();
    let features = weight.shape()[0];
    let flat = patches.reshape(&[count, -1])?;
    let out = flat.matmul(&weight.reshape(&[features, -1])?.transpose()?)?;
    let mut final_shape = vec![1];
    final_shape.extend(grid);
    final_shape.push(features);
    out.reshape(&final_shape)
}

fn main() -> Result<()> {
    println!("tower | dtype | conv | reshape+matmul | conv / matmul | largest difference");
    for dtype in [Dtype::Float32, Dtype::Bfloat16] {
        let key = random::key(1)?;
        let image = random::normal(&[1, 896, 896, 3], Dtype::Float32, 0.0, 1.0, Some(&key))?.astype(dtype)?;
        let weight =
            random::normal(&[1152, 14, 14, 3], Dtype::Float32, 0.0, 0.02, Some(&random::key(2)?))?.astype(dtype)?;
        mlx_rt::eval_all(&[&image, &weight])?;
        let conv = || conv2d(&image, &weight, [14, 14], [0, 0], [1, 1], 1);
        let matmul = || as_matmul(&image, &weight, &[14, 14]);
        report("SigLIP 896", dtype, time(20, &conv)?, time(20, &matmul)?, &conv()?, &matmul()?)?;

        let frames =
            random::normal(&[1, 2, 448, 448, 3], Dtype::Float32, 0.0, 1.0, Some(&random::key(3)?))?.astype(dtype)?;
        let weight =
            random::normal(&[1280, 2, 14, 14, 3], Dtype::Float32, 0.0, 0.02, Some(&random::key(4)?))?.astype(dtype)?;
        mlx_rt::eval_all(&[&frames, &weight])?;
        let conv = || conv3d(&frames, &weight, [2, 14, 14], [0, 0, 0], [1, 1, 1], 1);
        let matmul = || as_matmul(&frames, &weight, &[2, 14, 14]);
        report("Qwen-VL 448x2", dtype, time(20, &conv)?, time(20, &matmul)?, &conv()?, &matmul()?)?;
    }
    Ok(())
}

fn report(name: &str, dtype: Dtype, conv: f64, matmul: f64, a: &Array, b: &Array) -> Result<()> {
    let worst = a.astype(Dtype::Float32)?.sub(&b.astype(Dtype::Float32)?)?.abs()?.max(None, false)?.item_f32()?;
    println!("{name} | {dtype:?} | {conv:.3} ms | {matmul:.3} ms | {:.2} | {worst:e}", conv / matmul);
    Ok(())
}
