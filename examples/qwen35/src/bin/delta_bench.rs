//! How long the gated delta recurrence takes with mlx-lm's kernels (run through `MetalKernel`) and
//! with MLX's own `fast::gated_delta_update`, at the sizes of a large Qwen3.5 layer: 16 key heads
//! and 32 value heads of 128 features, bfloat16 inputs, a float32 state.
//!
//! ```sh
//! cargo run --release -p qwen35 --bin delta_bench
//! ```
//!
//! For each length (one position, as in a decode step, and prompt chunks) it prints the median of
//! many evaluated calls, and before that how long the first call of each kernel took in this
//! process, compilation included.
use std::time::{Duration, Instant};

use mlx_rt::{random, Array, Dtype, Result};
use qwen35::delta_kernel::Recurrence;

const KEY_HEADS: i32 = 16;
const VALUE_HEADS: i32 = 32;
const DIM: i32 = 128;

struct Inputs {
    q: Array,
    k: Array,
    v: Array,
    g: Array,
    beta: Array,
    state: Array,
}

fn inputs(length: i32) -> Result<Inputs> {
    let key = |i: u64| random::key(i);
    let normal = |i: u64, shape: &[i32], scale: f32| random::normal(shape, Dtype::Float32, 0.0, scale, Some(&key(i)?));
    let uniform =
        |i: u64, shape: &[i32], low: f32, high: f32| random::uniform(shape, Dtype::Float32, low, high, Some(&key(i)?));
    let scale = 1.0 / (DIM as f32).sqrt();
    let x = Inputs {
        q: normal(1, &[1, length, KEY_HEADS, DIM], scale)?.astype(Dtype::Bfloat16)?,
        k: normal(2, &[1, length, KEY_HEADS, DIM], scale)?.astype(Dtype::Bfloat16)?,
        v: normal(3, &[1, length, VALUE_HEADS, DIM], 1.0)?.astype(Dtype::Bfloat16)?,
        g: uniform(4, &[1, length, VALUE_HEADS], 0.5, 1.0)?,
        beta: uniform(5, &[1, length, VALUE_HEADS], 0.0, 1.0)?.astype(Dtype::Bfloat16)?,
        state: normal(6, &[1, VALUE_HEADS, DIM, DIM], 0.5)?,
    };
    for array in [&x.q, &x.k, &x.v, &x.g, &x.beta, &x.state] {
        array.eval()?;
    }
    Ok(x)
}

fn once(recurrence: Recurrence, x: &Inputs) -> Result<Duration> {
    let start = Instant::now();
    let (y, state) = recurrence.run(&x.q, &x.k, &x.v, &x.g, &x.beta, Some(&x.state), None)?;
    mlx_rt::eval_all(&[&y, &state])?;
    Ok(start.elapsed())
}

fn median(mut times: Vec<Duration>) -> Duration {
    times.sort();
    times[times.len() / 2]
}

/// What `--help` prints: the comment at the top of this file (`examples/help-build.rs`)
const HELP: &str = include_str!(concat!(env!("OUT_DIR"), "/help/delta_bench.txt"));

fn main() -> Result<()> {
    if std::env::args().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    let first = inputs(1)?;
    println!("first call in this process, compilation included:");
    for recurrence in [Recurrence::MlxLm, Recurrence::Mlx] {
        let cold = once(recurrence, &first)?;
        let warm = once(recurrence, &first)?;
        println!("  {recurrence:?}: {:.2} ms, then {:.3} ms", cold.as_secs_f64() * 1e3, warm.as_secs_f64() * 1e3);
    }
    println!("median of evaluated calls:");
    println!("  positions | mlx-lm's kernel | MLX's kernel | mlx-lm / MLX");
    for length in [1, 16, 128, 512, 2048] {
        let x = inputs(length)?;
        let rounds = if length <= 16 { 300 } else { 60 };
        let mut medians = Vec::new();
        for recurrence in [Recurrence::MlxLm, Recurrence::Mlx] {
            for _ in 0..5 {
                once(recurrence, &x)?;
            }
            let times = (0..rounds).map(|_| once(recurrence, &x)).collect::<Result<Vec<_>>>()?;
            medians.push(median(times));
        }
        let (ours, theirs) = (medians[0].as_secs_f64() * 1e3, medians[1].as_secs_f64() * 1e3);
        println!("  {length:9} | {ours:12.3} ms | {theirs:9.3} ms | {:.2}", ours / theirs);
    }
    Ok(())
}
