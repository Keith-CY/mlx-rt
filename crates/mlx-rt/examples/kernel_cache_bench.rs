//! How long the first use of a custom Metal kernel takes, to find out what is compiled once per
//! process and what once per machine. The kernel's source carries a number given on the command
//! line (`--salt`), so that a run can ask for a kernel this machine has never compiled, for the
//! one a process before it compiled, or for one that differs from it in one character.
//!
//! ```sh
//! cargo run --release -p mlx-rt --example kernel_cache_bench -- --salt 123456
//! ```
//!
//! It prints one line of JSON, the times in ms:
//!
//! - `gpu_first`: the first evaluation on the GPU (a matrix product, a kernel of the shader
//!   library): the device, the shader library and that kernel's pipeline;
//! - `kernel_first`: building the kernel and evaluating its first call: MLX compiles its source
//!   to a Metal library and the library's function to a pipeline;
//! - `kernel_second`: the second call of the same kernel;
//! - `same_source`: the first call of a second kernel object with the same name and source;
//! - `other_source`: the first call of a kernel whose source differs in the number (`salt` + 1),
//!   which the next process may ask for again.
//!
//! `tools/kernel_cache.sh` runs it in the orders that answer the question; the results are in
//! `docs/bench/kernel-cache/`.
use std::time::Instant;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel};
use mlx_rt::{metal, Array, Dtype, Error, Result};

const N: usize = 4096;
const ROUNDS: usize = 8;

/// The kernel's body: a few rounds of arithmetic on each element, with the salt in it twice.
fn body(salt: u32) -> String {
    format!(
        "uint i = thread_position_in_grid.x;
        float v = x[i];
        float s = {salt}.0f / 1000000.0f;
        for (int k = 0; k < {ROUNDS}; k++) {{
            v = sin(v) * cos(v + s) + sqrt(fabs(v) + 1.0f);
        }}
        y[i] = v + {salt}.0f;"
    )
}

/// What the kernel computes for `x`.
fn expected(x: f32, salt: u32) -> f32 {
    let s = salt as f32 / 1_000_000.0;
    (0..ROUNDS).fold(x, |v, _| v.sin() * (v + s).cos() + (v.abs() + 1.0).sqrt()) + salt as f32
}

/// Builds the kernel for `salt`, evaluates one call and checks it; the time in ms.
fn first_call(x: &Array, values: &[f32], salt: u32) -> Result<(MetalKernel, f64)> {
    let start = Instant::now();
    let source = body(salt);
    let kernel = MetalKernel::new(&KernelSource::new("kernel_cache_bench", &["x"], &["y"], &source))?;
    let y = call(&kernel, x)?;
    let elapsed = start.elapsed().as_secs_f64() * 1e3;
    for (got, &value) in y.iter().zip(values) {
        let want = expected(value, salt);
        // the salt is added to every element: a kernel compiled for another salt is off by 1 or more
        if (got - want).abs() > 0.25 {
            return Err(Error::new(format!("salt {salt}: the kernel gave {got} for {value}, expected {want}")));
        }
    }
    Ok((kernel, elapsed))
}

fn call(kernel: &MetalKernel, x: &Array) -> Result<Vec<f32>> {
    let launch = Launch {
        grid: [N as i32, 1, 1],
        threadgroup: [256, 1, 1],
        outputs: &[(&[N as i32], Dtype::Float32)],
        ..Default::default()
    };
    kernel.call(&[x], &launch)?[0].to_vec_f32()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let salt: u32 = match args.iter().position(|a| a == "--salt").and_then(|i| args.get(i + 1)) {
        Some(text) => text.parse().map_err(|_| Error::new("--salt takes a number below 1000000"))?,
        None => return Err(Error::new("usage: kernel_cache_bench --salt <number below 1000000>")),
    };
    let process = Instant::now();

    let start = Instant::now();
    let m = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    m.matmul(&m)?.eval()?;
    let gpu_first = start.elapsed().as_secs_f64() * 1e3;

    let values: Vec<f32> = (0..N).map(|i| i as f32 / N as f32).collect();
    let x = Array::from_f32(&values, &[N as i32])?;
    x.eval()?;

    let (kernel, kernel_first) = first_call(&x, &values, salt)?;
    let start = Instant::now();
    call(&kernel, &x)?;
    let kernel_second = start.elapsed().as_secs_f64() * 1e3;
    let (_, same_source) = first_call(&x, &values, salt)?;
    let (_, other_source) = first_call(&x, &values, salt + 1)?;

    // the file's name only: where it lies is the machine's business
    let exe = std::env::current_exe().ok();
    let exe = exe.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    println!(
        "{{\"exe\": \"{exe}\", \"gpu\": \"{}\", \"library\": \"{}\", \"salt\": {salt}, \"gpu_first\": {gpu_first:.2}, \
         \"kernel_first\": {kernel_first:.2}, \"kernel_second\": {kernel_second:.2}, \"same_source\": {same_source:.2}, \
         \"other_source\": {other_source:.2}, \"process\": {:.2}}}",
        metal::device_info()?.name,
        metal::library_origin()?.unwrap_or_default(),
        process.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}
