//! How long a mixture-of-experts layer takes with the `moe` helpers, its tokens sorted by expert
//! or not, at the shapes of a public checkpoint: 128 experts of 2048 to 768 to 2048 features, 8
//! per token, 4-bit weights in groups of 64 (as Qwen3-30B-A3B in its 4-bit MLX conversion).
//!
//! ```sh
//! cargo run --release -p mlx-rt --example moe_bench
//! ```
//!
//! For each number of tokens it prints the median of many evaluated calls of the layer (routing
//! included), unsorted and sorted.
use std::time::{Duration, Instant};

use mlx_rt::moe::{sort_by_expert, top_k_route, SwitchLinear};
use mlx_rt::{quantize, random, Array, Dtype, Quantization, Result};

const EXPERTS: i32 = 128;
const PER_TOKEN: i32 = 8;
const HIDDEN: i32 = 2048;
const INNER: i32 = 768;

fn experts(seed: u64, outputs: i32, inputs: i32) -> Result<SwitchLinear> {
    let scheme = Quantization::Affine { group_size: 64, bits: 4 };
    let key = random::key(seed)?;
    let w =
        random::normal(&[EXPERTS, outputs, inputs], Dtype::Float32, 0.0, 0.02, Some(&key))?.astype(Dtype::Bfloat16)?;
    let (packed, scales, biases) = quantize(&w, scheme)?;
    mlx_rt::eval_all(&[&packed, &scales, biases.as_ref().unwrap()])?;
    SwitchLinear::quantized(packed, scales, biases, None, scheme)
}

struct Layer {
    router: Array,
    gate: SwitchLinear,
    up: SwitchLinear,
    down: SwitchLinear,
}

impl Layer {
    fn forward(&self, x: &Array, sort: bool) -> Result<Array> {
        let route = top_k_route(&x.matmul(&self.router)?.softmax(-1)?, PER_TOKEN, true)?;
        let x4 = x.expand_dims(-2)?.expand_dims(-3)?;
        let glu = |x: &Array, idx: &Array, sorted: bool| -> Result<Array> {
            let g = self.gate.forward(x, idx, sorted)?;
            let h = g.mul(&g.sigmoid()?)?.mul(&self.up.forward(x, idx, sorted)?)?;
            self.down.forward(&h, idx, sorted)
        };
        let y = match sort {
            true => {
                let sorted = sort_by_expert(&route.experts)?;
                sorted.unsort(&glu(&sorted.rows(&x4)?, &sorted.experts, true)?)?
            }
            false => glu(&x4, &route.experts, false)?,
        };
        y.squeeze_axes(&[-2])?.mul(&route.weights.expand_dims(-1)?)?.sum(Some(-2), false)
    }
}

fn median(mut times: Vec<Duration>) -> Duration {
    times.sort();
    times[times.len() / 2]
}

fn main() -> Result<()> {
    let layer = Layer {
        router: random::normal(&[HIDDEN, EXPERTS], Dtype::Float32, 0.0, 0.02, Some(&random::key(1)?))?
            .astype(Dtype::Bfloat16)?,
        gate: experts(2, INNER, HIDDEN)?,
        up: experts(3, INNER, HIDDEN)?,
        down: experts(4, HIDDEN, INNER)?,
    };
    layer.router.eval()?;
    println!("tokens | unsorted | sorted | sorted / unsorted");
    for tokens in [1, 8, 32, 128, 512, 2048] {
        let x = random::normal(&[tokens, HIDDEN], Dtype::Float32, 0.0, 1.0, Some(&random::key(5)?))?
            .astype(Dtype::Bfloat16)?;
        x.eval()?;
        let rounds = if tokens <= 32 { 100 } else { 20 };
        let mut medians = Vec::new();
        for sort in [false, true] {
            for _ in 0..3 {
                layer.forward(&x, sort)?.eval()?;
            }
            let times = (0..rounds)
                .map(|_| {
                    let start = Instant::now();
                    layer.forward(&x, sort)?.eval()?;
                    Ok(start.elapsed())
                })
                .collect::<Result<Vec<_>>>()?;
            medians.push(median(times).as_secs_f64() * 1e3);
        }
        println!("{tokens:6} | {:8.3} ms | {:6.3} ms | {:.2}", medians[0], medians[1], medians[1] / medians[0]);
    }
    Ok(())
}
