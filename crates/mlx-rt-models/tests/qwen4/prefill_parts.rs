//! What the parts of a prompt chunk outside the packed products cost, each by itself at the sizes
//! of Qwen4-35B-A3B: a measurement, not a check (`--ignored --nocapture`).
//!
//! A part is built `REPEATS` times and evaluated in one evaluation, so that what an evaluation
//! costs by itself is paid once; the time printed is that of one. `MLX_RT_PARTS_TOKENS` sets the
//! number of positions (2,048).
use std::time::Instant;

use mlx_rt::fast::rms_norm;
use mlx_rt::{concatenate, conv1d, eval_all, random, Array, Compiled, Dtype, Result};
use mlx_rt_models::qwen35::conv_step::{conv_span, conv_span_parts};
use mlx_rt_models::qwen35::delta_kernel::Recurrence;
use mlx_rt_models::qwen4::hyper_kernel::{self, Scale};
use mlx_rt_models::qwen4::moe_kernel;

const REPEATS: usize = 12;
const ROUNDS: usize = 5;

fn normal(shape: &[i32], dtype: Dtype, scale: f32, seed: u64) -> Array {
    let made = random::normal(shape, Dtype::Float32, 0.0, scale, Some(&random::key(seed).unwrap())).unwrap();
    let made = made.astype(dtype).unwrap();
    eval_all(&[&made]).unwrap();
    made
}

/// The least time of one `part` in milliseconds, of `ROUNDS` evaluations of `REPEATS` of them;
/// and the megabytes a second it read and wrote, for `megabytes` of both.
fn time(name: &str, megabytes: f64, part: &dyn Fn() -> Result<Vec<Array>>) {
    let mut least = f64::MAX;
    let mut alone = f64::MAX;
    for _ in 0..ROUNDS {
        let built: Vec<Array> = (0..REPEATS).flat_map(|_| part().unwrap()).collect();
        let at = Instant::now();
        eval_all(&built.iter().collect::<Vec<_>>()).unwrap();
        least = least.min(at.elapsed().as_secs_f64() * 1e3 / REPEATS as f64);
        drop(built);
        let built = part().unwrap();
        let at = Instant::now();
        eval_all(&built.iter().collect::<Vec<_>>()).unwrap();
        alone = alone.min(at.elapsed().as_secs_f64() * 1e3);
    }
    println!("{name:<44} {least:7.3} ms  ({alone:7.3} alone)  {:6.0} GB/s of {megabytes:.0} MB", megabytes / least);
}

#[test]
#[ignore = "a measurement"]
fn parts_of_a_chunk() {
    let tokens: i32 = std::env::var("MLX_RT_PARTS_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let (streams, hidden) = (4, 2048);
    let wide = streams * hidden;
    let t = Dtype::Bfloat16;
    let mb = |elements: i64, bytes: i64| (elements * bytes) as f64 / 1e6;
    let state_mb = mb(tokens as i64 * wide as i64, 2);
    println!("{tokens} positions; the hyper state is {state_mb:.1} MB");

    // the hyper state and what a connection reads and writes
    let h = normal(&[tokens, wide], t, 1.0, 1);
    let b = normal(&[tokens, hidden], t, 1.0, 2);
    let g = normal(&[tokens, streams], t, 1.0, 3);
    let u = normal(&[tokens, wide], t, 3.0, 4);
    let scale = normal(&[streams, hidden], Dtype::Float32, 1.0, 5);
    let eps = Array::from_f32(&[1e-6], &[1]).unwrap();
    let inv = Array::from_f32(&[1.0 / hidden as f32], &[1]).unwrap();
    let hc = Scale { scale: &scale, eps: &eps, inv_width: &inv, streams, width: hidden };
    time("copy of the state (negation)", 2.0 * state_mb, &|| Ok(vec![h.neg()?]));
    time("norm of the state", 2.0 * state_mb, &|| Ok(vec![hyper_kernel::norm(&h, &hc)?]));
    time("add and norm", 3.0 * state_mb, &|| {
        let (state, normed) = hyper_kernel::add_norm(&h, &b, &g, &hc)?;
        Ok(vec![state, normed])
    });
    let add = Compiled::shapeless(|inputs| Ok(vec![inputs[0].add(&inputs[1].mul(&inputs[2])?)?])).unwrap();
    time("add alone (compiled)", 2.0 * state_mb, &|| {
        let streams_of = h.unflatten(-1, &[streams, hidden])?;
        let out = add.call(&[&streams_of, &b.expand_dims(-2)?, &g.expand_dims(-1)?])?.pop().unwrap();
        Ok(vec![out.flatten(-2, -1)?])
    });
    time("mix (gates and the normed state)", 2.25 * state_mb, &|| {
        Ok(vec![hyper_kernel::mix(&u, &h, streams, hidden)?])
    });

    // a gated delta layer between its projections
    let (key_heads, value_heads, key_dim, value_dim, taps) = (16, 32, 128, 128, 4);
    let keys = key_heads * key_dim;
    let channels = 2 * keys + value_heads * value_dim;
    let qkv = normal(&[1, tokens, channels], t, 1.0, 10);
    let earlier =
        normal(&[1, taps - 1, channels], Dtype::Float32, 1.0, 11).astype(t).unwrap().astype(Dtype::Float32).unwrap();
    eval_all(&[&earlier]).unwrap();
    let filter = normal(&[channels, taps, 1], t, 0.5, 12);
    let silu = Compiled::shapeless(|inputs| Ok(vec![inputs[0].mul(&inputs[0].sigmoid()?)?])).unwrap();
    let qkv_mb = mb(tokens as i64 * channels as i64, 2);
    let old = || -> Result<Array> {
        let input = concatenate(&[&earlier.astype(t)?, &qkv], 1)?;
        Ok(silu.call(&[&conv1d(&input, &filter, 1, 0, 1, channels)?])?.pop().unwrap())
    };
    time("convolution: concatenate, conv1d, silu", 6.0 * qkv_mb, &|| Ok(vec![old()?]));
    time("convolution: one kernel", 2.0 * qkv_mb, &|| Ok(vec![conv_span(&earlier, &qkv, &filter)?]));
    {
        let (a, b) = (old().unwrap(), conv_span(&earlier, &qkv, &filter).unwrap());
        let bits = |x: &Array| -> Vec<u32> {
            x.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap().iter().map(|v| v.to_bits()).collect()
        };
        println!("  the two differ in {} elements", bits(&a).iter().zip(&bits(&b)).filter(|(a, b)| a != b).count());
    }
    let mixed = old().unwrap();
    eval_all(&[&mixed]).unwrap();
    let q_scale = Array::full(&[key_dim], 1.0 / key_dim as f32).unwrap().astype(t).unwrap();
    let split = || -> Result<Vec<Array>> {
        let parts = mixed.split_at(&[keys, 2 * keys], -1)?;
        let q = rms_norm(&parts[0].reshape(&[1, tokens, key_heads, key_dim])?, Some(&q_scale), 1e-6)?;
        let k = rms_norm(&parts[1].reshape(&[1, tokens, key_heads, key_dim])?, Some(&q_scale), 1e-6)?;
        Ok(vec![q, k, parts[2].reshape(&[1, tokens, value_heads, value_dim])?])
    };
    time("split, norms of queries and keys", 2.0 * qkv_mb, &split);
    let parted = || -> Result<Vec<Array>> {
        let [q, k, v] = conv_span_parts(&earlier, &qkv, &filter, keys)?;
        let q = rms_norm(&q.reshape(&[1, tokens, key_heads, key_dim])?, Some(&q_scale), 1e-6)?;
        let k = rms_norm(&k.reshape(&[1, tokens, key_heads, key_dim])?, Some(&q_scale), 1e-6)?;
        Ok(vec![q, k, v.reshape(&[1, tokens, value_heads, value_dim])?])
    };
    time("convolution in three parts, norms", 3.0 * qkv_mb, &parted);
    time("the old convolution, split, norms", 8.0 * qkv_mb, &|| {
        let parts = old()?.split_at(&[keys, 2 * keys], -1)?;
        let q = rms_norm(&parts[0].reshape(&[1, tokens, key_heads, key_dim])?, Some(&q_scale), 1e-6)?;
        let k = rms_norm(&parts[1].reshape(&[1, tokens, key_heads, key_dim])?, Some(&q_scale), 1e-6)?;
        Ok(vec![q, k, parts[2].reshape(&[1, tokens, value_heads, value_dim])?.contiguous()?])
    });
    let parts = split().unwrap();
    eval_all(&parts.iter().collect::<Vec<_>>()).unwrap();
    let stay =
        random::uniform(&[1, tokens, value_heads], Dtype::Float32, 0.5, 1.0, Some(&random::key(13).unwrap())).unwrap();
    let step = random::uniform(&[1, tokens, value_heads], Dtype::Float32, 0.0, 1.0, Some(&random::key(14).unwrap()))
        .unwrap()
        .astype(t)
        .unwrap();
    eval_all(&[&stay, &step]).unwrap();
    time("recurrence", 0.0, &|| {
        let (read, memory) = Recurrence::default().run(&parts[0], &parts[1], &parts[2], &stay, &step, None, None)?;
        Ok(vec![read, memory])
    });
    let (read, _) = Recurrence::default().run(&parts[0], &parts[1], &parts[2], &stay, &step, None, None).unwrap();
    eval_all(&[&read]).unwrap();
    println!("  the recurrence reads out {:?} of {:?}", read.shape(), read.dtype());
    let z = normal(&[1, tokens, value_heads, value_dim], t, 1.0, 15);
    let weight = normal(&[value_dim], t, 1.0, 16);
    let gate = Compiled::shapeless(|inputs| {
        let (gate, x) = (&inputs[0], &inputs[1]);
        Ok(vec![gate.astype(Dtype::Float32)?.sigmoid()?.mul(&x.astype(Dtype::Float32)?)?.astype(Dtype::Bfloat16)?])
    })
    .unwrap();
    let read_bytes = read.dtype().map_or(4, |d| if d == Dtype::Float32 { 4 } else { 2 });
    let read_mb = mb(tokens as i64 * (value_heads * value_dim) as i64, read_bytes);
    time("gated norm", 3.0 * read_mb + mb(tokens as i64 * 4096, 4), &|| {
        Ok(vec![gate.call(&[&z, &rms_norm(&read, Some(&weight), 1e-6)?])?.pop().unwrap()])
    });

    // the experts' rows and their sum
    let per_token = 8;
    let pairs = tokens * per_token;
    let x = normal(&[tokens, hidden], t, 1.0, 20);
    let order = random::randint(&[pairs], Dtype::Int32, 0, tokens, Some(&random::key(21).unwrap())).unwrap();
    let order = order.astype(Dtype::Uint32).unwrap();
    eval_all(&[&order]).unwrap();
    let rows_mb = mb(pairs as i64 * hidden as i64, 2);
    time("the pairs' rows gathered", 1.125 * rows_mb, &|| Ok(vec![x.take(&order, 0)?]));
    let logits = normal(&[tokens, 256], t, 2.0, 25);
    time("router: softmax, partition, weights", 0.0, &|| {
        let routing = mlx_rt_models::qwen4::moe::route(&logits, per_token, true)?;
        Ok(vec![routing.experts, routing.weights])
    });
    let picked = mlx_rt_models::qwen4::moe::route(&logits, per_token, true).unwrap().experts;
    eval_all(&[&picked]).unwrap();
    time("pairs sorted by expert: order, inverse", 0.0, &|| {
        let sorted = mlx_rt::moe::sort_by_expert(&picked)?;
        Ok(vec![sorted.order, sorted.inverse, sorted.experts])
    });
    time("pairs sorted by expert: order alone", 0.0, &|| Ok(vec![picked.reshape(&[-1])?.argsort(0)?]));
    let sorted_order = picked.reshape(&[-1]).unwrap().argsort(0).unwrap();
    eval_all(&[&sorted_order]).unwrap();
    time("the inverse of the order by a scatter", 0.0, &|| {
        let places = Array::arange(0.0, pairs as f64, 1.0, Dtype::Uint32)?;
        Ok(vec![Array::zeros(&[pairs], Dtype::Uint32)?.scatter(
            &[&sorted_order],
            &places.reshape(&[pairs, 1])?,
            &[0],
        )?])
    });
    {
        let inverse = sorted_order.argsort(0).unwrap();
        let places = Array::arange(0.0, pairs as f64, 1.0, Dtype::Uint32).unwrap();
        let scattered = Array::zeros(&[pairs], Dtype::Uint32)
            .unwrap()
            .scatter(&[&sorted_order], &places.reshape(&[pairs, 1]).unwrap(), &[0])
            .unwrap();
        let (a, b): (Vec<u32>, Vec<u32>) = (inverse.to_vec().unwrap(), scattered.to_vec().unwrap());
        println!("  the scattered inverse is the sorted one: {}", a == b);
    }
    let outputs = normal(&[pairs, 1, hidden], t, 1.0, 22);
    let weights = normal(&[tokens, per_token], t, 1.0, 23);
    let place = random::randint(&[pairs], Dtype::Int32, 0, pairs, Some(&random::key(24).unwrap())).unwrap();
    let place = place.astype(Dtype::Uint32).unwrap();
    eval_all(&[&place]).unwrap();
    time("the experts' weighted sum", 1.125 * rows_mb, &|| {
        Ok(vec![moe_kernel::weighted_sum(&outputs, &weights, Some(&place), hidden)?])
    });
}
