//! How fast the decode attention of `serve::paged_attention` reads keys and values through block
//! tables, against MLX's fused attention over the same keys laid out contiguously (what a cache of
//! one buffer per sequence gives), and against gathering the blocks first and then calling MLX's
//! attention. One query per sequence, as in a decode step.
//!
//! ```sh
//! cargo run --release -p mlx-rt --example paged_bench
//! cargo run --release -p mlx-rt --example paged_bench -- --quick   # blocks of 32 only, no gather
//! ```
//!
//! With `--quick`, the blocks of 32 are also read packed in 8 and in 4 bits (`paged_attention_kv` with
//! MLX's affine quantization in groups of 64), for the KV cache of `BatcherOptions::kv_quantization`.
//!
//! Two head layouts: 16 query heads and 4 key heads of 256 (the attention layers of Qwen3.5), and
//! 32 and 8 of 128 (Llama-style), in bfloat16. Each time is the median over rounds of 32 calls
//! evaluated together, as the attention layers of one step are, divided by 32.
use std::time::{Duration, Instant};

use mlx_rt::fast::{scaled_dot_product_attention, Mask};
use mlx_rt::serve::{paged_attention, paged_attention_kv, PagedKv, PagedOptions};
use mlx_rt::{eval_all, quantize, random, Array, Dtype, Quantization, Result};

const CALLS: usize = 32;

fn median(mut times: Vec<Duration>) -> f64 {
    times.sort();
    times[times.len() / 2].as_secs_f64() * 1e3 / CALLS as f64
}

fn time(rounds: usize, f: &dyn Fn() -> Result<Array>) -> Result<f64> {
    let run = || -> Result<Duration> {
        let start = Instant::now();
        let outs = (0..CALLS).map(|_| f()).collect::<Result<Vec<_>>>()?;
        eval_all(&outs.iter().collect::<Vec<_>>())?;
        Ok(start.elapsed())
    };
    for _ in 0..3 {
        run()?;
    }
    let times = (0..rounds).map(|_| run()).collect::<Result<Vec<_>>>()?;
    Ok(median(times))
}

fn normal(shape: &[i32], seed: u64) -> Result<Array> {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed)?))?.astype(Dtype::Bfloat16)
}

fn main() -> Result<()> {
    let quick = std::env::args().any(|a| a == "--quick");
    let blocks: &[i32] = if quick { &[32] } else { &[16, 32, 64] };
    match quick {
        true => println!("heads/kv/dim | sequences | positions | contiguous | paged 32 | paged 32, 8 bits | paged 32, 4 bits"),
        false => println!("heads/kv/dim | sequences | positions | contiguous | paged 16 | paged 32 | paged 64 | gather 32 + attention"),
    }
    for (heads, kv_heads, dim) in [(16, 4, 256), (32, 8, 128)] {
        for rows in [1, 4, 16] {
            for length in [512, 2048, 8192, 32768] {
                if rows * length > 16 * 8192 {
                    continue;
                }
                let queries = normal(&[rows, heads, dim], 1)?;
                let keys = normal(&[rows, kv_heads, length, dim], 2)?;
                let values = normal(&[rows, kv_heads, length, dim], 3)?;
                eval_all(&[&queries, &keys, &values])?;
                let scale = 1.0 / (dim as f32).sqrt();
                let q4 = queries.reshape(&[rows, heads, 1, dim])?;
                let contiguous = time(20, &|| scaled_dot_product_attention(&q4, &keys, &values, scale, Mask::None))?;

                let mut paged = Vec::new();
                let mut gather = 0.0;
                let mut packed = [0.0; 2];
                for &block in blocks {
                    let per = length / block;
                    // the blocks of every sequence in the pool, interleaved: sequence r's block j
                    // is block j * rows + r
                    let pool = |cache: &Array| -> Result<Array> {
                        cache
                            .reshape(&[rows, kv_heads, per, block, dim])?
                            .transpose_axes(&[2, 0, 1, 3, 4])?
                            .reshape(&[per * rows, kv_heads, block, dim])?
                            .contiguous()
                    };
                    let (key_pool, value_pool) = (pool(&keys)?, pool(&values)?);
                    let table: Vec<i32> = (0..rows).flat_map(|r| (0..per).map(move |j| j * rows + r)).collect();
                    let tables = Array::from_i32(&table, &[rows, per])?;
                    let lengths = Array::from_i32(&vec![length; rows as usize], &[rows])?;
                    eval_all(&[&key_pool, &value_pool, &tables, &lengths])?;
                    let options = PagedOptions {
                        scale,
                        window: None,
                        soft_cap: None,
                        sinks: None,
                        partitions: None,
                        query_group: None,
                    };
                    paged.push(time(20, &|| {
                        paged_attention(&queries, &key_pool, &value_pool, &tables, &lengths, length, &options)
                    })?);
                    for (at, bits) in [8, 4].into_iter().enumerate().filter(|_| quick) {
                        let scheme = Quantization::Affine { group_size: 64, bits };
                        let (kq, ks, kb) = quantize(&key_pool, scheme)?;
                        let (vq, vs, vb) = quantize(&value_pool, scheme)?;
                        let (kb, vb) = (kb.expect("affine biases"), vb.expect("affine biases"));
                        eval_all(&[&kq, &ks, &kb, &vq, &vs, &vb])?;
                        packed[at] = time(20, &|| {
                            paged_attention_kv(
                                &queries,
                                PagedKv::Packed { packed: &kq, scales: &ks, biases: &kb, group_size: 64, bits },
                                PagedKv::Packed { packed: &vq, scales: &vs, biases: &vb, group_size: 64, bits },
                                &tables,
                                &lengths,
                                length,
                                &options,
                            )
                        })?;
                    }
                    if block == 32 && !quick {
                        gather = time(20, &|| {
                            let gathered = |pool: &Array| -> Result<Array> {
                                pool.take(&tables.reshape(&[-1])?, 0)?
                                    .reshape(&[rows, per, kv_heads, block, dim])?
                                    .transpose_axes(&[0, 2, 1, 3, 4])?
                                    .reshape(&[rows, kv_heads, length, dim])
                            };
                            scaled_dot_product_attention(
                                &q4,
                                &gathered(&key_pool)?,
                                &gathered(&value_pool)?,
                                scale,
                                Mask::None,
                            )
                        })?;
                    }
                }
                if quick {
                    println!(
                        "{heads}/{kv_heads}/{dim} | {rows} | {length} | {contiguous:.3} ms | {:.3} ms ({:.2}) | \
                         {:.3} ms ({:.2}) | {:.3} ms ({:.2})",
                        paged[0],
                        paged[0] / contiguous,
                        packed[0],
                        packed[0] / contiguous,
                        packed[1],
                        packed[1] / contiguous
                    );
                    continue;
                }
                println!(
                    "{heads}/{kv_heads}/{dim} | {rows} | {length} | {contiguous:.3} ms | {:.3} ms ({:.2}) | {:.3} ms ({:.2}) | \
                     {:.3} ms ({:.2}) | {gather:.3} ms ({:.2})",
                    paged[0],
                    paged[0] / contiguous,
                    paged[1],
                    paged[1] / contiguous,
                    paged[2],
                    paged[2] / contiguous,
                    gather / contiguous
                );
            }
        }
    }
    Ok(())
}
