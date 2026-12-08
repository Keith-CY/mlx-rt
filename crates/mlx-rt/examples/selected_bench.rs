//! What a step costs in one attention layer of a paged cache when every query reads a selection
//! of its sequence's positions (`CacheView::attend_selected`), by gathering the selected rows or
//! under a mask, against `CacheView::attend` over every position.
//!
//! ```sh
//! cargo run --release -p mlx-rt --example selected_bench
//! ```
//!
//! One layer of 16 query heads and 2 key heads of 256 in bfloat16, blocks of 32. Every query
//! lists 2048 positions in groups of four spread over its sequence, and its own unfinished group:
//! rows of 2051 entries, the selection of public models that read the best 512 blocks of four
//! tokens. Each time is the median of evaluated steps, the writing of the step's keys and values
//! included.
use std::time::{Duration, Instant};

use mlx_rt::serve::{Attend, Batch, BatchSequence, LayerCache, PagedCache, Selected, SelectedRead};
use mlx_rt::{eval_all, random, Array, Dtype, Result};

const HEADS: i32 = 16;
const KV_HEADS: i32 = 2;
const DIM: i32 = 256;
const BLOCK: i32 = 32;
const GROUP: i32 = 4;
const GROUPS: i32 = 512;
const WIDTH: i32 = GROUPS * GROUP + GROUP - 1;

fn normal(shape: &[i32], seed: u64) -> Result<Array> {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed)?))?.astype(Dtype::Bfloat16)
}

/// The row of the query at `position`: the groups of four at an even stride over the finished
/// groups, 512 of them at most, then the positions of its own group up to itself.
fn row(position: i32) -> Vec<i32> {
    let finished = (position + 1) / GROUP;
    let picked = finished.min(GROUPS);
    let mut row = Vec::with_capacity(WIDTH as usize);
    for j in 0..picked {
        let group = (j as i64 * finished as i64 / picked as i64) as i32;
        row.extend(group * GROUP..(group + 1) * GROUP);
    }
    row.extend(finished * GROUP..=position);
    row.resize(WIDTH as usize, -1);
    row
}

#[derive(Clone, Copy)]
enum How {
    Dense,
    Selected(SelectedRead),
}

/// The median time of a step in which each of `sequences` sequences of `context` positions reads
/// `tokens` more.
fn step(sequences: usize, context: i32, tokens: i32, how: How, rounds: usize) -> Result<f64> {
    let blocks = (context + tokens + BLOCK - 1) / BLOCK;
    let layer = LayerCache::Attention { kv_heads: KV_HEADS, head_dim: DIM, dtype: Dtype::Bfloat16, window: None };
    let mut cache = PagedCache::new(vec![layer], BLOCK, sequences as u32 * blocks as u32, sequences as u32)?;
    let mut tables: Vec<Vec<u32>> = Vec::new();
    for s in 0..sequences {
        let table: Vec<u32> = (0..blocks).filter_map(|_| cache.allocate()).collect();
        let filled = normal(&[2, blocks, KV_HEADS, BLOCK, DIM], 100 + s as u64)?;
        let contents: Vec<Vec<Array>> = (0..blocks)
            .map(|b| Ok(vec![filled.at(0, 0)?.at(0, b)?, filled.at(0, 1)?.at(0, b)?]))
            .collect::<Result<_>>()?;
        cache.write_blocks(&table, &contents)?;
        eval_all(&cache.arrays())?;
        tables.push(table);
    }
    let ids = vec![0u32; tokens as usize];
    let mut batch = Batch::new(BLOCK);
    let mut listed = Vec::new();
    for table in &tables {
        batch.push(BatchSequence {
            tokens: &ids,
            position: context,
            table,
            slot: 0,
            fresh: false,
            sample: true,
            bidirectional: &[],
        })?;
        for position in context..context + tokens {
            listed.extend(row(position));
        }
    }
    let count = batch.len() as i32;
    let positions = Array::from_i32(&listed, &[count, WIDTH])?;
    let (q, k, v) =
        (normal(&[count, HEADS, DIM], 1)?, normal(&[count, KV_HEADS, DIM], 2)?, normal(&[count, KV_HEADS, DIM], 3)?);
    eval_all(&[&positions, &q, &k, &v])?;
    let options = Attend::new(1.0 / (DIM as f32).sqrt());
    let mut run = || -> Result<Duration> {
        let start = Instant::now();
        let out = {
            let mut view = cache.view(&batch)?;
            match how {
                How::Dense => view.attend(0, &q, &k, &v, &options)?,
                How::Selected(read) => {
                    view.attend_selected(0, &q, &k, &v, &options, &Selected { positions: &positions, read })?
                }
            }
        };
        let mut arrays = cache.arrays();
        arrays.push(&out);
        eval_all(&arrays)?;
        Ok(start.elapsed())
    };
    for _ in 0..3 {
        run()?;
    }
    let mut times = (0..rounds).map(|_| run()).collect::<Result<Vec<_>>>()?;
    times.sort();
    Ok(times[times.len() / 2].as_secs_f64() * 1e3)
}

fn main() -> Result<()> {
    let only: Option<String> = std::env::args().nth(1);
    println!("sequences | tokens each | context | every position | selected, gathered | selected, masked");
    let cases: &[(usize, i32)] = &[(1, 1), (8, 1), (1, 32), (1, 256), (1, 1024)];
    for &(sequences, tokens) in cases {
        for context in [1024, 4096, 16384, 65536] {
            if only.as_deref().is_some_and(|o| o != format!("{sequences}x{tokens}")) {
                continue;
            }
            // the gathered rows of keys and of values, in bytes
            let gathered = 2 * sequences as i64 * tokens as i64 * (WIDTH * KV_HEADS * DIM * 2) as i64;
            let rounds = if tokens == 1 { 50 } else { 10 };
            let dense = step(sequences, context, tokens, How::Dense, rounds)?;
            let gather = match gathered <= 3 << 30 {
                true => {
                    format!("{:9.3} ms", step(sequences, context, tokens, How::Selected(SelectedRead::Gather), rounds)?)
                }
                false => format!("({:.1} GiB)", gathered as f64 / (1u64 << 30) as f64),
            };
            let mask = step(sequences, context, tokens, How::Selected(SelectedRead::Mask), rounds)?;
            println!("{sequences:9} | {tokens:11} | {context:7} | {dense:11.3} ms | {gather:>18} | {mask:13.3} ms");
        }
    }
    Ok(())
}
