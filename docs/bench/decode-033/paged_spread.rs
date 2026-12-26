//! Not a test: what a decoding step's writes into the KV pools and its paged attention take,
//! over pools of several sizes, the sequences' blocks packed at the start of the pool or spread
//! over it. Qwen3.5-9B's attention layers: 8 of them, 16 query heads, 4 key heads of 256, blocks
//! of 32 positions in bfloat16.
//!
//! Copied to crates/mlx-rt/tests/: cargo test --release -p mlx-rt --test paged_spread -- --ignored --nocapture
use std::time::Instant;

use mlx_rt::random::{key, normal};
use mlx_rt::serve::{paged_attention_kv, PagedKv, PagedOptions};
use mlx_rt::{eval_all, Array, Dtype};

const LAYERS: usize = 8;
const HEADS: i32 = 16;
const KV_HEADS: i32 = 4;
const DIM: i32 = 256;
const BLOCK: i32 = 32;

fn random(shape: &[i32], seed: u64) -> Array {
    normal(shape, Dtype::Float32, 0.0, 1.0, Some(&key(seed).unwrap())).unwrap().astype(Dtype::Bfloat16).unwrap()
}

/// A small deterministic generator, for the spread tables
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// `rows` sequences of `length` positions: their blocks, packed from block 0 or drawn without
/// repeats from the whole pool
fn tables(rows: usize, length: i32, capacity: u32, spread: bool, seed: u64) -> Vec<Vec<u32>> {
    let per = ((length + BLOCK - 1) / BLOCK) as usize;
    let mut all: Vec<u32> = (0..capacity).collect();
    if spread {
        let mut rng = Lcg(seed);
        for i in (1..all.len()).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            all.swap(i, j);
        }
    }
    (0..rows).map(|r| all[r * per..(r + 1) * per].to_vec()).collect()
}

fn time(capacity: u32, rows: usize, length: i32, spread: bool, steps: usize) -> f64 {
    let mut keys: Vec<Array> =
        (0..LAYERS).map(|l| random(&[capacity as i32, KV_HEADS, BLOCK, DIM], 100 + l as u64)).collect();
    let mut values: Vec<Array> =
        (0..LAYERS).map(|l| random(&[capacity as i32, KV_HEADS, BLOCK, DIM], 200 + l as u64)).collect();
    let all: Vec<&Array> = keys.iter().chain(values.iter()).collect();
    eval_all(&all).unwrap();
    let tables = tables(rows, length + steps as i32 + 20 + BLOCK, capacity, spread, 7);
    let width = tables[0].len();
    let flat: Vec<i32> = tables.iter().flat_map(|t| t.iter().map(|&b| b as i32)).collect();
    let table = Array::from_i32(&flat, &[rows as i32, width as i32]).unwrap();
    let queries = random(&[rows as i32, HEADS, DIM], 3);
    let new = random(&[rows as i32, KV_HEADS, DIM], 4);
    let options = PagedOptions {
        scale: 1.0 / (DIM as f32).sqrt(),
        window: None,
        soft_cap: None,
        sinks: None,
        partitions: None,
        query_group: None,
    };
    let mut run = |step: usize| {
        let position = length + step as i32;
        let blocks: Vec<i32> = tables.iter().map(|t| t[(position / BLOCK) as usize] as i32).collect();
        let offsets = vec![position % BLOCK; rows];
        let blocks = Array::from_i32(&blocks, &[rows as i32]).unwrap();
        let offsets = Array::from_i32(&offsets, &[rows as i32]).unwrap();
        let lengths = Array::from_i32(&vec![position + 1; rows], &[rows as i32]).unwrap();
        let update = new.reshape(&[rows as i32, 1, KV_HEADS, 1, DIM]).unwrap();
        let mut outs = Vec::new();
        for l in 0..LAYERS {
            keys[l] = keys[l].scatter(&[&blocks, &offsets], &update, &[0, 2]).unwrap();
            values[l] = values[l].scatter(&[&blocks, &offsets], &update, &[0, 2]).unwrap();
            outs.push(
                paged_attention_kv(
                    &queries,
                    PagedKv::Plain(&keys[l]),
                    PagedKv::Plain(&values[l]),
                    &table,
                    &lengths,
                    position + 1,
                    &options,
                )
                .unwrap(),
            );
        }
        let mut done: Vec<&Array> = outs.iter().collect();
        done.extend(keys.iter());
        done.extend(values.iter());
        eval_all(&done).unwrap();
    };
    for step in 0..20 {
        run(step);
    }
    let start = Instant::now();
    for step in 20..20 + steps {
        run(step);
    }
    start.elapsed().as_secs_f64() * 1e3 / steps as f64
}

#[test]
#[ignore]
fn paged_spread() {
    let steps = 200;
    for rows in [8usize, 4] {
        for capacity in [800u32, 1280, 2480, 3888] {
            let mut line = format!("rows {rows} capacity {capacity:5}:");
            for spread in [false, true] {
                // three passes, the best of them
                let best = (0..3).map(|_| time(capacity, rows, 1100, spread, steps)).fold(f64::MAX, f64::min);
                line += &format!("  {} {best:.4} ms", if spread { "spread" } else { "packed" });
            }
            println!("{line}");
        }
    }
}
