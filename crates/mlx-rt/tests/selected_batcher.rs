//! The batcher on a model that reads selected positions and keeps rows in the blocks: its next
//! token is the sum of its sequence's tokens, found twice, once by attention over the positions
//! it lists (all of them) and once from rows it wrote beside the keys, one per position and one
//! per group of four positions. A token is right only if both are: every key, value and row of
//! the sequence has to be where it belongs, in blocks shared with a prefix, moved when the pools
//! change size, and read back from the disk tier.
use std::time::{Duration, Instant};

use mlx_rt::serve::{
    Attend, Batch, BatchHandle, BatchModel, Batcher, BatcherOptions, CacheView, DiskTier, LayerCache, Request, Selected,
};
use mlx_rt::{concatenate, Array, ChunkSize, Cx, Dtype, Result, Worker};

const VOCABULARY: i32 = 61;
const DIM: i32 = 32;
/// Positions in a group of the second layer of rows
const GROUP: i32 = 4;

struct Indexed;

impl BatchModel for Indexed {
    fn layers(&self) -> Vec<LayerCache> {
        vec![
            LayerCache::Attention { kv_heads: 1, head_dim: DIM, dtype: Dtype::Float32, window: None },
            LayerCache::Rows { shape: vec![1], dtype: Dtype::Float32, every: 1 },
            LayerCache::Rows { shape: vec![1], dtype: Dtype::Float32, every: GROUP },
        ]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [9; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let count = batch.len() as i32;
        let tokens = batch.tokens()?.astype(Dtype::Float32)?;
        // the token in the first feature of its value; queries of zeros average the values read
        let mask: Vec<f32> = (0..DIM).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let values = tokens.reshape(&[count, 1, 1])?.mul(&Array::from_f32(&mask, &[1, 1, DIM])?)?;
        let queries = Array::zeros(&[count, 1, DIM], Dtype::Float32)?;
        // every token lists every position up to its own
        let width = batch.spans().iter().map(|span| span.position + span.len as i32).max().unwrap_or(1);
        let mut listed = Vec::with_capacity((count * width) as usize);
        for span in batch.spans() {
            for position in span.position..span.position + span.len as i32 {
                listed.extend((0..width).map(|at| if at <= position { at } else { -1 }));
            }
        }
        let positions = Array::from_i32(&listed, &[count, width])?;
        let mean =
            cache.attend_selected(0, &queries, &values, &values, &Attend::new(1.0), &Selected::new(&positions))?;
        let seen = batch.positions()?.astype(Dtype::Float32)?.add_scalar(1.0)?;
        let by_attention = mean.reshape(&[count, DIM])?.range(1, 0..1)?.reshape(&[count])?.mul(&seen)?;
        let by_attention = by_attention.take(batch.sample_rows()?, 0)?;

        // the same sum from the rows: a row per position, and a row per finished group that is
        // the sum of the group's rows; the positions after the last finished group are read one
        // by one
        cache.set_rows(1, &tokens.reshape(&[count, 1])?)?;
        let mut sums = Vec::new();
        for (i, span) in batch.spans().iter().enumerate() {
            let end = span.position + span.len as i32;
            let (before, done) = (span.position / GROUP, end / GROUP);
            if done > before {
                let groups = cache.rows(1, i, before * GROUP..done * GROUP)?.reshape(&[done - before, GROUP])?;
                cache.set_rows_of(2, i, before, &groups.sum(Some(1), true)?)?;
            }
            if span.sample {
                let whole = cache.rows(2, i, 0..done)?.sum(None, false)?;
                let rest = cache.rows(1, i, done * GROUP..end)?.sum(None, false)?;
                sums.push(whole.add(&rest)?.reshape(&[1])?);
            }
        }
        let by_rows = match sums.len() {
            0 => Array::zeros(&[0], Dtype::Float32)?,
            1 => sums[0].clone(),
            _ => concatenate(&sums.iter().collect::<Vec<_>>(), 0)?,
        };

        // half of each: a sum that one of the two got wrong gives another token
        let next = by_attention.add(&by_rows)?.mul_scalar(0.5)?.round(0)?;
        let next = next.sub(&next.div(&Array::scalar(VOCABULARY as f32)?)?.floor()?.mul_scalar(VOCABULARY as f32)?)?;
        let ids = Array::arange(0.0, VOCABULARY as f64, 1.0, Dtype::Float32)?.reshape(&[1, VOCABULARY])?;
        ids.eq(&next.reshape(&[-1, 1])?)?.astype(Dtype::Float32)?.mul_scalar(30.0)
    }
}

/// What the model gives: the running sums of the tokens, modulo the vocabulary.
fn expected(prompt: &[u32], count: usize) -> Vec<u32> {
    let mut sum: u64 = prompt.iter().map(|&t| t as u64).sum();
    let mut out = Vec::new();
    for _ in 0..count {
        let next = (sum % VOCABULARY as u64) as u32;
        out.push(next);
        sum += next as u64;
    }
    out
}

fn prompt(length: usize, seed: u32) -> Vec<u32> {
    (0..length as u32).map(|i| 1 + (i * 7 + seed * 13) % (VOCABULARY as u32 - 1)).collect()
}

fn start(options: BatcherOptions) -> (Worker, BatchHandle) {
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Indexed)).unwrap();
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle)
}

fn small() -> BatcherOptions {
    BatcherOptions { block_size: 8, step: ChunkSize::Fixed(24), blocks: 16, ..BatcherOptions::default() }
}

/// One request alone: its tokens, checked, and how many of its prompt's tokens were cached.
fn ask(handle: &BatchHandle, tokens: &[u32], count: usize) -> usize {
    let mut generation = handle.submit(Request::new(tokens.to_vec(), count as u32)).unwrap();
    let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(tokens, count));
    generation.cached().unwrap()
}

#[test]
fn sequences_that_select_and_keep_rows_join_and_leave_at_every_step() {
    let (worker, handle) = start(small());
    let mut threads = Vec::new();
    for i in 0..12usize {
        let handle = handle.clone();
        threads.push(std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(3 * i as u64));
            let tokens = prompt(1 + i * 9, i as u32);
            let count = 3 + (i * 5) % 17;
            let generation = handle.submit(Request::new(tokens.clone(), count as u32)).unwrap();
            let got: Vec<u32> = generation.map(|t| t.unwrap()).collect();
            assert_eq!(got, expected(&tokens, count), "request {i}");
        }));
    }
    for thread in threads {
        thread.join().unwrap();
    }
    let start = Instant::now();
    while handle.stats().running > 0 && start.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(2));
    }
    let stats = handle.stats();
    assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0));
    // the pools grew from their 16 blocks, with the rows in them
    assert!(stats.blocks > 16, "{stats:?}");
    drop(handle);
    drop(worker);
}

#[test]
fn a_prefix_is_found_with_its_rows() {
    let (_worker, handle) = start(small());
    let tokens = prompt(70, 5);
    assert_eq!(ask(&handle, &tokens, 5), 0);
    // the same prompt and more: its 8 full blocks are found, and the rows in them are read
    let longer = [&tokens[..], &prompt(21, 9)[..]].concat();
    assert_eq!(ask(&handle, &longer, 6), 64);
    // decoding alone for long enough that steps are sent ahead of their tokens
    assert_eq!(ask(&handle, &longer, 40), 88);
}

#[test]
fn rows_leave_memory_and_come_back_from_the_disk_with_their_blocks() {
    let dir = std::env::temp_dir().join(format!("mlx-rt-selected-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let tokens = prompt(70, 5);
    let longer = [&tokens[..], &prompt(20, 9)[..]].concat();
    {
        let disk = DiskTier::open(&dir, 1 << 24).unwrap();
        // 16 blocks and no more: the next requests take the first one's cached blocks
        let (_worker, handle) = start(BatcherOptions { max_blocks: 16, disk: Some(disk.clone()), ..small() });
        assert_eq!(ask(&handle, &tokens, 5), 0);
        ask(&handle, &prompt(100, 1), 20);
        ask(&handle, &prompt(100, 2), 20);
        assert!(disk.len() >= 8, "{} files", disk.len());
        // the 8 full blocks of the first 70 tokens came back from the disk
        assert_eq!(ask(&handle, &longer, 6), 64);
        assert!(handle.stats().restored_blocks >= 8, "{:?}", handle.stats());
    }
    // another batcher, later, with the same directory
    let disk = DiskTier::open(&dir, 1 << 24).unwrap();
    let (_worker, handle) = start(BatcherOptions { disk: Some(disk), ..small() });
    let cached = ask(&handle, &longer, 6);
    assert!(cached >= 64 && cached % 8 == 0, "{cached} cached");
    drop(handle);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The same model with rows of another shape: its blocks are not this model's.
struct Wider;

impl BatchModel for Wider {
    fn layers(&self) -> Vec<LayerCache> {
        let mut layers = Indexed.layers();
        layers[1] = LayerCache::Rows { shape: vec![2], dtype: Dtype::Float32, every: 1 };
        layers
    }

    fn fingerprint(&self) -> [u8; 16] {
        Indexed.fingerprint()
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let count = batch.len() as i32;
        let zeros = Array::zeros(&[count, 1, DIM], Dtype::Float32)?;
        cache.attend(0, &zeros, &zeros, &zeros, &Attend::new(1.0))?;
        Array::zeros(&[batch.samples() as i32, VOCABULARY], Dtype::Float32)
    }
}

#[test]
fn blocks_written_with_other_rows_are_not_installed() {
    let dir = std::env::temp_dir().join(format!("mlx-rt-selected-layout-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let tokens = prompt(70, 5);
    {
        let disk = DiskTier::open(&dir, 1 << 24).unwrap();
        let (_worker, handle) = start(BatcherOptions { disk: Some(disk), ..small() });
        assert_eq!(ask(&handle, &tokens, 3), 0);
    }
    // a model of the same fingerprint whose rows have another shape finds the files and reads
    // the prompt itself
    let disk = DiskTier::open(&dir, 1 << 24).unwrap();
    assert!(disk.len() >= 8, "{} files", disk.len());
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Wider)).unwrap();
    let handle = Batcher::spawn(&worker, model, BatcherOptions { disk: Some(disk), ..small() }).unwrap();
    let mut generation = handle.submit(Request::new(tokens.clone(), 2)).unwrap();
    assert_eq!(generation.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>().len(), 2);
    assert_eq!(generation.cached(), Some(0));
    assert_eq!(handle.stats().restored_blocks, 0);
    drop(handle);
    let _ = std::fs::remove_dir_all(&dir);
}
