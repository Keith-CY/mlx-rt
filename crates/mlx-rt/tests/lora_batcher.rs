//! Requests with different adapters in one batcher, on the model of tests/batcher.rs with a
//! layer adapters can change: the value a position keeps is its token through that layer, the
//! identity for the model as it is and `1 + k` times the token with adapter `k`. The next token is
//! the sum of the sequence's values modulo the vocabulary, so a request gets the right tokens only
//! if every one of its positions went through its own adapter, in its step and in the cache.
use std::time::Duration;

use mlx_rt::lora::{AdaptedLinear, Adapter, AdapterRef, AdapterSet};
use mlx_rt::serve::{
    Attend, Batch, BatchHandle, BatchModel, Batcher, BatcherOptions, CacheView, DiskTier, LayerCache, Request,
};
use mlx_rt::{Array, ChunkSize, Cx, Dtype, Linear, Owned, Result, Worker};

const VOCABULARY: i32 = 61;
const DIM: i32 = 32;

struct Scaled {
    adapters: AdapterSet,
    value: AdaptedLinear,
}

impl Scaled {
    fn new() -> Result<Scaled> {
        let adapters = AdapterSet::new();
        let value = adapters.linear("value", Linear::new(Array::eye(DIM, DIM, 0, Dtype::Float32)?, None))?;
        Ok(Scaled { adapters, value })
    }
}

/// The adapter that multiplies the token by `1 + k`, as matrices of rank `rank`.
fn times(k: u8, rank: i32) -> Result<Adapter> {
    let mut a = vec![0f32; (DIM * rank) as usize];
    let mut b = vec![0f32; (rank * DIM) as usize];
    (a[0], b[0]) = (1.0, k as f32);
    Adapter::new([k; 16]).lora("value", Array::from_f32(&a, &[DIM, rank])?, Array::from_f32(&b, &[rank, DIM])?, 1.0)
}

impl BatchModel for Scaled {
    fn layers(&self) -> Vec<LayerCache> {
        vec![LayerCache::Attention { kv_heads: 1, head_dim: DIM, dtype: Dtype::Float32, window: None }]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [9; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let count = batch.len() as i32;
        let tokens = batch.tokens()?.astype(Dtype::Float32)?.reshape(&[count, 1])?;
        // the token in the first feature, the rest zeros, through the layer with each row's adapter
        let mask: Vec<f32> = (0..DIM).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let rows = self.adapters.rows(&batch.token_adapters())?;
        assert_eq!(rows.is_none(), !batch.has_adapters());
        let values = self.value.forward(&tokens.mul(&Array::from_f32(&mask, &[1, DIM])?)?, &rows)?;
        let values = values.reshape(&[count, 1, DIM])?;
        let queries = Array::zeros(&[count, 1, DIM], Dtype::Float32)?;
        let mean = cache.attend(0, &queries, &values, &values, &Attend::new(1.0))?;
        let positions = batch.positions()?.astype(Dtype::Float32)?.add_scalar(1.0)?;
        let sum = mean.reshape(&[count, DIM])?.range(1, 0..1)?.reshape(&[count])?.mul(&positions)?.round(0)?;
        let next = sum.take(batch.sample_rows()?, 0)?;
        let next = next.sub(&next.div(&Array::scalar(VOCABULARY as f32)?)?.floor()?.mul_scalar(VOCABULARY as f32)?)?;
        let ids = Array::arange(0.0, VOCABULARY as f64, 1.0, Dtype::Float32)?.reshape(&[1, VOCABULARY])?;
        ids.eq(&next.reshape(&[-1, 1])?)?.astype(Dtype::Float32)?.mul_scalar(30.0)
    }
}

/// What a request whose values are `times` its tokens gets.
fn expected(prompt: &[u32], count: usize, times: u64) -> Vec<u32> {
    let mut sum: u64 = prompt.iter().map(|&t| t as u64).sum();
    let mut out = Vec::new();
    for _ in 0..count {
        let next = (times * sum % VOCABULARY as u64) as u32;
        out.push(next);
        sum += next as u64;
    }
    out
}

fn prompt(length: usize, seed: u32) -> Vec<u32> {
    (0..length as u32).map(|i| (i * 7 + seed * 13) % VOCABULARY as u32).collect()
}

/// In the order they are to go: the worker ends when the batcher's handle is gone.
struct Served {
    handle: BatchHandle,
    /// Adapters 1, 2 and 3: the second of rank 2, the others of rank 1
    adapters: Vec<AdapterRef>,
    model: Owned<Scaled>,
    worker: Worker,
}

fn start() -> Served {
    start_with(options())
}

fn options() -> BatcherOptions {
    BatcherOptions { block_size: 8, step: ChunkSize::Fixed(24), blocks: 64, ..BatcherOptions::default() }
}

fn start_with(options: BatcherOptions) -> Served {
    let worker = Worker::spawn("adapters").unwrap();
    let model = worker.own(Scaled::new).unwrap();
    let adapters = worker
        .run_with(&model, |model| {
            (1..=3u8).map(|k| model.adapters.insert(times(k, 1 + (k == 2) as i32)?)).collect::<Result<Vec<_>>>()
        })
        .unwrap();
    let handle = Batcher::spawn(&worker, model.clone(), options).unwrap();
    Served { worker, model, handle, adapters }
}

fn request(tokens: &[u32], count: u32, adapter: Option<&AdapterRef>) -> Request {
    let mut request = Request::new(tokens.to_vec(), count);
    request.adapter = adapter.cloned();
    request
}

/// The adapter of request `i` and what it multiplies by: none, then adapters 1 to 3.
fn pick(served: &Served, i: usize) -> (Option<&AdapterRef>, u64) {
    match i % 4 {
        0 => (None, 1),
        k => (Some(&served.adapters[k - 1]), 1 + k as u64),
    }
}

#[test]
fn requests_with_different_adapters_share_the_steps() {
    let served = start();
    std::thread::scope(|scope| {
        for i in 0..12usize {
            let served = &served;
            scope.spawn(move || {
                // arrivals spread over the steps of the others
                std::thread::sleep(Duration::from_millis(3 * i as u64));
                let tokens = prompt(1 + i * 4, i as u32);
                let count = 3 + (i * 5) % 17;
                let (adapter, times) = pick(served, i);
                let generation = served.handle.submit(request(&tokens, count as u32, adapter)).unwrap();
                let got: Vec<u32> = generation.map(|t| t.unwrap()).collect();
                assert_eq!(got, expected(&tokens, count, times), "request {i}");
            });
        }
    });
    // the same requests one at a time: what each gets alone
    for i in 0..12usize {
        let tokens = prompt(1 + i * 4, 20 + i as u32);
        let (adapter, times) = pick(&served, i);
        let got: Vec<u32> = served.handle.submit(request(&tokens, 5, adapter)).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(&tokens, 5, times), "request {i} alone");
    }
}

#[test]
fn a_prefix_is_found_only_by_requests_with_its_adapter() {
    let served = start();
    let (first, second) = (&served.adapters[0], &served.adapters[1]);
    let run = |tokens: &[u32], count: usize, adapter: Option<&AdapterRef>, times: u64| {
        let mut generation = served.handle.submit(request(tokens, count as u32, adapter)).unwrap();
        let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(tokens, count, times), "{adapter:?}");
        (got, generation.cached().unwrap())
    };
    let tokens = prompt(40, 5);
    let (got, cached) = run(&tokens, 5, Some(first), 2);
    assert_eq!(cached, 0);
    // the same prompt and more, with the same adapter: its full blocks are found
    let mut longer = tokens.clone();
    longer.extend(&got[..4]);
    longer.extend(prompt(10, 9));
    // 40 prompt tokens and 4 of the 5 generated were in the cache: 5 full blocks of 8
    assert_eq!(run(&longer, 6, Some(first), 2).1, 40);
    // the prompt with another adapter, and with none: nothing of it is found, and the tokens are
    // those of the request's own adapter, which the first adapter's blocks would not give
    assert_eq!(run(&longer, 6, Some(second), 3).1, 0);
    assert_eq!(run(&longer, 6, None, 1).1, 0);
    // each finds what it left itself: 54 prompt tokens, 6 full blocks before the last token
    assert_eq!(run(&longer, 6, Some(second), 3).1, 48);
    assert_eq!(run(&longer, 6, None, 1).1, 48);
    assert_eq!(run(&longer, 6, Some(first), 2).1, 48);
    // a salt still separates requests with one adapter
    let mut salted = request(&longer, 2, Some(first));
    salted.cache_salt = Some([1; 16]);
    let mut generation = served.handle.submit(salted).unwrap();
    assert_eq!(generation.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&longer, 2, 2));
    assert_eq!(generation.cached(), Some(0));
}

#[test]
fn adapters_are_loaded_and_unloaded_while_requests_run() {
    let Served { worker, model, handle, mut adapters } = start();
    let first = adapters.remove(0);
    let tokens = prompt(20, 1);
    let mut running = handle.submit(request(&tokens, 40, Some(&first))).unwrap();
    let mut got: Vec<u32> = running.by_ref().take(3).map(|t| t.unwrap()).collect();
    // a fourth adapter comes while the request runs, and a request with it joins
    let fourth = worker.run_with(&model, |model| model.adapters.insert(times(4, 3)?)).unwrap();
    let other = prompt(9, 2);
    let joined = handle.submit(request(&other, 12, Some(&fourth))).unwrap();
    // the first is removed: the request that runs with it holds it, so it stays until that ends
    let released = worker.run_with(&model, move |model| model.adapters.remove(first)).unwrap();
    assert!(!released);
    assert_eq!(worker.run_with(&model, |model| Ok(model.adapters.len())).unwrap(), 4);
    got.extend(running.map(|t| t.unwrap()));
    assert_eq!(got, expected(&tokens, 40, 2));
    assert_eq!(joined.map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&other, 12, 5));
    // the next step after it has ended lets the adapter go
    for _ in 0..200 {
        if handle.stats().running == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let again: Vec<u32> = handle.submit(request(&other, 3, None)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(again, expected(&other, 3, 1));
    assert_eq!(worker.run_with(&model, |model| Ok(model.adapters.len())).unwrap(), 3);
    // the others are as they were
    let got: Vec<u32> = handle.submit(request(&other, 4, Some(&adapters[1]))).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&other, 4, 4));
}

#[test]
fn blocks_in_files_are_found_only_by_their_adapter() {
    let dir = std::env::temp_dir().join(format!("mlx-rt-lora-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let tokens = prompt(40, 3);
    let run = |served: &Served, adapter: Option<&AdapterRef>, times: u64| {
        let mut generation = served.handle.submit(request(&tokens, 5, adapter)).unwrap();
        let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(&tokens, 5, times), "{adapter:?}");
        generation.cached().unwrap()
    };
    let first_id = {
        let disk = DiskTier::open(&dir, 1 << 24).unwrap();
        let served = start_with(BatcherOptions { disk: Some(disk), ..options() });
        // the first adapter reads the prompt; the batcher writes its blocks as it ends
        assert_eq!(run(&served, Some(&served.adapters[0]), 2), 0);
        served.adapters[0].id()
    };
    // another batcher, later, with the same directory, a model of the same fingerprint and its
    // own set of adapters
    let disk = DiskTier::open(&dir, 1 << 24).unwrap();
    assert!(disk.len() >= 5, "{} files", disk.len());
    let served = start_with(BatcherOptions { disk: Some(disk.clone()), ..options() });
    // an adapter of other values, as one loaded later under the first one's name would be: the
    // first one's blocks are not its own, and its tokens are not what they would give
    let other = served.worker.run_with(&served.model, |model| model.adapters.insert(times(6, 1)?)).unwrap();
    assert_eq!(run(&served, Some(&other), 7), 0);
    // nor the model's as it is, nor another adapter's
    assert_eq!(run(&served, None, 1), 0);
    assert_eq!(run(&served, Some(&served.adapters[1]), 3), 0);
    assert_eq!(disk.bytes_read(), 0);
    // the adapter of the same values, another object with another number in another set, finds
    // them: the 4 full blocks before the prompt's last token
    let again = &served.adapters[0];
    assert_ne!(again.id(), first_id);
    assert_eq!(run(&served, Some(again), 2), 32);
    assert!(disk.bytes_read() > 0);
    drop(served);
    let _ = std::fs::remove_dir_all(&dir);
}
