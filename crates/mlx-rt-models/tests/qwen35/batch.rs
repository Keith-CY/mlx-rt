//! The library's batcher on the small model of the repository (four layers, random weights,
//! quantized like the real checkpoint; three gated delta layers and one attention layer): every
//! request gets the tokens it gets alone, greedy, with the prompt read at once and one token per
//! step, while others join and leave, with prompts read in chunks between other sequences' decode
//! steps, and with prefixes found in the cache, at snapshots of the state kept at the end of a
//! chunk or inside it. Scores match within the rounding of products whose kernel depends on the
//! number of rows (see tests/qwen35/prefill.rs); the tokens are the same.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlx_rt::serve::{
    Ask, BatchHandle, Batcher, BatcherOptions, DiskTier, HookRow, LogitsHook, Proposer, Request, Speculation,
};
use mlx_rt::{
    eval_all, load_safetensors, weights_fingerprint, Array, ChunkSize, Cx, Dtype, Error, Parameters, Params, Priority,
    QuantizationConfig, Result, Step, Worker,
};
use mlx_rt_models::qwen35::model::{token_ids, Cache, Config, Model};
use mlx_rt_models::qwen35::served::Served;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen35/reference");

fn load(file: &str) -> Result<Model> {
    let (mut arrays, mut metadata) = load_safetensors(format!("{DIR}/{file}"))?;
    arrays.retain(|name, _| !name.starts_with("ref."));
    let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
    let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
    let model = Model::new(&Config::from_json(&config)?, &params)?;
    params.finish()?;
    model.eval()?;
    Ok(model)
}

/// Greedy tokens and the scores they were picked from, the prompt read at once.
fn alone(model: &Model, prompt: &[u32], count: usize) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
    let mut cache = Cache::new(&model.config);
    let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    let mut logits = model.next_logits(&token_ids(&ids)?, &mut cache)?;
    let (mut tokens, mut scores) = (Vec::new(), Vec::new());
    for _ in 0..count {
        let mut arrays = cache.arrays();
        arrays.push(&logits);
        eval_all(&arrays)?;
        let row = logits.astype(Dtype::Float32)?.to_vec_f32()?;
        let token = logits.argmax(Some(-1), false)?.item::<u32>()?;
        tokens.push(token);
        scores.push(row);
        logits = model.next_logits(&token_ids(&[token as i32])?, &mut cache)?;
    }
    Ok((tokens, scores))
}

/// The scores of every row, by request and index.
type Scores = Arc<Mutex<HashMap<(u64, usize), Vec<f32>>>>;

struct Record(Scores);

impl LogitsHook for Record {
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> Result<Array> {
        let all = logits.astype(Dtype::Float32)?.to_vec_f32()?;
        let width = all.len() / rows.len();
        let mut seen = self.0.lock().unwrap();
        for (i, row) in rows.iter().enumerate() {
            seen.insert((row.request, row.generated), all[i * width..(i + 1) * width].to_vec());
        }
        Ok(logits)
    }
}

fn prompt(length: usize, seed: u32) -> Vec<u32> {
    (0..length as u32).map(|i| (i * 31 + seed * 17 + 3) % 256).collect()
}

fn serve(file: &str, options: BatcherOptions) -> (Worker, BatchHandle, Scores) {
    let worker = Worker::spawn("batch").unwrap();
    let path = file.to_string();
    let model = worker.own(move || Served::new(load(&path)?, weights_fingerprint(format!("{DIR}/{path}"))?)).unwrap();
    let scores = Arc::new(Mutex::new(HashMap::new()));
    let options = BatcherOptions { hook: Some(Box::new(Record(scores.clone()))), ..options };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle, scores)
}

fn check(file: &str, tolerance: f32, options: BatcherOptions) {
    let (worker, handle, scores) = serve(file, options);
    let requests: Vec<(Vec<u32>, usize)> =
        (0..8).map(|i| (prompt([1, 5, 33, 64, 100, 17, 130, 2][i], i as u32), 4 + (i * 7) % 13)).collect();
    let model_file = file.to_string();
    let expected: Vec<(Vec<u32>, Vec<Vec<f32>>)> = {
        let requests = requests.clone();
        worker.run(move || {
            let model = load(&model_file)?;
            requests.iter().map(|(p, n)| alone(&model, p, *n)).collect::<Result<Vec<_>>>()
        })
    }
    .unwrap();
    let threads: Vec<_> = requests
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, (tokens, count))| {
            let handle = handle.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(2 * i as u64));
                let generation = handle.submit(Request::new(tokens, count as u32)).unwrap();
                let id = generation.id();
                (id, generation.map(|t| t.unwrap()).collect::<Vec<u32>>())
            })
        })
        .collect();
    let mut worst = 0.0f32;
    for (i, thread) in threads.into_iter().enumerate() {
        let (id, got) = thread.join().unwrap();
        let (tokens, rows) = &expected[i];
        assert_eq!(&got, tokens, "request {i} ({file})");
        let seen = scores.lock().unwrap();
        for (n, row) in rows.iter().enumerate() {
            let batched = &seen[&(id, n)];
            let error = row.iter().zip(batched).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            worst = worst.max(error);
        }
    }
    println!("{file}: largest difference in the scores {worst:e}");
    assert!(worst <= tolerance, "{file}: scores off by {worst}");

    // the same prompts again: their prefixes are found, at the snapshot kept at the end of each
    // prompt's last full block, and give the same tokens
    let (tokens, count) = requests[6].clone();
    let mut again = handle.submit(Request::new(tokens, count as u32)).unwrap();
    let got: Vec<u32> = again.by_ref().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected[6].0);
    assert_eq!(again.cached(), Some(128), "130 prompt tokens: four full blocks of 32 before the last token");
    drop(handle);
}

#[test]
fn batched_greedy_tokens_are_those_of_each_sequence_alone() {
    check("tiny_f32.safetensors", 1e-4, BatcherOptions::default());
    check("tiny_bf16.safetensors", 5e-2, BatcherOptions::default());
}

#[test]
fn prompts_read_in_chunks_between_decode_steps() {
    // chunks of 16: prompts take several steps, mixed with other sequences' decoding
    let options = BatcherOptions { step: ChunkSize::Fixed(16), ..BatcherOptions::default() };
    check("tiny_f32.safetensors", 1e-4, options);
    // and in two forward passes per step, decoding apart from prompts
    let options = BatcherOptions { step: ChunkSize::Fixed(16), mixed: false, ..BatcherOptions::default() };
    check("tiny_f32.safetensors", 1e-4, options);
}

#[test]
fn snapshots_kept_inside_a_chunk_resume_prompts() {
    // prompts read in one chunk, with a snapshot every block: the gated delta layers keep their
    // state at 32, 64, 96 and 128 in the pass that reads 130 tokens
    let options = BatcherOptions { step: ChunkSize::Fixed(512), snapshot_every: Some(1), ..BatcherOptions::default() };
    let (worker, handle, _) = serve("tiny_f32.safetensors", options);
    let model = load("tiny_f32.safetensors").unwrap();
    let (first, second) = (prompt(130, 8), prompt(130, 10));
    // two read in the same step, as one batch: hold the worker until both are there
    let gate = Arc::new(std::sync::Barrier::new(2));
    let held = gate.clone();
    let blocker = worker.spawn_task(Priority::Interactive, move |_| {
        held.wait();
        std::thread::sleep(Duration::from_millis(50));
        Ok(Step::Done(()))
    });
    gate.wait();
    let together: Vec<_> =
        [&first, &second].iter().map(|tokens| handle.submit(Request::new(tokens.to_vec(), 9)).unwrap()).collect();
    blocker.wait().unwrap();
    for (tokens, generation) in [&first, &second].into_iter().zip(together) {
        let got: Vec<u32> = generation.map(|t| t.unwrap()).collect();
        assert_eq!(got, alone(&model, tokens, 9).unwrap().0);
    }
    // a prompt that shares the first 100 tokens resumes at 96, the two again at 128
    let shared = [&first[..100], &prompt(40, 9)[..]].concat();
    for (tokens, cached) in [(&shared, 96), (&first, 128), (&second, 128)] {
        let mut generation = handle.submit(Request::new(tokens.clone(), 9)).unwrap();
        let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
        assert_eq!(got, alone(&model, tokens, 9).unwrap().0, "resumed at {cached}");
        assert_eq!(generation.cached(), Some(cached));
    }
}

#[test]
fn preempted_sequences_give_the_same_tokens() {
    let options = BatcherOptions {
        block_size: 16,
        blocks: 8,
        max_blocks: 12,
        step: ChunkSize::Fixed(32),
        ..BatcherOptions::default()
    };
    let (_worker, handle, _) = serve("tiny_f32.safetensors", options);
    let model = load("tiny_f32.safetensors").unwrap();
    let requests: Vec<(Vec<u32>, usize)> = (0..5).map(|i| (prompt(20 + 15 * i, i as u32), 30)).collect();
    let generations: Vec<_> =
        requests.iter().map(|(p, n)| handle.submit(Request::new(p.clone(), *n as u32)).unwrap()).collect();
    for ((tokens, count), generation) in requests.iter().zip(generations) {
        let got: Vec<u32> = generation.map(|t| t.unwrap()).collect();
        assert_eq!(got, alone(&model, tokens, *count).unwrap().0);
    }
    assert!(handle.stats().preempted > 0, "{:?}", handle.stats());
}

#[test]
fn prefixes_come_back_from_the_disk_after_a_restart() {
    let dir = std::env::temp_dir().join(format!("mlx-rt-qwen35-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = load("tiny_f32.safetensors").unwrap();
    let (tokens, count) = (prompt(130, 6), 7);
    let want = alone(&model, &tokens, count).unwrap().0;
    for round in 0..2 {
        let disk = DiskTier::open(&dir, 1 << 28).unwrap();
        let options = BatcherOptions { disk: Some(disk.clone()), ..BatcherOptions::default() };
        let (worker, handle, _) = serve("tiny_f32.safetensors", options);
        let mut generation = handle.submit(Request::new(tokens.clone(), count as u32)).unwrap();
        let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
        assert_eq!(got, want, "round {round}");
        // the second time, four full blocks and the state at their end came from the disk
        assert_eq!(generation.cached(), Some(if round == 0 { 0 } else { 128 }));
        drop(handle);
        // the batcher ends, and writes its cached blocks
        let start = Instant::now();
        while disk.len() < 4 {
            assert!(start.elapsed() < Duration::from_secs(10), "{} files", disk.len());
            std::thread::sleep(Duration::from_millis(10));
            disk.flush();
        }
        drop(worker);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tokens_are_the_same_when_decoding_steps_go_ahead() {
    // no logits hook: decoding steps are built on the tokens of the step before while it runs
    let worker = Worker::spawn("ahead").unwrap();
    let model = worker
        .own(|| Served::new(load("tiny_f32.safetensors")?, weights_fingerprint(format!("{DIR}/tiny_f32.safetensors"))?))
        .unwrap();
    let handle = Batcher::spawn(&worker, model, BatcherOptions::default()).unwrap();
    let alone_model = load("tiny_f32.safetensors").unwrap();
    let requests: Vec<(Vec<u32>, usize)> = (0..6).map(|i| (prompt(3 + 23 * i, 40 + i as u32), 20 + 9 * i)).collect();
    let threads: Vec<_> = requests
        .iter()
        .cloned()
        .map(|(tokens, count)| {
            let handle = handle.clone();
            std::thread::spawn(move || {
                handle.submit(Request::new(tokens, count as u32)).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
            })
        })
        .collect();
    for ((tokens, count), thread) in requests.iter().zip(threads) {
        assert_eq!(thread.join().unwrap(), alone(&alone_model, tokens, *count).unwrap().0);
    }
    assert!(handle.stats().ahead > 0, "{:?}", handle.stats());
}

/// The batcher's counters once the step that sent the last token has ended.
fn settled(handle: &BatchHandle) -> mlx_rt::serve::BatchStats {
    let start = Instant::now();
    loop {
        let stats = handle.stats();
        if (stats.running == 0 && stats.steps > 0) || start.elapsed() > Duration::from_secs(10) {
            return stats;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn snapshots_inside_a_piece_resume_like_those_at_its_end() {
    // a prompt of 200 tokens read in one piece, with a snapshot every block of 16: twelve of
    // them, at 16 to 192, all inside the piece
    let options = BatcherOptions {
        block_size: 16,
        snapshot_every: Some(1),
        step: ChunkSize::Fixed(4096),
        ..BatcherOptions::default()
    };
    let (_worker, handle, scores) = serve("tiny_f32.safetensors", options);
    let model = load("tiny_f32.safetensors").unwrap();
    let first = prompt(200, 1);
    let got: Vec<u32> = handle.submit(Request::new(first.clone(), 4)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got, alone(&model, &first, 4).unwrap().0);
    let stats = settled(&handle);
    assert_eq!(stats.snapshots, 12, "{stats:?}");
    // every prefix of it that ends at a block resumes there, with the state the snapshot kept
    for shared in [16, 100, 192] {
        let mut tokens = first[..shared].to_vec();
        tokens.extend(prompt(60, 9 + shared as u32));
        let (want, rows) = alone(&model, &tokens, 4).unwrap();
        let mut generation = handle.submit(Request::new(tokens, 4)).unwrap();
        let id = generation.id();
        let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
        assert_eq!(got, want, "{shared} tokens shared");
        assert_eq!(generation.cached(), Some(shared / 16 * 16), "{shared} tokens shared");
        let seen = scores.lock().unwrap();
        for (n, row) in rows.iter().enumerate() {
            let error = row.iter().zip(&seen[&(id, n)]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(error <= 1e-4, "{shared} tokens shared: scores off by {error}");
        }
    }
}

/// Proposes the tokens a request gets alone, known in advance, with one of them wrong at a place
/// that moves from call to call: every number of accepted tokens comes up, all of them included.
struct Known {
    answers: HashMap<Vec<u32>, Vec<u32>>,
    calls: usize,
}

impl Proposer for Known {
    fn propose(&mut self, _cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        let mut proposals = Vec::new();
        for ask in asks {
            self.calls += 1;
            let Some(answer) = self.answers.get(&ask.tokens[..ask.prompt]) else {
                proposals.push(Vec::new());
                continue;
            };
            let done = ask.tokens.len() - ask.prompt;
            let mut next: Vec<u32> = answer.iter().skip(done).take(ask.most).copied().collect();
            if let Some(token) = next.get_mut(self.calls % (ask.most + 2)) {
                *token = (*token + 1) % 256;
            }
            proposals.push(next);
        }
        Ok(proposals)
    }
}

#[test]
fn proposed_tokens_leave_the_state_where_the_accepted_ones_end() {
    // the gated delta layers read a span of proposed tokens and are set back to the state after
    // the last accepted one; the state at the end of a block, kept when a span ending there is
    // accepted in full, resumes a later prompt
    let model = load("tiny_f32.safetensors").unwrap();
    let requests: Vec<(Vec<u32>, usize)> = (0..5).map(|i| (prompt(5 + 9 * i, 70 + i as u32), 40 + 3 * i)).collect();
    let expected: Vec<Vec<u32>> = requests.iter().map(|(p, n)| alone(&model, p, *n).unwrap().0).collect();
    let answers = requests.iter().map(|(p, _)| p.clone()).zip(expected.iter().cloned()).collect();
    let proposer = Box::new(Known { answers, calls: 0 });
    let speculation = Speculation { proposer, max_tokens: 6, step_tokens: 64, adaptive: false };
    let options = BatcherOptions {
        block_size: 16,
        snapshot_every: Some(1),
        speculation: Some(speculation),
        ..BatcherOptions::default()
    };
    let worker = Worker::spawn("proposed").unwrap();
    let served = worker
        .own(|| Served::new(load("tiny_f32.safetensors")?, weights_fingerprint(format!("{DIR}/tiny_f32.safetensors"))?))
        .unwrap();
    let handle = Batcher::spawn(&worker, served, options).unwrap();
    let threads: Vec<_> = requests
        .iter()
        .cloned()
        .map(|(tokens, count)| {
            let handle = handle.clone();
            std::thread::spawn(move || {
                let mut request = Request::new(tokens, count as u32);
                request.speculate = 6;
                handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
            })
        })
        .collect();
    for (i, thread) in threads.into_iter().enumerate() {
        assert_eq!(thread.join().unwrap(), expected[i], "request {i}");
    }
    let stats = settled(&handle);
    assert!(stats.accepted > 0 && stats.accepted < stats.proposed, "{stats:?}");
    // the last request's prompt and answer, 41 + 52 tokens: a later prompt of its first 85
    // tokens and others resumes at 80, the last block end among the generated tokens
    let (first, _) = &requests[4];
    let mut tokens = [&first[..], &expected[4][..]].concat()[..85].to_vec();
    tokens.extend(prompt(12, 5));
    let want = alone(&model, &tokens, 6).unwrap().0;
    let mut generation = handle.submit(Request::new(tokens, 6)).unwrap();
    let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
    assert_eq!(got, want);
    assert_eq!(generation.cached(), Some(80));
}
