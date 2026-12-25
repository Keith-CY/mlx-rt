//! The library's batcher on the small Qwen4 of `common.rs`: every request gets the tokens it gets
//! read alone, greedy, while others join and leave, with prompts read in chunks between other
//! sequences' decode steps, and with prefixes found in the cache at snapshots of the state kept
//! at the end of a chunk or inside it. The model reads its token ids on the host (the rows of the
//! n-gram table) and the tokens before each span: both through the batcher here.
#![allow(clippy::ptr_arg)]
#[path = "common.rs"]
mod common;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{Alone, Names};
use mlx_rt::serve::{BatchHandle, BatchModel, Batcher, BatcherOptions, HookRow, LogitsHook, Request};
use mlx_rt::{weights_fingerprint, Array, ChunkSize, Dtype, Parameters, Result, Worker};
use mlx_rt_models::qwen4::served::Served;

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

fn options() -> BatcherOptions {
    BatcherOptions { block_size: common::BLOCK, ..BatcherOptions::default() }
}

fn serve(dir: &PathBuf, options: BatcherOptions, record: bool) -> (Worker, BatchHandle, Scores) {
    let worker = Worker::spawn("batch").unwrap();
    let path = dir.clone();
    let model = worker
        .own(move || {
            let served = Served::new(common::load(&path)?, weights_fingerprint(&path)?)?;
            assert!(served.reads_token_ids());
            assert_eq!(served.history(), 2);
            Ok(served)
        })
        .unwrap();
    let scores = Arc::new(Mutex::new(HashMap::new()));
    let hook: Option<Box<dyn LogitsHook>> = record.then(|| Box::new(Record(scores.clone())) as Box<dyn LogitsHook>);
    let handle = Batcher::spawn(&worker, model, BatcherOptions { hook, ..options }).unwrap();
    (worker, handle, scores)
}

fn check(test: &str, dtype: Dtype, tolerance: f32, options: BatcherOptions, record: bool) {
    let dir = common::write(test, dtype, Names::Vlm { separate: true });
    let (worker, handle, scores) = serve(&dir, options, record);
    // prompts on both sides of the positions every query reads whole
    let requests: Vec<(Vec<u32>, usize)> =
        (0..8).map(|i| (common::prompt([1, 5, 33, 64, 100, 17, 130, 2][i], i as u32), 4 + (i * 7) % 13)).collect();
    let expected: Vec<(Vec<u32>, Vec<Vec<f32>>)> = {
        let (requests, dir) = (requests.clone(), dir.clone());
        worker.run(move || {
            let model = common::load(&dir)?;
            requests.iter().map(|(p, n)| Alone::greedy(&model, p, p.len(), *n)).collect::<Result<Vec<_>>>()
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
    // In float32 the tokens are the same. In bfloat16 the scores of a model of random weights
    // are close to each other and their rounding depends on what else is in the step, so two
    // tokens whose scores are within the tolerance may swap: the scores are compared up to the
    // first such place, where the token picked alone must be as good as the batcher's.
    let exact = dtype == Dtype::Float32;
    let mut worst = 0.0f32;
    for (i, thread) in threads.into_iter().enumerate() {
        let (id, got) = thread.join().unwrap();
        let (tokens, rows) = &expected[i];
        if exact {
            assert_eq!(&got, tokens, "request {i} ({test})");
        }
        let seen = scores.lock().unwrap();
        for (n, row) in rows.iter().enumerate().filter(|_| record) {
            let batched = &seen[&(id, n)];
            worst = worst.max(common::worst(row, batched));
            if got[n] != tokens[n] {
                let best = batched.iter().copied().fold(f32::MIN, f32::max);
                let gap = best - batched[tokens[n] as usize];
                assert!(gap <= tolerance, "request {i} ({test}): token {n} differs, by a gap of {gap}");
                break;
            }
        }
    }
    println!("{test}: largest difference in the scores {worst:e}");
    assert!(worst <= tolerance, "{test}: scores off by {worst}");
    // the longest prompt again: its prefix is found at the snapshot kept at the end of its last
    // full block, and gives the same tokens
    let (tokens, count) = requests[6].clone();
    let mut again = handle.submit(Request::new(tokens, count as u32)).unwrap();
    let got: Vec<u32> = again.by_ref().map(|t| t.unwrap()).collect();
    if exact {
        assert_eq!(got, expected[6].0);
    }
    assert_eq!(again.cached(), Some(128), "130 prompt tokens: sixteen full blocks of 8 before the last token");
    drop(handle);
    drop(worker);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn batched_greedy_tokens_are_those_of_each_sequence_alone() {
    check("batch-f32", Dtype::Float32, 2e-3, options(), true);
    check("batch-bf16", Dtype::Bfloat16, 0.5, options(), true);
}

#[test]
fn prompts_read_in_chunks_between_decode_steps() {
    // chunks of 16: prompts take several steps, mixed with other sequences' decoding
    check("chunks", Dtype::Float32, 2e-3, BatcherOptions { step: ChunkSize::Fixed(16), ..options() }, true);
    // and in two forward passes per step, decoding apart from prompts
    let apart = BatcherOptions { step: ChunkSize::Fixed(16), mixed: false, ..options() };
    check("chunks-apart", Dtype::Float32, 2e-3, apart, true);
}

/// Without a hook the batcher builds decode steps ahead for the models that let it; this one
/// reads its token ids on the host and is given every step's ids there.
#[test]
fn decode_steps_without_a_hook() {
    check("no-hook", Dtype::Float32, 0.0, options(), false);
}

/// A prompt with an image whose tokens are placed by rows and columns, through the batcher: read
/// in steps that end inside the image, with a snapshot every block, it gives the tokens it gives
/// read alone in one piece, and again resumed from the blocks kept, the image's among them.
#[test]
fn an_image_cut_by_steps_reads_as_in_one_piece() {
    use mlx_rt::serve::{Media, Placement};
    use mlx_rt::{random, Priority, Step};
    use mlx_rt_models::qwen4::image::grid_places;

    let dir = common::write("image", Dtype::Float32, Names::Vlm { separate: true });
    let prompt = common::prompt(61, 3);
    // 4 rows of 6 tokens at positions 13 to 36: neither end at a block's
    let (start, rows, columns) = (13usize, 4usize, 6usize);
    let places = grid_places(rows, columns);
    let values: Vec<f32> = {
        let count = (rows * columns) as i32;
        Worker::spawn("values")
            .unwrap()
            .run(move || {
                random::normal(&[count, common::HIDDEN], Dtype::Float32, 0.0, 0.5, Some(&random::key(21)?))?
                    .to_vec_f32()
            })
            .unwrap()
    };
    for (name, options) in [
        ("steps of a block", BatcherOptions { step: ChunkSize::Fixed(8), snapshot_every: Some(1), ..options() }),
        ("steps of 20", BatcherOptions { step: ChunkSize::Fixed(20), snapshot_every: Some(1), ..options() }),
        (
            "exact resume",
            BatcherOptions { step: ChunkSize::Fixed(20), snapshot_every: Some(2), exact_resume: true, ..options() },
        ),
        ("one step", BatcherOptions { step: ChunkSize::Fixed(512), snapshot_every: Some(1), ..options() }),
    ] {
        let (worker, handle, _) = serve(&dir, options, false);
        let expected: Vec<u32> = {
            let (prompt, dir, values, places) = (prompt.clone(), dir.clone(), values.clone(), places.clone());
            worker.run(move || {
                let model = common::load(&dir)?;
                let rows = Array::from_f32(&values, &[places.offsets.len() as i32, common::HIDDEN])?;
                let placement =
                    Placement { start: start as i32, offsets: places.offsets.clone(), advance: places.advance as i32 };
                let mut alone = Alone::new(&model);
                alone.image = Some((start, rows, Some(placement)));
                let mut logits = alone.read(&model, &prompt)?.0;
                let mut tokens = Vec::new();
                for _ in 0..9 {
                    let token = logits.argmax(Some(-1), false)?.reshape(&[])?.item::<u32>()?;
                    tokens.push(token);
                    logits = alone.read(&model, &[token])?.0;
                }
                Ok(tokens)
            })
        }
        .unwrap();
        let mut cached = Vec::new();
        for _ in 0..2 {
            let (values, count) = (values.clone(), places.offsets.len() as i32);
            let embeddings = worker
                .spawn_task(Priority::Normal, move |cx| {
                    Ok(Step::Done(cx.own(Array::from_f32(&values, &[count, common::HIDDEN])?)))
                })
                .wait()
                .unwrap();
            let mut request = Request::new(prompt.clone(), 9);
            request.media = vec![Media {
                hash: [5; 16],
                start: start as u32,
                len: count as u32,
                embeddings,
                bidirectional: false,
                places: Some(places.clone()),
            }];
            let mut generation = handle.submit(request).unwrap();
            let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
            assert_eq!(got, expected, "{name}");
            cached.push(generation.cached().unwrap_or(0));
        }
        println!("{name}: resumed after {} of 61 tokens", cached[1]);
        assert_eq!(cached[0], 0, "{name}");
        assert!(cached[1] >= 40, "{name}: resumed after {} tokens, before the image's end", cached[1]);
        drop(handle);
        drop(worker);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn snapshots_kept_inside_a_chunk_resume_prompts() {
    // prompts read in one chunk, with a snapshot every block: every layer with a state keeps it
    // at 8, 16, ... 128 in the pass that reads 130 tokens
    let dir = common::write("snapshots", Dtype::Float32, Names::Vlm { separate: true });
    let options = BatcherOptions { step: ChunkSize::Fixed(512), snapshot_every: Some(1), ..options() };
    let (worker, handle, _) = serve(&dir, options, false);
    let (first, second) = (common::prompt(130, 8), common::prompt(130, 10));
    let shared = [&first[..100], &common::prompt(40, 9)[..]].concat();
    let expected: Vec<Vec<u32>> = {
        let (texts, dir) = (vec![first.clone(), second.clone(), shared.clone()], dir.clone());
        worker.run(move || {
            let model = common::load(&dir)?;
            texts.iter().map(|text| Ok(Alone::greedy(&model, text, text.len(), 9)?.0)).collect::<Result<Vec<_>>>()
        })
    }
    .unwrap();
    for (tokens, expected) in [&first, &second].into_iter().zip(&expected) {
        let got: Vec<u32> = handle.submit(Request::new(tokens.clone(), 9)).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(&got, expected);
    }
    // a prompt that shares the first 100 tokens resumes at 96, the two again at 128
    for (tokens, cached, expected) in
        [(&shared, 96, &expected[2]), (&first, 128, &expected[0]), (&second, 128, &expected[1])]
    {
        let mut generation = handle.submit(Request::new(tokens.clone(), 9)).unwrap();
        let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
        assert_eq!(&got, expected, "resumed at {cached}");
        assert_eq!(generation.cached(), Some(cached));
    }
    drop(handle);
    drop(worker);
    std::fs::remove_dir_all(dir).unwrap();
}

/// The bytes of the arrays of `value`, by their shapes and types: not those of the buffers that
/// hold them, which MLX can give larger than asked when it gives one freed before.
fn array_bytes<P: Parameters + ?Sized>(value: &P) -> usize {
    let bytes = |a: &&Array| a.dtype().map_or(0, Dtype::size) * a.shape().iter().product::<i32>() as usize;
    value.arrays().iter().map(bytes).sum()
}

#[test]
fn an_embedding_table_left_in_the_files_gives_the_same_scores() {
    for dtype in [Dtype::Float32, Dtype::Bfloat16] {
        let dir = common::write(&format!("embedding-files-{dtype:?}"), dtype, Names::Vlm { separate: true });
        let worker = Worker::spawn("batch").unwrap();
        let path = dir.clone();
        worker
            .run(move || {
                let memory = common::load(&path)?;
                let files = common::load_with(&path, |config| config.embedding_in_files = true)?;
                let table = array_bytes(memory.input().in_memory().expect("the table in memory"));
                assert!(files.input().in_memory().is_none() && table > 0);
                // the files' model has every array but the table
                assert_eq!(array_bytes(&memory) - array_bytes(&files), table);
                // prompts in one piece and in pieces of 16, then greedy steps: the same tokens
                // from the same scores, bit for bit
                for (i, length) in [1usize, 5, 33, 100].into_iter().enumerate() {
                    let prompt = common::prompt(length, i as u32);
                    for piece in [length, 16] {
                        let (tokens, scores) = Alone::greedy(&memory, &prompt, piece, 12)?;
                        let (from_files, their_scores) = Alone::greedy(&files, &prompt, piece, 12)?;
                        assert_eq!(tokens, from_files, "{dtype:?}: {length} tokens in pieces of {piece}");
                        let same = scores
                            .iter()
                            .flatten()
                            .map(|s| s.to_bits())
                            .eq(their_scores.iter().flatten().map(|s| s.to_bits()));
                        assert!(same, "{dtype:?}: {length} tokens in pieces of {piece}");
                    }
                }
                // the table is not held, and the model is the same one to the cache
                let weights = weights_fingerprint(&path)?;
                let (memory, files) = (Served::new(memory, weights)?, Served::new(files, weights)?);
                assert_eq!(memory.fingerprint(), files.fingerprint());
                // its rows are read by the ids on the host, with or without an n-gram table
                assert!(files.reads_token_ids());
                // and it is held without the table: by its buffers, which can be larger than their
                // arrays where MLX gives one freed before, as by tests that run beside this one
                assert!(files.weight_bytes() < memory.weight_bytes());
                Ok(())
            })
            .unwrap();
        drop(worker);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
