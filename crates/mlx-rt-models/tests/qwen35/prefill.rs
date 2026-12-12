//! The prefill helper of the library on the small model of the repository (four layers, random
//! weights, quantized like the real checkpoint). A prompt read in chunks by a `Prefill` task gives
//! bit for bit what the same chunks read by hand give, and what the whole prompt read at once gives
//! up to the rounding of float32 sums taken in another order; and another request whose steps come
//! between its chunks changes nothing in either. Yield points between the layers, which evaluate
//! what the pass has built at every layer, change no bit either, and neither does a request let in
//! at one.
//!
//! Why the prompt in pieces and the prompt at once may differ in the last bits: MLX picks the
//! kernel of a quantized matrix product from its number of rows. Below a limit (`vector_limit` in
//! `dispatch_qmm_t`, from `get_qmv_batch_limit` in `vendor/mlx/mlx/backend/metal/quantized.cpp`)
//! each row is a matrix-vector product (`qmv`), which sums the products along a row in another
//! order than the matrix-matrix kernels (`qmm`, and on GPUs with neural accelerators `qmm_nax`).
//! The limit depends on the GPU: for these layers (inputs and outputs of 2048 or fewer) it is 14
//! on the M1 and M2 class of the CI runners and 33 on the M5 class and newer. So a piece of 32
//! tokens is read by `qmm` on the CI runner, as the 96 tokens at once are, and gives the same bits;
//! on an M6 it is read by `qmv` and differs by up to about 1e-6 from the first product of the first
//! layer on (with `MLX_ENABLE_TF32=0` too: it is the order of the sums, not reduced precision).
//! Pieces of 48 tokens are above the limit of every GPU in the pinned MLX's table and give the same
//! bits as the prompt at once. Plain products, attention and the gated delta recurrence gave the
//! same bits for every split tried.
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use mlx_rt::{
    eval_all, load_safetensors, Array, ChunkSize, Dtype, Error, Owned, Parameters, Params, Prefill, Priority,
    QuantizationConfig, Result, Step, Worker,
};
use mlx_rt_models::qwen35::model::{token_ids, Cache, Config, Model};

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen35/reference/tiny_f32.safetensors");

fn load() -> Result<Model> {
    let (mut arrays, mut metadata) = load_safetensors(TINY)?;
    arrays.retain(|name, _| !name.starts_with("ref."));
    let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
    let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
    let model = Model::new(&Config::from_json(&config)?, &params)?;
    params.finish()?;
    model.eval()?;
    Ok(model)
}

/// A piece of a prompt that is not the last: the graph that reads it, and what the cache keeps,
/// to evaluate. The example's prefill loop and mlx-lm's do the same.
fn chunk(model: &Model, cache: &mut Cache, ids: &[i32]) -> Result<Vec<Array>> {
    model.hidden(&token_ids(ids)?, cache, None)?;
    Ok(cache.arrays().into_iter().cloned().collect())
}

/// The last piece: the scores of the token that comes next, as bits.
fn last(model: &Model, cache: &mut Cache, ids: &[i32]) -> Result<Vec<u32>> {
    let logits = model.next_logits(&token_ids(ids)?, cache)?;
    let mut outputs = cache.arrays();
    outputs.push(&logits);
    eval_all(&outputs)?;
    Ok(logits.astype(Dtype::Float32)?.to_vec_f32()?.iter().map(|score| score.to_bits()).collect())
}

/// The prompt read on the worker in the pieces of `sizes`, without the scheduler.
fn by_hand(worker: &Worker, model: &Owned<Model>, tokens: Vec<i32>, sizes: Vec<usize>) -> Result<Vec<u32>> {
    worker.run_with(model, move |model| {
        let mut cache = Cache::new(&model.config);
        let mut at = 0;
        for &size in &sizes[..sizes.len() - 1] {
            let arrays = chunk(model, &mut cache, &tokens[at..at + size])?;
            eval_all(&arrays.iter().collect::<Vec<_>>())?;
            at += size;
        }
        last(model, &mut cache, &tokens[at..])
    })
}

/// A new cache on the worker.
fn new_cache(worker: &Worker, model: &Owned<Model>) -> Owned<Cache> {
    let config = worker.run_with(model, |model| Ok(model.config.clone())).unwrap();
    worker.own(move || Ok(Cache::new(&config))).unwrap()
}

/// The prompt read by a `Prefill` task. Returns the scores' bits and the size of every piece, the
/// last included.
fn scheduled(worker: &Worker, model: &Owned<Model>, tokens: Vec<i32>, size: ChunkSize) -> (Vec<u32>, Vec<usize>) {
    let cache = new_cache(worker, model);
    let sizes = Arc::new(Mutex::new(Vec::new()));
    let (noted, noted_last) = (sizes.clone(), sizes.clone());
    let task = Prefill::new(tokens).chunks(size).priority(Priority::Background).spawn(
        worker,
        model,
        &cache,
        move |model, cache, ids| {
            noted.lock().unwrap().push(ids.len());
            chunk(model, cache, ids)
        },
        move |model, cache, ids| {
            noted_last.lock().unwrap().push(ids.len());
            last(model, cache, ids)
        },
    );
    let bits = task.wait().unwrap();
    let sizes = sizes.lock().unwrap().clone();
    (bits, sizes)
}

/// Checks that the scores of a prompt read in pieces are those of the prompt read at once up to
/// rounding: the largest difference at most 1e-5 of the largest score. A piece below MLX's limit
/// for a matrix-vector product sums each row in another order (see above); each product then
/// differs by a few units in the last place, and four layers carry that to at most about 7e-7 in
/// scores of up to about 1.6, some twenty times below the bound. A real mistake is far above it:
/// on this model, two neighbouring tokens of the 96 swapped move the scores by about 3e-3, and the
/// first 32 tokens left out by about 3e-2.
fn assert_rounding_only(bits: &[u32], whole: &[u32], what: &str) {
    let (_, largest) = differences(bits, whole);
    let scale = whole.iter().map(|&score| f32::from_bits(score).abs()).fold(0.0f32, f32::max);
    assert!(scale > 0.0, "{what}: every score is zero");
    assert!(
        largest <= 1e-5 * scale,
        "{what}: scores differ by up to {largest} from the prompt at once, whose largest is {scale}"
    );
}

/// How many scores differ, and the largest difference.
fn differences(a: &[u32], b: &[u32]) -> (usize, f32) {
    let pairs = a.iter().zip(b).filter(|(x, y)| x != y);
    pairs.fold((0usize, 0.0f32), |(count, largest), (&x, &y)| {
        (count + 1, largest.max((f32::from_bits(x) - f32::from_bits(y)).abs()))
    })
}

#[test]
fn a_prompt_read_in_chunks_by_the_scheduler_gives_what_it_gives_read_by_hand_and_at_once() {
    let worker = Worker::spawn("tiny").unwrap();
    let model = worker.own(load).unwrap();
    let tokens: Vec<i32> = (0..96).map(|i| (i * 37 + 11) % 256).collect();
    let whole = by_hand(&worker, &model, tokens.clone(), vec![tokens.len()]).unwrap();
    // a time target in multiples of 32 cuts the 96 tokens into multiples of 32, whatever sizes the
    // clock gives it. Pieces of 48 are above MLX's limit for a matrix-vector product on every GPU
    // in its table: here the same kernels as the prompt at once, and the same bits.
    let target = ChunkSize::Target { step: Duration::from_millis(5), min: 32, max: 64 };
    for (size, same_bits) in [(ChunkSize::Fixed(32), false), (ChunkSize::Fixed(48), true), (target, false)] {
        let (bits, sizes) = scheduled(&worker, &model, tokens.clone(), size);
        assert_eq!(sizes.iter().sum::<usize>(), tokens.len(), "{size:?}: {sizes:?}");
        let same_chunks = by_hand(&worker, &model, tokens.clone(), sizes.clone()).unwrap();
        assert_eq!(differences(&bits, &same_chunks), (0, 0.0), "{size:?} in {sizes:?} against the same by hand");
        match same_bits {
            true => {
                assert_eq!(differences(&bits, &whole), (0, 0.0), "{size:?} in {sizes:?} against the prompt at once")
            }
            false => assert_rounding_only(&bits, &whole, &format!("{size:?} in {sizes:?}")),
        }
    }
}

#[test]
fn pieces_of_few_tokens_differ_from_the_prompt_at_once_in_the_last_bits_only() {
    let worker = Worker::spawn("tiny, small pieces").unwrap();
    let model = worker.own(load).unwrap();
    let tokens: Vec<i32> = (0..96).map(|i| (i * 37 + 11) % 256).collect();
    let whole = by_hand(&worker, &model, tokens.clone(), vec![tokens.len()]).unwrap();
    // pieces of 16, and pieces of 40 whose last has 16 tokens
    for size in [ChunkSize::Fixed(16), ChunkSize::Fixed(40)] {
        let (bits, sizes) = scheduled(&worker, &model, tokens.clone(), size);
        let same_chunks = by_hand(&worker, &model, tokens.clone(), sizes.clone()).unwrap();
        assert_eq!(differences(&bits, &same_chunks), (0, 0.0), "{size:?} in {sizes:?} against the same by hand");
        assert_rounding_only(&bits, &whole, &format!("{size:?} in {sizes:?}"));
    }
}

#[test]
fn a_request_whose_steps_come_between_the_chunks_changes_nothing() {
    let worker = Worker::spawn("tiny, two requests").unwrap();
    let model = worker.own(load).unwrap();
    let tokens: Vec<i32> = (0..96).map(|i| (i * 53 + 7) % 256).collect();
    let short: Vec<i32> = (5..10).collect();
    let (undisturbed, sizes) = scheduled(&worker, &model, tokens.clone(), ChunkSize::Fixed(16));
    assert_eq!(sizes, [16, 16, 16, 16, 16, 16]);
    let alone = {
        let short = short.clone();
        worker.run_with(&model, move |model| last(model, &mut Cache::new(&model.config), &short)).unwrap()
    };

    // the worker waits in a step of its own while both are queued, so their steps alternate
    let cache = new_cache(&worker, &model);
    let (release, released) = channel::<()>();
    let hold = worker.spawn_task(Priority::Background, move |_| {
        let _ = released.recv();
        Ok(Step::Done(()))
    });
    let log = Arc::new(Mutex::new(Vec::new()));
    let (noted, noted_last) = (log.clone(), log.clone());
    let prefill = Prefill::new(tokens).chunks(ChunkSize::Fixed(16)).priority(Priority::Background).spawn(
        &worker,
        &model,
        &cache,
        move |model, cache, ids| {
            noted.lock().unwrap().push("chunk");
            chunk(model, cache, ids)
        },
        move |model, cache, ids| {
            noted_last.lock().unwrap().push("last");
            last(model, cache, ids)
        },
    );
    let (noted, request_model) = (log.clone(), model.clone());
    let mut answers = Vec::new();
    let request = worker.spawn_task(Priority::Background, move |cx| {
        let answer = cx.with(&request_model, |model| last(model, &mut Cache::new(&model.config), &short))?;
        noted.lock().unwrap().push("request");
        answers.push(answer);
        Ok(if answers.len() == 3 { Step::Done(std::mem::take(&mut answers)) } else { Step::More })
    });
    release.send(()).unwrap();
    hold.wait().unwrap();

    assert_eq!(differences(&prefill.wait().unwrap(), &undisturbed), (0, 0.0));
    for answer in request.wait().unwrap() {
        assert_eq!(differences(&answer, &alone), (0, 0.0));
    }
    let log = log.lock().unwrap().clone();
    assert_eq!(log, ["chunk", "request", "chunk", "request", "chunk", "request", "chunk", "chunk", "last"]);
}

/// The prompt read by a `Prefill` task with a yield point between every two layers, at `priority`.
/// Returns the scores' bits and the size of every piece, the last included.
fn yielding(
    worker: &Worker,
    model: &Owned<Model>,
    tokens: Vec<i32>,
    size: ChunkSize,
    priority: Priority,
) -> (Vec<u32>, Vec<usize>) {
    let cache = new_cache(worker, model);
    let sizes = Arc::new(Mutex::new(Vec::new()));
    let (noted, noted_last) = (sizes.clone(), sizes.clone());
    let task = Prefill::new(tokens).chunks(size).priority(priority).spawn_yielding(
        worker,
        model,
        &cache,
        move |model, cache, ids, cx| {
            noted.lock().unwrap().push(ids.len());
            model.hidden_yielding(&token_ids(ids)?, cache, cx)?;
            Ok(cache.arrays().into_iter().cloned().collect())
        },
        move |model, cache, ids, cx| {
            noted_last.lock().unwrap().push(ids.len());
            let hidden = model.hidden_yielding(&token_ids(ids)?, cache, cx)?;
            let logits = model.logits(&hidden.at(1, -1)?)?;
            let mut outputs = cache.arrays();
            outputs.push(&logits);
            eval_all(&outputs)?;
            Ok(logits.astype(Dtype::Float32)?.to_vec_f32()?.iter().map(|score| score.to_bits()).collect())
        },
    );
    let bits = task.wait().unwrap();
    let sizes = sizes.lock().unwrap().clone();
    (bits, sizes)
}

#[test]
fn a_prompt_read_with_yield_points_gives_the_bits_it_gives_without() {
    let worker = Worker::spawn("tiny, yield points").unwrap();
    let model = worker.own(load).unwrap();
    let tokens: Vec<i32> = (0..96).map(|i| (i * 37 + 11) % 256).collect();
    for size in [ChunkSize::Fixed(32), ChunkSize::Fixed(16), ChunkSize::Fixed(96)] {
        let (without, sizes) = scheduled(&worker, &model, tokens.clone(), size);
        // at the background priority every yield point evaluates; at the interactive one none does
        for priority in [Priority::Background, Priority::Interactive] {
            let (with, same_sizes) = yielding(&worker, &model, tokens.clone(), size, priority);
            assert_eq!(same_sizes, sizes);
            assert_eq!(differences(&with, &without), (0, 0.0), "{size:?} at {priority:?}");
        }
    }
}

#[test]
fn a_request_let_in_at_a_yield_point_changes_nothing() {
    let worker = Worker::spawn("tiny, a request at a yield point").unwrap();
    let model = worker.own(load).unwrap();
    let layers = worker.run_with(&model, |model| Ok(model.layers.len())).unwrap();
    let tokens: Vec<i32> = (0..96).map(|i| (i * 53 + 7) % 256).collect();
    let short: Vec<i32> = (5..10).collect();
    let (undisturbed, _) = scheduled(&worker, &model, tokens.clone(), ChunkSize::Fixed(32));
    let alone = {
        let short = short.clone();
        worker.run_with(&model, move |model| last(model, &mut Cache::new(&model.config), &short)).unwrap()
    };

    // the first chunk waits for the test before its forward pass, so the request is waiting when
    // the chunk reaches its first yield point
    let (there, reached) = channel::<()>();
    let (go, wait_for_go) = channel::<()>();
    let log = Arc::new(Mutex::new(Vec::new()));
    let noted = log.clone();
    let cache = new_cache(&worker, &model);
    let mut chunks = 0;
    let background = Prefill::new(tokens).chunks(ChunkSize::Fixed(32)).priority(Priority::Background).spawn_yielding(
        &worker,
        &model,
        &cache,
        move |model, cache, ids, cx| {
            chunks += 1;
            if chunks == 1 {
                there.send(()).unwrap();
                wait_for_go.recv().unwrap();
            }
            let mut boundary = |index: usize, built: &[&Array]| {
                noted.lock().unwrap().push(format!("chunk{chunks}, layer{index}"));
                match index + 1 < layers {
                    true => cx.yield_point(built),
                    false => Ok(()),
                }
            };
            model.hidden_with_boundaries(&token_ids(ids)?, cache, None, Some(&mut boundary))?;
            Ok(cache.arrays().into_iter().cloned().collect())
        },
        move |model, cache, ids, _| last(model, cache, ids),
    );
    reached.recv().unwrap();
    let (noted, request_model) = (log.clone(), model.clone());
    let request = worker.spawn_task(Priority::Interactive, move |cx| {
        // the prefill reads the model: so can the request, with a cache of its own
        let model = cx.borrow(&request_model)?;
        let answer = last(&model, &mut Cache::new(&model.config), &short)?;
        noted.lock().unwrap().push(String::from("request"));
        Ok(Step::Done(answer))
    });
    go.send(()).unwrap();

    assert_eq!(differences(&request.wait().unwrap(), &alone), (0, 0.0));
    assert_eq!(differences(&background.wait().unwrap(), &undisturbed), (0, 0.0));
    let log = log.lock().unwrap().clone();
    assert_eq!(log[..3], ["chunk1, layer0", "request", "chunk1, layer1"]);
    // two chunks went through the layers; the last piece is read by `last`
    assert_eq!(log.len(), 1 + 2 * layers);
}
