//! Where the time of reading a prompt goes: the example's engine (one contiguous cache, read as
//! mlx-lm reads a prompt) against the batched forward pass over a paged cache (as the batcher
//! reads one), whole and by kind of layer, at several chunk sizes; and the batcher itself, one
//! request at a time.
//!
//! ```text
//! prefill_parts <model directory> [--tokens 2048,8192] [--chunks 2048,512,256] [--runs 3]
//!               [--only whole|layers|batcher] [--mlx-cache <GiB>]
//! ```
//!
//! - `whole`: the prompt read in chunks of each size, `--runs` times, the ways below in turn
//!   (after one untimed read of each):
//!   - engine: `Model::hidden` over the example's cache; after every chunk the cache's arrays are
//!     evaluated and MLX's cache of buffers is cleared, as mlx-lm's prompt loop does; the last
//!     chunk ends with the next token picked and read.
//!   - batched, evaluated at every layer: `Model::forward_batch` in a task of `Priority::Normal`,
//!     as the batcher runs it: a yield point after every layer, which evaluates what the pass has
//!     built and waits for it. After every chunk what the batcher does: the cache's arrays and the
//!     picked token evaluated, the token read, MLX's cache cleared.
//!   - batched, evaluated once: the same pass with nothing evaluated between the layers.
//!   - batched, sent at every layer: every layer sent to the GPU once it is built (`async_eval`)
//!     and the one before it waited for, so that the GPU has the next layer before it has ended
//!     one, and a yield point still comes after every layer.
//!   - some of them with MLX's cache of free buffers kept from one chunk to the next instead of
//!     cleared: the next chunk then reuses buffers instead of allocating new ones. `--mlx-cache`
//!     limits that cache as serve's option of that name does (by default MLX's own limit).
//! - `layers`: the prompt's last chunk, after the chunks before it have been read, with every
//!   mixer and every MLP evaluated on its own, engine and batched: the time of each kind of
//!   layer. And the gated delta recurrence alone, 24 times at the chunk's length.
//! - `batcher`: one request of the prompt through a `Batcher`, one token to generate, the time
//!   to it, with several chunkings: the default (a target of 300 ms per step, snapshots of the
//!   state every 16 blocks), fixed chunks, and no snapshots inside the prompt. Each after one
//!   untimed request of the same length.
//!
//! The prompts are token ids spread over the vocabulary, as `serve_bench`'s; the time does not
//! depend on what they say.
use std::path::PathBuf;
use std::time::{Duration, Instant};

use mlx_rt::serve::{Batch, BatchSequence, Batcher, BatcherOptions, PagedCache, Request};
use mlx_rt::{
    async_eval, eval_all, memory, random, weights_fingerprint, Array, ChunkSize, Cx, Dtype, Error, Parameters,
    Priority, Result, Step, Worker,
};
use qwen35::delta_kernel::gated_delta_kernel;
use qwen35::model::{token_ids, Cache, LayerCache, Mixer, Model};
use qwen35::served::Served;

const BLOCK: i32 = 32;

struct Args {
    dir: PathBuf,
    tokens: Vec<usize>,
    chunks: Vec<usize>,
    runs: usize,
    only: Option<String>,
    /// MLX's limit on its cache of free buffers, bytes, as serve's `--mlx-cache` sets it
    mlx_cache: Option<usize>,
}

fn list(text: &str) -> Vec<usize> {
    text.split(',').map(|v| v.parse().expect("a list of numbers")).collect()
}

fn args() -> Args {
    let mut argv = std::env::args().skip(1);
    let dir =
        PathBuf::from(argv.next().expect("usage: prefill_parts <model directory> [--tokens N,..] [--chunks N,..]"));
    let mut args =
        Args { dir, tokens: vec![2048, 8192], chunks: vec![2048, 512, 256], runs: 3, only: None, mlx_cache: None };
    while let Some(flag) = argv.next() {
        let mut value = || argv.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--tokens" => args.tokens = list(&value()),
            "--chunks" => args.chunks = list(&value()),
            "--runs" => args.runs = value().parse().expect("--runs N"),
            "--only" => args.only = Some(value()),
            "--mlx-cache" => {
                let gib: f64 = value().parse().expect("--mlx-cache <GiB>");
                args.mlx_cache = Some((gib * (1u64 << 30) as f64) as usize);
            }
            other => panic!("unknown argument {other}; see --help"),
        }
    }
    args
}

fn prompt(length: usize, seed: usize) -> Vec<u32> {
    // spread over the first 100k ids, away from the special tokens at the end of the vocabulary
    (0..length).map(|i| ((i * 7919 + seed * 104_729) % 100_000) as u32 + 1000).collect()
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    sorted[sorted.len() / 2]
}

fn spread(values: &[f64]) -> String {
    let low = values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = values.iter().copied().fold(0.0, f64::max);
    format!("{low:.0}–{high:.0}")
}

/// Reads the prompt with the example's engine in chunks of `chunk`: mlx-lm's prompt loop.
fn engine_read(model: &Model, tokens: &[u32], chunk: usize, clear: bool) -> Result<u32> {
    let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
    let mut cache = Cache::new(&model.config);
    let pieces: Vec<&[i32]> = ids.chunks(chunk).collect();
    let mut token = 0;
    for (i, piece) in pieces.iter().enumerate() {
        let ids = token_ids(piece)?;
        if i + 1 < pieces.len() {
            model.hidden(&ids, &mut cache, None)?;
            eval_all(&cache.arrays())?;
        } else {
            let choice = model.next_logits(&ids, &mut cache)?.argmax(Some(-1), false)?.astype(Dtype::Uint32)?;
            let mut held = cache.arrays();
            held.push(&choice);
            eval_all(&held)?;
            token = choice.to_vec::<u32>()?[0];
        }
        if clear {
            memory::clear_cache()?;
        }
    }
    Ok(token)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Way {
    /// `forward_batch` in a task of `Normal`: evaluated and waited for at every layer
    EveryLayer,
    /// Nothing evaluated between the layers
    Once,
    /// Every layer sent when built, the one before it waited for
    Sent,
}

/// A paged cache of one slot with blocks for `positions`, and its block table.
fn paged(model: &Model, positions: usize) -> Result<(PagedCache, Vec<u32>)> {
    let blocks = positions as u32 / BLOCK as u32 + 2;
    let cache = PagedCache::new(model.served_layers(Dtype::Bfloat16), BLOCK, blocks, 1)?;
    Ok((cache, (0..blocks).collect()))
}

/// The batch of one sequence's chunk `piece` at `position`.
fn chunk_batch<'a>(piece: &'a [u32], position: usize, table: &'a [u32], sample: bool) -> Result<Batch> {
    let mut batch = Batch::new(BLOCK);
    batch.push(BatchSequence {
        tokens: piece,
        position: position as i32,
        table,
        slot: 0,
        fresh: position == 0,
        sample,
        bidirectional: &[],
    })?;
    Ok(batch)
}

/// One chunk through the batched pass, the way `way`; returns the logits.
fn batched_chunk(model: &Model, cx: &mut Cx<'_>, batch: &Batch, cache: &mut PagedCache, way: Way) -> Result<Array> {
    let mut view = cache.view(batch)?;
    match way {
        Way::EveryLayer => model.forward_batch(cx, batch, &mut view),
        Way::Once => model.forward_batch_with_boundaries(batch, &mut view, None),
        Way::Sent => {
            let last = model.layers.len() - 1;
            let mut before: Vec<Array> = Vec::new();
            let mut boundary = |index: usize, built: &[&Array]| -> Result<()> {
                if index == last {
                    return Ok(());
                }
                async_eval(built)?;
                if !before.is_empty() {
                    eval_all(&before.iter().collect::<Vec<_>>())?;
                }
                before = built.iter().map(|a| (*a).clone()).collect();
                Ok(())
            };
            model.forward_batch_with_boundaries(batch, &mut view, Some(&mut boundary))
        }
    }
}

/// Reads the prompt through the batched pass in chunks of `chunk`, ending every chunk as the
/// batcher ends a step.
fn batched_read(model: &Model, cx: &mut Cx<'_>, tokens: &[u32], chunk: usize, way: Way, clear: bool) -> Result<u32> {
    let (mut cache, table) = paged(model, tokens.len())?;
    let mut token = 0;
    let mut position = 0;
    for piece in tokens.chunks(chunk) {
        let sample = position + piece.len() == tokens.len();
        let batch = chunk_batch(piece, position, &table, sample)?;
        let logits = batched_chunk(model, cx, &batch, &mut cache, way)?;
        let picked = match sample {
            true => Some(logits.argmax(Some(-1), false)?.astype(Dtype::Uint32)?),
            false => None,
        };
        let mut arrays = cache.arrays();
        arrays.extend(picked.iter());
        eval_all(&arrays)?;
        if let Some(picked) = picked {
            token = picked.to_vec::<u32>()?[0];
        }
        if clear {
            memory::clear_cache()?;
        }
        position += piece.len();
    }
    Ok(token)
}

fn whole(model: &Model, cx: &mut Cx<'_>, args: &Args) -> Result<()> {
    println!("## The prompt read whole\n");
    println!("| tokens | chunk | way | tok/s (median) | runs | token |");
    println!("|---:|---:|---|---:|---|---:|");
    // (what, the batched way or the engine, MLX's cache cleared after every chunk)
    let ways: [(&str, Option<Way>, bool); 7] = [
        ("engine", None, true),
        ("engine, MLX's cache kept", None, false),
        ("batched, evaluated at every layer", Some(Way::EveryLayer), true),
        ("batched, evaluated at every layer, MLX's cache kept", Some(Way::EveryLayer), false),
        ("batched, evaluated once", Some(Way::Once), true),
        ("batched, sent at every layer", Some(Way::Sent), true),
        ("batched, sent at every layer, MLX's cache kept", Some(Way::Sent), false),
    ];
    for &n in &args.tokens {
        let tokens = prompt(n, 1);
        for &chunk in &args.chunks {
            let mut rates: Vec<Vec<f64>> = vec![Vec::new(); ways.len()];
            let mut picked = vec![0u32; ways.len()];
            for run in 0..=args.runs {
                for (i, (_, way, clear)) in ways.iter().enumerate() {
                    let start = Instant::now();
                    let token = match way {
                        None => engine_read(model, &tokens, chunk, *clear)?,
                        Some(way) => batched_read(model, cx, &tokens, chunk, *way, *clear)?,
                    };
                    let seconds = start.elapsed().as_secs_f64();
                    // the first run of each is a warm-up: new shapes are slower the first time
                    if run > 0 {
                        rates[i].push(n as f64 / seconds);
                    }
                    picked[i] = token;
                }
            }
            for (i, (what, ..)) in ways.iter().enumerate() {
                println!(
                    "| {n} | {chunk} | {what} | {:.0} | {} | {} |",
                    median(&rates[i]),
                    spread(&rates[i]),
                    picked[i]
                );
            }
        }
    }
    println!();
    Ok(())
}

/// Milliseconds of each kind of layer in one chunk: (recurrent mixers, attention mixers, MLPs),
/// with everything evaluated after each mixer and each MLP.
#[derive(Default, Clone, Copy)]
struct Kinds {
    delta: f64,
    attention: f64,
    mlp: f64,
}

fn timed<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, f64)> {
    let start = Instant::now();
    let out = f()?;
    Ok((out, start.elapsed().as_secs_f64() * 1e3))
}

/// The last chunk of `tokens` through the engine, layer by layer.
fn engine_layers(model: &Model, tokens: &[u32], chunk: usize) -> Result<Kinds> {
    let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
    let (head, last) = ids.split_at(ids.len() - chunk);
    let mut cache = Cache::new(&model.config);
    for piece in head.chunks(chunk) {
        model.hidden(&token_ids(piece)?, &mut cache, None)?;
        eval_all(&cache.arrays())?;
        memory::clear_cache()?;
    }
    let mut h = model.embed(&token_ids(last)?)?;
    eval_all(&[&h])?;
    let mut kinds = Kinds::default();
    for (index, layer) in model.layers.iter().enumerate() {
        let state = cache.layer_mut(index).ok_or_else(|| Error::new("no such layer"))?;
        let ((), ms) = timed(|| {
            let normed = layer.mixer_input(&h)?;
            let mixed = match (&layer.mixer, &mut *state) {
                (Mixer::Delta(delta), LayerCache::Delta(s)) => delta.forward(&normed, s)?,
                (Mixer::Attention(attention), LayerCache::Attention(kv)) => attention.forward(&normed, kv)?,
                _ => return Err(Error::new("the cache was made for other layers")),
            };
            let mut held = state.arrays();
            held.push(&mixed);
            eval_all(&held)?;
            h = layer.after_mixer(&h, &mixed)?;
            Ok(())
        })?;
        match layer.mixer {
            Mixer::Delta(_) => kinds.delta += ms,
            Mixer::Attention(_) => kinds.attention += ms,
        }
        let ((), ms) = timed(|| eval_all(&[&h]))?;
        kinds.mlp += ms;
    }
    memory::clear_cache()?;
    Ok(kinds)
}

/// The last chunk of `tokens` through the batched pass, layer by layer.
fn batched_layers(model: &Model, tokens: &[u32], chunk: usize) -> Result<Kinds> {
    let (mut cache, table) = paged(model, tokens.len())?;
    let head = tokens.len() - chunk;
    let mut position = 0;
    for piece in tokens[..head].chunks(chunk) {
        let batch = chunk_batch(piece, position, &table, false)?;
        {
            let mut view = cache.view(&batch)?;
            model.forward_batch_with_boundaries(&batch, &mut view, None)?;
        }
        eval_all(&cache.arrays())?;
        memory::clear_cache()?;
        position += piece.len();
    }
    let batch = chunk_batch(&tokens[head..], head, &table, true)?;
    let mut view = cache.view(&batch)?;
    let hidden = model.config.hidden_size;
    let mut h = model.embed(&batch.tokens()?.reshape(&[1, -1])?)?.reshape(&[chunk as i32, hidden])?;
    eval_all(&[&h])?;
    let positions = batch.positions()?.clone();
    let mut kinds = Kinds::default();
    for (index, layer) in model.layers.iter().enumerate() {
        let ((), ms) = timed(|| {
            let normed = layer.mixer_input(&h)?;
            let mixed = match &layer.mixer {
                Mixer::Delta(delta) => delta.forward_batch(&normed, &batch, &mut view, index)?,
                Mixer::Attention(attention) => attention.forward_batch(&normed, &positions, &mut view, index)?,
            };
            let mut held = view.layer_arrays(index);
            held.push(&mixed);
            eval_all(&held)?;
            h = layer.after_mixer(&h, &mixed)?;
            Ok(())
        })?;
        match layer.mixer {
            Mixer::Delta(_) => kinds.delta += ms,
            Mixer::Attention(_) => kinds.attention += ms,
        }
        let ((), ms) = timed(|| eval_all(&[&h]))?;
        kinds.mlp += ms;
    }
    drop(view);
    memory::clear_cache()?;
    Ok(kinds)
}

/// The gated delta recurrence alone, as many times as the model has recurrent layers, at the
/// chunk's length, from a state of zeros: milliseconds.
fn recurrence(model: &Model, chunk: usize, layers: usize) -> Result<f64> {
    let c = &model.config;
    let t = chunk as i32;
    let normal = |shape: &[i32]| random::normal(shape, Dtype::Bfloat16, 0.0, 1.0, None);
    let q = normal(&[1, t, c.delta_key_heads, c.delta_key_dim])?;
    let k = normal(&[1, t, c.delta_key_heads, c.delta_key_dim])?;
    let v = normal(&[1, t, c.delta_value_heads, c.delta_value_dim])?;
    let g = random::uniform(&[1, t, c.delta_value_heads], Dtype::Float32, 0.5, 1.0, None)?;
    let beta = random::uniform(&[1, t, c.delta_value_heads], Dtype::Bfloat16, 0.0, 1.0, None)?;
    let state = Array::zeros(&[1, c.delta_value_heads, c.delta_value_dim, c.delta_key_dim], Dtype::Float32)?;
    eval_all(&[&q, &k, &v, &g, &beta, &state])?;
    let mut times = Vec::new();
    for run in 0..4 {
        let ((), ms) = timed(|| {
            let mut out = Vec::new();
            for _ in 0..layers {
                let (y, s) = gated_delta_kernel(&q, &k, &v, &g, &beta, Some(&state), None)?;
                out.push(y);
                out.push(s);
            }
            eval_all(&out.iter().collect::<Vec<_>>())
        })?;
        if run > 0 {
            times.push(ms);
        }
    }
    Ok(median(&times))
}

fn layers(model: &Model, args: &Args) -> Result<()> {
    let deltas = model.layers.iter().filter(|l| matches!(l.mixer, Mixer::Delta(_))).count();
    let attentions = model.layers.len() - deltas;
    println!("## The last chunk, layer by layer (milliseconds, median of {} runs)\n", args.runs);
    println!(
        "| tokens | chunk | way | {deltas} recurrent mixers | {attentions} attention mixers | {} MLPs | sum | recurrence alone x{deltas} |",
        model.layers.len()
    );
    println!("|---:|---:|---|---:|---:|---:|---:|---:|");
    for &n in &args.tokens {
        let tokens = prompt(n, 2);
        for &chunk in &args.chunks {
            if chunk > n {
                continue;
            }
            let mut runs: [Vec<Kinds>; 2] = [Vec::new(), Vec::new()];
            for run in 0..=args.runs {
                let engine = engine_layers(model, &tokens, chunk)?;
                let batched = batched_layers(model, &tokens, chunk)?;
                if run > 0 {
                    runs[0].push(engine);
                    runs[1].push(batched);
                }
            }
            let alone = recurrence(model, chunk, deltas)?;
            for (what, kinds) in [("engine", &runs[0]), ("batched", &runs[1])] {
                let d = median(&kinds.iter().map(|k| k.delta).collect::<Vec<_>>());
                let a = median(&kinds.iter().map(|k| k.attention).collect::<Vec<_>>());
                let m = median(&kinds.iter().map(|k| k.mlp).collect::<Vec<_>>());
                println!("| {n} | {chunk} | {what} | {d:.1} | {a:.1} | {m:.1} | {:.1} | {alone:.1} |", d + a + m);
            }
        }
    }
    println!();
    Ok(())
}

fn batcher(args: &Args) -> Result<()> {
    println!("## One request through the batcher: time to its first token\n");
    println!("| tokens | chunking | ms (median) | tok/s | runs, ms | steps |");
    println!("|---:|---|---:|---:|---|---:|");
    let target = ChunkSize::default();
    let configs: Vec<(String, ChunkSize, Option<i32>)> = vec![
        ("target 300 ms, snapshots every 16 blocks (the default)".into(), target, Some(16)),
        ("target 300 ms, snapshots at the end only".into(), target, None),
        (
            "target 1000 ms, snapshots at the end only".into(),
            ChunkSize::Target { step: Duration::from_millis(1000), min: 128, max: 2048 },
            None,
        ),
        ("fixed 2048, snapshots at the end only".into(), ChunkSize::Fixed(2048), None),
        ("fixed 2048, snapshots every 16 blocks".into(), ChunkSize::Fixed(2048), Some(16)),
    ];
    let worker = Worker::spawn("prefill_parts")?;
    let mut seed = 100;
    for (what, step, snapshot_every) in configs {
        let dir = args.dir.clone();
        let model = worker.own(move || Served::new(Model::from_dir(&dir)?, weights_fingerprint(&dir)?))?;
        let options = BatcherOptions { step, snapshot_every, ..BatcherOptions::default() };
        let handle = Batcher::spawn(&worker, model, options)?;
        for &n in &args.tokens {
            let mut times = Vec::new();
            let mut steps = 0;
            for run in 0..=args.runs {
                let before = handle.stats().steps;
                let start = Instant::now();
                // a prompt no request had before: none is found in the prefix cache
                seed += 1;
                let mut generation = handle.submit(Request::new(prompt(n, seed), 1))?;
                generation.next().transpose()?;
                let ms = start.elapsed().as_secs_f64() * 1e3;
                for token in generation {
                    token?;
                }
                if run > 0 {
                    times.push(ms);
                    steps = handle.stats().steps - before;
                }
            }
            let m = median(&times);
            println!("| {n} | {what} | {m:.0} | {:.0} | {} | {steps} |", n as f64 / m * 1e3, spread(&times));
        }
        drop(handle);
        // the batcher's task ends and its model with it
        std::thread::sleep(Duration::from_millis(500));
    }
    println!();
    Ok(())
}

/// What `--help` prints: the comment at the top of this file (`examples/help-build.rs`)
const HELP: &str = include_str!(concat!(env!("OUT_DIR"), "/help/prefill_parts.txt"));

fn main() -> Result<()> {
    if std::env::args().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    let args = args();
    if let Some(limit) = args.mlx_cache {
        memory::set_cache_limit(limit)?;
    }
    let only = args.only.clone();
    let wants = |what: &str| only.as_deref().is_none_or(|o| o == what);
    if wants("whole") || wants("layers") {
        let worker = Worker::spawn("prefill_parts")?;
        let dir = args.dir.clone();
        let model = worker.own(move || Model::from_dir(&dir))?;
        let (do_whole, do_layers) = (wants("whole"), wants("layers"));
        let mut state = Some(Args {
            dir: args.dir.clone(),
            tokens: args.tokens.clone(),
            chunks: args.chunks.clone(),
            runs: args.runs,
            only: None,
            mlx_cache: args.mlx_cache,
        });
        worker
            .spawn_task(Priority::Normal, move |cx| {
                let model = cx.borrow(&model)?;
                let args = state.take().ok_or_else(|| Error::new("run twice"))?;
                if do_whole {
                    whole(&model, cx, &args)?;
                }
                if do_layers {
                    layers(&model, &args)?;
                }
                Ok(Step::Done(()))
            })
            .wait()?;
    }
    if wants("batcher") {
        batcher(&args)?;
    }
    Ok(())
}
