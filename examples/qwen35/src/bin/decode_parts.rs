//! Where the time of one decoding step of one sequence goes: the example's engine against the
//! batched forward pass over a paged cache, at the same position, whole and by part.
//!
//! ```text
//! decode_parts <model directory> [--position N] [--steps N] [--pool N] [--sequences N] [--whole] [--split] [--parts]
//! ```
//!
//! Every measurement builds a step, evaluates it and waits, `--steps` times (100) after ten
//! untimed, at a context of `--position` positions (576: a prompt of 512 and half of 128 generated
//! tokens, the middle of serve_bench's decoding). The model's numbers are the real ones; what the
//! caches hold before the position is zeros or random, which costs the same. The paged cache has
//! as many blocks as the steps need, or `--pool` blocks if that is more (a server's pools are
//! sized by its memory budget).
//!
//! - the whole step: the engine (`Model::next_logits` over its own cache) against
//!   `Model::forward_batch` over a paged cache, each with greedy picking; and both with every
//!   step sent to the GPU before the last is waited for, as the engine and the batcher decode:
//!   for the batched step with the attention pools among what that evaluates, as the batcher
//!   did, and without them, as it does. The batched steps decode one sequence, or N at the same
//!   position with `--sequences N`. For one sequence, two steps between the two: the batched
//!   step with its attention layers on the engine's cache, and with its recurrent layers on the
//!   engine's state, sent ahead, so that what each kind of layer costs in the batched step shows
//!   in the step as the batcher runs it.
//! - with `--split`, each whole step in three parts, one step at a time: building it on the host,
//!   sending it (`async_eval`: encoding it for the GPU and committing it) and waiting for it. With
//!   `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER` set high enough for a step to be one
//!   command buffer, the GPU starts when sending ends: sending is then the host's time alone and
//!   the wait the GPU's.
//! - the recurrent layers alone (their mixers, 24 of Qwen3.5's 32 layers), both ways.
//! - the attention layers alone (8), both ways.
//! - the parts of the batched path against the engine's, at the shapes of the model, as many as
//!   a step has of each: reading and writing a slot's recurrent state in a pool, writing a
//!   position's keys and values, the attention kernel, the rotary encoding, and making the step's
//!   host arrays. With `--parts`, only these, from the model's `config.json` without its weights;
//!   with `--whole`, only the whole steps.
use std::path::PathBuf;
use std::time::Instant;

use mlx_rt::fast::{rope, rope_dynamic, scaled_dot_product_attention, Frequencies, Mask};
use mlx_rt::serve::{paged_attention, Attend, Batch, BatchSequence, PagedCache, PagedOptions};
use mlx_rt::{async_eval, eval_all, random, Array, Cx, Dtype, Error, Parameters, Priority, Result, Step, Worker};
use qwen35::model::{token_ids, Cache, Config, Mixer, Model};

const BLOCK: i32 = 32;

struct Args {
    dir: PathBuf,
    position: i32,
    steps: usize,
    parts_only: bool,
    /// Blocks in the paged cache's pools, at least what the steps need
    pool: i32,
    /// Sequences in the batched steps
    sequences: i32,
    /// The whole step only, without the mixers and the parts
    whole: bool,
    /// Also each whole step in three parts: built, sent, waited for
    split: bool,
}

fn args() -> Args {
    let mut argv = std::env::args().skip(1);
    let dir = PathBuf::from(argv.next().expect("usage: decode_parts <model directory> [--position N] [--steps N]"));
    let mut args =
        Args { dir, position: 576, steps: 100, parts_only: false, pool: 0, sequences: 1, whole: false, split: false };
    while let Some(flag) = argv.next() {
        match flag.as_str() {
            "--position" => args.position = argv.next().and_then(|v| v.parse().ok()).expect("--position N"),
            "--steps" => args.steps = argv.next().and_then(|v| v.parse().ok()).expect("--steps N"),
            "--parts" => args.parts_only = true,
            "--pool" => args.pool = argv.next().and_then(|v| v.parse().ok()).expect("--pool N"),
            "--sequences" => args.sequences = argv.next().and_then(|v| v.parse().ok()).expect("--sequences N"),
            "--whole" => args.whole = true,
            "--split" => args.split = true,
            other => panic!("unknown argument {other}; see --help"),
        }
    }
    args
}

/// Milliseconds per step of `step`, which builds one step and returns what to evaluate, over
/// `steps` steps after ten untimed. Also the share of it spent building, on the host.
fn time(steps: usize, mut step: impl FnMut(i32) -> Result<Vec<Array>>) -> Result<(f64, f64)> {
    for i in 0..10 {
        let out = step(i)?;
        eval_all(&out.iter().collect::<Vec<_>>())?;
    }
    let (mut total, mut building) = (0.0, 0.0);
    for i in 0..steps {
        let start = Instant::now();
        let out = step(10 + i as i32)?;
        let built = start.elapsed();
        eval_all(&out.iter().collect::<Vec<_>>())?;
        total += start.elapsed().as_secs_f64();
        building += built.as_secs_f64();
    }
    Ok((total * 1e3 / steps as f64, building * 1e3 / steps as f64))
}

/// [`time`] with every step sent to the GPU before the step before it is waited for, as the
/// batcher and the engine decode, so that building a step overlaps the GPU's work on the last.
/// What a step returns last is what is waited for; the rest is only sent. The second number is
/// the host's time to build and send a step.
fn ahead(steps: usize, mut step: impl FnMut(i32) -> Result<Vec<Array>>) -> Result<(f64, f64)> {
    let mut send = |i: i32| -> Result<(Array, f64)> {
        let start = Instant::now();
        let mut out = step(i)?;
        async_eval(&out.iter().collect::<Vec<_>>())?;
        let sent = start.elapsed().as_secs_f64();
        Ok((out.pop().ok_or_else(|| Error::new("a step returned nothing"))?, sent))
    };
    let (mut last, _) = send(0)?;
    for i in 1..10 {
        let (next, _) = send(i)?;
        eval_all(&[&last])?;
        last = next;
    }
    let (start, mut building) = (Instant::now(), 0.0);
    for i in 0..steps {
        let (next, sent) = send(10 + i as i32)?;
        building += sent;
        eval_all(&[&last])?;
        last = next;
    }
    eval_all(&[&last])?;
    Ok((start.elapsed().as_secs_f64() * 1e3 / steps as f64, building * 1e3 / steps as f64))
}

/// [`time`] in three parts, one step at a time: building it, sending it (`async_eval`) and
/// waiting for it, in milliseconds per step.
fn split(steps: usize, mut step: impl FnMut(i32) -> Result<Vec<Array>>) -> Result<[f64; 3]> {
    for i in 0..10 {
        let out = step(i)?;
        eval_all(&out.iter().collect::<Vec<_>>())?;
    }
    let mut sums = [0.0; 3];
    for i in 0..steps {
        let start = Instant::now();
        let out = step(10 + i as i32)?;
        let built = Instant::now();
        let out: Vec<&Array> = out.iter().collect();
        async_eval(&out)?;
        let sent = Instant::now();
        eval_all(&out)?;
        sums[0] += (built - start).as_secs_f64();
        sums[1] += (sent - built).as_secs_f64();
        sums[2] += sent.elapsed().as_secs_f64();
    }
    Ok(sums.map(|sum| sum * 1e3 / steps as f64))
}

fn row(what: &str, (ms, build): (f64, f64)) {
    println!("| {what} | {ms:.2} ms | {build:.2} ms |");
}

fn split_row(what: &str, [built, sent, waited]: [f64; 3]) {
    let total = built + sent + waited;
    println!("| {what} | {built:.2} ms | {sent:.2} ms | {waited:.2} ms | {total:.2} ms |");
}

/// A paged cache for the model with `slots` state slots and blocks for `positions` positions and
/// some to spare, and the block table of the one sequence in it.
fn paged(model: &Model, slots: u32, positions: i32, pool: i32) -> Result<(PagedCache, Vec<u32>)> {
    let (cache, mut tables) = paged_for(model, 1, slots, positions, pool)?;
    Ok((cache, tables.remove(0)))
}

/// [`paged`] for `sequences` sequences, each with blocks of its own.
fn paged_for(
    model: &Model,
    sequences: i32,
    slots: u32,
    positions: i32,
    pool: i32,
) -> Result<(PagedCache, Vec<Vec<u32>>)> {
    let blocks = (positions + 256) / BLOCK + 1;
    let all = (blocks * sequences).max(pool);
    let cache = PagedCache::new(model.served_layers(Dtype::Bfloat16), BLOCK, all as u32, slots)?;
    let tables = (0..sequences).map(|s| ((s * blocks) as u32..((s + 1) * blocks) as u32).collect()).collect();
    Ok((cache, tables))
}

fn decode_batch(table: &[u32], position: i32, token: u32) -> Result<Batch> {
    decode_batch_of(&[table], position, token)
}

/// A decoding step of one token for each sequence of `tables`, all at `position`, sequence `i` in
/// slot `i`.
fn decode_batch_of<T: AsRef<[u32]>>(tables: &[T], position: i32, token: u32) -> Result<Batch> {
    let mut batch = Batch::new(BLOCK);
    let tokens = [token];
    for (slot, table) in tables.iter().enumerate() {
        batch.push(BatchSequence {
            tokens: &tokens,
            position,
            table: table.as_ref(),
            slot: slot as u32,
            fresh: false,
            sample: true,
            bidirectional: &[],
        })?;
    }
    Ok(batch)
}

fn run(model: &Model, cx: &mut Cx<'_>, args: &Args) -> Result<()> {
    let config = &model.config;
    let p = args.position;
    let steps = args.steps;
    let hidden = config.hidden_size;
    let token = 1000u32;
    println!("context of {p} positions, {steps} steps each\n");
    println!("| what | per step | building it on the host |");
    println!("|---|---|---|");

    // the whole step
    let mut splits = Vec::new();
    let prompt: Vec<i32> = (0..p).map(|i| 1000 + (i * 7919) % 100_000).collect();
    let filled = |cache: &mut Cache| -> Result<()> {
        let logits = model.next_logits(&token_ids(&prompt)?, cache)?;
        let mut held = cache.arrays();
        held.push(&logits);
        eval_all(&held)
    };
    {
        let mut cache = Cache::new(config);
        filled(&mut cache)?;
        let mut step = |_: i32| -> Result<Vec<Array>> {
            let choice = model.next_logits(&token_ids(&[token as i32])?, &mut cache)?.argmax(Some(-1), true)?;
            let mut out: Vec<Array> = cache.arrays().into_iter().cloned().collect();
            out.push(choice);
            Ok(out)
        };
        row("whole step, engine", time(steps, &mut step)?);
        row("whole step, engine, sent ahead", ahead(steps, &mut step)?);
        if args.split {
            splits.push(("whole step, engine".to_string(), split(steps, &mut step)?));
        }
    }
    // sent ahead: with the pools among what is evaluated, or the tokens and the state only
    let n = args.sequences;
    let seqs = if n == 1 { "1 sequence".to_string() } else { format!("{n} sequences") };
    for sent_ahead in [None, Some(true), Some(false)] {
        let (mut cache, tables) = paged_for(model, n, n as u32, p + 2 * (steps as i32 + 10), args.pool)?;
        let with_pools = sent_ahead != Some(false);
        let mut step = |i: i32| -> Result<Vec<Array>> {
            let batch = decode_batch_of(&tables, p + i, token)?;
            let logits = {
                let mut view = cache.view(&batch)?;
                model.forward_batch(cx, &batch, &mut view)?
            };
            let choice = logits.argmax(Some(-1), false)?.astype(Dtype::Uint32)?;
            let held = if with_pools { cache.arrays() } else { cache.state_arrays() };
            let mut out: Vec<Array> = held.into_iter().cloned().collect();
            out.push(choice);
            Ok(out)
        };
        let what = format!("whole step, batched, {seqs}");
        match sent_ahead {
            None => {
                row(&what, time(steps, &mut step)?);
                if args.split {
                    splits.push((what, split(steps, &mut step)?));
                }
            }
            Some(true) => row(&format!("{what}, sent ahead with the pools"), ahead(steps, &mut step)?),
            Some(false) => row(&format!("{what}, sent ahead without the pools"), ahead(steps, &mut step)?),
        }
    }
    // the batched step with one kind of layer on the engine's cache instead
    if n == 1 {
        for engine_attention in [true, false] {
            let (mut cache, table) = paged(model, 1, p + 2 * (steps as i32 + 10), args.pool)?;
            let mut engine = Cache::new(config);
            filled(&mut engine)?;
            let mut step = |i: i32| -> Result<Vec<Array>> {
                let batch = decode_batch(&table, p + i, token)?;
                let positions = batch.positions()?.clone();
                let mut h = model.embed(&token_ids(&[token as i32])?)?.reshape(&[1, hidden])?;
                {
                    let mut view = cache.view(&batch)?;
                    for (index, layer) in model.layers.iter().enumerate() {
                        let on_engine = matches!(layer.mixer, Mixer::Attention(_)) == engine_attention;
                        h = match on_engine {
                            true => {
                                let state = engine.layer_mut(index).ok_or_else(|| Error::new("no such layer"))?;
                                layer.forward(&h.reshape(&[1, 1, hidden])?, state)?.reshape(&[1, hidden])?
                            }
                            false => layer.forward_batch(&h, &positions, &batch, &mut view, index)?,
                        };
                    }
                }
                let choice = model.final_logits(&h)?.argmax(Some(-1), false)?.astype(Dtype::Uint32)?;
                let mut out: Vec<Array> = cache.state_arrays().into_iter().cloned().collect();
                out.extend(engine.arrays().into_iter().cloned());
                out.push(choice);
                Ok(out)
            };
            let what = match engine_attention {
                true => "whole step, batched, attention layers on the engine's cache, sent ahead",
                false => "whole step, batched, recurrent layers on the engine's state, sent ahead",
            };
            row(what, ahead(steps, &mut step)?);
        }
    }
    if !splits.is_empty() {
        println!("\n| one step at a time | built | sent | waited for | in all |");
        println!("|---|---|---|---|---|");
        for (what, parts) in &splits {
            split_row(what, *parts);
        }
    }
    if args.whole {
        return Ok(());
    }
    if !splits.is_empty() {
        println!("\n| what | per step | building it on the host |");
        println!("|---|---|---|");
    }

    // the mixers alone
    let x = random::normal(&[1, 1, hidden], Dtype::Bfloat16, 0.0, 1.0, None)?;
    let flat = x.reshape(&[1, hidden])?;
    let deltas: Vec<usize> =
        model.layers.iter().enumerate().filter(|(_, l)| matches!(l.mixer, Mixer::Delta(_))).map(|(i, _)| i).collect();
    let attentions: Vec<usize> = model
        .layers
        .iter()
        .enumerate()
        .filter(|(_, l)| matches!(l.mixer, Mixer::Attention(_)))
        .map(|(i, _)| i)
        .collect();
    {
        let mut cache = Cache::new(config);
        row(
            &format!("{} recurrent mixers, engine", deltas.len()),
            time(steps, |_| {
                let mut out = Vec::new();
                for &i in &deltas {
                    let (Mixer::Delta(delta), Some(qwen35::model::LayerCache::Delta(state))) =
                        (&model.layers[i].mixer, cache.layer_mut(i))
                    else {
                        return Err(Error::new("not a recurrent layer"));
                    };
                    out.push(delta.forward(&x, state)?);
                }
                out.extend(cache.arrays().into_iter().cloned());
                Ok(out)
            })?,
        );
    }
    for slots in [1, 16] {
        let (mut cache, table) = paged(model, slots, p + 2 * (steps as i32 + 10), args.pool)?;
        row(
            &format!("{} recurrent mixers, batched, {slots} slot(s)", deltas.len()),
            time(steps, |i| {
                let batch = decode_batch(&table, p + i, token)?;
                let mut out = Vec::new();
                {
                    let mut view = cache.view(&batch)?;
                    for &l in &deltas {
                        let Mixer::Delta(delta) = &model.layers[l].mixer else {
                            return Err(Error::new("not a recurrent layer"));
                        };
                        out.push(delta.forward_batch(&flat, &batch, &mut view, l)?);
                    }
                }
                out.extend(cache.arrays().into_iter().cloned());
                Ok(out)
            })?,
        );
    }
    {
        let mut cache = Cache::new(config);
        let prompt = random::normal(&[1, p, hidden], Dtype::Bfloat16, 0.0, 1.0, None)?;
        for &i in &attentions {
            let (Mixer::Attention(attention), Some(qwen35::model::LayerCache::Attention(kv))) =
                (&model.layers[i].mixer, cache.layer_mut(i))
            else {
                return Err(Error::new("not an attention layer"));
            };
            attention.forward(&prompt, kv)?;
        }
        eval_all(&cache.arrays())?;
        row(
            &format!("{} attention mixers, engine", attentions.len()),
            time(steps, |_| {
                let mut out = Vec::new();
                for &i in &attentions {
                    let (Mixer::Attention(attention), Some(qwen35::model::LayerCache::Attention(kv))) =
                        (&model.layers[i].mixer, cache.layer_mut(i))
                    else {
                        return Err(Error::new("not an attention layer"));
                    };
                    out.push(attention.forward(&x, kv)?);
                }
                out.extend(cache.arrays().into_iter().cloned());
                Ok(out)
            })?,
        );
    }
    {
        let (mut cache, table) = paged(model, 1, p + 2 * (steps as i32 + 10), args.pool)?;
        row(
            &format!("{} attention mixers, batched", attentions.len()),
            time(steps, |i| {
                let batch = decode_batch(&table, p + i, token)?;
                let mut out = Vec::new();
                {
                    let positions = batch.positions()?.clone();
                    let mut view = cache.view(&batch)?;
                    for &l in &attentions {
                        let Mixer::Attention(attention) = &model.layers[l].mixer else {
                            return Err(Error::new("not an attention layer"));
                        };
                        out.push(attention.forward_batch(&flat, &positions, &mut view, l)?);
                    }
                }
                out.extend(cache.arrays().into_iter().cloned());
                Ok(out)
            })?,
        );
    }

    parts(config, args, deltas.len(), attentions.len())
}

/// The parts, each as many times as a step has it.
fn parts(config: &Config, args: &Args, deltas: usize, attentions: usize) -> Result<()> {
    let (p, steps) = (args.position, args.steps);
    let (heads, kv_heads, dim) = (config.heads, config.kv_heads, config.head_dim);
    let state = [config.delta_value_heads, config.delta_value_dim, config.delta_key_dim];
    let normal = |shape: &[i32], dtype| random::normal(shape, dtype, 0.0, 1.0, None);

    // the recurrent state of one sequence, read, changed as the kernel would (read and written
    // once) and written back
    {
        let mut states: Vec<Array> = (0..deltas).map(|_| normal(&state, Dtype::Float32)).collect::<Result<_>>()?;
        row(
            &format!("recurrent state x{deltas}, engine: kept as an array"),
            time(steps, |_| {
                for s in states.iter_mut() {
                    *s = s.mul_scalar(0.999)?;
                }
                Ok(states.clone())
            })?,
        );
    }
    for slots in [1, 16] {
        let mut shape = vec![slots];
        shape.extend(state);
        let mut pools: Vec<Array> =
            (0..deltas).map(|_| Array::zeros(&shape, Dtype::Float32)?.contiguous()).collect::<Result<_>>()?;
        eval_all(&pools.iter().collect::<Vec<_>>())?;
        row(
            &format!("recurrent state x{deltas}, pool of {slots}: slice, slice update"),
            time(steps, |_| {
                for pool in pools.iter_mut() {
                    let new = pool.range(0, 0..1)?.mul_scalar(0.999)?;
                    *pool = pool.with_range(0, 0..1, &new)?;
                }
                Ok(pools.clone())
            })?,
        );
        let index = Array::from_i32(&[0], &[1])?;
        row(
            &format!("recurrent state x{deltas}, pool of {slots}: take, scatter"),
            time(steps, |_| {
                for pool in pools.iter_mut() {
                    let new = pool.take(&index, 0)?.mul_scalar(0.999)?;
                    let mut update = vec![1, 1];
                    update.extend(state);
                    *pool = pool.scatter(&[&index], &new.reshape(&update)?, &[0])?;
                }
                Ok(pools.clone())
            })?,
        );
    }

    // writing one position's keys and values
    let blocks = (p + 2 * (steps as i32 + 10) + 256) / BLOCK + 1;
    {
        let room = (p + 2 * (steps as i32 + 10) + 255) / 256 * 256;
        let mut held: Vec<Array> = (0..2 * attentions)
            .map(|_| Array::zeros(&[1, kv_heads, room, dim], Dtype::Bfloat16)?.contiguous())
            .collect::<Result<_>>()?;
        let new = normal(&[1, kv_heads, 1, dim], Dtype::Bfloat16)?;
        eval_all(&held.iter().collect::<Vec<_>>())?;
        row(
            &format!("keys and values x{attentions}, engine: slice update"),
            time(steps, |i| {
                for h in held.iter_mut() {
                    *h = h.with_range(2, p + i..p + i + 1, &new)?;
                }
                Ok(held.clone())
            })?,
        );
    }
    {
        let mut pools: Vec<Array> = (0..2 * attentions)
            .map(|_| Array::zeros(&[blocks, kv_heads, BLOCK, dim], Dtype::Bfloat16)?.contiguous())
            .collect::<Result<_>>()?;
        let new = normal(&[1, 1, kv_heads, 1, dim], Dtype::Bfloat16)?;
        eval_all(&pools.iter().collect::<Vec<_>>())?;
        row(
            &format!("keys and values x{attentions}, batched: scatter by block and offset"),
            time(steps, |i| {
                let at = p + i;
                let block = Array::from_i32(&[at / BLOCK], &[1])?;
                let offset = Array::from_i32(&[at % BLOCK], &[1])?;
                for pool in pools.iter_mut() {
                    *pool = pool.scatter(&[&block, &offset], &new, &[0, 2])?;
                }
                Ok(pools.clone())
            })?,
        );
    }

    // attention of one query over the context
    let scale = (dim as f32).powf(-0.5);
    {
        let keys = normal(&[1, kv_heads, p, dim], Dtype::Bfloat16)?;
        let values = normal(&[1, kv_heads, p, dim], Dtype::Bfloat16)?;
        let q = normal(&[1, heads, 1, dim], Dtype::Bfloat16)?;
        eval_all(&[&keys, &values, &q])?;
        row(
            &format!("attention x{attentions}, engine: fused attention"),
            time(steps, |_| {
                (0..attentions).map(|_| scaled_dot_product_attention(&q, &keys, &values, scale, Mask::None)).collect()
            })?,
        );
    }
    {
        let keys = normal(&[blocks, kv_heads, BLOCK, dim], Dtype::Bfloat16)?;
        let values = normal(&[blocks, kv_heads, BLOCK, dim], Dtype::Bfloat16)?;
        let q = normal(&[1, heads, dim], Dtype::Bfloat16)?;
        let table: Vec<i32> = (0..(p + BLOCK) / BLOCK).collect();
        let tables = Array::from_i32(&table, &[1, table.len() as i32])?;
        let lengths = Array::from_i32(&[p], &[1])?;
        eval_all(&[&keys, &values, &q])?;
        for (partitions, query_group) in
            [(None, None), (Some(1), None), (None, Some(1)), (None, Some(2)), (None, Some(4))]
        {
            let options = PagedOptions { scale, window: None, soft_cap: None, sinks: None, partitions, query_group };
            let label = match (partitions, query_group) {
                (Some(n), _) => format!("paged kernel, {n} partition"),
                (None, Some(g)) => format!("paged kernel, {g} query head(s) per threadgroup"),
                (None, None) => "paged kernel".to_string(),
            };
            row(
                &format!("attention x{attentions}, batched: {label}"),
                time(steps, |_| {
                    (0..attentions)
                        .map(|_| paged_attention(&q, &keys, &values, &tables, &lengths, p, &options))
                        .collect()
                })?,
            );
        }
    }

    // rotary encoding of the queries and keys
    {
        let q = normal(&[1, heads, 1, dim], Dtype::Bfloat16)?;
        let k = normal(&[1, kv_heads, 1, dim], Dtype::Bfloat16)?;
        eval_all(&[&q, &k])?;
        let (dims, base) = (config.rope_dims, config.rope_base);
        row(
            &format!("rotary x{attentions}, engine: offset"),
            time(steps, |i| {
                let mut out = Vec::new();
                for _ in 0..attentions {
                    out.push(rope(&q, dims, false, base, 1.0, p + i)?);
                    out.push(rope(&k, dims, false, base, 1.0, p + i)?);
                }
                Ok(out)
            })?,
        );
        let qd = q.reshape(&[1, heads, 1, dim])?;
        let kd = k.reshape(&[1, kv_heads, 1, dim])?;
        row(
            &format!("rotary x{attentions}, batched: positions array"),
            time(steps, |i| {
                let positions = Array::from_i32(&[p + i], &[1])?;
                let mut out = Vec::new();
                for _ in 0..attentions {
                    out.push(rope_dynamic(&qd, dims, false, Frequencies::Base(base), 1.0, &positions)?);
                    out.push(rope_dynamic(&kd, dims, false, Frequencies::Base(base), 1.0, &positions)?);
                }
                Ok(out)
            })?,
        );
    }

    // the host arrays of a step: the batch's and the view's, without the model
    {
        let (mut cache, table) = {
            let layers = vec![mlx_rt::serve::LayerCache::Attention {
                kv_heads,
                head_dim: dim,
                dtype: Dtype::Bfloat16,
                window: None,
            }];
            (PagedCache::new(layers, BLOCK, blocks as u32, 1)?, (0..blocks as u32).collect::<Vec<_>>())
        };
        let q = normal(&[1, heads, dim], Dtype::Bfloat16)?;
        let kv = normal(&[1, kv_heads, dim], Dtype::Bfloat16)?;
        eval_all(&[&q, &kv])?;
        row(
            "one attention layer with the step's host arrays, batched",
            time(steps, |i| {
                let batch = decode_batch(&table, p + i, 1000)?;
                let out = cache.view(&batch)?.attend(0, &q, &kv, &kv, &Attend::new(scale))?;
                let mut all: Vec<Array> = cache.arrays().into_iter().cloned().collect();
                all.push(out);
                Ok(all)
            })?,
        );
    }
    Ok(())
}

/// What `--help` prints: the comment at the top of this file (`examples/help-build.rs`)
const HELP: &str = include_str!(concat!(env!("OUT_DIR"), "/help/decode_parts.txt"));

fn main() -> Result<()> {
    if std::env::args().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    let args = args();
    let worker = Worker::spawn("decode_parts")?;
    if args.parts_only {
        let path = args.dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let config = Config::from_json(&text)?;
        let deltas = (0..config.layers).filter(|&i| config.is_delta(i)).count();
        let attentions = config.layers as usize - deltas;
        println!("context of {} positions, {} steps each\n", args.position, args.steps);
        println!("| what | per step | building it on the host |");
        println!("|---|---|---|");
        return worker.run(move || parts(&config, &args, deltas, attentions));
    }
    let dir = args.dir.clone();
    let model = worker.own(move || Model::from_dir(&dir))?;
    let mut args = Some(args);
    worker
        .spawn_task(Priority::Normal, move |cx| {
            let model = cx.borrow(&model)?;
            let args = args.take().ok_or_else(|| Error::new("run twice"))?;
            run(&model, cx, &args)?;
            Ok(Step::Done(()))
        })
        .wait()
}
