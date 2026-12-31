//! Where the time of a step with proposed tokens goes (speculative decoding): the batched forward
//! pass over a paged cache with decoding sequences that each read their last token and `k`
//! proposed tokens after it, against the plain decoding step, whole and by part.
//!
//! ```text
//! verify_parts <model directory> [--position N] [--steps N] [--sequences 1,8] [--proposed 1,2,4,10] [--rows 1,2,4,8,16,32] [--memory]
//! ```
//!
//! Every measurement builds a step, evaluates it and waits, `--steps` times (30) after five
//! untimed, every sequence at a context of `--position` positions (576), each in a slot and blocks
//! of its own. What the caches hold is zeros, which costs what anything else does. Per number of
//! sequences and of proposed tokens `k`:
//!
//! - the whole step, one at a time (built, sent with `async_eval`, waited for), with the spans
//!   laid out as the batcher lays them out: decoding sequences of one token first, then those
//!   with proposed tokens, each a span that samples at every token. Two ways: as the batcher runs
//!   it, with the state of the recurrent layers settled after the tokens are picked (a lazily
//!   computed number of tokens that stay, here one, then `Model::settle_batch`), all in one
//!   evaluation; and without the settling, the forward pass and the pick alone.
//! - the parts, each alone over the same layout: the 24 recurrent mixers, the 8 attention
//!   mixers, the 32 MLPs with their norms, and the head (final norm, output layer, greedy pick)
//!   over the sampled rows.
//! - `--rows`: plain decoding steps of that many sequences, one at a time and sent ahead: what a
//!   row of a step costs.
//! - `--memory`: instead of the times, what a step takes beyond what MLX holds before and after
//!   it (MLX's peak, started again for each step, against its active memory before and after,
//!   read once the step is done): a plain decoding step of the sequences, one whose rows come in
//!   another order than the step before (the state is gathered), one with `k` tokens proposed for
//!   one sequence, whose row the batcher moves after the others, and one with `k` proposed for
//!   every sequence, each with the state settled as the batcher settles it.
//!
//! The first version of this program (commit b5490b5) measured the branch before the step was
//! changed: the state kept after every token of a span and written back after the step.
use std::path::PathBuf;
use std::time::Instant;

use mlx_rt::serve::{Batch, BatchSequence, PagedCache};
use mlx_rt::{async_eval, eval_all, memory, synchronize, Array, Cx, Dtype, Error, Priority, Result, Step, Worker};
use qwen35::model::{Mixer, Model};

const BLOCK: i32 = 32;

struct Args {
    dir: PathBuf,
    position: i32,
    steps: usize,
    sequences: Vec<usize>,
    proposed: Vec<usize>,
    rows: Vec<usize>,
    memory: bool,
}

fn list(value: Option<String>, flag: &str) -> Vec<usize> {
    value
        .unwrap_or_else(|| panic!("{flag} N,N,..."))
        .split(',')
        .map(|v| v.parse().unwrap_or_else(|_| panic!("{flag} N,N,...")))
        .collect()
}

fn args() -> Args {
    let mut argv = std::env::args().skip(1);
    let dir = PathBuf::from(argv.next().expect("usage: verify_parts <model directory> [options]"));
    let mut args = Args {
        dir,
        position: 576,
        steps: 30,
        sequences: vec![1, 8],
        proposed: vec![1, 2, 4, 10],
        rows: vec![1, 2, 4, 8, 16, 24, 32, 48],
        memory: false,
    };
    while let Some(flag) = argv.next() {
        match flag.as_str() {
            "--position" => args.position = argv.next().and_then(|v| v.parse().ok()).expect("--position N"),
            "--steps" => args.steps = argv.next().and_then(|v| v.parse().ok()).expect("--steps N"),
            "--sequences" => args.sequences = list(argv.next(), "--sequences"),
            "--proposed" => args.proposed = list(argv.next(), "--proposed"),
            "--rows" => args.rows = list(argv.next(), "--rows"),
            "--memory" => args.memory = true,
            other => panic!("unknown argument {other}; see --help"),
        }
    }
    args
}

/// Milliseconds per step of `step` in three parts, one step at a time: building it, sending it
/// (`async_eval`) and waiting for it; after five untimed.
fn split(steps: usize, mut step: impl FnMut() -> Result<Vec<Array>>) -> Result<[f64; 3]> {
    for _ in 0..5 {
        let out = step()?;
        eval_all(&out.iter().collect::<Vec<_>>())?;
    }
    let mut sums = [0.0; 3];
    for _ in 0..steps {
        let start = Instant::now();
        let out = step()?;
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

/// Milliseconds per step with every step sent before the one before it is waited for, as the
/// batcher decodes; what a step returns last is what is waited for.
fn ahead(steps: usize, mut step: impl FnMut() -> Result<Vec<Array>>) -> Result<f64> {
    let mut send = || -> Result<Array> {
        let mut out = step()?;
        async_eval(&out.iter().collect::<Vec<_>>())?;
        out.pop().ok_or_else(|| Error::new("a step returned nothing"))
    };
    let mut last = send()?;
    for _ in 0..5 {
        let next = send()?;
        eval_all(&[&last])?;
        last = next;
    }
    let start = Instant::now();
    for _ in 0..steps {
        let next = send()?;
        eval_all(&[&last])?;
        last = next;
    }
    eval_all(&[&last])?;
    Ok(start.elapsed().as_secs_f64() * 1e3 / steps as f64)
}

fn split_row(what: &str, [built, sent, waited]: [f64; 3], plain: Option<f64>) {
    let total = built + sent + waited;
    let ratio = plain.map_or(String::new(), |plain| format!("{:.2} ×", total / plain));
    println!("| {what} | {built:.2} | {sent:.2} | {waited:.2} | {total:.2} | {ratio} |");
}

/// The layout of one step: `plain` sequences of one token, then one span of `1 + k` tokens for
/// each `k` of `proposed`, the fewest first. The number of tokens of each span.
fn layout(plain: usize, proposed: &[usize]) -> Vec<usize> {
    let mut sorted = proposed.to_vec();
    sorted.sort();
    (0..plain).map(|_| 1).chain(sorted.into_iter().map(|k| 1 + k)).collect()
}

/// A paged cache for `sequences` sequences of `positions` positions and some to spare, each in a
/// slot and blocks of its own.
fn paged(model: &Model, sequences: usize, positions: i32) -> Result<(PagedCache, Vec<Vec<u32>>)> {
    let blocks = (positions + 64) / BLOCK + 1;
    let all = blocks * sequences as i32;
    let cache = PagedCache::new(model.served_layers(Dtype::Bfloat16), BLOCK, all as u32, sequences as u32)?;
    let tables = (0..sequences as i32).map(|s| ((s * blocks) as u32..((s + 1) * blocks) as u32).collect()).collect();
    Ok((cache, tables))
}

/// The step's batch: span `i` in slot `i`, every span at `position`.
fn batch(specs: &[usize], tables: &[Vec<u32>], position: i32) -> Result<Batch> {
    let spans: Vec<(u32, usize)> = specs.iter().enumerate().map(|(i, &len)| (i as u32, len)).collect();
    slotted(&spans, tables, position)
}

/// The step's batch of `spans`, each a slot and a number of tokens, every span at `position`.
fn slotted(spans: &[(u32, usize)], tables: &[Vec<u32>], position: i32) -> Result<Batch> {
    let mut batch = Batch::new(BLOCK);
    for (i, &(slot, len)) in spans.iter().enumerate() {
        let tokens: Vec<u32> = (0..len).map(|t| 1000 + t as u32 * 7).collect();
        batch.push(BatchSequence {
            tokens: &tokens,
            position,
            table: &tables[slot as usize],
            slot,
            fresh: false,
            sample: true,
            bidirectional: &[],
        })?;
        if len > 1 {
            batch.sample_every(i)?;
        }
    }
    Ok(batch)
}

fn deltas(model: &Model) -> Vec<usize> {
    let delta = |(i, l): (usize, &qwen35::model::Layer)| matches!(l.mixer, Mixer::Delta(_)).then_some(i);
    model.layers.iter().enumerate().filter_map(delta).collect()
}

fn attentions(model: &Model) -> Vec<usize> {
    let attention = |(i, l): (usize, &qwen35::model::Layer)| matches!(l.mixer, Mixer::Attention(_)).then_some(i);
    model.layers.iter().enumerate().filter_map(attention).collect()
}

/// One step of `specs`: what to evaluate, the pools and the picked tokens. With `settle`, the
/// state of the recurrent layers set back to the first token of every span with proposed
/// tokens, by a number computed from the picked tokens, as the batcher does.
fn one_step(
    model: &Model,
    cx: &mut Cx<'_>,
    cache: &mut PagedCache,
    specs: &[usize],
    tables: &[Vec<u32>],
    position: i32,
    settle: bool,
) -> Result<Vec<Array>> {
    let batch = batch(specs, tables, position)?;
    step_of(model, cx, cache, &batch, settle)
}

/// [`one_step`] of a batch already made.
fn step_of(model: &Model, cx: &mut Cx<'_>, cache: &mut PagedCache, batch: &Batch, settle: bool) -> Result<Vec<Array>> {
    let specs: Vec<usize> = batch.spans().iter().map(|span| span.len).collect();
    let picked = {
        let mut view = cache.view(batch)?;
        let logits = model.forward_batch(cx, batch, &mut view)?;
        let picked = logits.argmax(Some(-1), false)?.astype(Dtype::Int32)?;
        if settle && specs.iter().any(|&len| len > 1) {
            // a span's first row, and one token staying of every span with proposed tokens: a
            // number that depends on the picked tokens, as the batcher's does
            let mut first = Vec::new();
            let mut row = 0;
            for &len in &specs {
                first.push(row);
                row += if len > 1 { len as i32 } else { 1 };
            }
            let lengths: Vec<i32> = specs.iter().map(|&len| len as i32).collect();
            let count = specs.len() as i32;
            let first = picked.take(&Array::from_i32(&first, &[count])?, 0)?;
            let one = first.mul(&Array::scalar(0i32)?)?.add(&Array::scalar(1i32)?)?;
            let proposed = Array::from_i32(&lengths, &[count])?.gt(&Array::scalar(1i32)?)?;
            let stay = mlx_rt::where_(&proposed, &one, &Array::from_i32(&lengths, &[count])?)?;
            model.settle_batch(batch, &mut view, &stay)?;
        }
        picked
    };
    let mut out: Vec<Array> = cache.arrays().into_iter().cloned().collect();
    out.push(picked);
    Ok(out)
}

/// What a step of `spans` (slot, tokens) takes beyond what MLX holds before and after it, in
/// MiB, with the state settled where tokens are proposed; and what MLX holds before it.
fn step_memory(
    model: &Model,
    cx: &mut Cx<'_>,
    cache: &mut PagedCache,
    spans: &[(u32, usize)],
    tables: &[Vec<u32>],
    position: i32,
) -> Result<(f64, f64)> {
    let batch = slotted(spans, tables, position)?;
    synchronize()?;
    let before = memory::active()?;
    memory::reset_peak()?;
    let out = step_of(model, cx, cache, &batch, true)?;
    eval_all(&out.iter().collect::<Vec<_>>())?;
    drop(out);
    // what the work used is let go of once Metal reports it complete
    synchronize()?;
    let (peak, after) = (memory::peak()?, memory::active()?);
    let mib = |bytes: usize| bytes as f64 / (1u64 << 20) as f64;
    Ok((mib(peak.saturating_sub(before.max(after))), mib(before)))
}

/// `--memory`: per number of sequences, what a plain step, one in another order than the step
/// before, and steps with proposed tokens take beyond what is held before and after them.
fn memory_table(model: &Model, cx: &mut Cx<'_>, args: &Args) -> Result<()> {
    println!("context of {} positions; MiB a step takes beyond what MLX holds before and after it\n", args.position);
    println!("| sequences | step | MiB beyond | MLX active before, MiB |");
    println!("|---:|---|---:|---:|");
    for &n in &args.sequences {
        let (mut cache, tables) = paged(model, n, args.position + 64)?;
        let n32 = n as u32;
        let plain: Vec<(u32, usize)> = (0..n32).map(|slot| (slot, 1)).collect();
        // the first sequence's row after the others, as the batcher lays out a span with
        // proposed tokens
        let moved: Vec<(u32, usize)> = (1..n32).chain(std::iter::once(0)).map(|slot| (slot, 1)).collect();
        let mut row = |what: String, spans: &[(u32, usize)], before: &[(u32, usize)]| -> Result<()> {
            // twice, after a step of `before` each time: the second is printed
            let mut got = (0.0, 0.0);
            for _ in 0..2 {
                step_memory(model, cx, &mut cache, before, &tables, args.position)?;
                got = step_memory(model, cx, &mut cache, spans, &tables, args.position)?;
            }
            println!("| {n} | {what} | {:.1} | {:.0} |", got.0, got.1);
            Ok(())
        };
        row("plain".to_string(), &plain, &plain)?;
        if n > 1 {
            row("plain, rows in another order than the step before".to_string(), &moved, &plain)?;
        }
        for &k in &args.proposed {
            if n > 1 {
                let mut one = moved.clone();
                one[n - 1].1 = 1 + k;
                row(format!("{} plain, 1 with {k} proposed (its row moved last)", n - 1), &one, &plain)?;
                let half: Vec<(u32, usize)> =
                    (0..n32).map(|slot| (slot, if slot < n32 - n32 / 2 { 1 } else { 1 + k })).collect();
                row(format!("{} plain, {} with {k} proposed", n - n / 2, n / 2), &half, &plain)?;
                let most: Vec<(u32, usize)> = (0..n32).map(|slot| (slot, if slot == 0 { 1 } else { 1 + k })).collect();
                row(format!("1 plain, {} with {k} proposed", n - 1), &most, &plain)?;
            }
            let all: Vec<(u32, usize)> = (0..n32).map(|slot| (slot, 1 + k)).collect();
            row(format!("{n} with {k} proposed"), &all, &plain)?;
        }
    }
    println!();
    Ok(())
}

/// The whole step of `specs`, with or without the settling.
fn whole(model: &Model, cx: &mut Cx<'_>, specs: &[usize], args: &Args, settle: bool) -> Result<[f64; 3]> {
    let (mut cache, tables) = paged(model, specs.len(), args.position + 64)?;
    split(args.steps, || one_step(model, cx, &mut cache, specs, &tables, args.position, settle))
}

/// The parts of the step of `specs`, each alone: milliseconds per step of the recurrent mixers,
/// the attention mixers, the MLPs and the head.
fn parts(model: &Model, specs: &[usize], args: &Args) -> Result<Vec<(String, [f64; 3])>> {
    let hidden = model.config.hidden_size;
    let rows: usize = specs.iter().sum();
    let x = mlx_rt::random::normal(&[rows as i32, hidden], Dtype::Bfloat16, 0.0, 1.0, None)?;
    eval_all(&[&x])?;
    let mut out = Vec::new();
    let (mut cache, tables) = paged(model, specs.len(), args.position + 64)?;
    let deltas = deltas(model);
    let attentions = attentions(model);
    out.push((
        format!("{} recurrent mixers", deltas.len()),
        split(args.steps, || {
            let batch = batch(specs, &tables, args.position)?;
            let mut out = Vec::new();
            {
                let mut view = cache.view(&batch)?;
                for &l in &deltas {
                    let Mixer::Delta(delta) = &model.layers[l].mixer else { return Err(Error::new("not recurrent")) };
                    out.push(delta.forward_batch(&x, &batch, &mut view, l)?);
                }
            }
            out.extend(cache.arrays().into_iter().cloned());
            Ok(out)
        })?,
    ));
    out.push((
        format!("{} attention mixers", attentions.len()),
        split(args.steps, || {
            let batch = batch(specs, &tables, args.position)?;
            let positions = batch.positions()?.clone();
            let mut out = Vec::new();
            {
                let mut view = cache.view(&batch)?;
                for &l in &attentions {
                    let Mixer::Attention(attention) = &model.layers[l].mixer else {
                        return Err(Error::new("not attention"));
                    };
                    out.push(attention.forward_batch(&x, &positions, &mut view, l)?);
                }
            }
            out.extend(cache.arrays().into_iter().cloned());
            Ok(out)
        })?,
    ));
    let zero = Array::zeros(&[rows as i32, hidden], Dtype::Bfloat16)?;
    out.push((
        format!("{} MLPs and their norms", model.layers.len()),
        split(args.steps, || {
            let mut h = x.clone();
            for layer in &model.layers {
                h = layer.after_mixer(&h, &zero)?;
            }
            Ok(vec![h])
        })?,
    ));
    let samples = batch(specs, &tables, args.position)?.sample_rows()?.clone();
    out.push((
        "head: norm, output layer, greedy pick".to_string(),
        split(args.steps, || {
            let rows = x.take(&samples, 0)?;
            Ok(vec![model.final_logits(&rows)?.argmax(Some(-1), false)?])
        })?,
    ));
    Ok(out)
}

fn run(model: &Model, cx: &mut Cx<'_>, args: &Args) -> Result<()> {
    if args.memory {
        return memory_table(model, cx, args);
    }
    println!("context of {} positions, {} steps each, milliseconds per step\n", args.position, args.steps);
    if !args.rows.is_empty() {
        println!("| plain decoding step | built | sent | waited for | one at a time | sent ahead |");
        println!("|---|---:|---:|---:|---:|---:|");
        for &n in &args.rows {
            let specs = layout(n, &[]);
            let (mut cache, tables) = paged(model, n, args.position + 64)?;
            let mut step = || -> Result<Vec<Array>> {
                let batch = batch(&specs, &tables, args.position)?;
                let logits = {
                    let mut view = cache.view(&batch)?;
                    model.forward_batch(cx, &batch, &mut view)?
                };
                let picked = logits.argmax(Some(-1), false)?.astype(Dtype::Uint32)?;
                let mut out: Vec<Array> = cache.state_arrays().into_iter().cloned().collect();
                out.push(picked);
                Ok(out)
            };
            let [built, sent, waited] = split(args.steps, &mut step)?;
            let total = built + sent + waited;
            let sent_ahead = ahead(args.steps, &mut step)?;
            println!("| {n} sequences | {built:.2} | {sent:.2} | {waited:.2} | {total:.2} | {sent_ahead:.2} |");
        }
        println!();
    }
    for &n in &args.sequences {
        let plain = layout(n, &[]);
        let base = whole(model, cx, &plain, args, false)?;
        let base_total: f64 = base.iter().sum();
        println!("### {n} sequences\n");
        println!("| whole step | built | sent | waited for | in all | against plain |");
        println!("|---|---:|---:|---:|---:|---:|");
        split_row("plain", base, Some(base_total));
        let mut layouts: Vec<(String, usize, Vec<usize>)> =
            args.proposed.iter().map(|&k| (format!("{k} proposed each"), 0, vec![k; n])).collect();
        if n >= 4 {
            layouts.push((format!("{} plain, {} with 4 proposed", n - n / 2, n / 2), n - n / 2, vec![4; n / 2]));
            layouts.push((format!("1 to {n} proposed, one each"), 0, (1..=n).collect()));
        }
        let mut by_part = Vec::new();
        for (what, plain_count, proposed) in &layouts {
            let specs = layout(*plain_count, proposed);
            let settled = whole(model, cx, &specs, args, true)?;
            split_row(&format!("{what}, state settled"), settled, Some(base_total));
            let unsettled = whole(model, cx, &specs, args, false)?;
            split_row(&format!("{what}, not settled"), unsettled, Some(base_total));
            by_part.push((what.clone(), specs));
        }
        println!("\n| part alone | built | sent | waited for | in all | against plain |");
        println!("|---|---:|---:|---:|---:|---:|");
        let base_parts = parts(model, &plain, args)?;
        for (what, parts) in &base_parts {
            split_row(&format!("plain: {what}"), *parts, None);
        }
        for (what, specs) in &by_part {
            for ((part, numbers), (_, base)) in parts(model, specs, args)?.iter().zip(&base_parts) {
                split_row(&format!("{what}: {part}"), *numbers, Some(base.iter().sum()));
            }
        }
        println!();
    }
    Ok(())
}

/// What `--help` prints: the comment at the top of this file (`examples/help-build.rs`)
const HELP: &str = include_str!(concat!(env!("OUT_DIR"), "/help/verify_parts.txt"));

fn main() -> Result<()> {
    if std::env::args().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    let args = args();
    let worker = Worker::spawn("verify_parts")?;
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
