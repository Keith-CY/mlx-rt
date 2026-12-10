//! Where the time of a step with proposed tokens goes (speculative decoding): the batched forward
//! pass over a paged cache with decoding sequences that each read their last token and `k`
//! proposed tokens after it, against the plain decoding step, whole and by part.
//!
//! ```text
//! verify_parts <model directory> [--position N] [--steps N] [--sequences 1,8] [--proposed 1,2,4,10] [--rows 1,2,4,8,16,32]
//! ```
//!
//! Every measurement builds a step, evaluates it and waits, `--steps` times (30) after five
//! untimed, every sequence at a context of `--position` positions (576), each in a slot and blocks
//! of its own. What the caches hold is zeros, which costs what anything else does. Per number of
//! sequences and of proposed tokens `k`:
//!
//! - the whole step, one at a time (built, sent with `async_eval`, waited for), with the spans
//!   laid out as the batcher lays them out: decoding sequences of one token first, then those
//!   with proposed tokens, each a span that samples at every token. Three ways for the layers with
//!   a state: the state kept inside the span after every token (what the batcher asks for, to put
//!   back the one after the last accepted token), and the put-back itself as the batcher does it
//!   after the step (the state after the first token written to the slot, and evaluated); the
//!   state kept after no token (one piece).
//! - the parts, each alone over the same layout: the 24 recurrent mixers (state kept after every
//!   token, and after none), the 8 attention mixers, the 32 MLPs with their norms, and the head
//!   (final norm, output layer, greedy pick) over the sampled rows.
//! - `--rows`: plain decoding steps of that many sequences, one at a time and sent ahead: what a
//!   row of a step costs.
use std::path::PathBuf;
use std::time::Instant;

use mlx_rt::serve::{Batch, BatchSequence, PagedCache};
use mlx_rt::{async_eval, eval_all, Array, Cx, Dtype, Error, Priority, Result, Step, Worker};
use qwen35::model::{Mixer, Model};

const BLOCK: i32 = 32;

struct Args {
    dir: PathBuf,
    position: i32,
    steps: usize,
    sequences: Vec<usize>,
    proposed: Vec<usize>,
    rows: Vec<usize>,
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
    };
    while let Some(flag) = argv.next() {
        match flag.as_str() {
            "--position" => args.position = argv.next().and_then(|v| v.parse().ok()).expect("--position N"),
            "--steps" => args.steps = argv.next().and_then(|v| v.parse().ok()).expect("--steps N"),
            "--sequences" => args.sequences = list(argv.next(), "--sequences"),
            "--proposed" => args.proposed = list(argv.next(), "--proposed"),
            "--rows" => args.rows = list(argv.next(), "--rows"),
            other => panic!("unknown argument {other}"),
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

/// A span of the step: how many tokens it reads, and after which of them the state is kept.
#[derive(Clone)]
struct Spec {
    tokens: usize,
    keep: Vec<usize>,
}

/// The layout of one step: `plain` sequences of one token, then one span of `1 + k` tokens for
/// each `k` of `proposed`, kept after every token or after none.
fn layout(plain: usize, proposed: &[usize], keep_every: bool) -> Vec<Spec> {
    let mut specs: Vec<Spec> = (0..plain).map(|_| Spec { tokens: 1, keep: Vec::new() }).collect();
    let mut sorted = proposed.to_vec();
    sorted.sort();
    for k in sorted {
        let keep = match keep_every {
            true => (1..=k).collect(),
            false => Vec::new(),
        };
        specs.push(Spec { tokens: 1 + k, keep });
    }
    specs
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
fn batch(specs: &[Spec], tables: &[Vec<u32>], position: i32) -> Result<Batch> {
    let mut batch = Batch::new(BLOCK);
    for (i, spec) in specs.iter().enumerate() {
        let tokens: Vec<u32> = (0..spec.tokens).map(|t| 1000 + t as u32 * 7).collect();
        batch.push(BatchSequence {
            tokens: &tokens,
            position,
            table: &tables[i],
            slot: i as u32,
            fresh: false,
            sample: true,
            bidirectional: &[],
        })?;
        if spec.tokens > 1 {
            batch.sample_every(i)?;
        }
        if !spec.keep.is_empty() {
            batch.keep_state(i, &spec.keep)?;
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

type Kept = Vec<(u32, usize, Vec<Array>)>;

/// One step of `specs`: what to evaluate (the pools and the picked tokens), and the states the
/// model kept inside the spans, taken as the batcher takes them.
fn one_step(
    model: &Model,
    cx: &mut Cx<'_>,
    cache: &mut PagedCache,
    specs: &[Spec],
    tables: &[Vec<u32>],
    position: i32,
) -> Result<(Vec<Array>, Kept)> {
    let batch = batch(specs, tables, position)?;
    let logits = {
        let mut view = cache.view(&batch)?;
        model.forward_batch(cx, &batch, &mut view)?
    };
    let picked = logits.argmax(Some(-1), false)?.astype(Dtype::Uint32)?;
    let kept = cache.take_kept()?;
    let mut out: Vec<Array> = cache.arrays().into_iter().cloned().collect();
    out.push(picked);
    Ok((out, kept))
}

/// The whole step of `specs`, and with `restore` the state put back after the first token of
/// every span with proposed tokens, as the batcher does after a step where only that one stayed:
/// returns the whole step's time and that of the put-back alone.
fn whole(model: &Model, cx: &mut Cx<'_>, specs: &[Spec], args: &Args, restore: bool) -> Result<([f64; 3], f64)> {
    let (mut cache, tables) = paged(model, specs.len(), args.position + 64)?;
    let parts = split(args.steps, || Ok(one_step(model, cx, &mut cache, specs, &tables, args.position)?.0))?;
    if !restore || specs.iter().all(|s| s.keep.is_empty()) {
        return Ok((parts, 0.0));
    }
    // the step, then the state after its first token written back and evaluated, timed apart
    let mut put_back = 0.0;
    for i in 0..5 + args.steps {
        let (out, kept) = one_step(model, cx, &mut cache, specs, &tables, args.position)?;
        eval_all(&out.iter().collect::<Vec<_>>())?;
        let start = Instant::now();
        for (slot, spec) in specs.iter().enumerate() {
            if spec.keep.is_empty() {
                continue;
            }
            let at = args.position as usize + 1;
            let state = kept
                .iter()
                .find(|k| k.0 == slot as u32 && k.1 == at)
                .ok_or_else(|| Error::new("no state kept after the first token"))?;
            cache.write_state(slot as u32, &state.2)?;
        }
        drop(kept);
        eval_all(&cache.state_arrays())?;
        if i >= 5 {
            put_back += start.elapsed().as_secs_f64();
        }
    }
    Ok((parts, put_back * 1e3 / args.steps as f64))
}

/// The parts of the step of `specs`, each alone: milliseconds per step of the recurrent mixers,
/// the attention mixers, the MLPs and the head.
fn parts(model: &Model, specs: &[Spec], args: &Args) -> Result<Vec<(String, [f64; 3])>> {
    let hidden = model.config.hidden_size;
    let rows: usize = specs.iter().map(|s| s.tokens).sum();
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
            cache.take_kept()?;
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
    println!("context of {} positions, {} steps each, milliseconds per step\n", args.position, args.steps);
    if !args.rows.is_empty() {
        println!("| plain decoding step | built | sent | waited for | one at a time | sent ahead |");
        println!("|---|---:|---:|---:|---:|---:|");
        for &n in &args.rows {
            let specs = layout(n, &[], false);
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
        let plain = layout(n, &[], false);
        let (base, _) = whole(model, cx, &plain, args, false)?;
        let base_total: f64 = base.iter().sum();
        println!("### {n} sequences\n");
        println!("| whole step | built | sent | waited for | in all | against plain |");
        println!("|---|---:|---:|---:|---:|---:|");
        split_row("plain", base, Some(base_total));
        let mut layouts: Vec<(String, usize, Vec<usize>)> = args
            .proposed
            .iter()
            .map(|&k| (format!("{k} proposed each"), 0, vec![k; n]))
            .collect();
        if n >= 4 {
            layouts.push((format!("{} plain, {} with 4 proposed", n - n / 2, n / 2), n - n / 2, vec![4; n / 2]));
            layouts.push((format!("1 to {n} proposed, one each"), 0, (1..=n).collect()));
        }
        let mut by_part = Vec::new();
        for (what, plain_count, proposed) in &layouts {
            let every = layout(*plain_count, proposed, true);
            let none = layout(*plain_count, proposed, false);
            let (kept, put_back) = whole(model, cx, &every, args, true)?;
            split_row(&format!("{what}, state kept after every token"), kept, Some(base_total));
            println!("| {what}, then the state put back | | | | {put_back:.2} | |");
            let (one, _) = whole(model, cx, &none, args, false)?;
            split_row(&format!("{what}, state kept after none"), one, Some(base_total));
            by_part.push((what.clone(), every, none));
        }
        println!("\n| part alone | built | sent | waited for | in all | against plain |");
        println!("|---|---:|---:|---:|---:|---:|");
        let base_parts = parts(model, &plain, args)?;
        for (what, parts) in &base_parts {
            split_row(&format!("plain: {what}"), *parts, None);
        }
        for (what, every, none) in &by_part {
            let kept = parts(model, every, args)?;
            for ((part, numbers), (_, base)) in kept.iter().zip(&base_parts) {
                split_row(&format!("{what}: {part}"), *numbers, Some(base.iter().sum()));
            }
            let one = parts(model, none, args)?;
            split_row(&format!("{what}: {}, state kept after none", one[0].0), one[0].1, Some(base_parts[0].1.iter().sum()));
        }
        println!();
    }
    Ok(())
}

fn main() -> Result<()> {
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
