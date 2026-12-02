//! The measurements. Each writes its records as it goes; `docs/sched-bench.md` says what question
//! each one answers and how to read the records.
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use mlx_rt::{
    eval_all, memory, synchronize, Array, ChunkSize, Cx, Error, Gate, Owned, Parameters, Prefill, Priority, Result,
    Step, Task, Ticket, WorkerOptions,
};
use qwen35::model::{token_ids, Cache, Model};
use serde_json::{json, Value};

use crate::qos::{self, Qos};
use crate::rig::{
    emit, fingerprint, ms, pieces, prefill, read, round, rounded, stats, Failure, Loaded, Picked, Prompts, Random,
    Source, Talk,
};
use crate::{buffers, Options};

const MIB: f64 = (1 << 20) as f64;

pub struct Bench {
    pub options: Options,
    pub source: Source,
    /// The model every measurement uses
    pub first: Loaded,
    /// The same files loaded again on a second worker, for the measurements with two threads
    pub second: Option<Loaded>,
    /// The same files loaded on two more workers, behind one gate, for M3's measurement with a gate
    pub gated: Option<(Loaded, Loaded)>,
    pub prompts: Prompts,
}

fn per_second(tokens: usize, seconds: f64) -> f64 {
    round(tokens as f64 / seconds)
}

/// Reads one piece of each of `sizes` into a cache that is thrown away. The first pass at a new
/// length is slower than the ones after it, and should not be among the ones timed.
fn warm(loaded: &Loaded, prompts: &Prompts, sizes: &[usize]) -> Result<()> {
    let (long, sizes) = (prompts.long.clone(), sizes.to_vec());
    loaded.worker.run_with(&loaded.model, move |model| {
        for &size in sizes.iter().filter(|&&size| size > 0) {
            let mut cache = Cache::new(&model.config);
            // two pieces: the second is the first to find a cache that is not empty
            for part in pieces(&long, size).iter().take(2) {
                read(model, &mut cache, part, false, None)?;
            }
        }
        Ok(())
    })
}

/// `steps` tokens decoded one step ahead, the time of each in milliseconds.
fn decode_ahead(model: &Model, talk: &mut Talk, steps: usize) -> Result<Vec<f64>> {
    // the first call starts a step and has none to wait for
    talk.next_ahead(model)?;
    let mut times = Vec::with_capacity(steps);
    for _ in 0..steps {
        let start = Instant::now();
        talk.next_ahead(model)?;
        times.push(ms(start));
    }
    talk.drain()?;
    Ok(times)
}

/// `steps` tokens decoded with every step waited for.
fn decode_sync(model: &Model, talk: &mut Talk, steps: usize) -> Result<Vec<f64>> {
    let mut times = Vec::with_capacity(steps);
    for _ in 0..steps {
        let start = Instant::now();
        talk.next_sync(model, None)?;
        times.push(ms(start));
    }
    Ok(times)
}

/// Both ways of decoding on one conversation, a record each.
fn decode_both(model: &Model, talk: &mut Talk, steps: usize) -> Result<()> {
    for mode in ["ahead", "sync"] {
        let cache_tokens = talk.cache.tokens();
        let times = match mode {
            "ahead" => decode_ahead(model, talk, steps)?,
            _ => decode_sync(model, talk, steps)?,
        };
        emit(json!({
            "m": "M1", "what": "decode", "mode": mode, "cache_tokens": cache_tokens,
            "step_ms": stats(&times), "step_ms_all": rounded(&times),
        }));
    }
    Ok(())
}

/// M1. How long a decode step is, at a short and at a long cache, and how fast a long prompt is
/// read at each chunk size, every time into an empty cache.
pub fn m1(bench: &Bench) -> std::result::Result<(), Failure> {
    warm(&bench.first, &bench.prompts, &bench.options.chunks)?;
    let (long, short) = (bench.prompts.long.clone(), bench.prompts.short.clone());
    let (sizes, steps) = (bench.options.chunks.clone(), bench.options.decode_steps);
    bench.first.worker.run_with(&bench.first.model, move |model| {
        let mut talk = Talk::start(model, &model.config, &short)?;
        decode_both(model, &mut talk, steps)?;
        drop(talk);
        let mut filled = None;
        for &size in &sizes {
            let mut cache = Cache::new(&model.config);
            let start = Instant::now();
            let (times, picked) = prefill(model, &mut cache, &long, size)?;
            let seconds = start.elapsed().as_secs_f64();
            emit(json!({
                "m": "M1", "what": "prefill", "chunk": size, "tokens": long.len(),
                "seconds": round(seconds), "tokens_per_s": per_second(long.len(), seconds),
                "chunk_ms": stats(&times), "chunk_ms_all": rounded(&times),
                "first_token": picked.token()?, "logits": fingerprint(&picked.scores()?),
            }));
            filled = Some(Talk::resume(cache, picked));
        }
        // the cache of the last prefill, for the decode step after a long prompt
        if let Some(mut talk) = filled {
            decode_both(model, &mut talk, steps)?;
        }
        Ok(())
    })?;
    Ok(())
}

fn threshold(name: &str) -> Value {
    std::env::var(name).ok().and_then(|value| value.parse::<u64>().ok()).map_or(Value::Null, Value::from)
}

/// M2, one setting: command buffers per decode step and per prefill chunk, with the commit
/// thresholds this process was started with. MLX reads them from the environment once.
pub fn m2_one(bench: &Bench) -> std::result::Result<(), Failure> {
    warm(&bench.first, &bench.prompts, &bench.options.m2_chunks)?;
    let (long, short) = (bench.prompts.long.clone(), bench.prompts.short.clone());
    let (sizes, steps, tokens) = (bench.options.m2_chunks.clone(), bench.options.decode_steps, bench.options.m2_tokens);
    let (ops, mb) = (threshold("MLX_MAX_OPS_PER_BUFFER"), threshold("MLX_MAX_MB_PER_BUFFER"));
    bench.first.worker.run_with(&bench.first.model, move |model| {
        buffers::install()?;
        let record = |what: &str, chunk: usize, counts: &[f64], times: &[f64], read: usize| {
            let (buffers, total): (f64, f64) = (counts.iter().sum(), times.iter().sum());
            emit(json!({
                "m": "M2", "what": what, "chunk": chunk, "ops": ops, "mb": mb, "layers": model.config.layers,
                "buffers": stats(counts), "buffers_all": counts, "eval_ms": stats(times),
                "ms_per_buffer": round(total / buffers.max(1.0)),
                "tokens_per_s": per_second(read, total / 1e3),
            }));
        };

        let mut talk = Talk::start(model, &model.config, &short)?;
        let (mut counts, mut times) = (Vec::new(), Vec::new());
        for _ in 0..steps {
            let (before, start) = (buffers::committed(), Instant::now());
            talk.next_sync(model, None)?;
            times.push(ms(start));
            counts.push((buffers::committed() - before) as f64);
        }
        record("decode", 1, &counts, &times, steps);
        drop(talk);

        let long = &long[..tokens.min(long.len())];
        for &size in &sizes {
            let mut cache = Cache::new(&model.config);
            let (mut counts, mut times) = (Vec::new(), Vec::new());
            let parts = pieces(long, size);
            for (index, part) in parts.iter().enumerate() {
                let (before, start) = (buffers::committed(), Instant::now());
                read(model, &mut cache, part, index + 1 == parts.len(), None)?;
                times.push(ms(start));
                counts.push((buffers::committed() - before) as f64);
            }
            record("prefill", size, &counts, &times, long.len());
        }
        Ok(())
    })?;
    Ok(())
}

/// M2. Runs [`m2_one`] in a child process per setting of the two commit thresholds: the defaults,
/// each threshold swept with the other at its default, and both at their largest.
pub fn m2(options: &Options) -> std::result::Result<(), Failure> {
    let mut settings: Vec<(Option<usize>, Option<usize>)> = vec![(None, None)];
    settings.extend(options.m2_ops.iter().map(|&ops| (Some(ops), None)));
    settings.extend(options.m2_mb.iter().map(|&mb| (None, Some(mb))));
    if let (Some(&ops), Some(&mb)) = (options.m2_ops.iter().max(), options.m2_mb.iter().max()) {
        settings.push((Some(ops), Some(mb)));
    }
    let program = std::env::current_exe()?;
    for (ops, mb) in settings {
        let mut child = Command::new(&program);
        child.arg("m2-one").args(&options.given);
        for (name, value) in [("MLX_MAX_OPS_PER_BUFFER", ops), ("MLX_MAX_MB_PER_BUFFER", mb)] {
            match value {
                Some(value) => child.env(name, value.to_string()),
                None => child.env_remove(name),
            };
        }
        if !child.status()?.success() {
            return Err(format!("the run with ops {ops:?} and mb {mb:?} failed").into());
        }
    }
    Ok(())
}

/// Decode steps on `loaded` until `stop` is set and at least `at_least` are done. Returns, for
/// every step, when it started (milliseconds after `origin`) and how long it took.
fn decode_job(
    loaded: &Loaded,
    prompt: Arc<Vec<i32>>,
    origin: Instant,
    stop: Arc<AtomicBool>,
    at_least: usize,
    done: Arc<AtomicUsize>,
) -> Ticket<Vec<(f64, f64)>> {
    loaded.worker.submit_with(&loaded.model, move |model| {
        let mut talk = Talk::start(model, &model.config, &prompt)?;
        talk.next_ahead(model)?;
        let mut steps = Vec::new();
        while steps.len() < at_least || !stop.load(Ordering::Relaxed) {
            let start = Instant::now();
            talk.next_ahead(model)?;
            steps.push((start.duration_since(origin).as_secs_f64() * 1e3, ms(start)));
            done.store(steps.len(), Ordering::Relaxed);
        }
        Ok(steps)
    })
}

/// A prefill of the long prompt on `loaded`. Returns when it started and ended (milliseconds
/// after `origin`) and the time of every chunk.
fn prefill_job(loaded: &Loaded, prompt: Arc<Vec<i32>>, origin: Instant, size: usize) -> Ticket<(f64, f64, Vec<f64>)> {
    loaded.worker.submit_with(&loaded.model, move |model| {
        let mut cache = Cache::new(&model.config);
        let start = origin.elapsed().as_secs_f64() * 1e3;
        let (times, _) = prefill(model, &mut cache, &prompt, size)?;
        Ok((start, origin.elapsed().as_secs_f64() * 1e3, times))
    })
}

/// Waits until `done` has reached `count`.
fn wait_for(done: &AtomicUsize, count: usize) -> std::result::Result<(), Failure> {
    let start = Instant::now();
    while done.load(Ordering::Relaxed) < count {
        if start.elapsed() > Duration::from_secs(1800) {
            return Err("the decode loop made no progress for half an hour".into());
        }
        thread::sleep(Duration::from_millis(2));
    }
    Ok(())
}

/// Two workers, each with the model and its own command queue, nothing between them: a prefill
/// on one and a decode loop on the other, each alone and then together.
fn two_queues(bench: &Bench, label: &str, classes: Option<(Qos, Qos)>) -> std::result::Result<(), Failure> {
    let (a, b) = (&bench.first, bench.second.as_ref().ok_or("the second model is not loaded")?);
    let (long, short) = (&bench.prompts.long, &bench.prompts.short);
    let (size, steps) = (bench.options.pair_chunk, bench.options.decode_steps);
    warm(a, &bench.prompts, &[size])?;
    let class = |loaded: &Loaded, class: Option<Qos>| {
        loaded.worker.run(move || {
            if let Some(class) = class {
                class.set()?;
            }
            Ok(qos::current())
        })
    };
    let class_a = class(a, classes.map(|(prefill, _)| prefill))?;
    let class_b = class(b, classes.map(|(_, decode)| decode))?;
    let origin = Instant::now();
    let prefill_record = |(start, end, times): &(f64, f64, Vec<f64>)| {
        let seconds = (end - start) / 1e3;
        json!({ "seconds": round(seconds), "tokens_per_s": per_second(long.len(), seconds), "chunk_ms": stats(times) })
    };

    let finished = Arc::new(AtomicBool::new(true));
    let decode_alone = decode_job(b, short.clone(), origin, finished, steps, Arc::new(AtomicUsize::new(0))).wait()?;
    let prefill_alone = prefill_job(a, long.clone(), origin, size).wait()?;

    // together: the decode loop runs first, the prefill starts under it, and the loop goes on a
    // little after the prefill has ended
    let (stop, done) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
    let lead = steps.min(20);
    let decoding = decode_job(b, short.clone(), origin, stop.clone(), 0, done.clone());
    let prefill_together = wait_for(&done, lead).and_then(|_| Ok(prefill_job(a, long.clone(), origin, size).wait()?));
    let tail = wait_for(&done, done.load(Ordering::Relaxed) + lead);
    stop.store(true, Ordering::Relaxed);
    let decode_together = decoding.wait()?;
    let prefill_together = prefill_together?;
    tail?;

    let times = |steps: &[(f64, f64)], inside: bool| -> Vec<f64> {
        let during = |at: f64| at >= prefill_together.0 && at <= prefill_together.1;
        steps.iter().filter(|(at, _)| during(*at) == inside).map(|&(_, time)| time).collect()
    };
    let alone: Vec<f64> = decode_alone.iter().map(|&(_, time)| time).collect();
    emit(json!({
        "m": label, "what": "two-queues", "chunk": size,
        "class_prefill": class_a, "class_decode": class_b,
        "decode_alone_ms": stats(&alone),
        "decode_during_prefill_ms": stats(&times(&decode_together, true)),
        "decode_around_prefill_ms": stats(&times(&decode_together, false)),
        "decode_during_prefill_ms_all": rounded(&times(&decode_together, true)),
        "prefill_alone": prefill_record(&prefill_alone),
        "prefill_with_decode": prefill_record(&prefill_together),
    }));
    Ok(())
}

fn load_second(bench: &mut Bench) -> std::result::Result<(), Failure> {
    if bench.second.is_none() {
        let warm_up: Vec<i32> = (1..=32).collect();
        bench.second = Some(Loaded::new("bench-b", &bench.source, &warm_up)?);
    }
    Ok(())
}

/// M3. Two queues with no gate between them, both threads as they come; then the same two jobs on
/// two workers behind one gate, with the prefill read without yield points and with them.
pub fn m3(bench: &mut Bench) -> std::result::Result<(), Failure> {
    load_second(bench)?;
    two_queues(bench, "M3", None)?;
    if bench.gated.is_none() {
        let (gate, warm_up): (Gate, Vec<i32>) = (Gate::new(), (1..=32).collect());
        let options = WorkerOptions::new().gate(&gate);
        let a = Loaded::with_options("gated-a", &bench.source, &warm_up, options.clone())?;
        let b = Loaded::with_options("gated-b", &bench.source, &warm_up, options)?;
        bench.gated = Some((a, b));
    }
    for yields in [false, true] {
        gated_pair(bench, yields)?;
    }
    // the two copies of the model are not needed any more
    bench.gated = None;
    Ok(())
}

/// A decode loop as a task of the interactive priority, one decode step per step, decoding one
/// step ahead as the example's engine does: `steps` tokens after the one its prompt gives. The
/// task gives the time of every step in milliseconds, from the end of the step before (or from
/// its submission for the first, which reads the prompt) to its own end: what the stream sees,
/// waits for the gate included.
fn decode_task(loaded: &Loaded, prompt: Arc<Vec<i32>>, steps: usize) -> Task<Vec<f64>> {
    let model = loaded.model.clone();
    let mut talk: Option<Owned<Talk>> = None;
    let (mut times, mut last) = (Vec::new(), Instant::now());
    loaded.worker.spawn_task(Priority::Interactive, move |cx| {
        let model = cx.borrow(&model)?;
        if let Some(talk) = &talk {
            cx.borrow_mut(talk)?.next_ahead(&model)?;
        } else {
            talk = Some(cx.own(Talk::start(&model, &model.config, &prompt)?));
        }
        times.push(ms(last));
        last = Instant::now();
        Ok(if times.len() > steps { Step::Done(std::mem::take(&mut times)) } else { Step::More })
    })
}

/// M3 on two workers behind one gate: the decode loop on one as an interactive task, a step per
/// token; the long prompt on the other as a background `Prefill` task in chunks of
/// `--pair-chunk`, with a yield point between every two layers or without. Each alone, then the
/// decode loop started during the prefill. With a gate, a task of a higher priority keeps the GPU
/// while it has steps to run, so the prefill waits for the decode loop to end.
fn gated_pair(bench: &Bench, yields: bool) -> std::result::Result<(), Failure> {
    let (a, b) = bench.gated.as_ref().ok_or("the gated workers are not loaded")?;
    let (prompts, steps) = (&bench.prompts, bench.options.decode_steps);
    let size = ChunkSize::Fixed(bench.options.pair_chunk);
    warm(a, prompts, &[bench.options.pair_chunk])?;
    let decode_alone = decode_task(b, prompts.short.clone(), steps).wait()?;
    let prefill_alone = scheduled(a, prompts, size, yields)?;
    // the decode loop arrives a third of the way into the prefill
    let lead = Duration::from_secs_f64(prefill_alone.seconds / 3.0);
    let (prefill_together, decode_together) = thread::scope(|scope| {
        let decoding = scope.spawn(|| {
            thread::sleep(lead);
            decode_task(b, prompts.short.clone(), steps).wait()
        });
        (scheduled(a, prompts, size, yields), decoding.join())
    });
    let prefill_together = prefill_together?;
    let decode_together = decode_together.map_err(|_| "the decoding thread panicked")??;
    let prefill_record = |run: &Scheduled| {
        json!({
            "seconds": round(run.seconds), "tokens_per_s": per_second(prompts.long.len(), run.seconds),
            "step_ms": stats(&run.steps()), "yield_ms": stats(&run.yield_ms),
        })
    };
    emit(json!({
        "m": "M3", "what": "gated", "chunk": bench.options.pair_chunk, "yields": yields,
        "decode_alone_first_ms": round(decode_alone[0]), "decode_alone_ms": stats(&decode_alone[1..]),
        "decode_first_during_prefill_ms": round(decode_together[0]),
        "decode_during_prefill_ms": stats(&decode_together[1..]),
        "decode_during_prefill_ms_all": rounded(&decode_together),
        "prefill_alone": prefill_record(&prefill_alone), "prefill_with_decode": prefill_record(&prefill_together),
        "prefill_identical": prefill_together.token == prefill_alone.token
            && same_bits(&prefill_together.scores, &prefill_alone.scores),
    }));
    Ok(())
}

/// M4. The same with the decoding thread at the highest class and the prefilling thread at a
/// lower one. Both threads are left at the default class afterwards.
pub fn m4(bench: &mut Bench) -> std::result::Result<(), Failure> {
    load_second(bench)?;
    for prefill in [Qos::Utility, Qos::Background] {
        two_queues(bench, "M4", Some((prefill, Qos::UserInteractive)))?;
    }
    for loaded in [&bench.first, bench.second.as_ref().ok_or("the second model is not loaded")?] {
        loaded.worker.run(|| Qos::Default.set())?;
    }
    Ok(())
}

/// M5. What an evaluation at every layer boundary costs, against one per step or per chunk, and
/// how long a single layer of a step or chunk is: the wait a yield point between layers would
/// leave.
pub fn m5(bench: &Bench) -> std::result::Result<(), Failure> {
    warm(&bench.first, &bench.prompts, &bench.options.m5_chunks)?;
    let (long, short) = (bench.prompts.long.clone(), bench.prompts.short.clone());
    let (sizes, steps) = (bench.options.m5_chunks.clone(), bench.options.decode_steps);
    bench.first.worker.run_with(&bench.first.model, move |model| {
        for boundaries in [false, true] {
            let mut talk = Talk::start(model, &model.config, &short)?;
            let (mut times, mut layers, mut slowest) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..steps {
                let mut of_step = Vec::new();
                let start = Instant::now();
                talk.next_sync(model, boundaries.then_some(&mut of_step))?;
                times.push(ms(start));
                slowest.extend(of_step.iter().copied().reduce(f64::max));
                layers.extend(of_step);
            }
            emit(json!({
                "m": "M5", "what": "decode", "boundaries": boundaries,
                "step_ms": stats(&times), "layer_ms": stats(&layers), "slowest_layer_ms": stats(&slowest),
            }));
        }
        for &size in &sizes {
            for boundaries in [false, true] {
                let mut cache = Cache::new(&model.config);
                let parts = pieces(&long, size);
                let (mut times, mut layers, mut slowest) = (Vec::new(), Vec::new(), Vec::new());
                let mut picked = None;
                let begin = Instant::now();
                for (index, part) in parts.iter().enumerate() {
                    let mut of_chunk = Vec::new();
                    let start = Instant::now();
                    picked =
                        read(model, &mut cache, part, index + 1 == parts.len(), boundaries.then_some(&mut of_chunk))?;
                    times.push(ms(start));
                    slowest.extend(of_chunk.iter().copied().reduce(f64::max));
                    layers.extend(of_chunk);
                }
                let seconds = begin.elapsed().as_secs_f64();
                let picked = picked.ok_or_else(|| Error::new("the prompt is empty"))?;
                emit(json!({
                    "m": "M5", "what": "prefill", "chunk": size, "boundaries": boundaries,
                    "seconds": round(seconds), "tokens_per_s": per_second(long.len(), seconds),
                    "chunk_ms": stats(&times), "layer_ms": stats(&layers), "slowest_layer_ms": stats(&slowest),
                    "first_token": picked.token()?, "logits": fingerprint(&picked.scores()?),
                }));
            }
        }
        Ok(())
    })?;
    Ok(())
}

/// M6. Memory at chunk boundaries: the peak of every chunk over what was active before the
/// prefill, with and without `clear_cache` after each chunk and what the clearing costs; what the
/// model and a filled cache hold; and how long after an evaluation the counter of active memory
/// keeps falling when nothing waits for the GPU's completion handlers.
pub fn m6(bench: &Bench) -> std::result::Result<(), Failure> {
    warm(&bench.first, &bench.prompts, &bench.options.chunks)?;
    let long = bench.prompts.long.clone();
    let sizes = bench.options.chunks.clone();
    bench.first.worker.run_with(&bench.first.model, move |model| {
        emit(json!({
            "m": "M6", "what": "held",
            "model_mib": round(memory::held(&*model)? as f64 / MIB), "model_values_mib": round(model.bytes() as f64 / MIB),
        }));
        for &size in &sizes {
            for clear in [false, true] {
                let mut cache = Cache::new(&model.config);
                synchronize()?;
                memory::clear_cache()?;
                let before = memory::active()?;
                let parts = pieces(&long, size);
                let (mut times, mut peaks, mut clears) = (Vec::new(), Vec::new(), Vec::new());
                let mut kept = 0usize;
                let begin = Instant::now();
                for (index, part) in parts.iter().enumerate() {
                    memory::reset_peak()?;
                    let start = Instant::now();
                    read(model, &mut cache, part, index + 1 == parts.len(), None)?;
                    times.push(ms(start));
                    synchronize()?;
                    peaks.push(memory::peak()?.saturating_sub(before) as f64 / MIB);
                    kept = kept.max(memory::cache()?);
                    if clear {
                        let start = Instant::now();
                        memory::clear_cache()?;
                        clears.push(ms(start));
                    }
                }
                let seconds = begin.elapsed().as_secs_f64();
                emit(json!({
                    "m": "M6", "what": "prefill", "chunk": size, "clear_cache": clear,
                    "seconds": round(seconds), "tokens_per_s": per_second(long.len(), seconds),
                    "chunk_ms": stats(&times), "peak_over_start_mib": stats(&peaks),
                    "peak_over_start_mib_all": rounded(&peaks),
                    "largest_allocator_cache_mib": round(kept as f64 / MIB),
                    "clear_ms": stats(&clears),
                    "kv_cache_held_mib": round(memory::held(&cache)? as f64 / MIB),
                    "active_over_start_mib_at_end": round(memory::active()?.saturating_sub(before) as f64 / MIB),
                }));
            }
        }
        for &size in &sizes {
            let mut cache = Cache::new(&model.config);
            let (mut settle, mut released, mut left) = (Vec::new(), Vec::new(), Vec::new());
            for part in pieces(&long, size).iter().take(4) {
                read(model, &mut cache, part, false, None)?;
                let (start, first) = (Instant::now(), memory::active()?);
                let (mut seen, mut changed) = (first, 0.0);
                // until the counter has been still for 20 ms
                while ms(start) < changed + 20.0 && ms(start) < 1000.0 {
                    let now = memory::active()?;
                    if now != seen {
                        (seen, changed) = (now, ms(start));
                    }
                }
                synchronize()?;
                settle.push(changed);
                released.push(first.saturating_sub(seen) as f64 / MIB);
                left.push(seen.saturating_sub(memory::active()?) as f64 / MIB);
            }
            emit(json!({
                "m": "M6", "what": "settle", "chunk": size, "last_change_ms": rounded(&settle),
                "released_meanwhile_mib": rounded(&released), "left_for_synchronize_mib": rounded(&left),
            }));
        }
        Ok(())
    })?;
    Ok(())
}

/// M7. One worker switching between two requests at every step: a decode step of A, then a
/// prefill chunk of B. A decodes one step ahead and keeps its step running across the switch
/// ("ahead"), or waits for it before the switch ("ahead-drain", what handing the GPU over would
/// need), or does not start ahead at all ("sync"). Against each alone.
pub fn m7(bench: &Bench) -> std::result::Result<(), Failure> {
    warm(&bench.first, &bench.prompts, &[bench.options.m7_chunk])?;
    let (long, short) = (bench.prompts.long.clone(), bench.prompts.short.clone());
    let size = bench.options.m7_chunk;
    bench.first.worker.run_with(&bench.first.model, move |model| {
        let parts = pieces(&long, size);
        let mut talk = Talk::start(model, &model.config, &short)?;
        let ahead = decode_ahead(model, &mut talk, parts.len())?;
        let mut talk = Talk::start(model, &model.config, &short)?;
        let sync = decode_sync(model, &mut talk, parts.len())?;
        drop(talk);
        let mut cache = Cache::new(&model.config);
        let start = Instant::now();
        let (times, picked) = prefill(model, &mut cache, &long, size)?;
        let seconds = start.elapsed().as_secs_f64();
        let expected = fingerprint(&picked.scores()?);
        drop((cache, picked));
        emit(json!({
            "m": "M7", "what": "alone", "chunk": size, "switches": parts.len(),
            "a_ahead_ms": stats(&ahead), "a_sync_ms": stats(&sync), "b_chunk_ms": stats(&times),
            "a_ahead_total_ms": round(ahead.iter().sum()), "a_sync_total_ms": round(sync.iter().sum()),
            "b_total_ms": round(seconds * 1e3), "b_tokens_per_s": per_second(long.len(), seconds),
        }));

        for mode in ["ahead", "ahead-drain", "sync"] {
            let mut talk = Talk::start(model, &model.config, &short)?;
            if mode != "sync" {
                talk.next_ahead(model)?;
            }
            let mut cache = Cache::new(&model.config);
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let mut picked = None;
            let begin = Instant::now();
            for (index, part) in parts.iter().enumerate() {
                let start = Instant::now();
                match mode {
                    "sync" => talk.next_sync(model, None)?,
                    _ => talk.next_ahead(model)?,
                };
                if mode == "ahead-drain" {
                    talk.drain()?;
                }
                a.push(ms(start));
                let start = Instant::now();
                picked = read(model, &mut cache, part, index + 1 == parts.len(), None)?;
                b.push(ms(start));
            }
            talk.drain()?;
            let total = ms(begin);
            let picked = picked.ok_or_else(|| Error::new("the prompt is empty"))?;
            emit(json!({
                "m": "M7", "what": "alternating", "mode": mode, "chunk": size, "switches": parts.len(),
                "a_ms": stats(&a), "b_chunk_ms": stats(&b),
                "a_total_ms": round(a.iter().sum()), "b_total_ms": round(b.iter().sum()), "total_ms": round(total),
                "b_tokens_per_s": per_second(long.len(), b.iter().sum::<f64>() / 1e3),
                "b_result_same_as_alone": fingerprint(&picked.scores()?) == expected,
            }));
        }
        Ok(())
    })?;
    Ok(())
}

/// One background prefill driven from this thread, a job per chunk.
struct Background {
    seconds: f64,
    token: i32,
    scores: Vec<f32>,
    chunk_ms: Vec<f64>,
    peak_mib: f64,
}

/// Reads the long prompt on the first worker, each chunk a job submitted when the one before has
/// returned. A job another thread submits meanwhile is in the queue before the next chunk, so it
/// runs between two chunks: the worker's plain order is all the yielding there is.
fn background(first: &Loaded, prompts: &Prompts, size: usize) -> std::result::Result<Background, Failure> {
    let config = first.config.clone();
    first.worker.run(memory::reset_peak)?;
    let cache = first.worker.own(move || Ok(Cache::new(&config)))?;
    let parts = pieces(&prompts.long, size);
    let mut chunk_ms = Vec::with_capacity(parts.len());
    let mut picked = None;
    let begin = Instant::now();
    for (index, part) in parts.iter().enumerate() {
        let (part, last) = (part.to_vec(), index + 1 == parts.len());
        let start = Instant::now();
        picked = first.worker.run_with2(&first.model, &cache, move |model, cache| {
            match read(model, cache, &part, last, None)? {
                Some(picked) => Ok(Some((picked.token()?, picked.scores()?))),
                None => Ok(None),
            }
        })?;
        chunk_ms.push(ms(start));
    }
    let seconds = begin.elapsed().as_secs_f64();
    let (token, scores) = picked.ok_or("the prompt is empty")?;
    let peak = first.worker.run(|| {
        synchronize()?;
        memory::peak()
    })?;
    Ok(Background { seconds, token, scores, chunk_ms, peak_mib: peak as f64 / MIB })
}

/// A short request as one job: a new cache, the short prompt, the first token. The ticket gives
/// how long the job sat in the queue, in milliseconds, and the token.
fn probe(first: &Loaded, prompt: Arc<Vec<i32>>) -> Ticket<(f64, i32)> {
    let submitted = Instant::now();
    first.worker.submit_with(&first.model, move |model| {
        let queued = ms(submitted);
        let mut cache = Cache::new(&model.config);
        let picked = read(model, &mut cache, &prompt, true, None)?.ok_or_else(|| Error::new("no token was picked"))?;
        Ok((queued, picked.token()?))
    })
}

/// Time to first token of a short request that arrives at a random point of a long prefill on
/// the same worker, with the prefill as one job and cut into chunks of several sizes; and whether
/// the prefill's result is the one of its undisturbed run.
pub fn ttft(bench: &Bench) -> std::result::Result<(), Failure> {
    let (first, prompts, options) = (&bench.first, &bench.prompts, &bench.options);
    warm(first, prompts, &options.ttft_chunks)?;
    let mut floor = Vec::new();
    for _ in 0..options.arrivals.max(3) {
        let start = Instant::now();
        probe(first, prompts.short.clone()).wait()?;
        floor.push(ms(start));
    }
    emit(json!({ "m": "TTFT", "what": "probe-alone", "ttft_ms": stats(&floor), "ttft_ms_all": rounded(&floor) }));

    for &size in &options.ttft_chunks {
        let alone = background(first, prompts, size)?;
        emit(json!({
            "m": "TTFT", "what": "background-alone", "chunk": size,
            "seconds": round(alone.seconds), "tokens_per_s": per_second(prompts.long.len(), alone.seconds),
            "chunk_ms": stats(&alone.chunk_ms), "peak_mib": round(alone.peak_mib),
            "first_token": alone.token, "logits": fingerprint(&alone.scores),
        }));
        let mut random = Random::new(options.seed.wrapping_add(size as u64));
        let (mut waits, mut queued, mut slowed) = (Vec::new(), Vec::new(), Vec::new());
        let (mut identical, mut late) = (true, 0);
        for _ in 0..options.arrivals {
            // somewhere in the first nine tenths of the time the prefill took alone
            let offset = Duration::from_secs_f64(random.unit() * 0.9 * alone.seconds);
            let (run, arrival) = thread::scope(|scope| {
                let arrival = scope.spawn(|| {
                    thread::sleep(offset);
                    let start = Instant::now();
                    probe(first, prompts.short.clone()).wait().map(|(queued, _)| (ms(start), queued))
                });
                (background(first, prompts, size), arrival.join())
            });
            let run = run?;
            let (wait, in_queue) = arrival.map_err(|_| "the arriving thread panicked")??;
            let same = run.token == alone.token
                && run.scores.iter().map(|s| s.to_bits()).eq(alone.scores.iter().map(|s| s.to_bits()));
            identical &= same;
            // under changing load the prefill can be over before the request arrives
            let after = offset.as_secs_f64() > run.seconds;
            emit(json!({
                "m": "TTFT", "what": "arrival", "chunk": size, "offset_ms": round(offset.as_secs_f64() * 1e3),
                "ttft_ms": round(wait), "queued_ms": round(in_queue), "background_seconds": round(run.seconds),
                "background_identical": same, "after_background": after, "peak_mib": round(run.peak_mib),
            }));
            match after {
                true => late += 1,
                false => {
                    waits.push(wait);
                    queued.push(in_queue);
                    slowed.push(run.seconds);
                }
            }
        }
        emit(json!({
            "m": "TTFT", "what": "summary", "chunk": size, "ttft_ms": stats(&waits), "queued_ms": stats(&queued),
            "background_seconds": stats(&slowed), "background_seconds_alone": round(alone.seconds),
            "background_identical": identical, "arrived_after_background": late,
        }));
    }
    Ok(())
}

/// One long prefill through the scheduler.
struct Scheduled {
    seconds: f64,
    token: i32,
    scores: Vec<f32>,
    /// The size of every piece the prefill read, the last included
    sizes: Vec<usize>,
    /// When the step of each piece started, in milliseconds after the prefill was submitted
    starts: Vec<f64>,
    /// With yield points: how long each of them took, in milliseconds, without the steps it let in
    yield_ms: Vec<f64>,
    peak_mib: f64,
}

impl Scheduled {
    /// From the start of each piece's step to the start of the next, and from the last to the end,
    /// in milliseconds: the time of each step when no other task's step came between them.
    fn steps(&self) -> Vec<f64> {
        let ends = self.starts.iter().skip(1).copied().chain([self.seconds * 1e3]);
        self.starts.iter().zip(ends).map(|(start, end)| end - start).collect()
    }
}

/// Whether two lists of scores are the same bits.
fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter().map(|score| score.to_bits()).eq(b.iter().map(|score| score.to_bits()))
}

/// [`Model::hidden_yielding`], with the time of every yield point noted in `times`, in
/// milliseconds: the evaluation of one layer, and when something was let in, not what that took.
fn timed_hidden(
    model: &Model,
    cache: &mut Cache,
    ids: &[i32],
    cx: &mut Cx<'_>,
    times: &Mutex<Vec<f64>>,
) -> Result<Array> {
    let last = model.layers.len().saturating_sub(1);
    let mut boundary = |index: usize, built: &[&Array]| {
        if index >= last {
            return Ok(());
        }
        let (start, let_in) = (Instant::now(), cx.yielded());
        cx.yield_point(built)?;
        let took = start.elapsed().saturating_sub(cx.yielded() - let_in);
        times.lock().unwrap().push(took.as_secs_f64() * 1e3);
        Ok(())
    };
    model.hidden_with_boundaries(&token_ids(ids)?, cache, None, Some(&mut boundary))
}

/// Reads the long prompt on the first worker as a `Prefill` task at the background priority, cut
/// as `size` says, into a new cache; with `yields`, with a yield point between every two layers.
fn scheduled(
    first: &Loaded,
    prompts: &Prompts,
    size: ChunkSize,
    yields: bool,
) -> std::result::Result<Scheduled, Failure> {
    let config = first.config.clone();
    first.worker.run(memory::reset_peak)?;
    let cache = first.worker.own(move || Ok(Cache::new(&config)))?;
    let marks = Arc::new(Mutex::new(Vec::new()));
    let (noted, noted_last) = (marks.clone(), marks.clone());
    let yield_times = Arc::new(Mutex::new(Vec::new()));
    let (timed, timed_last) = (yield_times.clone(), yield_times.clone());
    let begin = Instant::now();
    let prefill = Prefill::new(prompts.long.to_vec()).chunks(size).priority(Priority::Background);
    let task = match yields {
        false => prefill.spawn(
            &first.worker,
            &first.model,
            &cache,
            move |model: &mut Model, cache: &mut Cache, ids: &[i32]| {
                noted.lock().unwrap().push((ms(begin), ids.len()));
                model.hidden(&token_ids(ids)?, cache, None)?;
                Ok(cache.arrays().into_iter().cloned().collect())
            },
            move |model: &mut Model, cache: &mut Cache, ids: &[i32]| {
                noted_last.lock().unwrap().push((ms(begin), ids.len()));
                let picked = read(model, cache, ids, true, None)?.ok_or_else(|| Error::new("no token was picked"))?;
                Ok((picked.token()?, picked.scores()?))
            },
        ),
        true => prefill.spawn_yielding(
            &first.worker,
            &first.model,
            &cache,
            move |model: &Model, cache: &mut Cache, ids: &[i32], cx: &mut Cx<'_>| {
                noted.lock().unwrap().push((ms(begin), ids.len()));
                timed_hidden(model, cache, ids, cx, &timed)?;
                Ok(cache.arrays().into_iter().cloned().collect())
            },
            move |model: &Model, cache: &mut Cache, ids: &[i32], cx: &mut Cx<'_>| {
                noted_last.lock().unwrap().push((ms(begin), ids.len()));
                let hidden = timed_hidden(model, cache, ids, cx, &timed_last)?;
                let logits = model.logits(&hidden.at(1, -1)?)?;
                let choice = logits.argmax(Some(-1), true)?;
                let mut outputs = cache.arrays();
                outputs.extend([&choice, &logits]);
                eval_all(&outputs)?;
                let picked = Picked { choice, logits };
                Ok((picked.token()?, picked.scores()?))
            },
        ),
    };
    let (token, scores) = task.wait()?;
    let seconds = begin.elapsed().as_secs_f64();
    let peak = first.worker.run(|| {
        synchronize()?;
        memory::peak()
    })?;
    let marks = marks.lock().unwrap().clone();
    let (starts, sizes) = marks.into_iter().unzip();
    let yield_ms = yield_times.lock().unwrap().clone();
    Ok(Scheduled { seconds, token, scores, sizes, starts, yield_ms, peak_mib: peak as f64 / MIB })
}

/// The short request as a task at the interactive priority: a new cache, the short prompt, the
/// first token. The task gives how long it waited for its step, in milliseconds, and the token.
/// It borrows the model to read it, so it can run at a yield point of the background prefill.
fn interactive_probe(first: &Loaded, prompt: Arc<Vec<i32>>) -> Task<(f64, i32)> {
    let submitted = Instant::now();
    let model = first.model.clone();
    first.worker.spawn_task(Priority::Interactive, move |cx| {
        let model = cx.borrow(&model)?;
        let queued = ms(submitted);
        let mut cache = Cache::new(&model.config);
        let picked = read(&model, &mut cache, &prompt, true, None)?.ok_or_else(|| Error::new("no token was picked"))?;
        Ok(Step::Done((queued, picked.token()?)))
    })
}

/// `ttft` through the library's scheduler: the long prefill is a `Prefill` task at the background
/// priority, cut as each of `--sched-sizes` says, and the short request a task at the interactive
/// priority that arrives at a random point of it.
pub fn sched(bench: &Bench) -> std::result::Result<(), Failure> {
    arrivals(bench, "SCHED", &bench.options.sched_sizes, false)
}

/// `yield`: the same with a yield point between every two layers of the background prefill; and
/// before that, what the yield points cost when nobody is waiting, and what one costs by itself.
pub fn yields(bench: &Bench) -> std::result::Result<(), Failure> {
    let (first, prompts, options) = (&bench.first, &bench.prompts, &bench.options);
    for (label, size) in &options.yield_sizes {
        // the first run reads the shapes this chunking picks for the first time; then one run
        // without yield points and one with, nothing else on the worker
        scheduled(first, prompts, *size, false)?;
        let without = scheduled(first, prompts, *size, false)?;
        let with = scheduled(first, prompts, *size, true)?;
        // a time target picks its chunks by the clock: results compare only when the chunks are the same
        let same_chunks = with.sizes == without.sizes;
        emit(json!({
            "m": "YIELD", "what": "nobody-waiting", "size": label,
            "seconds_without": round(without.seconds), "seconds_with": round(with.seconds),
            "tokens_per_s_without": per_second(prompts.long.len(), without.seconds),
            "tokens_per_s_with": per_second(prompts.long.len(), with.seconds),
            "step_ms_without": stats(&without.steps()), "step_ms_with": stats(&with.steps()),
            "yield_ms": stats(&with.yield_ms),
            "peak_mib_without": round(without.peak_mib), "peak_mib_with": round(with.peak_mib),
            "same_chunks": same_chunks,
            "identical": same_chunks && with.token == without.token && same_bits(&with.scores, &without.scores),
        }));
    }
    // a yield point with nothing to evaluate and nobody waiting, at each priority: at the
    // interactive one it returns at once, at the others it calls an evaluation that finds the
    // array computed and looks whether a task is waiting
    let calls = options.yield_calls.max(1);
    for priority in [Priority::Interactive, Priority::Normal, Priority::Background] {
        let task = first.worker.spawn_task(priority, move |cx| {
            let array = Array::scalar(1.0f32)?;
            array.eval()?;
            let start = Instant::now();
            for _ in 0..calls {
                cx.yield_point(&[&array])?;
            }
            Ok(Step::Done(start.elapsed().as_secs_f64() * 1e9 / calls as f64))
        });
        let ns = task.wait()?;
        let priority = format!("{priority:?}");
        emit(json!({ "m": "YIELD", "what": "call", "priority": priority, "calls": calls, "ns_per_call": round(ns) }));
    }
    arrivals(bench, "YIELD", &options.yield_sizes, true)
}

/// The short request, as a task at the interactive priority, arriving at a random point of the
/// background prefill cut as each of `sizes` says, with yield points between its layers or without.
/// Records are marked `m`.
fn arrivals(bench: &Bench, m: &str, sizes: &[(String, ChunkSize)], yields: bool) -> std::result::Result<(), Failure> {
    let (first, prompts, options) = (&bench.first, &bench.prompts, &bench.options);
    let mut floor = Vec::new();
    for _ in 0..options.arrivals.max(3) {
        let start = Instant::now();
        interactive_probe(first, prompts.short.clone()).wait()?;
        floor.push(ms(start));
    }
    emit(json!({ "m": m, "what": "probe-alone", "ttft_ms": stats(&floor), "ttft_ms_all": rounded(&floor) }));

    for (index, (label, size)) in sizes.iter().enumerate() {
        // the first run reads the shapes this chunking picks for the first time, the second is timed
        scheduled(first, prompts, *size, yields)?;
        let alone = scheduled(first, prompts, *size, yields)?;
        let chunk_tokens: Vec<f64> = alone.sizes.iter().map(|&size| size as f64).collect();
        emit(json!({
            "m": m, "what": "background-alone", "size": label, "yields": yields,
            "seconds": round(alone.seconds), "tokens_per_s": per_second(prompts.long.len(), alone.seconds),
            "chunk_tokens": stats(&chunk_tokens), "chunk_tokens_all": alone.sizes,
            "step_ms": stats(&alone.steps()), "step_ms_all": rounded(&alone.steps()),
            "yield_ms": stats(&alone.yield_ms),
            "peak_mib": round(alone.peak_mib), "first_token": alone.token, "logits": fingerprint(&alone.scores),
        }));
        let mut random = Random::new(options.seed.wrapping_add(1000 + index as u64));
        let (mut waits, mut queued, mut slowed) = (Vec::new(), Vec::new(), Vec::new());
        let (mut compared, mut identical, mut tokens_same, mut late) = (0usize, 0usize, 0usize, 0usize);
        for _ in 0..options.arrivals {
            // somewhere in the first nine tenths of the time the prefill took alone
            let offset = Duration::from_secs_f64(random.unit() * 0.9 * alone.seconds);
            let (run, arrival) = thread::scope(|scope| {
                let arrival = scope.spawn(|| {
                    thread::sleep(offset);
                    let start = Instant::now();
                    interactive_probe(first, prompts.short.clone()).wait().map(|(queued, _)| (ms(start), queued))
                });
                (scheduled(first, prompts, *size, yields), arrival.join())
            });
            let run = run?;
            let (wait, in_queue) = arrival.map_err(|_| "the arriving thread panicked")??;
            // a time target picks its chunks by the clock: results compare only when the chunks are the same
            let same_chunks = run.sizes == alone.sizes;
            let same = run.token == alone.token && same_bits(&run.scores, &alone.scores);
            compared += usize::from(same_chunks);
            identical += usize::from(same_chunks && same);
            tokens_same += usize::from(run.token == alone.token);
            let after = offset.as_secs_f64() > run.seconds;
            emit(json!({
                "m": m, "what": "arrival", "size": label, "offset_ms": round(offset.as_secs_f64() * 1e3),
                "ttft_ms": round(wait), "queued_ms": round(in_queue), "background_seconds": round(run.seconds),
                "same_chunks": same_chunks, "background_identical": same, "after_background": after,
                "peak_mib": round(run.peak_mib),
            }));
            match after {
                true => late += 1,
                false => {
                    waits.push(wait);
                    queued.push(in_queue);
                    slowed.push(run.seconds);
                }
            }
        }
        emit(json!({
            "m": m, "what": "summary", "size": label, "yields": yields, "ttft_ms": stats(&waits),
            "queued_ms": stats(&queued), "background_seconds": stats(&slowed),
            "background_seconds_alone": round(alone.seconds), "same_chunks": compared,
            "identical_with_same_chunks": identical, "same_token": tokens_same, "arrived_after_background": late,
        }));
    }
    Ok(())
}
