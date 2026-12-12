//! Measurements for deciding how GPU work should yield: how long the steps of a real model are,
//! what shorter steps cost, and what two threads do to each other. See `docs/sched-bench.md` for
//! what each measurement answers.
//!
//! ```text
//! MLX_RT_QWEN35_DIR=<model directory> sched_bench all --out results.jsonl
//! MLX_RT_QWEN35_DIR=<model directory> sched_bench m1 --prompt-tokens 4096
//! sched_bench all --tiny crates/mlx-rt-models/tests/qwen35/reference/tiny_f32.safetensors --prompt-tokens 96 ...
//! ```
//!
//! The first argument is what to run: `m1` to `m7`, `ttft`, `sched`, `yield`, or `all`. Every
//! record is one line of JSON, appended to the file of `--out` or printed. `m1` to `m7` and `ttft`
//! measure what the library's scheduler was designed from, with the worker as it was before (one
//! job after the other); `sched` measures the scheduler, and `yield` the yield points between
//! layers. What they need beyond the library (thread classes, a count of command buffers) is local
//! to this program.
mod buffers;
mod measure;
mod qos;
mod rig;

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mlx_rt::ChunkSize;
use serde_json::json;

use measure::Bench;
use rig::{emit, load_averages, open_output, round, Failure, Loaded, Prompts, Source};

const MODEL_DIR: &str = "MLX_RT_QWEN35_DIR";

/// The measurements `all` runs, in this order: the ones on one worker first, then the sweep in
/// child processes, then the ones that load the model a second time.
const ALL: [&str; 10] = ["m1", "m5", "m6", "m7", "ttft", "sched", "yield", "m2", "m3", "m4"];

/// What the command line set, with the defaults of a full run.
pub struct Options {
    /// Length of the long prompt, in tokens
    pub prompt_tokens: usize,
    /// Prefill chunk sizes of M1 and M6
    pub chunks: Vec<usize>,
    /// Decode steps per timing
    pub decode_steps: usize,
    /// Interactive requests per configuration of `ttft`
    pub arrivals: usize,
    /// Chunk sizes of the background prefill in `ttft`; 0 is the whole prompt as one job
    pub ttft_chunks: Vec<usize>,
    /// How the scheduler cuts the background prefill in `sched`, as given and as read
    pub sched_sizes: Vec<(String, ChunkSize)>,
    /// How the background prefill is cut in `yield`, which reads it with yield points between its layers
    pub yield_sizes: Vec<(String, ChunkSize)>,
    /// How many yield points `yield` times one by one, at each priority
    pub yield_calls: usize,
    /// Chunk size of the prefill in M3 and M4
    pub pair_chunk: usize,
    /// Chunk size of the prefill in M7
    pub m7_chunk: usize,
    /// Chunk sizes of M5
    pub m5_chunks: Vec<usize>,
    /// Values of `MLX_MAX_OPS_PER_BUFFER` and of `MLX_MAX_MB_PER_BUFFER` in M2
    pub m2_ops: Vec<usize>,
    pub m2_mb: Vec<usize>,
    /// Chunk sizes of M2, and how much of the long prompt it reads
    pub m2_chunks: Vec<usize>,
    pub m2_tokens: usize,
    pub seed: u64,
    /// Free text for the record of the conditions: what else the machine was doing
    pub note: String,
    /// The arguments after the command, to hand to the child processes of M2
    pub given: Vec<String>,
}

fn list(text: &str) -> Result<Vec<usize>, Failure> {
    text.split(',').map(|part| part.trim().parse::<usize>().map_err(|e| format!("{part:?}: {e}").into())).collect()
}

/// A chunk size of `sched`: `t300` is a time target of 300 ms with chunks of 128 to 2048 tokens,
/// `t300:16:64` the same with chunks of 16 to 64 tokens, and a plain number a fixed size.
fn chunk_size(text: &str) -> Result<ChunkSize, Failure> {
    let target = match text.strip_prefix('t') {
        Some(target) => target,
        None => return Ok(ChunkSize::Fixed(text.parse()?)),
    };
    let parts: Vec<&str> = target.split(':').collect();
    let number = |index: usize, default: usize| -> Result<usize, Failure> {
        match parts.get(index) {
            Some(part) => Ok(part.parse::<usize>()?),
            None => Ok(default),
        }
    };
    let step = Duration::from_millis(number(0, 300)? as u64);
    Ok(ChunkSize::Target { step, min: number(1, 128)?, max: number(2, 2048)? })
}

fn chunk_sizes(text: &str) -> Result<Vec<(String, ChunkSize)>, Failure> {
    let mut sizes = Vec::new();
    for part in text.split(',') {
        sizes.push((part.trim().to_string(), chunk_size(part.trim())?));
    }
    Ok(sizes)
}

fn arguments() -> Result<(String, Source, Option<PathBuf>, Options), Failure> {
    let mut args = std::env::args().skip(1);
    let command = args.next().ok_or("say what to run: m1 .. m7, ttft, sched, yield or all; see sched_bench/main.rs")?;
    let given: Vec<String> = args.collect();
    let mut values = HashMap::new();
    let mut rest = given.iter();
    while let Some(flag) = rest.next() {
        let name = flag.strip_prefix("--").ok_or(format!("unknown argument {flag}"))?;
        values.insert(name.to_string(), rest.next().ok_or(format!("{flag} needs a value"))?.clone());
    }
    let mut take = |name: &str, default: &str| values.remove(name).unwrap_or_else(|| default.to_string());
    let options = Options {
        prompt_tokens: take("prompt-tokens", "16384").parse()?,
        chunks: list(&take("chunks", "128,256,512,1024,2048"))?,
        decode_steps: take("decode-steps", "200").parse()?,
        arrivals: take("arrivals", "30").parse()?,
        ttft_chunks: list(&take("ttft-chunks", "0,2048,512,256"))?,
        sched_sizes: chunk_sizes(&take("sched-sizes", "t300,512"))?,
        yield_sizes: chunk_sizes(&take("yield-sizes", "2048,t300"))?,
        yield_calls: take("yield-calls", "100000").parse()?,
        pair_chunk: take("pair-chunk", "2048").parse()?,
        m7_chunk: take("m7-chunk", "256").parse()?,
        m5_chunks: list(&take("m5-chunks", "2048,256"))?,
        m2_ops: list(&take("m2-ops", "5,10,25,100,400"))?,
        m2_mb: list(&take("m2-mb", "5,10,25,100,400"))?,
        m2_chunks: list(&take("m2-chunks", "2048,256"))?,
        m2_tokens: take("m2-tokens", "8192").parse()?,
        seed: take("seed", "1").parse()?,
        note: take("note", ""),
        given: given.clone(),
    };
    let out = values.remove("out").map(PathBuf::from);
    let source = match (values.remove("tiny"), values.remove("model"), std::env::var_os(MODEL_DIR)) {
        (Some(file), _, _) => Source::Tiny(PathBuf::from(file)),
        (None, Some(dir), _) => Source::Dir(PathBuf::from(dir)),
        (None, None, Some(dir)) => Source::Dir(PathBuf::from(dir)),
        (None, None, None) => return Err(format!("set {MODEL_DIR} or pass --model <directory>").into()),
    };
    if let Some(unknown) = values.keys().next() {
        return Err(format!("unknown argument --{unknown}").into());
    }
    Ok((command, source, out, options))
}

fn unix_seconds() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|since| since.as_secs()).unwrap_or(0)
}

fn run() -> Result<(), Failure> {
    let (command, source, out, options) = arguments()?;
    open_output(out.as_deref())?;
    let names: Vec<&str> = match command.as_str() {
        "all" => ALL.to_vec(),
        name if ALL.contains(&name) || name == "m2-one" => vec![name],
        other => return Err(format!("unknown measurement {other}").into()),
    };
    // one of the sweep's child processes says nothing about the conditions: its parent has
    if command != "m2-one" {
        emit(json!({
            "m": "conditions",
            "command": command,
            "options": {
                "prompt_tokens": options.prompt_tokens,
                "chunks": options.chunks,
                "decode_steps": options.decode_steps,
                "arrivals": options.arrivals,
                "ttft_chunks": options.ttft_chunks,
                "sched_sizes": options.sched_sizes.iter().map(|(label, _)| label.as_str()).collect::<Vec<_>>(),
                "yield_sizes": options.yield_sizes.iter().map(|(label, _)| label.as_str()).collect::<Vec<_>>(),
                "yield_calls": options.yield_calls,
                "pair_chunk": options.pair_chunk,
                "m7_chunk": options.m7_chunk,
                "m5_chunks": options.m5_chunks,
                "m2_ops": options.m2_ops,
                "m2_mb": options.m2_mb,
                "m2_chunks": options.m2_chunks,
                "m2_tokens": options.m2_tokens,
                "seed": options.seed,
            },
            "unix_seconds": unix_seconds(),
            "load_averages": load_averages(),
            "mlx": mlx_rt::version()?,
            "model": source.name(),
            "note": options.note,
        }));
    }
    // the sweep alone needs no model in this process: its children load it
    if command == "m2" {
        return measure::m2(&options);
    }

    let start = Instant::now();
    let warm_up: Vec<i32> = (1..=32).collect();
    let first = Loaded::new("bench-a", &source, &warm_up)?;
    let prompts = Prompts::new(&source, first.config.vocab_size, options.prompt_tokens, options.seed)?;
    if command != "m2-one" {
        emit(json!({
            "m": "model",
            "layers": first.config.layers,
            "hidden_size": first.config.hidden_size,
            "long_prompt_tokens": prompts.long.len(),
            "short_prompt_tokens": prompts.short.len(),
            "load_and_warm_up_seconds": round(start.elapsed().as_secs_f64()),
        }));
    }
    let mut bench = Bench { options, source, first, second: None, gated: None, prompts };
    for name in names {
        let start = Instant::now();
        match name {
            "m1" => measure::m1(&bench)?,
            "m2" => measure::m2(&bench.options)?,
            "m2-one" => measure::m2_one(&bench)?,
            "m3" => measure::m3(&mut bench)?,
            "m4" => measure::m4(&mut bench)?,
            "m5" => measure::m5(&bench)?,
            "m6" => measure::m6(&bench)?,
            "m7" => measure::m7(&bench)?,
            "sched" => measure::sched(&bench)?,
            "yield" => measure::yields(&bench)?,
            _ => measure::ttft(&bench)?,
        }
        if name != "m2-one" {
            emit(json!({
                "m": "done",
                "what": name,
                "seconds": round(start.elapsed().as_secs_f64()),
                "unix_seconds": unix_seconds(),
                "load_averages": load_averages(),
            }));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("sched_bench: {error}");
            ExitCode::FAILURE
        }
    }
}
