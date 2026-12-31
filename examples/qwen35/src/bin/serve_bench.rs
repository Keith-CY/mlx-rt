//! Throughput and latency of the library's batcher (`mlx_rt::serve`) on Qwen3.5 (4-bit), with
//! several sequences at once.
//!
//! ```text
//! serve_bench <model directory> [all|throughput|arrival|prefix|chunks|blocks|mixed|alone] [--generate N] [--prompt N]
//! ```
//!
//! - `throughput`: 1, 2, 4, 8 and 16 requests submitted together, each with a prompt of `--prompt`
//!   tokens (512) and `--generate` tokens to generate (128). Per run: the time to the first token
//!   of each request (median and largest), the tokens generated per second over the whole run, and
//!   per second of decoding once every prompt has been read.
//! - `arrival`: a request arriving while 1, 4, 8 or 15 others are decoding, and while another reads
//!   a prompt of 8192 tokens: its time to the first token, at `Interactive` and at `Normal`.
//! - `prefix`: a prompt of 2048 tokens and a different end of 64, read cold and then with the 2048
//!   found in the cache (a prefix of a hybrid model ends at a snapshot of the state, kept every
//!   16 blocks by default), and the same prompt again; and the snapshots' memory.
//! - `chunks`: `throughput` at 1 and 4 requests with prompt chunks of a fixed 256, 512, 1024 and
//!   2048 tokens, against the default time target.
//! - `blocks`: `throughput` at 8 requests with blocks of 16, 32 and 64 positions.
//! - `mixed`: `throughput` with decoding and prompts in one forward pass per step, and in two.
//! - `alone`: one sequence through the example's own engine (one cache buffer per sequence, the
//!   next step built while the GPU finishes the last), for comparison with one request on the
//!   batcher.
//!
//! Every prompt is different from the others, so that none is found in the prefix cache except in
//! `prefix`. The prompts are token ids spread over the vocabulary, not text: the speed does not depend on
//! what they say. Greedy decoding with no stop token, so every request generates its full count.
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use mlx_rt::serve::{BatchHandle, Batcher, BatcherOptions, Request};
use mlx_rt::{weights_fingerprint, Priority, Result, Worker};
use qwen35::engine::Engine;
use qwen35::model::Model;
use qwen35::served::Served;

struct Args {
    dir: PathBuf,
    what: String,
    generate: usize,
    prompt: usize,
}

fn args() -> Args {
    let mut argv = std::env::args().skip(1);
    let dir = PathBuf::from(argv.next().expect("the model directory"));
    let mut args = Args { dir, what: "all".into(), generate: 128, prompt: 512 };
    while let Some(arg) = argv.next() {
        match arg.as_str() {
            "--generate" => args.generate = argv.next().and_then(|v| v.parse().ok()).expect("--generate N"),
            "--prompt" => args.prompt = argv.next().and_then(|v| v.parse().ok()).expect("--prompt N"),
            other if other.starts_with("--") => panic!("unknown argument {other}; see --help"),
            other => args.what = other.to_string(),
        }
    }
    args
}

fn prompt(length: usize, seed: usize) -> Vec<u32> {
    // spread over the first 100k ids, away from the special tokens at the end of the vocabulary
    (0..length).map(|i| ((i * 7919 + seed * 104_729) % 100_000) as u32 + 1000).collect()
}

/// A seed no prompt had before.
fn fresh() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(10_000);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

/// A batcher of the model, loaded once per call.
fn start(worker: &Worker, dir: &Path, options: BatcherOptions) -> Result<BatchHandle> {
    let dir = dir.to_path_buf();
    let model = worker.own(move || Served::new(Model::from_dir(&dir)?, weights_fingerprint(&dir)?))?;
    Batcher::spawn(worker, model, options)
}

/// What one run of requests submitted together gave.
struct Run {
    first: Vec<Duration>,
    wall: Duration,
    /// From the last first token to the end
    decoding: Duration,
    generated: usize,
    decoded: usize,
}

fn together(handle: &BatchHandle, count: usize, prompt_len: usize, generate: usize, seed: usize) -> Result<Run> {
    let start = Instant::now();
    let threads: Vec<_> = (0..count)
        .map(|i| {
            let handle = handle.clone();
            let tokens = prompt(prompt_len, seed + i);
            std::thread::spawn(move || -> Result<(Duration, Vec<Instant>)> {
                let generation = handle.submit(Request::new(tokens, generate as u32))?;
                let mut times = Vec::new();
                for token in generation {
                    token?;
                    times.push(Instant::now());
                }
                Ok((times[0] - start, times))
            })
        })
        .collect();
    let mut first = Vec::new();
    let mut all_times = Vec::new();
    for thread in threads {
        let (ttft, times) = thread.join().expect("a request thread panicked")?;
        first.push(ttft);
        all_times.push(times);
    }
    let wall = start.elapsed();
    let last_first = all_times.iter().map(|t| t[0]).max().unwrap_or(start);
    let end = all_times.iter().filter_map(|t| t.last().copied()).max().unwrap_or(start);
    let decoded = all_times.iter().map(|t| t.iter().filter(|&&at| at > last_first).count()).sum();
    Ok(Run { first, wall, decoding: end - last_first, generated: all_times.iter().map(Vec::len).sum(), decoded })
}

fn report(label: &str, count: usize, run: &Run) {
    let firsts: Vec<f64> = run.first.iter().map(|&d| ms(d)).collect();
    let largest = firsts.iter().copied().fold(0.0, f64::max);
    println!(
        "| {label} | {count} | {:.0} ms | {largest:.0} ms | {:.1} tok/s | {:.1} tok/s |",
        median(firsts),
        run.generated as f64 / run.wall.as_secs_f64(),
        run.decoded as f64 / run.decoding.as_secs_f64().max(1e-9),
    );
}

fn header() {
    println!("| run | requests | first token (median) | first token (largest) | generated per second | decoding per second |");
    println!("|---|---|---|---|---|---|");
}

fn throughput(args: &Args, label: &str, options: impl Fn() -> BatcherOptions, counts: &[usize]) -> Result<()> {
    let worker = Worker::spawn("serve")?;
    let handle = start(&worker, &args.dir, options())?;
    // warm-up: kernels compiled, pools grown
    together(&handle, 2, args.prompt, 8, 999)?;
    for &count in counts {
        let run = together(&handle, count, args.prompt, args.generate, 100 * count)?;
        report(label, count, &run);
    }
    drop(handle);
    Ok(())
}

fn arrival(args: &Args) -> Result<()> {
    let worker = Worker::spawn("serve")?;
    let handle = start(&worker, &args.dir, BatcherOptions::default())?;
    together(&handle, 2, args.prompt, 8, 999)?;
    println!("| others | the others | priority | first token (median of 5) |");
    println!("|---|---|---|---|");
    for (others, long) in [(1, false), (4, false), (8, false), (15, false), (1, true)] {
        for priority in [Priority::Interactive, Priority::Normal] {
            // the others: decoding for long enough, or one reading a long prompt
            let background: Vec<_> = (0..others)
                .map(|_| {
                    let length = if long { 8192 } else { 256 };
                    let mut request = Request::new(prompt(length, fresh()), 100_000);
                    request.priority = Priority::Normal;
                    handle.submit(request)
                })
                .collect::<Result<_>>()?;
            let mut times = Vec::new();
            for _ in 0..5 {
                // let the others be under way
                std::thread::sleep(Duration::from_millis(if long { 300 } else { 1500 }));
                let mut request = Request::new(prompt(args.prompt, fresh()), 1);
                request.priority = priority;
                let start = Instant::now();
                let mut generation = handle.submit(request)?;
                generation.next().transpose()?;
                times.push(ms(start.elapsed()));
                if long {
                    break;
                }
            }
            drop(background);
            let what = if long { "reading 8192 prompt tokens" } else { "decoding" };
            println!("| {others} | {what} | {priority:?} | {:.0} ms |", median(times));
            // let the cancelled ones go
            std::thread::sleep(Duration::from_millis(500));
        }
    }
    Ok(())
}

fn prefix(args: &Args) -> Result<()> {
    let worker = Worker::spawn("serve")?;
    let handle = start(&worker, &args.dir, BatcherOptions::default())?;
    together(&handle, 2, args.prompt, 8, 999)?;
    let shared = prompt(2048, 1);
    println!("| run | prompt tokens found in the cache | first token |");
    println!("|---|---|---|");
    for (round, label) in
        [(0, "cold"), (1, "same 2048 first tokens"), (2, "same 2048 first tokens"), (2, "same prompt")]
    {
        let mut tokens = shared.clone();
        tokens.extend(prompt(64, 50 + round));
        let start = Instant::now();
        let mut generation = handle.submit(Request::new(tokens, 1))?;
        generation.next().transpose()?;
        let took = ms(start.elapsed());
        println!("| {label} | {} | {took:.0} ms |", generation.cached().unwrap_or(0));
    }
    let stats = handle.stats();
    println!(
        "\n{} snapshots of the state kept, {:.1} MiB in all, {:.1} MiB each",
        stats.snapshots,
        stats.snapshot_bytes as f64 / (1 << 20) as f64,
        stats.snapshot_bytes as f64 / stats.snapshots.max(1) as f64 / (1 << 20) as f64
    );
    Ok(())
}

fn alone(args: &Args) -> Result<()> {
    let engine = Engine::load(&args.dir)?;
    let session = engine.session()?;
    let tokens: Vec<i32> = prompt(args.prompt, 1).iter().map(|&t| t as i32).collect();
    let start = Instant::now();
    engine.prefill(&session, tokens, false, Priority::Interactive)?;
    let first = start.elapsed();
    let decode = Instant::now();
    for _ in 1..args.generate {
        engine.next(&session)?;
    }
    let rate = (args.generate - 1) as f64 / decode.elapsed().as_secs_f64();
    println!("| the example's engine, one sequence | 1 | {:.0} ms | | | {rate:.1} tok/s |", ms(first));
    Ok(())
}

/// What `--help` prints: the comment at the top of this file (`examples/help-build.rs`)
const HELP: &str = include_str!(concat!(env!("OUT_DIR"), "/help/serve_bench.txt"));

fn main() -> Result<()> {
    if std::env::args().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    let args = args();
    let all = args.what == "all";
    if all || args.what == "throughput" {
        header();
        throughput(&args, "batcher", BatcherOptions::default, &[1, 2, 4, 8, 16])?;
    }
    if all || args.what == "alone" {
        alone(&args)?;
    }
    if all || args.what == "mixed" {
        header();
        throughput(&args, "one forward per step", BatcherOptions::default, &[4, 16])?;
        let two = || BatcherOptions { mixed: false, ..BatcherOptions::default() };
        throughput(&args, "two forwards per step", two, &[4, 16])?;
    }
    if all || args.what == "chunks" {
        header();
        for tokens in [256, 512, 1024, 2048] {
            let label = format!("chunks of {tokens}");
            let step = mlx_rt::ChunkSize::Fixed(tokens);
            throughput(&args, &label, || BatcherOptions { step, ..BatcherOptions::default() }, &[1, 4])?;
        }
        let step = mlx_rt::ChunkSize::Fixed(2048);
        let label = "chunks of 2048, no snapshots";
        throughput(&args, label, || BatcherOptions { step, snapshot_every: None, ..BatcherOptions::default() }, &[1])?;
    }
    if all || args.what == "blocks" {
        header();
        for block_size in [16, 32, 64] {
            let label = format!("blocks of {block_size}");
            throughput(&args, &label, || BatcherOptions { block_size, ..BatcherOptions::default() }, &[8])?;
        }
    }
    if all || args.what == "arrival" {
        arrival(&args)?;
    }
    if all || args.what == "prefix" {
        prefix(&args)?;
    }
    Ok(())
}
