//! What scoring candidates after a prompt costs on the library's batcher (`mlx_rt::serve`), two
//! ways: with [`BatchHandle::score`], and as a program had to before it, with one generating
//! request per candidate and a logits hook that leaves each request its candidate's next token
//! and records that token's log probability.
//!
//! ```text
//! score_bench <model directory> [--rounds N] [--prompts 16,256] [--candidates 4,16] [--tokens 1,4,16]
//! ```
//!
//! Per prompt length, number of candidates and tokens per candidate, with the prompt new to the
//! batcher and with it read once before (its blocks in the prefix cache), the time from the
//! first submission to the last result, the median of `--rounds` rounds (5) after two untimed:
//!
//! - the hook way: the candidates' requests submitted together, each generating as many tokens
//!   as its candidate has;
//! - one scoring request with every candidate as a continuation;
//! - a scoring request per candidate, submitted together.
//!
//! And how far the log probabilities of the two ways are apart: how many are the same bits, and
//! the largest difference. Every round has a prompt and candidates of its own, the same for the
//! three ways, each way under a cache salt of its own so that none finds what another read.
//! The prompts and candidates are token ids spread over the vocabulary, not text.
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mlx_rt::serve::{BatchHandle, Batcher, BatcherOptions, HookRow, LogitsHook, Request, ScoreRequest};
use mlx_rt::{eval_all, weights_fingerprint, where_, Array, Dtype, Result, Worker};
use qwen35::model::Model;
use qwen35::served::Served;

struct Args {
    dir: PathBuf,
    rounds: usize,
    prompts: Vec<usize>,
    candidates: Vec<usize>,
    tokens: Vec<usize>,
}

fn list(value: Option<String>, flag: &str) -> Vec<usize> {
    let value = value.unwrap_or_else(|| panic!("{flag} N,N,..."));
    value.split(',').map(|v| v.parse().unwrap_or_else(|_| panic!("{flag} N,N,..."))).collect()
}

fn args() -> Args {
    let mut argv = std::env::args().skip(1);
    let dir = PathBuf::from(argv.next().expect("usage: score_bench <model directory> [options]"));
    let mut args = Args { dir, rounds: 5, prompts: vec![16, 256], candidates: vec![4, 16], tokens: vec![1, 4, 16] };
    while let Some(flag) = argv.next() {
        match flag.as_str() {
            "--rounds" => args.rounds = argv.next().and_then(|v| v.parse().ok()).expect("--rounds N"),
            "--prompts" => args.prompts = list(argv.next(), "--prompts"),
            "--candidates" => args.candidates = list(argv.next(), "--candidates"),
            "--tokens" => args.tokens = list(argv.next(), "--tokens"),
            other => panic!("unknown argument {other}; see --help"),
        }
    }
    args
}

fn ids(length: usize, seed: usize) -> Vec<u32> {
    // spread over the first 100k ids, away from the special tokens at the end of the vocabulary
    (0..length).map(|i| ((i * 7919 + seed * 104_729) % 100_000) as u32 + 1000).collect()
}

/// The candidate of each request the hook forces, and the log probabilities recorded so far.
type Forced = Arc<Mutex<HashMap<u64, (Vec<u32>, Vec<f32>)>>>;

/// Leaves a request it knows only the next token of its candidate, and records that token's log
/// probability: `score[token] - logsumexp(scores)` in float32.
struct Forcing(Forced);

impl LogitsHook for Forcing {
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> Result<Array> {
        let mut forced = self.0.lock().unwrap();
        let count = rows.len() as i32;
        let next = |row: &HookRow| forced.get(&row.request).and_then(|(tokens, _)| tokens.get(row.generated).copied());
        let given: Vec<i32> = rows.iter().map(|row| next(row).map_or(-1, |token| token as i32)).collect();
        if given.iter().all(|&token| token < 0) {
            return Ok(logits);
        }
        let given = Array::from_i32(&given, &[count, 1])?;
        let scores = logits.astype(Dtype::Float32)?;
        let at = given.maximum(&Array::scalar(0i32)?)?;
        let values = scores.take_along_axis(&at, 1)?.sub(&scores.logsumexp(Some(-1), true)?)?;
        eval_all(&[&values])?;
        for (row, value) in rows.iter().zip(values.to_vec_f32()?) {
            if let Some((tokens, values)) = forced.get_mut(&row.request) {
                if row.generated < tokens.len() {
                    values.push(value);
                }
            }
        }
        // a row of a request the hook does not know stays as it is
        let vocabulary = logits.shape()[1];
        let tokens = Array::arange(0.0, vocabulary as f64, 1.0, Dtype::Int32)?.reshape(&[1, vocabulary])?;
        let keep = tokens.eq(&given)?.logical_or(&given.lt(&Array::scalar(0i32)?)?)?;
        where_(&keep, &logits, &Array::scalar(f32::NEG_INFINITY)?.astype(logits.dtype().unwrap_or(Dtype::Float32))?)
    }

    fn wants(&self, request: u64) -> bool {
        self.0.lock().unwrap().contains_key(&request)
    }
}

/// The hook way: a request per candidate, submitted together. With `cached`, the prompt is read
/// by a request before the time starts.
fn by_hook(
    handle: &BatchHandle,
    forced: &Forced,
    prompt: &[u32],
    candidates: &[Vec<u32>],
    salt: [u8; 16],
    cached: bool,
) -> Result<(f64, Vec<Vec<f32>>)> {
    let request = |tokens: u32| {
        let mut request = Request::new(prompt.to_vec(), tokens);
        request.cache_salt = Some(salt);
        request
    };
    if cached {
        handle.submit(request(1))?.collect::<Result<Vec<u32>>>()?;
    }
    let start = Instant::now();
    let generations = {
        // the hook waits here until every request is known to it
        let mut forced = forced.lock().unwrap();
        let mut generations = Vec::new();
        for candidate in candidates {
            let generation = handle.submit(request(candidate.len() as u32))?;
            forced.insert(generation.id(), (candidate.clone(), Vec::new()));
            generations.push(generation);
        }
        generations
    };
    let mut values = Vec::new();
    for (generation, candidate) in generations.into_iter().zip(candidates) {
        let id = generation.id();
        let got = generation.collect::<Result<Vec<u32>>>()?;
        assert_eq!(&got, candidate, "the hook left another token");
        values.push(forced.lock().unwrap().remove(&id).map(|(_, values)| values).unwrap_or_default());
    }
    Ok((start.elapsed().as_secs_f64() * 1e3, values))
}

/// With scoring requests: one for all the candidates, or one for each, submitted together.
fn by_score(
    handle: &BatchHandle,
    prompt: &[u32],
    candidates: &[Vec<u32>],
    salt: [u8; 16],
    cached: bool,
    each: bool,
) -> Result<(f64, Vec<Vec<f32>>)> {
    let request = |continuations: Vec<Vec<u32>>| {
        let mut request = ScoreRequest::new(prompt.to_vec(), continuations);
        request.cache_salt = Some(salt);
        request
    };
    if cached {
        handle.score(request(vec![vec![0]]))?.wait()?;
    }
    let start = Instant::now();
    let values = match each {
        false => handle.score(request(candidates.to_vec()))?.wait()?,
        true => {
            let waiting: Vec<_> =
                candidates.iter().map(|c| handle.score(request(vec![c.clone()]))).collect::<Result<_>>()?;
            waiting.into_iter().map(|scores| Ok(scores.wait()?.remove(0))).collect::<Result<_>>()?
        }
    };
    Ok((start.elapsed().as_secs_f64() * 1e3, values))
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

/// What `--help` prints: the comment at the top of this file (`examples/help-build.rs`)
const HELP: &str = include_str!(concat!(env!("OUT_DIR"), "/help/score_bench.txt"));

fn main() -> Result<()> {
    if std::env::args().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    let args = args();
    let worker = Worker::spawn("score_bench")?;
    let dir = args.dir.clone();
    let model = worker.own(move || Served::new(Model::from_dir(&dir)?, weights_fingerprint(&dir)?))?;
    let forced: Forced = Arc::new(Mutex::new(HashMap::new()));
    let options = BatcherOptions { hook: Some(Box::new(Forcing(forced.clone()))), ..BatcherOptions::default() };
    let handle = Batcher::spawn(&worker, model, options)?;
    println!("{} rounds each, milliseconds\n", args.rounds);
    println!(
        "| prompt | read before | candidates | tokens each | hook, a request each | one scoring request | \
         a scoring request each | hook against scoring | same bits | largest difference |"
    );
    println!("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut unique = 0usize;
    for &length in &args.prompts {
        for cached in [false, true] {
            for &count in &args.candidates {
                for &tokens in &args.tokens {
                    let mut times = [Vec::new(), Vec::new(), Vec::new()];
                    let (mut same, mut all, mut largest) = (0, 0, 0f32);
                    for round in 0..args.rounds + 2 {
                        unique += 1;
                        let prompt = ids(length, unique);
                        let candidates: Vec<Vec<u32>> = (0..count).map(|i| ids(tokens, unique * 31 + i + 1)).collect();
                        let salt = |way: u8| {
                            let mut salt = [way; 16];
                            salt[..8].copy_from_slice(&(unique as u64).to_le_bytes());
                            salt
                        };
                        let (hook, hooked) = by_hook(&handle, &forced, &prompt, &candidates, salt(1), cached)?;
                        let (one, scored) = by_score(&handle, &prompt, &candidates, salt(2), cached, false)?;
                        let (each, _) = by_score(&handle, &prompt, &candidates, salt(3), cached, true)?;
                        if round < 2 {
                            continue;
                        }
                        times[0].push(hook);
                        times[1].push(one);
                        times[2].push(each);
                        for (a, b) in hooked.iter().flatten().zip(scored.iter().flatten()) {
                            all += 1;
                            same += (a.to_bits() == b.to_bits()) as usize;
                            largest = largest.max((a - b).abs());
                        }
                    }
                    let [hook, one, each] = times.map(median);
                    println!(
                        "| {length} | {} | {count} | {tokens} | {hook:.1} | {one:.1} | {each:.1} | {:.1} × | \
                         {same} of {all} | {largest:.4} |",
                        if cached { "yes" } else { "no" },
                        hook / one,
                    );
                }
            }
        }
    }
    drop(handle);
    Ok(())
}
