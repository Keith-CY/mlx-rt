//! Checks mlx-rt-models' Gemma 4 against the Python reference.
//!
//! ```text
//! gemma4 --model <model directory> --check crates/mlx-rt-models/reference/gemma4-26b-a4b-it-4bit.json
//! ```
//!
//! The model directory is a local copy of the checkpoint the reference file names
//! (`mlx-community/gemma-4-26b-a4b-it-4bit`). Every prompt of the file goes through the library's
//! batcher alone, greedy, as `examples/serve` runs it: the scores after the prompt are compared
//! with the reference's 20 highest, and the continuation token by token. Where the two
//! continuations part, the token each picked must have had scores at most one bfloat16 step apart
//! in the reference (milestone 4's rule for ties); after that the two texts go their own ways and
//! are not compared.
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mlx_rt::serve::{Batcher, BatcherOptions, HookRow, LogitsHook, Request};
use mlx_rt::{weights_fingerprint, Array, Dtype, Result as MlxResult, Worker};
use mlx_rt_models::gemma4::model::Model;
use mlx_rt_models::gemma4::served::Served;
use serde_json::Value;

type Failure = Box<dyn std::error::Error + Send + Sync>;

/// How far a score may be from the one Python computed for the same token.
///
/// The model runs in bfloat16, where the capped scores of the likely tokens (below 30) are at
/// most 1/8 apart. The two read the cache differently (the batcher's paged attention against a
/// contiguous cache) and round some sums differently; two steps are allowed. The reference also
/// records how far its own scores move when mlx-lm reads the same prompt in other shapes
/// (`spread`), printed beside for comparison; on this model it is more than a step.
const LOGIT_TOLERANCE: f32 = 0.25;

/// The scores of every row, by request and by the number of tokens generated before it.
type Scores = Arc<Mutex<HashMap<(u64, usize), Vec<f32>>>>;

struct Record(Scores);

impl LogitsHook for Record {
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> MlxResult<Array> {
        let all = logits.astype(Dtype::Float32)?.to_vec_f32()?;
        let width = all.len() / rows.len();
        let mut seen = self.0.lock().unwrap_or_else(|e| e.into_inner());
        for (i, row) in rows.iter().enumerate() {
            seen.insert((row.request, row.generated), all[i * width..(i + 1) * width].to_vec());
        }
        Ok(logits)
    }
}

/// The distance between neighbouring bfloat16 numbers around `x`: 8 bits of precision.
fn bfloat16_step(x: f32) -> f32 {
    let exponent = x.abs().max(f32::MIN_POSITIVE).log2().floor();
    (exponent - 7.0).exp2()
}

/// Where the continuations part, whether the reference's scores of the two tokens are at most one
/// bfloat16 step apart, with a line saying so.
fn tie(
    at: usize,
    ours: Option<u32>,
    theirs: Option<u32>,
    reference: &Value,
    scores: Option<&Vec<f32>>,
) -> (bool, String) {
    let (Some(ours), Some(theirs)) = (ours, theirs) else {
        return (false, format!("token {at}: one of the two ended"));
    };
    let top = &reference["continuation_top"][at];
    let score = |id: u32| -> Option<f32> {
        let at = ids(&top["ids"]).iter().position(|&i| i == id)?;
        top["logits"][at].as_f64().map(|v| v as f32)
    };
    let (Some(a), Some(b)) = (score(theirs), score(ours)) else {
        return (false, format!("token {at}: ours ({ours}) is not among the reference's 5 highest"));
    };
    let step = bfloat16_step(a.abs().max(b.abs()));
    let ours_scores =
        scores.map(|s| format!("; ours {:.4} and {:.4}", s[theirs as usize], s[ours as usize])).unwrap_or_default();
    let tied = (a - b).abs() <= step;
    (tied, format!("token {at}: the reference's scores for its {theirs} and our {ours} are {a:.4} and {b:.4} (a step is {step}){ours_scores}"))
}

fn ids(value: &Value) -> Vec<u32> {
    value.as_array().map(|a| a.iter().filter_map(Value::as_u64).map(|v| v as u32).collect()).unwrap_or_default()
}

fn run() -> Result<bool, Failure> {
    let (mut model_dir, mut check) = (None, None);
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => model_dir = Some(PathBuf::from(value()?)),
            "--check" => check = Some(PathBuf::from(value()?)),
            other => return Err(format!("unknown argument {other}; see --help").into()),
        }
    }
    let (Some(model_dir), Some(check)) = (model_dir, check) else {
        return Err("--model <directory> and --check <reference file> are needed".into());
    };
    let reference: Value = serde_json::from_str(&std::fs::read_to_string(&check)?)?;

    let worker = Worker::spawn("gemma4")?;
    let started = Instant::now();
    let model = worker.own(move || Served::new(Model::from_dir(&model_dir)?, weights_fingerprint(&model_dir)?))?;
    println!("loaded in {:.1} s", started.elapsed().as_secs_f64());
    let scores: Scores = Arc::new(Mutex::new(HashMap::new()));
    let options = BatcherOptions { hook: Some(Box::new(Record(scores.clone()))), ..Default::default() };
    let batcher = Batcher::spawn(&worker, model, options)?;

    let stop = ids(&reference["stop_ids"]);
    let max_tokens = reference["max_tokens"].as_u64().unwrap_or(32) as u32;
    let mut passed = true;
    for prompt in reference["prompts"].as_array().ok_or("the reference has no prompts")? {
        let name = prompt["name"].as_str().unwrap_or("?");
        let tokens = ids(&prompt["prompt_ids"]);
        let mut request = Request::new(tokens.clone(), max_tokens);
        request.stop = stop.iter().map(|&id| vec![id]).collect();
        let started = Instant::now();
        let generation = batcher.submit(request)?;
        let request_id = generation.id();
        let out: Vec<u32> = generation.collect::<MlxResult<_>>()?;
        let seconds = started.elapsed().as_secs_f64();
        let mut recorded = std::mem::take(&mut *scores.lock().unwrap_or_else(|e| e.into_inner()));
        let first = recorded.remove(&(request_id, 0)).ok_or("no scores recorded")?;

        let top_ids = ids(&prompt["top_ids"]);
        let top_logits: Vec<f32> = prompt["top_logits"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).map(|v| v as f32).collect())
            .unwrap_or_default();
        let mut worst = 0f32;
        for (&id, &expected) in top_ids.iter().zip(&top_logits) {
            worst = worst.max((first[id as usize] - expected).abs());
        }
        let spread = prompt["spread"].as_f64().unwrap_or(0.0) as f32;
        let argmax = first.iter().enumerate().fold(0, |best, (i, &s)| if s > first[best] { i } else { best }) as u64;
        let continuation = ids(&prompt["continuation"]);
        let agree = out.iter().zip(&continuation).take_while(|(a, b)| a == b).count();
        let same = out == continuation;
        let (tied, why) = match same {
            true => (false, String::new()),
            false => tie(
                agree,
                out.get(agree).copied(),
                continuation.get(agree).copied(),
                prompt,
                recorded.get(&(request_id, agree)),
            ),
        };
        let ok = argmax == prompt["argmax"].as_u64().unwrap_or(u64::MAX) && worst <= LOGIT_TOLERANCE && (same || tied);
        passed &= ok;
        println!(
            "{name}: {} prompt tokens; first token {argmax} (reference {}); 20 highest scores within {worst:.4} \
             (the reference's own spread {spread:.4}); \
             {agree} of {} tokens agree{}; {:.2} s; {}",
            tokens.len(),
            prompt["argmax"],
            continuation.len(),
            if tied { ", then a tie" } else { "" },
            seconds,
            if ok { "ok" } else { "DIFFERENT" }
        );
        if !same {
            println!("  {why}\n  ours:      {out:?}\n  reference: {continuation:?}");
        }
    }
    drop(batcher);
    drop(worker);
    Ok(passed)
}

/// What `--help` prints: the comment at the top of this file (`examples/help-build.rs`)
const HELP: &str = include_str!(concat!(env!("OUT_DIR"), "/help/main.txt"));

fn main() -> ExitCode {
    if std::env::args().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    }
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("gemma4: {error}");
            ExitCode::FAILURE
        }
    }
}
