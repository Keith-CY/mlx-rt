//! Generates text with Qwen3.5, or checks this implementation against the Python reference.
//!
//! ```text
//! MLX_RT_QWEN35_DIR=<model directory> qwen35 --prompt "Why is the sky blue?" --max-tokens 48
//! MLX_RT_QWEN35_DIR=<model directory> qwen35 --check crates/mlx-rt-models/reference/qwen35-9b-4bit.json
//! MLX_RT_QWEN35_DIR=<Ternary-Bonsai-2-4B-mlx-2bit> qwen35 --check crates/mlx-rt-models/reference/ternary-bonsai-2-4b.json
//! MLX_RT_QWEN35_DIR=<model directory> qwen35 --trace <file from crates/mlx-rt-models/tools/qwen35/reference.py --trace>
//! ```
//!
//! The model directory is a local copy of `mlx-community/Qwen3.5-9B-4bit`. Decoding is greedy:
//! the token with the highest score, every time.
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use mlx_rt::Priority;
use qwen35::chat::{chat_prompt, Vocabulary};
use qwen35::engine::Engine;
use serde_json::Value;

type Failure = Box<dyn std::error::Error + Send + Sync>;

const MODEL_DIR: &str = "MLX_RT_QWEN35_DIR";

/// How far a score may be from the one Python computed for the same token.
///
/// The model runs in bfloat16, where the scores of the likely tokens, between 8 and 32 in size,
/// are 1/16 or 1/8 apart. The recurrence of the gated delta layers is computed here by MLX's own
/// kernel and in mlx-lm by one it brings along; the two agree up to float32 rounding, and where a
/// rounding falls the other way a score ends up one of those steps off. Two steps are allowed.
const LOGIT_TOLERANCE: f32 = 0.25;

struct Arguments {
    prompt: String,
    max_tokens: usize,
    check: Option<PathBuf>,
    trace: Option<PathBuf>,
}

fn arguments() -> Result<Arguments, Failure> {
    let mut parsed =
        Arguments { prompt: String::from("Why is the sky blue?"), max_tokens: 48, check: None, trace: None };
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--prompt" => parsed.prompt = value()?,
            "--max-tokens" => parsed.max_tokens = value()?.parse()?,
            "--check" => parsed.check = Some(PathBuf::from(value()?)),
            "--trace" => parsed.trace = Some(PathBuf::from(value()?)),
            other => return Err(format!("unknown argument {other}; see --help").into()),
        }
    }
    Ok(parsed)
}

/// Greedy decoding from an already tokenized prompt.
struct Generated {
    /// The scores after the last prompt token
    first_logits: Vec<f32>,
    /// The tokens picked, the stop token included if one came
    tokens: Vec<i32>,
    prefill_seconds: f64,
    decode_seconds: f64,
}

/// The prompt is read as a task of `priority`; see [`Engine::prefill`].
fn generate(
    engine: &Engine,
    prompt: &[i32],
    stop: &[i32],
    max_tokens: usize,
    priority: Priority,
) -> Result<Generated, Failure> {
    let session = engine.session()?;
    let start = Instant::now();
    let first = engine.prefill(&session, prompt.to_vec(), true, priority)?;
    let prefill_seconds = start.elapsed().as_secs_f64();

    let mut tokens = vec![first.token];
    let start = Instant::now();
    // then one token at a time, each the input of the next step
    while tokens.len() < max_tokens && !stop.contains(&tokens[tokens.len() - 1]) {
        tokens.push(engine.next(&session)?);
    }
    let decode_seconds = start.elapsed().as_secs_f64();
    Ok(Generated { first_logits: first.logits.unwrap_or_default(), tokens, prefill_seconds, decode_seconds })
}

fn run(engine: &Engine, vocabulary: &Vocabulary, arguments: &Arguments) -> Result<(), Failure> {
    let prompt = vocabulary.encode(&chat_prompt(&arguments.prompt))?;
    let stop = vocabulary.stop_ids()?;
    // someone is waiting for it: nothing is more urgent, and the yield points evaluate nothing
    let out = generate(engine, &prompt, &stop, arguments.max_tokens, Priority::Interactive)?;
    let text: Vec<i32> = out.tokens.iter().copied().filter(|token| !stop.contains(token)).collect();
    println!("{}", vocabulary.decode(&text)?);
    println!();
    println!(
        "prefill: {} tokens in {:.2} s, {:.1} tokens/s",
        prompt.len(),
        out.prefill_seconds,
        prompt.len() as f64 / out.prefill_seconds
    );
    // the first token came out of the prefill pass
    let steps = out.tokens.len() - 1;
    if steps > 0 {
        println!(
            "decode: {} tokens in {:.2} s, {:.1} tokens/s",
            steps,
            out.decode_seconds,
            steps as f64 / out.decode_seconds
        );
    }
    println!("peak memory: {:.2} GB", mlx_rt::memory::peak()? as f64 / 1e9);
    Ok(())
}

fn ids(value: &Value, what: &str) -> Result<Vec<i32>, Failure> {
    let list = value.as_array().ok_or(format!("the reference has no list {what}"))?;
    list.iter()
        .map(|v| v.as_i64().map(|id| id as i32).ok_or(format!("{what} holds something else than ids").into()))
        .collect()
}

/// Runs every prompt of the reference file and compares with what Python computed. Returns
/// whether all of them passed: the prompt's token ids and the first token must be equal and the
/// scores of the reference's top tokens within [`LOGIT_TOLERANCE`]. How much of the continuation
/// agrees is reported and does not decide.
///
/// Each prompt is read at [`Priority::Normal`], where every yield point of the prefill evaluates
/// what the pass has built so far, and once more at [`Priority::Interactive`], where they evaluate
/// nothing; the scores of the two must be the same bits.
fn check(engine: &Engine, vocabulary: &Vocabulary, path: &Path) -> Result<bool, Failure> {
    let reference: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let max_tokens = reference["max_tokens"].as_u64().ok_or("the reference has no max_tokens")? as usize;
    let stop = vocabulary.stop_ids()?;
    let mut passed = true;
    println!(
        "| prompt | prompt ids | first token | worst top-{} logit difference | continuation | first divergence | yield points |",
        reference["top"].as_u64().unwrap_or(0)
    );
    println!("|---|---|---|---|---|---|---|");
    for case in reference["prompts"].as_array().ok_or("the reference has no prompts")? {
        let name = case["name"].as_str().unwrap_or("?");
        let user = case["user"].as_str().ok_or("a prompt of the reference has no user text")?;
        let expected_prompt = ids(&case["prompt_ids"], "prompt_ids")?;
        let text = chat_prompt(user);
        let prompt = vocabulary.encode(&text)?;
        let same_prompt = prompt == expected_prompt && Some(text.as_str()) == case["text"].as_str();

        // run on the reference's ids, so one difference in the tokenizer is not counted twice
        let out = generate(engine, &expected_prompt, &stop, max_tokens, Priority::Normal)?;
        let same_first = Some(out.tokens[0] as i64) == case["argmax"].as_i64();
        // the prompt read again with one evaluation per chunk
        let once = engine.prefill(&engine.session()?, expected_prompt.clone(), true, Priority::Interactive)?;
        let bits = |scores: &[f32]| scores.iter().map(|score| score.to_bits()).collect::<Vec<u32>>();
        let same_bits = once.logits.as_deref().is_some_and(|scores| bits(scores) == bits(&out.first_logits[..]));

        let top_ids = ids(&case["top_ids"], "top_ids")?;
        let top_logits = case["top_logits"].as_array().ok_or("the reference has no top_logits")?;
        let mut worst = 0f32;
        for (id, logit) in top_ids.iter().zip(top_logits) {
            let expected = logit.as_f64().ok_or("top_logits holds something else than numbers")? as f32;
            let difference = (out.first_logits[*id as usize] - expected).abs();
            // a NaN counts as the worst, and stays
            if difference.is_nan() || difference > worst {
                worst = difference;
            }
        }

        let expected = ids(&case["continuation"], "continuation")?;
        let agreeing = out.tokens.iter().zip(&expected).take_while(|(got, want)| got == want).count();
        let matching = out.tokens.iter().zip(&expected).filter(|(got, want)| got == want).count();
        let divergence = match agreeing == expected.len() && out.tokens.len() == expected.len() {
            true => String::from("none"),
            false => format!("at token {agreeing}"),
        };
        println!(
            "| {name} | {} ({} tokens) | {} | {worst:.4} | {matching} of {} | {divergence} | {} |",
            if same_prompt { "equal" } else { "DIFFERENT" },
            expected_prompt.len(),
            if same_first { "equal" } else { "DIFFERENT" },
            expected.len(),
            if same_bits { "same bits" } else { "DIFFERENT" },
        );
        if divergence != "none" {
            println!();
            println!("  {name}, Python: {:?}", vocabulary.decode(&expected)?);
            println!("  {name}, here:   {:?}", vocabulary.decode(&out.tokens)?);
            println!();
        }
        passed &= same_prompt && same_first && worst <= LOGIT_TOLERANCE && same_bits;
    }
    println!();
    println!("the scores may differ by up to {LOGIT_TOLERANCE}");
    Ok(passed)
}

/// Prints, for one prompt recorded from Python, how far the residual stream is from the recording
/// after every layer, and how far every layer alone is on the recorded input to it.
fn trace(engine: &Engine, path: &Path) -> Result<(), Failure> {
    let path = path.to_path_buf();
    let stages = engine.with_model(move |model| {
        let (reference, _) = mlx_rt::load_safetensors(&path)?;
        qwen35::trace::compare(model, &reference)
    })?;
    println!("| stage | largest value | difference, run from the tokens | difference, layer alone | elements differing, layer alone |");
    println!("|---|---|---|---|---|");
    for stage in stages {
        let (alone, share) = match stage.alone {
            Some((worst, share)) => (format!("{worst:.4}"), format!("{:.2}%", share * 100.0)),
            None => (String::new(), String::new()),
        };
        println!("| {} | {:.2} | {:.4} | {alone} | {share} |", stage.name, stage.largest, stage.chained);
    }
    Ok(())
}

/// What `--help` prints: the comment at the top of this file (`examples/help-build.rs`)
const HELP: &str = include_str!(concat!(env!("OUT_DIR"), "/help/main.txt"));

fn main() -> ExitCode {
    if std::env::args().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    }
    let outcome = (|| -> Result<bool, Failure> {
        let arguments = arguments()?;
        let dir = std::env::var_os(MODEL_DIR)
            .ok_or(format!("set {MODEL_DIR} to a model directory, a local copy of mlx-community/Qwen3.5-9B-4bit"))?;
        let dir = PathBuf::from(dir);
        let vocabulary = Vocabulary::from_dir(&dir)?;
        let start = Instant::now();
        let engine = Engine::load(&dir)?;
        eprintln!("loaded the model in {:.1} s", start.elapsed().as_secs_f64());
        match (&arguments.check, &arguments.trace) {
            (Some(reference), _) => check(&engine, &vocabulary, reference),
            (None, Some(recording)) => trace(&engine, recording).map(|_| true),
            (None, None) => run(&engine, &vocabulary, &arguments).map(|_| true),
        }
    })();
    match outcome {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("qwen35: {error}");
            ExitCode::FAILURE
        }
    }
}
