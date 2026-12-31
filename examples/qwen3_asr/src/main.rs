//! Speech to text with mlx-rt-models' Qwen3-ASR, and its check against mlx-audio.
//!
//! ```text
//! qwen3_asr --model <model directory> [--context <text>] [--language <name or code>]
//!           [--max-tokens <n>] <file.wav>...
//! qwen3_asr --model <model directory> --check <reference directory> [--repeat <n>]
//! ```
//!
//! The model directory is a local copy of a Qwen3-ASR checkpoint
//! (`mlx-community/Qwen3-ASR-1.7B-8bit`). The files are WAV, 16 kHz, one channel, 16-bit: this
//! program reads nothing else and does not resample.
//!
//! One sound is one request: its features are made on this thread, the audio tower runs on the
//! worker, and the decoder in the library's batcher with the tower's rows as the request's media,
//! greedy. A sound longer than 20 minutes is cut where it is quiet
//! (`mlx_rt_models::qwen3_asr::features::cut`), the pieces run one after the other and their
//! texts are joined, as the reference does.
//!
//! `--check` runs every case of the directory `crates/mlx-rt-models/tools/qwen3_asr/reference.py`
//! wrote: the prompt's ids must be the reference's, and so must the ids generated and the text.
//! It prints, beside the reference's own times, how long the features, the tower and the decoder
//! took (the best of `--repeat` runs, 4 unless given, each run a sound the batcher's cache of
//! prompts has not seen), the time to the first token, and the peak memory.
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use mlx_rt::serve::{BatchHandle, Batcher, BatcherOptions, Media, Request};
use mlx_rt::{memory, Owned, Priority, Step, Worker};
use mlx_rt_chat::qwen3_asr::{join_pieces, language_name, prompt, split_answer, Options};
use mlx_rt_chat::Text;
use mlx_rt_models::qwen3_asr::{self, features, AudioConfig, Config, Encoder, Extractor};
use serde_json::Value;

type Failure = Box<dyn std::error::Error + Send + Sync>;

const RATE: usize = 16_000;
/// The longest sound of one request, and how far from that the quiet place to cut is looked for:
/// the reference's 1,200 seconds and 5 seconds.
const LONGEST: usize = 1200 * RATE;
const SEARCH: usize = 5 * RATE;

/// The samples of a WAV file of 16 kHz, one channel, 16 bits.
fn read_wav(path: &Path) -> Result<Vec<i16>, Failure> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let wrong = |what: &str| -> Failure { format!("{}: {what}", path.display()).into() };
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(wrong("not a WAV file"));
    }
    let (mut at, mut format) = (12, None);
    while at + 8 <= bytes.len() {
        let size = u32::from_le_bytes([bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]]) as usize;
        let body = &bytes[at + 8..(at + 8 + size).min(bytes.len())];
        match &bytes[at..at + 4] {
            b"fmt " if body.len() >= 16 => {
                let field = |i: usize| u16::from_le_bytes([body[i], body[i + 1]]);
                let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                format = Some((field(0), field(2), rate, field(14)));
            }
            b"data" => {
                return match format {
                    Some((1, 1, 16_000, 16)) => {
                        Ok(body.chunks_exact(2).map(|pair| i16::from_le_bytes([pair[0], pair[1]])).collect())
                    }
                    Some((_, channels, rate, bits)) => Err(wrong(&format!(
                        "{channels} channel(s) of {bits} bits at {rate} Hz: this program reads one channel of 16-bit samples at 16,000 Hz"
                    ))),
                    None => Err(wrong("the samples come before their format")),
                };
            }
            _ => {}
        }
        // a chunk of odd size is followed by a byte of padding
        at += 8 + size + (size & 1);
    }
    Err(wrong("no samples"))
}

/// A hash of the samples for the batcher's cache of prompts (FNV-1a, twice). `salt` makes the
/// same sound another one to the cache: the check measures each run as the first of its sound.
fn hash(samples: &[i16], salt: u64) -> [u8; 16] {
    let (mut a, mut b) = (0xcbf2_9ce4_8422_2325u64 ^ salt, 0x8422_2325_cbf2_9ce4u64 ^ samples.len() as u64);
    for &sample in samples {
        for byte in sample.to_le_bytes() {
            a = (a ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
            b = (b.rotate_left(5) ^ byte as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&a.to_le_bytes());
    out[8..].copy_from_slice(&b.to_le_bytes());
    out
}

/// The checkpoint on a worker: the decoder in a batcher, the tower beside it.
struct Engine {
    batcher: BatchHandle,
    encoder: Owned<Encoder>,
    extractor: Extractor,
    config: Config,
    audio: AudioConfig,
    text: Text,
    /// The last field: the batcher ends before the worker waits for its thread
    worker: Worker,
}

/// One request's result and how long its parts took, in seconds.
#[derive(Clone, Default)]
struct Outcome {
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    text: String,
    features: f64,
    tower: f64,
    first_token: f64,
    decoder: f64,
}

impl Engine {
    fn open(dir: &Path) -> Result<Engine, Failure> {
        let worker = Worker::spawn("speech")?;
        let text = Text::from_dir(dir)?;
        let path = dir.to_path_buf();
        let (decoder, encoder, extractor, config, audio) = worker
            .spawn_task(Priority::Normal, move |cx| {
                let speech = qwen3_asr::open(&path)?;
                let extractor = speech.extractor()?;
                let (config, audio) = (speech.decoder.model.config.clone(), speech.encoder.config.clone());
                Ok(Step::Done((cx.own(speech.decoder), cx.own(speech.encoder), extractor, config, audio)))
            })
            .wait()?;
        let batcher = Batcher::spawn(&worker, decoder, BatcherOptions::default())?;
        Ok(Engine { batcher, encoder, extractor, config, audio, text, worker })
    }

    /// One sound as one request.
    fn request(&self, samples: &[i16], options: &Options<'_>, max_tokens: u32, salt: u64) -> Result<Outcome, Failure> {
        let start = Instant::now();
        let features = self.extractor.log_mel_pcm16(samples)?;
        let made = start.elapsed().as_secs_f64();
        let placeholders = self.audio.placeholders(features.frames);
        let encoder = self.encoder.clone();
        let start = Instant::now();
        let embeddings = self
            .worker
            .spawn_task(Priority::Normal, move |cx| {
                let rows = cx.with(&encoder, |encoder| {
                    let rows = encoder.encode(&features)?;
                    rows.eval()?;
                    Ok(rows)
                })?;
                Ok(Step::Done(cx.own(rows)))
            })
            .wait()?;
        let tower = start.elapsed().as_secs_f64();

        let prompt = prompt(&self.text, placeholders, options)?;
        let mut request = Request::new(prompt.tokens.clone(), max_tokens);
        request.stop = self.text.stop_ids.iter().map(|&id| vec![id]).collect();
        request.media = vec![Media {
            hash: hash(samples, salt),
            start: prompt.audio_start as u32,
            len: prompt.placeholders as u32,
            embeddings,
            bidirectional: false,
            places: None,
        }];
        let start = Instant::now();
        let (mut tokens, mut first_token) = (Vec::new(), None);
        for token in self.batcher.submit(request)? {
            first_token.get_or_insert_with(|| start.elapsed().as_secs_f64());
            tokens.push(token?);
        }
        let decoder = start.elapsed().as_secs_f64();
        if tokens.last().is_some_and(|last| self.text.stop_ids.contains(last)) {
            tokens.pop();
        }
        let text = self.text.decode(&tokens)?;
        let first_token = first_token.unwrap_or(decoder);
        Ok(Outcome { prompt: prompt.tokens, tokens, text, features: made, tower, first_token, decoder })
    }

    /// A sound of any length: its language, if the model named one or it was given, and its text.
    fn transcribe(
        &self,
        samples: &[i16],
        options: &Options<'_>,
        max_tokens: u32,
    ) -> Result<(Option<String>, String, Vec<Outcome>), Failure> {
        let floats: Vec<f32> = samples.iter().map(|&sample| sample as f32 / 32768.0).collect();
        let mut outcomes = Vec::new();
        let mut pieces: Vec<(Option<String>, String)> = Vec::new();
        for range in features::cut(&floats, RATE, LONGEST, SEARCH) {
            // a piece shorter than a second is run as a second, the rest silence
            let mut piece = samples[range].to_vec();
            piece.resize(piece.len().max(RATE), 0);
            let outcome = self.request(&piece, options, max_tokens, 0)?;
            let (language, text) = match options.language {
                Some(given) => (Some(given.to_string()), outcome.text.clone()),
                None => {
                    let (language, text) = split_answer(&outcome.text);
                    (language.map(str::to_string), text.to_string())
                }
            };
            pieces.push((language, text));
            outcomes.push(outcome);
        }
        let language = pieces.iter().find_map(|(language, _)| language.clone());
        let text = join_pieces(pieces.iter().map(|(language, text)| (language.as_deref(), text.as_str())));
        Ok((language, text, outcomes))
    }
}

fn ids(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .map(|ids| ids.iter().filter_map(|id| id.as_u64()).map(|id| id as u32).collect())
        .unwrap_or_default()
}

/// Every case of a reference directory; whether all of them gave the reference's tokens.
fn check(engine: &Engine, dir: &Path, repeat: usize) -> Result<bool, Failure> {
    let reference: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json"))?)?;
    let max_tokens = reference["max_tokens"].as_u64().unwrap_or(512) as u32;
    println!(
        "reference: mlx-audio {}, mlx {}, transformers {}, {}",
        reference["mlx_audio"].as_str().unwrap_or("?"),
        reference["mlx"].as_str().unwrap_or("?"),
        reference["transformers"].as_str().unwrap_or("?"),
        reference["model"].as_str().unwrap_or("?"),
    );
    let weights = memory::active()?;
    println!(
        "weights held: {:.2} GiB (reference {:.2} GiB)",
        weights as f64 / 2f64.powi(30),
        reference["weights_bytes"].as_f64().unwrap_or(0.0) / 2f64.powi(30)
    );
    let mut all = true;
    for (number, case) in reference["cases"].as_array().ok_or("reference.json has no cases")?.iter().enumerate() {
        let name = case["name"].as_str().unwrap_or("?");
        let samples = read_wav(&dir.join(format!("{}.wav", case["sound"].as_str().unwrap_or("?"))))?;
        let seconds = samples.len() as f64 / RATE as f64;
        let language = case["language"].as_str();
        let options = Options { context: case["context"].as_str().unwrap_or(""), language };

        memory::clear_cache()?;
        memory::reset_peak()?;
        let mut best: Option<Outcome> = None;
        for run in 0..repeat.max(1) {
            // every run reads the sound's rows again: no run finds in the cache the one before,
            // or another case's of the same sound
            let salt = (1 + number as u64) << 32 | run as u64;
            let outcome = engine.request(&samples, &options, max_tokens, salt)?;
            best = Some(match best {
                Some(mut best) => {
                    best.features = best.features.min(outcome.features);
                    best.tower = best.tower.min(outcome.tower);
                    best.first_token = best.first_token.min(outcome.first_token);
                    best.decoder = best.decoder.min(outcome.decoder);
                    best
                }
                None => outcome,
            });
        }
        let outcome = best.expect("at least one run");
        let (peak, held) = (memory::peak()?, memory::active()?);

        let same_prompt = outcome.prompt == ids(&case["prompt"]);
        let expected = ids(&case["tokens"]);
        let same_tokens = outcome.tokens == expected;
        let same_text = Some(outcome.text.as_str()) == case["text"].as_str();
        // and what the reference's `generate` gives: the language and the text apart
        let (said, text) = match language {
            Some(given) => (Some(given), outcome.text.as_str()),
            None => split_answer(&outcome.text),
        };
        let whole = &case["generate"];
        let same_whole = whole["text"].as_str() == Some(text.trim()) && whole["language"][0].as_str() == said;
        let ok = same_prompt && same_tokens && same_text && same_whole;
        all &= ok;

        let theirs = &case["seconds"];
        let their = |key: &str| theirs[key].as_f64().unwrap_or(f64::NAN);
        let total = outcome.features + outcome.tower + outcome.decoder;
        println!(
            "\n{name}: {seconds:.2} s of sound, {} prompt tokens, {} generated",
            outcome.prompt.len(),
            outcome.tokens.len()
        );
        println!(
            "  prompt {}, tokens {}, text {}, language and text {}",
            if same_prompt { "same" } else { "DIFFERENT" },
            if same_tokens { "same" } else { "DIFFERENT" },
            if same_text { "same" } else { "DIFFERENT" },
            if same_whole { "same" } else { "DIFFERENT" },
        );
        if !same_tokens {
            let agree = outcome.tokens.iter().zip(&expected).take_while(|(a, b)| a == b).count();
            println!("  the first {agree} tokens agree; here {:?}", outcome.text);
            println!("  reference {:?}", case["text"].as_str().unwrap_or(""));
        }
        println!(
            "  features {:.1} ms ({:.1}), tower {:.1} ms ({:.1}), first token {:.1} ms, decoder {:.3} s; reference: first token {:.1} ms and all {:.3} s, both with its features and tower",
            outcome.features * 1e3,
            their("features") * 1e3,
            outcome.tower * 1e3,
            their("tower") * 1e3,
            outcome.first_token * 1e3,
            outcome.decoder,
            their("first_token") * 1e3,
            their("all"),
        );
        println!(
            "  {:.1} times real time (tower alone {:.0}, decoder alone {:.1}); reference {:.1}; first token after {:.1} ms from the samples (reference {:.1}); peak {:.2} GiB (reference {:.2}), {:.2} GiB held after",
            seconds / total,
            seconds / outcome.tower,
            seconds / outcome.decoder,
            seconds / their("all"),
            (outcome.features + outcome.tower + outcome.first_token) * 1e3,
            their("first_token") * 1e3,
            peak as f64 / 2f64.powi(30),
            case["peak_bytes"].as_f64().unwrap_or(0.0) / 2f64.powi(30),
            held as f64 / 2f64.powi(30),
        );
    }
    Ok(all)
}

struct Arguments {
    model: PathBuf,
    check: Option<PathBuf>,
    context: String,
    language: Option<String>,
    max_tokens: u32,
    repeat: usize,
    files: Vec<PathBuf>,
}

fn arguments() -> Result<Arguments, Failure> {
    let mut out = Arguments {
        model: PathBuf::new(),
        check: None,
        context: String::new(),
        language: None,
        max_tokens: 512,
        repeat: 4,
        files: Vec::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--model" => out.model = value()?.into(),
            "--check" => out.check = Some(value()?.into()),
            "--context" => out.context = value()?,
            "--language" => out.language = Some(value()?),
            "--max-tokens" => out.max_tokens = value()?.parse()?,
            "--repeat" => out.repeat = value()?.parse()?,
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}; see --help").into()),
            file => out.files.push(file.into()),
        }
    }
    if out.model.as_os_str().is_empty() || (out.check.is_none() && out.files.is_empty()) {
        return Err("usage: qwen3_asr --model <model directory> [--context <text>] [--language <name or code>] [--max-tokens <n>] <file.wav>...\n       qwen3_asr --model <model directory> --check <reference directory> [--repeat <n>]".into());
    }
    Ok(out)
}

fn run() -> Result<bool, Failure> {
    let arguments = arguments()?;
    let start = Instant::now();
    let engine = Engine::open(&arguments.model)?;
    eprintln!("loaded in {:.2} s", start.elapsed().as_secs_f64());
    if let Some(dir) = &arguments.check {
        return check(&engine, dir, arguments.repeat);
    }
    let language = arguments.language.as_deref().and_then(|language| language_name(language, &engine.config.languages));
    let options = Options { context: &arguments.context, language: language.as_deref() };
    for file in &arguments.files {
        let samples = read_wav(file)?;
        let seconds = samples.len() as f64 / RATE as f64;
        let start = Instant::now();
        let (language, text, outcomes) = engine.transcribe(&samples, &options, arguments.max_tokens)?;
        let took = start.elapsed().as_secs_f64();
        let tower: f64 = outcomes.iter().map(|outcome| outcome.tower).sum();
        let decoder: f64 = outcomes.iter().map(|outcome| outcome.decoder).sum();
        eprintln!(
            "{}: {seconds:.2} s of sound in {took:.2} s ({:.1} times real time; tower {tower:.3} s, decoder {decoder:.3} s), language {}",
            file.display(),
            seconds / took,
            language.as_deref().unwrap_or("not named"),
        );
        println!("{text}");
    }
    Ok(true)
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
        Ok(false) => {
            eprintln!("\nnot every case gave the reference's result");
            ExitCode::FAILURE
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
