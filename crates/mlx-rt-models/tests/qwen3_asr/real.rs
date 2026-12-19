//! Qwen3-ASR on a real checkpoint (`mlx-community/Qwen3-ASR-1.7B-8bit`) against mlx-audio's
//! results. Ignored unless asked for:
//!
//! - `MLX_RT_QWEN3_ASR_MODEL`: the checkpoint's directory.
//! - `MLX_RT_QWEN3_ASR_REFERENCE`: the directory `tools/qwen3_asr/reference.py` wrote, with its
//!   sounds, their features and the tower's rows for them, the decoder's scores for two prompts,
//!   and for each case the prompt's ids and the ids mlx-audio generated at temperature 0.
//!
//! ```text
//! cargo test --release -p mlx-rt-models --test qwen3_asr_real -- --ignored --nocapture --test-threads 1
//! ```
//!
//! `docs/qwen3-asr.md` has the numbers measured.
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mlx_rt::serve::{BatchHandle, Batcher, BatcherOptions, HookRow, LogitsHook, Media, Request};
use mlx_rt::{load_safetensors, Array, Dtype, Owned, Priority, Result, Step, Worker};
use mlx_rt_models::qwen3_asr::{self, AudioConfig, Config, Encoder, Extractor};
use serde_json::Value;

fn directory(variable: &str) -> PathBuf {
    PathBuf::from(std::env::var(variable).unwrap_or_else(|_| panic!("set {variable}")))
}

type Scores = Arc<Mutex<HashMap<(u64, usize), Vec<f32>>>>;

struct Record(Scores);

impl LogitsHook for Record {
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> Result<Array> {
        let all = logits.astype(Dtype::Float32)?.to_vec_f32()?;
        let width = all.len() / rows.len();
        let mut seen = self.0.lock().unwrap();
        for (i, row) in rows.iter().enumerate() {
            seen.insert((row.request, row.generated), all[i * width..(i + 1) * width].to_vec());
        }
        Ok(logits)
    }
}

/// The reference's arrays, read on a worker of their own and kept there.
struct Recorded {
    arrays: Owned<HashMap<String, Array>>,
    worker: Worker,
}

impl Recorded {
    fn open() -> Recorded {
        let worker = Worker::spawn("recorded").unwrap();
        let path = directory("MLX_RT_QWEN3_ASR_REFERENCE").join("reference.safetensors");
        let arrays = worker.own(move || Ok(load_safetensors(&path)?.0)).unwrap();
        Recorded { arrays, worker }
    }

    fn floats(&self, name: &str) -> Vec<f32> {
        let name = name.to_string();
        self.worker.run_with(&self.arrays, move |arrays| arrays[&name].astype(Dtype::Float32)?.to_vec_f32()).unwrap()
    }

    fn ints(&self, name: &str) -> Vec<i32> {
        let name = name.to_string();
        self.worker.run_with(&self.arrays, move |arrays| arrays[&name].astype(Dtype::Int32)?.to_vec_i32()).unwrap()
    }

    fn samples(&self, sound: &str) -> Vec<i16> {
        self.ints(&format!("{sound}.samples")).into_iter().map(|sample| sample as i16).collect()
    }

    fn sounds(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .worker
            .run_with(&self.arrays, |arrays| {
                Ok(arrays.keys().filter_map(|name| name.strip_suffix(".samples")).map(str::to_string).collect())
            })
            .unwrap();
        names.sort();
        names
    }
}

/// The checkpoint on a worker: the decoder in a batcher, the tower beside it.
struct Loaded {
    batcher: BatchHandle,
    encoder: Owned<Encoder>,
    extractor: Extractor,
    config: Config,
    audio: AudioConfig,
    scores: Scores,
    /// The last field: the batcher ends before the worker waits for its thread
    worker: Worker,
}

impl Loaded {
    fn open() -> Loaded {
        let worker = Worker::spawn("speech").unwrap();
        let dir = directory("MLX_RT_QWEN3_ASR_MODEL");
        let (decoder, encoder, extractor, config, audio) = worker
            .spawn_task(Priority::Normal, move |cx| {
                let speech = qwen3_asr::open(&dir)?;
                let extractor = speech.extractor()?;
                let (config, audio) = (speech.decoder.model.config.clone(), speech.encoder.config.clone());
                Ok(Step::Done((cx.own(speech.decoder), cx.own(speech.encoder), extractor, config, audio)))
            })
            .wait()
            .unwrap();
        let scores: Scores = Arc::new(Mutex::new(HashMap::new()));
        let options = BatcherOptions { hook: Some(Box::new(Record(scores.clone()))), ..BatcherOptions::default() };
        let batcher = Batcher::spawn(&worker, decoder, options).unwrap();
        Loaded { batcher, encoder, extractor, config, audio, scores, worker }
    }

    /// The tower's rows for a sound, as float32, and their shape.
    fn rows(&self, samples: &[i16]) -> (Vec<i32>, Vec<f32>) {
        let features = self.extractor.log_mel_pcm16(samples).unwrap();
        self.worker
            .run_with(&self.encoder, move |encoder| {
                let rows = encoder.encode(&features)?;
                Ok((rows.shape(), rows.astype(Dtype::Float32)?.to_vec_f32()?))
            })
            .unwrap()
    }

    /// A prompt holding a sound's placeholders through the batcher, greedy: the request's
    /// number and its tokens up to the one that ends it.
    fn generate(&self, prompt: Vec<u32>, samples: &[i16], max_tokens: u32) -> (u64, Vec<u32>) {
        let features = self.extractor.log_mel_pcm16(samples).unwrap();
        let encoder = self.encoder.clone();
        let embeddings = self
            .worker
            .spawn_task(Priority::Normal, move |cx| {
                let rows = cx.with(&encoder, |encoder| encoder.encode(&features))?;
                Ok(Step::Done(cx.own(rows)))
            })
            .wait()
            .unwrap();
        let start = prompt.iter().position(|&t| t == self.config.audio_token).unwrap();
        let len = prompt.iter().filter(|&&t| t == self.config.audio_token).count();
        let mut request = Request::new(prompt, max_tokens);
        request.stop = vec![vec![151645], vec![151643]];
        let mut hash = [0u8; 16];
        hash[..8].copy_from_slice(&(samples.len() as u64).to_le_bytes());
        hash[8..].copy_from_slice(
            &samples.iter().fold(0u64, |h, &s| h.wrapping_mul(31).wrapping_add(s as u64)).to_le_bytes(),
        );
        request.media =
            vec![Media { hash, start: start as u32, len: len as u32, embeddings, bidirectional: false, places: None }];
        let generation = self.batcher.submit(request).unwrap();
        let id = generation.id();
        let mut tokens: Vec<u32> = generation.collect::<Result<_>>().unwrap();
        if matches!(tokens.last(), Some(151645 | 151643)) {
            tokens.pop();
        }
        (id, tokens)
    }
}

/// The largest difference of an element, and the mean one; the values must be numbers.
fn spread(a: &[f32], b: &[f32]) -> (f32, f64) {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().all(|x| x.is_finite()), "a value that is not a number");
    let worst = a.iter().zip(b).fold(0f32, |worst, (x, y)| worst.max((x - y).abs()));
    let mean = a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / a.len().max(1) as f64;
    (worst, mean)
}

fn reference() -> Value {
    let path = directory("MLX_RT_QWEN3_ASR_REFERENCE").join("reference.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn ids(value: &Value) -> Vec<u32> {
    value.as_array().unwrap().iter().map(|id| id.as_u64().unwrap() as u32).collect()
}

/// Every sound's features: computed in double precision as the reference computes them.
#[test]
#[ignore = "needs a real checkpoint and its reference: MLX_RT_QWEN3_ASR_MODEL, MLX_RT_QWEN3_ASR_REFERENCE"]
fn features_are_the_feature_extractors() {
    let recorded = Recorded::open();
    let dir = directory("MLX_RT_QWEN3_ASR_MODEL");
    let text = std::fs::read_to_string(dir.join("preprocessor_config.json")).unwrap();
    let extractor = Extractor::new(&qwen3_asr::FeatureOptions::from_json(&text).unwrap()).unwrap();
    for sound in recorded.sounds() {
        let samples = recorded.samples(&sound);
        let start = Instant::now();
        let features = extractor.log_mel_pcm16(&samples).unwrap();
        let took = start.elapsed().as_secs_f64();
        let expected = recorded.floats(&format!("{sound}.features"));
        let (worst, mean) = spread(&features.values, &expected);
        let same = features.values.iter().zip(&expected).filter(|(a, b)| a == b).count();
        let seconds = samples.len() as f64 / 16000.0;
        println!(
            "{sound}: {seconds:.2} s, {} frames, within {worst:.2e} (mean {mean:.2e}), {:.2}% of values the same; {:.1} ms, {:.0} times real time",
            features.frames,
            100.0 * same as f64 / expected.len() as f64,
            took * 1e3,
            seconds / took
        );
        assert!(worst <= 2e-6, "{sound}: features off by {worst}");
    }
}

/// The tower's rows for every sound: one chunk, several, more than a window of attention, and
/// lengths that leave part of a chunk. The tower computes in float32 on both sides.
#[test]
#[ignore = "needs a real checkpoint and its reference: MLX_RT_QWEN3_ASR_MODEL, MLX_RT_QWEN3_ASR_REFERENCE"]
fn the_towers_rows_match_mlx_audio() {
    let (recorded, loaded) = (Recorded::open(), Loaded::open());
    for sound in recorded.sounds() {
        let samples = recorded.samples(&sound);
        let expected = recorded.floats(&format!("{sound}.encoded"));
        let (shape, got) = loaded.rows(&samples);
        assert_eq!(shape, [loaded.audio.placeholders(samples.len() / 160) as i32, loaded.config.hidden_size]);
        let (worst, mean) = spread(&got, &expected);
        let size = (expected.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / expected.len() as f64).sqrt();
        println!("{sound}: {} rows, within {worst:.2e} (mean {mean:.2e}) of elements of {size:.3}", shape[0]);
        assert!(worst <= 2e-5 && mean <= 2e-7, "{sound}: rows off by {worst}, {mean} on average");
    }
}

/// The decoder's scores after two prompts and after each greedy token, through the batcher.
/// The decoder is bfloat16 with 8-bit weights on both sides, and its likely tokens score 35 to
/// 47, where neighbouring bfloat16 numbers are 0.25 apart; the batcher reads the cache through
/// its blocks and the reference a contiguous one. The reference's own scores move when it reads
/// the same prompt in two calls (printed beside); the bar is four steps at the worst of 151,936
/// scores and less than one on average.
#[test]
#[ignore = "needs a real checkpoint and its reference: MLX_RT_QWEN3_ASR_MODEL, MLX_RT_QWEN3_ASR_REFERENCE"]
fn the_decoders_scores_match_mlx_audio() {
    let (recorded, loaded) = (Recorded::open(), Loaded::open());
    for sound in ["en-short", "en-10s"] {
        let prompt: Vec<u32> = recorded.ints(&format!("{sound}.prompt")).into_iter().map(|t| t as u32).collect();
        let expected: Vec<u32> = recorded.ints(&format!("{sound}.tokens")).into_iter().map(|t| t as u32).collect();
        let (request, tokens) = loaded.generate(prompt, &recorded.samples(sound), expected.len() as u32);
        let (whole, split) =
            (recorded.floats(&format!("{sound}.logits.0")), recorded.floats(&format!("{sound}.logits.split")));
        let (own_worst, own_mean) = spread(&split, &whole);
        println!(
            "{sound}: the reference in two calls against itself in one: within {own_worst:.3} (mean {own_mean:.4})"
        );
        let scores = loaded.scores.lock().unwrap();
        let (mut worst_of_all, mut worst_mean) = (0f32, 0f64);
        for step in 0..tokens.len().min(expected.len()) {
            let reference = recorded.floats(&format!("{sound}.logits.{step}"));
            let (worst, mean) = spread(&scores[&(request, step)], &reference);
            let top = reference.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            println!("{sound} step {step}: within {worst:.3} (mean {mean:.4}), highest score {top:.2}");
            worst_of_all = worst_of_all.max(worst);
            worst_mean = worst_mean.max(mean);
        }
        assert_eq!(tokens, expected[..tokens.len()], "{sound}: the greedy tokens");
        assert!(tokens.len() >= expected.len() - 1, "{sound}: {} tokens of {}", tokens.len(), expected.len());
        assert!(
            worst_of_all <= 1.0 && worst_mean <= 0.2,
            "{sound}: scores off by {worst_of_all}, {worst_mean} on average"
        );
    }
}

/// A long sound is cut where the reference cuts it.
#[test]
#[ignore = "needs a real checkpoint and its reference: MLX_RT_QWEN3_ASR_MODEL, MLX_RT_QWEN3_ASR_REFERENCE"]
fn a_long_sound_is_cut_where_mlx_audio_cuts_it() {
    let (recorded, reference) = (Recorded::open(), reference());
    for cut in reference["cuts"].as_array().unwrap() {
        let sound = cut["sound"].as_str().unwrap();
        let (longest, search) = (cut["longest"].as_f64().unwrap(), cut["search"].as_f64().unwrap());
        let samples: Vec<f32> = recorded.samples(sound).iter().map(|&sample| sample as f32 / 32768.0).collect();
        let pieces =
            qwen3_asr::features::cut(&samples, 16000, (longest * 16000.0) as usize, (search * 16000.0) as usize);
        let ends: Vec<u32> = pieces.iter().map(|piece| piece.end as u32).collect();
        println!("{sound} in pieces of {longest} s at most: {ends:?}");
        assert_eq!(ends, ids(&cut["ends"]), "{sound} cut at {longest} s");
        assert!(pieces[0].start == 0 && pieces.windows(2).all(|pair| pair[0].end == pair[1].start));
    }
}

/// Every case of the reference: the ids generated at temperature 0 for its prompt and its sound.
#[test]
#[ignore = "needs a real checkpoint and its reference: MLX_RT_QWEN3_ASR_MODEL, MLX_RT_QWEN3_ASR_REFERENCE"]
fn the_transcripts_tokens_are_mlx_audios() {
    let (recorded, loaded, reference) = (Recorded::open(), Loaded::open(), reference());
    let max_tokens = reference["max_tokens"].as_u64().unwrap() as u32;
    let mut differ = Vec::new();
    for case in reference["cases"].as_array().unwrap() {
        let (name, sound) = (case["name"].as_str().unwrap(), case["sound"].as_str().unwrap());
        let samples = recorded.samples(sound);
        let prompt = ids(&case["prompt"]);
        assert_eq!(
            prompt.iter().filter(|&&t| t == loaded.config.audio_token).count(),
            loaded.audio.placeholders(samples.len() / 160),
            "{name}: the placeholders of the reference's prompt"
        );
        let expected = ids(&case["tokens"]);
        let start = Instant::now();
        let (_, tokens) = loaded.generate(prompt, &samples, max_tokens);
        let took = start.elapsed().as_secs_f64();
        let seconds = samples.len() as f64 / 16000.0;
        let same = tokens.iter().zip(&expected).take_while(|(a, b)| a == b).count();
        println!(
            "{name}: {} tokens ({} of the reference's {} the same from the start), {took:.2} s for {seconds:.2} s of sound",
            tokens.len(),
            same,
            expected.len()
        );
        if tokens != expected {
            differ.push(name.to_string());
        }
    }
    assert!(differ.is_empty(), "other tokens than the reference's: {differ:?}");
}
