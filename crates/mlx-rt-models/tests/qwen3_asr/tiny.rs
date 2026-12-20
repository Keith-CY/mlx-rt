//! Qwen3-ASR against mlx-audio's Python implementation, on a model small enough to keep in the
//! repository: an audio tower of two layers over 16 mel bins and a decoder of two layers, random
//! weights, in float32 and as the published conversions are (bfloat16, the decoder quantized to 8
//! bits, the tower not).
//!
//! `tools/qwen3_asr/tiny_reference.py` wrote the weights, 2.37 seconds of sound, its features as
//! transformers' `WhisperFeatureExtractor` makes them, the tower's rows for it and for its first
//! half second, and the scores of a prompt holding the sound's 31 placeholders and of the greedy
//! continuation after it. Here the features are made on the host, the rows on the worker, and the
//! prompt runs in the library's batcher with the rows as the request's media.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use mlx_rt::serve::{Batcher, BatcherOptions, HookRow, LogitsHook, Media, Request};
use mlx_rt::{load_safetensors, Array, ChunkSize, Dtype, Priority, Result, Step, Worker};
use mlx_rt_models::qwen3_asr::{self, AudioConfig, Extractor, FeatureOptions, Features};
use mlx_rt_models::{LoadOptions, Registry};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen3_asr/reference");

type Scores = Arc<Mutex<HashMap<usize, Vec<f32>>>>;

struct Record(Scores);

impl LogitsHook for Record {
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> Result<Array> {
        let all = logits.astype(Dtype::Float32)?.to_vec_f32()?;
        let width = all.len() / rows.len();
        let mut seen = self.0.lock().unwrap();
        for (i, row) in rows.iter().enumerate() {
            seen.insert(row.generated, all[i * width..(i + 1) * width].to_vec());
        }
        Ok(logits)
    }
}

/// What the reference recorded in a file (`ref.*`), as numbers.
struct Recorded {
    floats: HashMap<String, Vec<f32>>,
    ints: HashMap<String, Vec<i32>>,
}

impl Recorded {
    fn read(file: &str) -> Recorded {
        let worker = Worker::spawn("recorded").unwrap();
        let path = format!("{DIR}/{file}");
        worker
            .run(move || {
                let (arrays, _) = load_safetensors(&path)?;
                let (mut floats, mut ints) = (HashMap::new(), HashMap::new());
                for (name, array) in arrays.iter().filter(|(name, _)| name.starts_with("ref.")) {
                    match array.dtype() {
                        Some(Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16) => {
                            floats.insert(name.clone(), array.astype(Dtype::Float32)?.to_vec_f32()?);
                        }
                        _ => {
                            ints.insert(name.clone(), array.astype(Dtype::Int32)?.to_vec_i32()?);
                        }
                    }
                }
                Ok(Recorded { floats, ints })
            })
            .unwrap()
    }

    fn samples(&self) -> Vec<i16> {
        self.ints["ref.samples"].iter().map(|&sample| sample as i16).collect()
    }

    fn tokens(&self, name: &str) -> Vec<u32> {
        self.ints[name].iter().map(|&token| token as u32).collect()
    }
}

/// The largest difference of an element; the values must be numbers.
fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().all(|x| x.is_finite()), "a value that is not a number");
    a.iter().zip(b).fold(0f32, |worst, (x, y)| worst.max((x - y).abs()))
}

fn extractor(mel_bins: usize) -> Extractor {
    Extractor::new(&FeatureOptions { mel_bins, ..FeatureOptions::default() }).unwrap()
}

/// The features are computed in double precision as the reference computes them: what is left
/// is the order of two sums, far below the last digit of a float32 in most values.
#[test]
fn features_are_the_feature_extractors() {
    let recorded = Recorded::read("tiny_f32.safetensors");
    let samples = recorded.samples();
    for (bins, name, length) in
        [(16, "ref.features", samples.len()), (128, "ref.features128", samples.len()), (16, "ref.short.features", 8000)]
    {
        let features = extractor(bins).log_mel_pcm16(&samples[..length]).unwrap();
        assert_eq!((features.mel_bins, features.frames), (bins, length / 160));
        let off = worst(&features.values, &recorded.floats[name]);
        let same = features.values.iter().zip(&recorded.floats[name]).filter(|(a, b)| a == b).count();
        println!("{name}: within {off}, {same} of {} values the same", features.values.len());
        assert!(off <= 2e-6, "{name}: features off by {off}");
    }
}

fn rows_match(file: &str, tolerance: f32) {
    let recorded = Recorded::read(file);
    let samples = recorded.samples();
    let worker = Worker::spawn("tower").unwrap();
    let path = format!("{DIR}/{file}");
    let speech = worker.own(move || qwen3_asr::open(&path)).unwrap();
    let audio: AudioConfig = worker.run_with(&speech, |speech| Ok(speech.encoder.config.clone())).unwrap();
    for (name, length, rows) in [("ref.encoded", samples.len(), 31), ("ref.short.encoded", 8000, 7)] {
        let features = extractor(16).log_mel_pcm16(&samples[..length]).unwrap();
        assert_eq!(audio.placeholders(features.frames), rows);
        let (shape, got) = worker
            .run_with(&speech, move |speech| {
                let rows = speech.encoder.encode(&features)?;
                Ok((rows.shape(), rows.astype(Dtype::Float32)?.to_vec_f32()?))
            })
            .unwrap();
        assert_eq!(shape, [rows as i32, 64]);
        let off = worst(&got, &recorded.floats[name]);
        println!("{file}: {name} within {off}");
        assert!(off <= tolerance, "{file}: {name} off by {off} (allowed {tolerance})");
    }
}

#[test]
fn float32_rows_match_mlx_audio() {
    rows_match("tiny_f32.safetensors", 1e-4);
}

/// The tower's weights are bfloat16 and its features float32: it computes in float32, here as in
/// the reference.
#[test]
fn bfloat16_rows_match_mlx_audio() {
    rows_match("tiny_q8.safetensors", 1e-4);
}

/// The tower refuses features that are not its own.
#[test]
fn features_of_another_shape_are_refused() {
    let worker = Worker::spawn("tower").unwrap();
    let speech = worker.own(|| qwen3_asr::open(format!("{DIR}/tiny_f32.safetensors"))).unwrap();
    let errors: Vec<Option<String>> = worker
        .run_with(&speech, |speech| {
            let wide = Features { mel_bins: 128, frames: 10, values: vec![0.0; 1280] };
            let empty = Features { mel_bins: 16, frames: 0, values: Vec::new() };
            let short = Features { mel_bins: 16, frames: 10, values: vec![0.0; 100] };
            let refused = |features: &Features| speech.encoder.encode(features).err().map(|e| e.to_string());
            Ok(vec![refused(&wide), refused(&empty), refused(&short)])
        })
        .unwrap();
    let errors: Vec<String> = errors.into_iter().map(|e| e.expect("features that are not the tower's")).collect();
    assert!(errors[0].contains("128 mel bins"), "{}", errors[0]);
}

fn prompt_matches(file: &str, tolerance: f32, step: ChunkSize) {
    let recorded = Recorded::read(file);
    let (prompt, tokens) = (recorded.tokens("ref.prompt"), recorded.tokens("ref.tokens"));
    let worker = Worker::spawn("speech").unwrap();
    let path = format!("{DIR}/{file}");
    let (decoder, encoder, extractor, config) = worker
        .spawn_task(Priority::Normal, move |cx| {
            let speech = qwen3_asr::open(&path)?;
            let (extractor, config) = (speech.extractor()?, speech.decoder.model.config.clone());
            Ok(Step::Done((cx.own(speech.decoder), cx.own(speech.encoder), extractor, config)))
        })
        .wait()
        .unwrap();

    // the sound's rows, made on the worker from features made here, and kept there
    let features = extractor.log_mel_pcm16(&recorded.samples()).unwrap();
    let embeddings = worker
        .spawn_task(Priority::Normal, move |cx| {
            let rows = cx.with(&encoder, |encoder| encoder.encode(&features))?;
            Ok(Step::Done(cx.own(rows)))
        })
        .wait()
        .unwrap();
    let start = prompt.iter().position(|&t| t == config.audio_token).unwrap();
    let len = prompt.iter().filter(|&&t| t == config.audio_token).count();
    assert_eq!((prompt[start - 1], prompt[start + len]), (config.audio_start_token, config.audio_end_token));
    let mut request = Request::new(prompt, tokens.len() as u32);
    request.media = vec![Media {
        hash: [3; 16],
        start: start as u32,
        len: len as u32,
        embeddings,
        bidirectional: false,
        places: None,
    }];

    let scores: Scores = Arc::new(Mutex::new(HashMap::new()));
    let options = BatcherOptions { hook: Some(Box::new(Record(scores.clone()))), step, ..BatcherOptions::default() };
    let batcher = Batcher::spawn(&worker, decoder, options).unwrap();
    let out: Vec<u32> = batcher.submit(request).unwrap().collect::<Result<_>>().unwrap();
    assert_eq!(out, tokens, "{file}: the greedy tokens");
    let scores = scores.lock().unwrap();
    let mut worst_score = 0f32;
    for step in 0..tokens.len() {
        worst_score = worst_score.max(worst(&scores[&step], &recorded.floats[&format!("ref.logits.{step}")]));
    }
    println!("{file}: scores within {worst_score}");
    assert!(worst_score <= tolerance, "{file}: scores off by {worst_score} (allowed {tolerance})");
}

#[test]
fn float32_prompt_with_a_sound_matches_mlx_audio() {
    prompt_matches("tiny_f32.safetensors", 1e-4, ChunkSize::default());
}

/// The decoder in bfloat16 with 8-bit weights. The reference ran on the CPU, whose bfloat16
/// operations round differently from a GPU's; the float32 test holds the model to 1e-4.
#[test]
fn quantized_prompt_with_a_sound_matches_mlx_audio() {
    prompt_matches("tiny_q8.safetensors", 0.25, ChunkSize::default());
}

/// The prompt in pieces of 9 tokens, the sound's 31 placeholders over several of them.
#[test]
fn a_prompt_with_a_sound_in_pieces_matches_mlx_audio() {
    prompt_matches("tiny_f32.safetensors", 1e-4, ChunkSize::Fixed(9));
}

/// The registry has the decoder for the `model_type`, and leaves the tower's weights alone.
#[test]
fn the_registry_loads_the_decoder() {
    let worker = Worker::spawn("registry").unwrap();
    worker
        .run(|| {
            let registry = Registry::builtin();
            assert!(registry.loader("qwen3_asr").is_some());
            let loaded = registry.load(format!("{DIR}/tiny_q8.safetensors"), &LoadOptions::default())?;
            assert!(loaded.vision.is_none());
            let adapters = LoadOptions { adapters: vec![("a".into(), "nowhere".into())] };
            assert!(registry.load(format!("{DIR}/tiny_q8.safetensors"), &adapters).is_err());
            Ok(())
        })
        .unwrap();
}
