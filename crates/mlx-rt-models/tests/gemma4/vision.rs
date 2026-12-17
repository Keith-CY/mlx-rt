//! The vision tower and a prompt with an image against mlx-vlm's Python implementation, on a model
//! small enough to keep in the repository: the text model of `tests/gemma4/text.rs` with a tower of two
//! layers whose heads (72 features) are padded for MLX's fused attention as at full size, patches
//! of 4 by 4 pixels averaged 3 by 3, random weights, quantized like the real checkpoint.
//!
//! `tools/gemma4/vision_reference.py` wrote the weights, the pixels of an image of 24 by 36 pixels, their
//! embeddings, and the scores of a prompt of 16 tokens holding the image's 6 soft tokens and of
//! the greedy continuation after it. Here the embeddings are made on the worker as
//! `examples/serve` makes them, and the prompt runs in the library's batcher with them as the
//! request's media, its tokens seeing each other.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use mlx_rt::serve::{Batcher, BatcherOptions, HookRow, LogitsHook, Media, Request};
use mlx_rt::{
    load_safetensors, weights_fingerprint, Array, ChunkSize, Dtype, Error, Owned, Parameters, Params, Priority,
    QuantizationConfig, Result, Step, Worker,
};
use mlx_rt_models::gemma4::model::{Config, Model};
use mlx_rt_models::gemma4::served::Served;
use mlx_rt_models::gemma4::vision::{Vision, VisionConfig};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/gemma4/reference");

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

/// The text model and the tower of a reference file, and the file's recorded arrays (`ref.*`).
fn load(file: &str) -> Result<(Model, Vision, HashMap<String, Array>)> {
    let (mut arrays, mut metadata) = load_safetensors(format!("{DIR}/{file}"))?;
    let names: Vec<String> = arrays.keys().filter(|k| k.starts_with("ref.")).cloned().collect();
    let recorded = names.into_iter().map(|k| (k.clone(), arrays.remove(&k).unwrap())).collect();
    let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
    let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
    let model = Model::new(&Config::from_json(&config)?, &params)?;
    let vision_config = VisionConfig::from_json(&config)?.ok_or_else(|| Error::new("no vision tower"))?;
    let vision = Vision::new(&vision_config, &params)?;
    params.finish()?;
    model.eval()?;
    vision.eval()?;
    Ok((model, vision, recorded))
}

fn floats(recorded: &HashMap<String, Array>, name: &str) -> Result<Vec<f32>> {
    recorded[name].astype(Dtype::Float32)?.to_vec_f32()
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0f32, |worst, (x, y)| worst.max((x - y).abs()))
}

fn embeddings_match(file: &str, tolerance: f32) {
    let worker = Worker::spawn("vision").unwrap();
    let path = file.to_string();
    let (got, expected) = worker
        .run(move || {
            let (_, vision, recorded) = load(&path)?;
            let got = vision.encode(&recorded["ref.pixels"])?;
            assert_eq!(got.shape(), recorded["ref.embeddings"].shape());
            Ok((got.astype(Dtype::Float32)?.to_vec_f32()?, floats(&recorded, "ref.embeddings")?))
        })
        .unwrap();
    let worst = worst(&got, &expected);
    println!("{file}: embeddings within {worst}");
    assert!(worst <= tolerance, "{file}: embeddings off by {worst} (allowed {tolerance})");
}

#[test]
fn float32_embeddings_match_mlx_vlm() {
    embeddings_match("vision_f32.safetensors", 1e-4);
}

#[test]
fn bfloat16_embeddings_match_mlx_vlm() {
    embeddings_match("vision_bf16.safetensors", 0.0625);
}

fn prompt_matches(file: &str, tolerance: f32, step: ChunkSize) {
    let worker = Worker::spawn("vision").unwrap();
    let path = file.to_string();
    let (send, receive) = std::sync::mpsc::channel();
    let model = worker
        .own(move || {
            let (model, vision, recorded) = load(&path)?;
            let ints = |name: &str| -> Result<Vec<u32>> {
                Ok(recorded[name].to_vec_i32()?.into_iter().map(|t| t as u32).collect())
            };
            let (prompt, tokens) = (ints("ref.prompt")?, ints("ref.tokens")?);
            let mut logits = Vec::new();
            for step in 0..tokens.len() {
                logits.push(floats(&recorded, &format!("ref.logits.{step}"))?);
            }
            let pixels = floats(&recorded, "ref.pixels")?;
            let _ = send.send((prompt, tokens, logits, pixels, recorded["ref.pixels"].shape(), vision.config.clone()));
            Served::new(model, weights_fingerprint(format!("{DIR}/{path}"))?)
        })
        .unwrap();
    let (prompt, tokens, expected, pixels, shape, config) = receive.recv().unwrap();
    let path = file.to_string();
    let vision: Owned<Vision> = worker.own(move || Ok(load(&path)?.1)).unwrap();

    // the image's embeddings, made on the worker from pixels sent there and kept there
    let mut pixels = Some(pixels);
    let embeddings = worker
        .spawn_task(Priority::Normal, move |cx| {
            let pixels = Array::from_f32(&pixels.take().ok_or_else(|| Error::new("called twice"))?, &shape)?;
            let embeddings = cx.with(&vision, |vision| vision.encode(&pixels))?;
            Ok(Step::Done(cx.own(embeddings)))
        })
        .wait()
        .unwrap();
    let start = prompt.iter().position(|&t| t == config.image_token).unwrap();
    let len = prompt.iter().filter(|&&t| t == config.image_token).count();
    let mut request = Request::new(prompt, tokens.len() as u32);
    request.media = vec![Media {
        hash: [7; 16],
        start: start as u32,
        len: len as u32,
        embeddings,
        bidirectional: true,
        places: None,
    }];

    let scores: Scores = Arc::new(Mutex::new(HashMap::new()));
    let options = BatcherOptions { hook: Some(Box::new(Record(scores.clone()))), step, ..BatcherOptions::default() };
    let batcher = Batcher::spawn(&worker, model, options).unwrap();
    let out: Vec<u32> = batcher.submit(request).unwrap().collect::<Result<_>>().unwrap();
    assert_eq!(out, tokens, "{file}: the greedy tokens");
    let scores = scores.lock().unwrap();
    let mut worst_score = 0f32;
    for (step, expected) in expected.iter().enumerate() {
        worst_score = worst_score.max(worst(&scores[&step], expected));
    }
    println!("{file}: scores within {worst_score}");
    assert!(worst_score <= tolerance, "{file}: scores off by {worst_score} (allowed {tolerance})");
}

#[test]
fn float32_prompt_with_an_image_matches_mlx_vlm() {
    prompt_matches("vision_f32.safetensors", 1e-4, ChunkSize::default());
}

/// Four bfloat16 steps at the scores' size (16 to 32). The reference ran on the CPU, whose
/// bfloat16 operations round differently from a GPU's; CI's GPU is 0.3125 from it here. The
/// float32 tests hold the model to 1e-4, and `gemma4 --check` the real checkpoint to two steps.
#[test]
fn bfloat16_prompt_with_an_image_matches_mlx_vlm() {
    prompt_matches("vision_bf16.safetensors", 0.5, ChunkSize::default());
}

/// The prompt in pieces of 5 tokens: the image's 6 tokens (positions 5 to 10) are never split, so
/// the pieces are 0..5, 5..11 and 11..16.
#[test]
fn a_prompt_with_an_image_in_pieces_matches_mlx_vlm() {
    prompt_matches("vision_f32.safetensors", 1e-4, ChunkSize::Fixed(5));
}
