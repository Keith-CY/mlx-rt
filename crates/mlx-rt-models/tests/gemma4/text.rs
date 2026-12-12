//! The text model against mlx-lm's Python implementation, on a model small enough to keep in the
//! repository: four layers (three with a sliding window of 8 positions, one that sees every
//! position with its keys as values), a mixture of 8 experts beside every MLP (2 per token in
//! float32, all 8 in bfloat16, where a near tie would go either way on different hardware), random
//! weights, quantized like the real checkpoint. The references were computed on the CPU.
//!
//! `tools/gemma4/tiny_reference.py` wrote the weights and the scores of a prompt of 12 tokens and of the
//! greedy continuation after it. Here the model runs in the library's batcher, as `examples/serve`
//! runs it, with the prompt read at once and in pieces smaller than the window.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use mlx_rt::serve::{Batcher, BatcherOptions, HookRow, LogitsHook, Request};
use mlx_rt::{
    load_safetensors, weights_fingerprint, Array, ChunkSize, Dtype, Error, Parameters, Params, QuantizationConfig,
    Result, Worker,
};
use mlx_rt_models::gemma4::model::{Config, Model};
use mlx_rt_models::gemma4::served::Served;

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

/// The model of a reference file, and the file's recorded arrays (`ref.*`).
fn load(file: &str) -> Result<(Model, HashMap<String, Array>)> {
    let (mut arrays, mut metadata) = load_safetensors(format!("{DIR}/{file}"))?;
    let names: Vec<String> = arrays.keys().filter(|k| k.starts_with("ref.")).cloned().collect();
    let recorded = names.into_iter().map(|k| (k.clone(), arrays.remove(&k).unwrap())).collect();
    let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
    let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
    let model = Model::new(&Config::from_json(&config)?, &params)?;
    params.finish()?;
    model.eval()?;
    Ok((model, recorded))
}

fn check(file: &str, tolerance: f32, step: ChunkSize) {
    let worker = Worker::spawn("text").unwrap();
    let path = file.to_string();
    let (send, receive) = std::sync::mpsc::channel();
    let model = worker
        .own(move || {
            let (model, recorded) = load(&path)?;
            let prompt: Vec<u32> = recorded["ref.prompt"].to_vec_i32()?.into_iter().map(|t| t as u32).collect();
            let tokens: Vec<u32> = recorded["ref.tokens"].to_vec_i32()?.into_iter().map(|t| t as u32).collect();
            let mut logits = Vec::new();
            for step in 0..tokens.len() {
                logits.push(recorded[&format!("ref.logits.{step}")].astype(Dtype::Float32)?.to_vec_f32()?);
            }
            let _ = send.send((prompt, tokens, logits));
            Served::new(model, weights_fingerprint(format!("{DIR}/{path}"))?)
        })
        .unwrap();
    let (prompt, tokens, expected) = receive.recv().unwrap();
    let scores: Scores = Arc::new(Mutex::new(HashMap::new()));
    let options = BatcherOptions { hook: Some(Box::new(Record(scores.clone()))), step, ..BatcherOptions::default() };
    let batcher = Batcher::spawn(&worker, model, options).unwrap();
    let out: Vec<u32> =
        batcher.submit(Request::new(prompt, tokens.len() as u32)).unwrap().collect::<Result<_>>().unwrap();
    assert_eq!(out, tokens, "{file}: the greedy tokens");
    let scores = scores.lock().unwrap();
    let mut worst = 0f32;
    for (step, expected) in expected.iter().enumerate() {
        let got = &scores[&step];
        for (a, b) in got.iter().zip(expected) {
            worst = worst.max((a - b).abs());
        }
    }
    println!("{file}: scores within {worst}");
    assert!(worst <= tolerance, "{file}: scores off by {worst} (allowed {tolerance})");
}

#[test]
fn float32_matches_mlx_lm() {
    check("text_f32.safetensors", 1e-4, ChunkSize::default());
}

/// The reference ran on the CPU, whose bfloat16 operations round differently from a GPU's. Measured
/// with this file: bfloat16 is up to 0.33 from the same weights computed in float32, on the CPU
/// and on a GPU alike, and not on the same side, so two correct runs are up to twice that apart.
/// mlx-lm itself on the GPU of an Apple M6 32 GB is 0.640625 from its own result on the CPU; this
/// model is 0.609375 from it there and 0.6328125 on CI's GPU, and 0.1796875 from mlx-lm on the
/// same GPU. The allowance is three bfloat16 steps at the scores' size (0.125 from 16 to 32) over
/// the largest of those; the first score leads the second by 8. The float32 tests hold the model
/// to 1e-4, and `gemma4 --check` the real checkpoint to two steps.
#[test]
fn bfloat16_matches_mlx_lm() {
    check("text_bf16.safetensors", 1.0, ChunkSize::default());
}

/// The prompt in pieces of 5 tokens: the window of the sliding layers spans two pieces.
#[test]
fn a_prompt_in_pieces_matches_mlx_lm() {
    check("text_f32.safetensors", 1e-4, ChunkSize::Fixed(5));
}
