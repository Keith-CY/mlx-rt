//! The log probabilities of given tokens ([`BatchHandle::score`](mlx_rt::serve::BatchHandle::score))
//! against mlx-lm's, for Qwen3.5 and Gemma 4 on the small models of the repository, and on a real
//! checkpoint when asked for.
//!
//! `tools/score_reference.py` wrote, per model, mlx-lm's log probabilities of the tokens of six
//! continuations of 1 to 40 tokens after prompts of 21 and of 70 tokens, each from one pass over
//! the prompt and the continuation without a cache, on the CPU. Here every prompt goes to the
//! batcher with all its continuations in one request and with a request for each, with the
//! batcher's default pieces and with pieces of 5 tokens.
//!
//! In float32 the two programs round sums in other orders: the values are held to 1e-4 (measured
//! on an M3 Ultra: 1.4e-6 for Qwen3.5, 1.5e-5 for Gemma 4, of values up to 7.5 and 25). In
//! bfloat16 every operation rounds by a part in 256: Qwen3.5's values are held to 0.1 (measured
//! 0.02), and the small Gemma 4's to 1.0 as its scores are in tests/gemma4/text.rs, where mlx-lm
//! on a GPU is up to 0.64 from the CPU the reference ran on (measured here 0.41).
//!
//! A real checkpoint is ignored unless asked for:
//!
//! - `MLX_RT_SCORE_MODEL`: the checkpoint's directory;
//! - `MLX_RT_SCORE_REFERENCE`: the file `tools/score_reference.py <model directory> <file>` wrote;
//! - `MLX_RT_SCORE_TOLERANCE`: how far a value may be from the reference's (0.25);
//! - `MLX_RT_SCORE_PRINT`: set, to print every value beside the reference's.
//!
//! The reference also says how far mlx-lm's own values move when it reads the same tokens in
//! other pieces, which the test prints: a checkpoint in bfloat16 cannot be held closer than that.
//! Measured on an M3 Ultra 256 GB: Qwen3.5-0.8B (4-bit) within 0.10 where mlx-lm moves by 0.08,
//! Qwen3.5-9B (4-bit) within 0.17 (0.05), Gemma 4 26B A4B (8-bit) within 4.2 (2.3; it needs a
//! tolerance of its own).
//!
//! ```text
//! cargo test --release -p mlx-rt-models --test score -- --ignored --nocapture
//! ```
use std::path::PathBuf;

use mlx_rt::serve::{Batcher, BatcherOptions, ScoreRequest};
use mlx_rt::{ChunkSize, Worker};
use mlx_rt_models::{LoadOptions, Registry};
use serde_json::Value;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests");

fn tokens(value: &Value) -> Vec<u32> {
    value.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

/// Every case of `model` in a reference file against the batcher's values for it: the largest
/// difference, the largest value, and how many values were compared.
fn compare(path: PathBuf, model: &Value, step: ChunkSize) -> (f64, f64, usize) {
    let worker = Worker::spawn("score").unwrap();
    let served = worker.own(move || Ok(Registry::builtin().load(&path, &LoadOptions::default())?.model)).unwrap();
    let handle = Batcher::spawn(&worker, served, BatcherOptions { step, ..BatcherOptions::default() }).unwrap();
    let (mut off, mut largest, mut count) = (0f64, 0f64, 0);
    for (case, reference) in model["cases"].as_array().unwrap().iter().enumerate() {
        let prompt = tokens(&reference["prompt"]);
        let continuations: Vec<Vec<u32>> = reference["continuations"].as_array().unwrap().iter().map(tokens).collect();
        let expected: Vec<Vec<f64>> = reference["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|values| values.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect())
            .collect();
        // under salts of their own, so that neither finds what the other read
        let request = |continuations: Vec<Vec<u32>>, salt: u8| {
            let mut request = ScoreRequest::new(prompt.clone(), continuations);
            request.cache_salt = Some([salt; 16]);
            request
        };
        let together = handle.score(request(continuations.clone(), 2 * case as u8)).unwrap().wait().unwrap();
        let waiting: Vec<_> =
            continuations.iter().map(|c| handle.score(request(vec![c.clone()], 2 * case as u8 + 1)).unwrap()).collect();
        let apart: Vec<Vec<f32>> = waiting.into_iter().map(|scores| scores.wait().unwrap().remove(0)).collect();
        for (way, got) in [("together", together), ("apart", apart)] {
            assert_eq!(got.len(), expected.len());
            for (got, expected) in got.iter().zip(&expected) {
                assert_eq!(got.len(), expected.len());
                if std::env::var_os("MLX_RT_SCORE_PRINT").is_some() {
                    println!("case {case} {way}: {got:?} against {expected:?}");
                }
                for (&g, &e) in got.iter().zip(expected) {
                    off = off.max((g as f64 - e).abs());
                    largest = largest.max(e.abs());
                    count += 1;
                }
            }
        }
    }
    drop(handle);
    (off, largest, count)
}

fn check(file: &str, tolerance: f64) {
    let text = std::fs::read_to_string(format!("{DIR}/reference/scores.json")).unwrap();
    let reference: Value = serde_json::from_str(&text).unwrap();
    let model = reference["models"].as_array().unwrap().iter().find(|m| m["model"] == file).expect("the model's cases");
    for step in [ChunkSize::default(), ChunkSize::Fixed(5)] {
        let (off, largest, count) = compare(PathBuf::from(format!("{DIR}/{file}")), model, step);
        println!("{file} {step:?}: {count} values, the largest {largest:.3}, within {off:.2e}");
        assert!(off <= tolerance, "{file} {step:?}: off by {off} (allowed {tolerance})");
    }
}

#[cfg(feature = "qwen35")]
#[test]
fn qwen35_in_float32_matches_mlx_lm() {
    check("qwen35/reference/tiny_f32.safetensors", 1e-4);
}

#[cfg(feature = "qwen35")]
#[test]
fn qwen35_in_bfloat16_matches_mlx_lm() {
    check("qwen35/reference/tiny_bf16.safetensors", 0.1);
}

#[cfg(feature = "gemma4")]
#[test]
fn gemma4_in_float32_matches_mlx_lm() {
    check("gemma4/reference/text_f32.safetensors", 1e-4);
}

#[cfg(feature = "gemma4")]
#[test]
fn gemma4_in_bfloat16_matches_mlx_lm() {
    check("gemma4/reference/text_bf16.safetensors", 1.0);
}

#[test]
#[ignore = "needs a checkpoint and its reference: MLX_RT_SCORE_MODEL, MLX_RT_SCORE_REFERENCE"]
fn a_real_checkpoint_matches_mlx_lm() {
    let variable = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
    let text = std::fs::read_to_string(variable("MLX_RT_SCORE_REFERENCE")).unwrap();
    let reference: Value = serde_json::from_str(&text).unwrap();
    let tolerance = std::env::var("MLX_RT_SCORE_TOLERANCE").map_or(0.25, |t| t.parse().unwrap());
    let model = &reference["models"][0];
    println!("mlx-lm's values move by up to {} when it reads the tokens in other pieces", model["in_other_pieces"]);
    let (off, largest, count) = compare(PathBuf::from(variable("MLX_RT_SCORE_MODEL")), model, ChunkSize::default());
    println!("{}: {count} values, the largest {largest:.3}, within {off:.4}", model["model"]);
    assert!(off <= tolerance, "off by {off} (allowed {tolerance})");
}
