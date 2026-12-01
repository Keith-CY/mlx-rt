//! The model against mlx-lm's Python implementation, on a model small enough to keep in the
//! repository: four layers with random weights, quantized like the real checkpoint.
//!
//! `tools/layer_reference.py` wrote the weights and, for a few calls in a row on one cache, the
//! residual stream after the embedding, after every layer and after the last norm. The tests
//! recompute them. A layer is also run alone on the reference's input to it, so a difference is
//! pinned to the layer that makes it instead of showing in every layer after. Run with
//! `--nocapture` to see every number.
use std::collections::HashMap;

use mlx_rt::{load_safetensors, Array, Dtype};
use qwen35::model::{token_ids, Cache, Config, Mixer, Model, Weights};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference");

struct Reference {
    model: Model,
    /// The recorded runs, named `ref.<call>.<what>`
    arrays: HashMap<String, Array>,
}

impl Reference {
    fn load(name: &str) -> Reference {
        let (mut arrays, metadata) = load_safetensors(format!("{DIR}/{name}.safetensors")).unwrap();
        let config = Config::from_json(&metadata["config"]).unwrap();
        let recorded: Vec<String> = arrays.keys().filter(|key| key.starts_with("ref.")).cloned().collect();
        let recorded = recorded.into_iter().map(|key| (key.clone(), arrays.remove(&key).unwrap())).collect();
        let model = Model::new(&config, &mut Weights::new(arrays)).unwrap();
        Reference { model, arrays: recorded }
    }

    fn array(&self, key: &str) -> &Array {
        self.arrays.get(key).unwrap_or_else(|| panic!("the reference has no {key}"))
    }

    /// The token ids of a call, as the model takes them.
    fn tokens(&self, call: &str) -> Array {
        token_ids(&self.array(&format!("ref.{call}.tokens")).to_vec_i32().unwrap()).unwrap()
    }

    /// The largest difference between `got` and the recorded array, as a fraction of the largest
    /// recorded value.
    fn off(&self, key: &str, got: &Array) -> f32 {
        let expected = self.array(key);
        assert_eq!(got.shape(), expected.shape(), "{key}");
        assert_eq!(got.dtype(), expected.dtype(), "{key}");
        let expected = expected.astype(Dtype::Float32).unwrap();
        let worst = got.astype(Dtype::Float32).unwrap().sub(&expected).unwrap().abs().unwrap();
        let worst = worst.max(None, false).unwrap().item_f32().unwrap();
        worst / expected.abs().unwrap().max(None, false).unwrap().item_f32().unwrap()
    }

    fn kind(&self, layer: usize) -> &'static str {
        match self.model.layers[layer].mixer {
            Mixer::Delta(_) => "gated delta",
            Mixer::Attention(_) => "attention",
        }
    }

    /// What the stream is after stage `index` of the trace.
    fn stage(&self, index: usize) -> String {
        let layers = self.model.layers.len();
        match index {
            0 => String::from("embedding"),
            i if i <= layers => format!("layer {} ({})", i - 1, self.kind(i - 1)),
            _ => String::from("final norm"),
        }
    }

    /// Runs the recorded calls in order on one cache and requires every stage of every call, and
    /// the logits, to be within `tolerance` of the reference.
    fn compare_the_calls(&self, label: &str, tolerance: f32) {
        let mut cache = Cache::new(&self.model.config);
        for call in ["prefill", "step0", "step1", "step2", "chunk"] {
            let mut trace = Vec::new();
            let hidden = self.model.hidden(&self.tokens(call), &mut cache, Some(&mut trace)).unwrap();
            let logits = self.model.logits(&hidden).unwrap();
            let mut failures = Vec::new();
            for (index, h) in trace.iter().enumerate() {
                let off = self.off(&format!("ref.{call}.h.{index}"), h);
                println!("layers | {label} | {call} | {} | {off:e}", self.stage(index));
                // written so that a NaN fails
                if !(off <= tolerance) {
                    failures.push(format!("{} is off by {off}", self.stage(index)));
                }
            }
            let off = self.off(&format!("ref.{call}.logits"), &logits);
            println!("layers | {label} | {call} | logits | {off:e}");
            if !(off <= tolerance) {
                failures.push(format!("the logits are off by {off}"));
            }
            assert!(failures.is_empty(), "{label}, {call}: {failures:?} (allowed: {tolerance})");
        }
        assert_eq!(cache.tokens(), 8 + 3 + 5);
    }

    /// Runs every layer alone, from an empty cache, on the input the reference recorded for it in
    /// the prefill call, and requires its output to be within `tolerance`.
    fn compare_each_layer_alone(&self, label: &str, tolerance: f32) {
        let mut cache = Cache::new(&self.model.config);
        for (index, layer) in self.model.layers.iter().enumerate() {
            let input = self.array(&format!("ref.prefill.h.{index}"));
            let output = layer.forward(input, cache.layer_mut(index).unwrap()).unwrap();
            let off = self.off(&format!("ref.prefill.h.{}", index + 1), &output);
            println!("layers | {label} | alone | {} | {off:e}", self.stage(index + 1));
            assert!(off <= tolerance, "{label}: {} alone is off by {off}", self.stage(index + 1));
        }
    }
}

/// Float32 parameters: the only differences are the order of additions inside a kernel.
const F32_TOLERANCE: f32 = 1e-5;

/// Bfloat16 parameters, as in the real checkpoint: neighbouring values are up to 1/128 apart
/// relative to their size, and a float32 rounding that falls the other way moves a value by one
/// such step. Two steps are allowed; on this small model no value moves at all.
const BF16_TOLERANCE: f32 = 2e-2;

#[test]
fn the_configuration_names_the_layer_kinds() {
    let reference = Reference::load("tiny_f32");
    let kinds: Vec<&str> = (0..4).map(|layer| reference.kind(layer)).collect();
    assert_eq!(kinds, ["gated delta", "gated delta", "gated delta", "attention"]);
    assert_eq!(reference.model.config.rope_dims, 8);
}

#[test]
fn float32_calls_match_python_stage_by_stage() {
    Reference::load("tiny_f32").compare_the_calls("float32", F32_TOLERANCE);
}

#[test]
fn float32_layers_match_python_one_by_one() {
    Reference::load("tiny_f32").compare_each_layer_alone("float32", F32_TOLERANCE);
}

#[test]
fn bfloat16_calls_match_python_stage_by_stage() {
    Reference::load("tiny_bf16").compare_the_calls("bfloat16", BF16_TOLERANCE);
}

#[test]
fn bfloat16_layers_match_python_one_by_one() {
    Reference::load("tiny_bf16").compare_each_layer_alone("bfloat16", BF16_TOLERANCE);
}

#[test]
fn a_cache_of_another_model_is_refused() {
    let reference = Reference::load("tiny_f32");
    let mut other = reference.model.config.clone();
    other.layers = 3;
    let mut cache = Cache::new(&other);
    let two = token_ids(&[1, 2]).unwrap();
    assert!(reference.model.hidden(&two, &mut cache, None).is_err());
    // attention where the model has a gated delta layer
    other.layers = 4;
    other.full_attention_interval = 1;
    let mut cache = Cache::new(&other);
    assert!(reference.model.hidden(&two, &mut cache, None).is_err());
    // no tokens, and ids without the batch axis
    assert!(reference.model.embed(&Array::zeros(&[1, 0], Dtype::Int32).unwrap()).is_err());
    assert!(reference.model.embed(&Array::from_i32(&[1, 2], &[2]).unwrap()).is_err());
}
