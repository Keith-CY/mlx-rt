//! The model against mlx-lm's Python implementation, on a model small enough to keep in the
//! repository: four layers with random weights, quantized like the real checkpoint.
//!
//! `tools/qwen35/layer_reference.py` wrote the weights and, for a few calls in a row on one cache, the
//! residual stream after the embedding, after every layer and after the last norm. The tests
//! recompute them. A layer is also run alone on the reference's input to it, so a difference is
//! pinned to the layer that makes it instead of showing in every layer after. Run with
//! `--nocapture` to see every number.
use std::collections::HashMap;

use mlx_rt::{dequantize, load_safetensors, Array, Dtype, Parameters, Params, Quantization, QuantizationConfig};
use mlx_rt_models::qwen35::model::{token_ids, Cache, Config, Mixer, Model, Recurrence};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen35/reference");

struct Reference {
    model: Model,
    /// The recorded runs, named `ref.<call>.<what>`
    arrays: HashMap<String, Array>,
}

/// The weights of a reference file, the model's configuration as JSON, and the recorded runs.
fn read(name: &str) -> (HashMap<String, Array>, String, HashMap<String, Array>) {
    let (mut arrays, mut metadata) = load_safetensors(format!("{DIR}/{name}.safetensors")).unwrap();
    let recorded: Vec<String> = arrays.keys().filter(|key| key.starts_with("ref.")).cloned().collect();
    let recorded = recorded.into_iter().map(|key| (key.clone(), arrays.remove(&key).unwrap())).collect();
    (arrays, metadata.remove("config").unwrap(), recorded)
}

impl Reference {
    fn load(name: &str) -> Reference {
        Reference::load_with(name, Recurrence::default())
    }

    /// [`Reference::load`] with the gated delta recurrence of `recurrence`.
    fn load_with(name: &str, recurrence: Recurrence) -> Reference {
        let (weights, config, recorded) = read(name);
        let params = Params::new(weights).with_quantization(QuantizationConfig::from_config_json(&config).unwrap());
        let config = Config { recurrence, ..Config::from_json(&config).unwrap() };
        let model = Model::new(&config, &params).unwrap();
        // the model took every array of the checkpoint
        params.finish().unwrap();
        Reference { model, arrays: recorded }
    }

    /// The same model from a checkpoint of plain weights: every packed matrix of the file
    /// unpacked, its scales and biases gone, and no quantization declared.
    fn load_unpacked(name: &str) -> Reference {
        let (mut weights, config, recorded) = read(name);
        let scheme = Quantization::Affine { group_size: 64, bits: 4 };
        let packed: Vec<String> =
            weights.keys().filter_map(|key| key.strip_suffix(".scales")).map(String::from).collect();
        assert_eq!(packed.len(), 2 + 3 * (5 + 3) + 4 + 3, "the embedding, the head and every projection");
        for layer in packed {
            let scales = weights.remove(&format!("{layer}.scales")).unwrap();
            let biases = weights.remove(&format!("{layer}.biases")).unwrap();
            let weight = weights.get_mut(&format!("{layer}.weight")).unwrap();
            *weight = dequantize(weight, &scales, Some(&biases), scheme).unwrap();
        }
        let params = Params::new(weights);
        let model = Model::new(&Config::from_json(&config).unwrap(), &params).unwrap();
        params.finish().unwrap();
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
                if off.is_nan() || off > tolerance {
                    failures.push(format!("{} is off by {off}", self.stage(index)));
                }
            }
            let off = self.off(&format!("ref.{call}.logits"), &logits);
            println!("layers | {label} | {call} | logits | {off:e}");
            if off.is_nan() || off > tolerance {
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

/// Float32 parameters: the only differences are the order of additions inside a kernel. With
/// mlx-lm's kernels for the recurrence (the default) there are none on an Apple M6, where the
/// reference was made on an M3 Ultra; the allowance is for the GPUs on which MLX picks other
/// kernels for the quantized products than the reference's machine did.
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

/// A checkpoint with `tie_word_embeddings`: no `lm_head` in the file, and the logits are the
/// embedding table's, as mlx-lm computes them.
#[test]
fn a_tied_checkpoint_matches_python_stage_by_stage() {
    let reference = Reference::load("tiny_tied_f32");
    assert!(reference.model.config.tied_embeddings);
    reference.compare_the_calls("float32, tied", F32_TOLERANCE);
}

/// The head of a tied checkpoint is the embedding's arrays and nothing more: the model lists the
/// file's arrays once each, and holds the untied model's bytes less a head's.
#[test]
fn a_tied_checkpoint_has_one_table() {
    let (weights, _, _) = read("tiny_tied_f32");
    assert!(!weights.keys().any(|name| name.contains("lm_head")));
    let table = |suffix: &str| {
        let array = &weights[&format!("language_model.model.embed_tokens.{suffix}")];
        array.len() * array.dtype().unwrap().size()
    };
    let table = table("weight") + table("scales") + table("biases");
    let tied = Reference::load("tiny_tied_f32").model;
    let names = tied.names();
    assert!(!names.iter().any(|name| name.contains("lm_head")));
    assert_eq!(names.iter().filter(|name| name.contains("embed_tokens")).count(), 3);
    let untied = Reference::load("tiny_f32").model;
    assert_eq!(names.len() + 3, untied.names().len());
    tied.eval().unwrap();
    untied.eval().unwrap();
    // the two models differ by the head alone, which is as large as the table
    assert_eq!(tied.bytes() + table, untied.bytes());
}

/// A head left in the file of a tied checkpoint is not read, as in mlx-lm; without the field the
/// same file is short of a head.
#[test]
fn a_tied_checkpoint_leaves_a_head_in_the_file_unread() {
    let (mut weights, config, _) = read("tiny_tied_f32");
    let quantization = QuantizationConfig::from_config_json(&config).unwrap();
    let untied = Config { tied_embeddings: false, ..Config::from_json(&config).unwrap() };
    let params = Params::new(weights.clone()).with_quantization(quantization.clone());
    assert_eq!(
        Model::new(&untied, &params).err().unwrap().message(),
        "the checkpoint has no array named language_model.lm_head.weight"
    );
    weights.insert("language_model.lm_head.weight".to_string(), Array::zeros(&[2], Dtype::Float32).unwrap());
    let params = Params::new(weights).with_quantization(quantization);
    let model = Model::new(&Config::from_json(&config).unwrap(), &params).unwrap();
    params.finish().unwrap();
    assert!(!model.names().iter().any(|name| name.contains("lm_head")));
}

/// MLX's own kernel for the recurrence sums in another order than mlx-lm's: within rounding.
#[test]
fn with_mlx_s_recurrence_the_calls_match_python_within_rounding() {
    Reference::load_with("tiny_f32", Recurrence::Mlx).compare_the_calls("float32, MLX's recurrence", F32_TOLERANCE);
    Reference::load_with("tiny_bf16", Recurrence::Mlx).compare_the_calls("bfloat16, MLX's recurrence", BF16_TOLERANCE);
}

/// Multiplying by the packed matrix and by the same matrix unpacked differ in the order of their
/// additions.
const UNPACKED_TOLERANCE: f32 = 1e-4;

#[test]
fn a_checkpoint_of_plain_weights_is_read_by_the_same_model() {
    let reference = Reference::load_unpacked("tiny_f32");
    let names = reference.model.names();
    assert!(!names.iter().any(|name| name.ends_with(".scales") || name.ends_with(".biases")));
    reference.compare_the_calls("float32, unpacked", UNPACKED_TOLERANCE);
}

#[test]
fn the_model_lists_its_arrays_under_the_names_of_the_checkpoint() {
    let (weights, _, _) = read("tiny_f32");
    let mut in_file: Vec<String> = weights.into_keys().collect();
    in_file.sort();
    let model = Reference::load("tiny_f32").model;
    // what the three gated delta layers compute when they are loaded is not in the file, and
    // `fade` is there in place of the file's `A_log`
    let made = |name: &String| ["fade", "zero", "q_scale", "k_scale"].iter().any(|own| name.ends_with(own));
    let mut listed: Vec<String> = model.names().into_iter().filter(|name| !made(name)).collect();
    assert_eq!(model.names().len(), listed.len() + 3 * 4);
    listed.sort();
    in_file.retain(|name| !name.ends_with(".A_log"));
    assert_eq!(listed, in_file);
    model.eval().unwrap();
    // 4-bit matrices and float32 for the rest: well under a float32 copy of the model
    assert!(model.bytes() > 0 && model.bytes() < 4 * 1024 * 1024, "{} bytes", model.bytes());

    // a cache lists what it holds as it fills
    let mut cache = Cache::new(&model.config);
    assert!(cache.names().is_empty());
    model.hidden(&token_ids(&[1, 2, 3]).unwrap(), &mut cache, None).unwrap();
    assert_eq!(cache.names(), ["0.conv", "0.memory", "1.conv", "1.memory", "2.conv", "2.memory", "3.keys", "3.values"]);
}

#[test]
fn a_misnamed_or_unknown_array_fails_the_load_by_name() {
    let (mut weights, config, _) = read("tiny_f32");
    let quantization = QuantizationConfig::from_config_json(&config).unwrap();
    let config = Config::from_json(&config).unwrap();
    // an array the model does not know
    weights.insert(
        "language_model.model.layers.0.mlp.extra.weight".to_string(),
        Array::zeros(&[2], Dtype::Float32).unwrap(),
    );
    // and one it needs, under another name
    let norm = weights.remove("language_model.model.layers.3.self_attn.q_norm.weight").unwrap();
    let renamed = weights.clone();
    weights.insert("language_model.model.layers.3.self_attn.q_norm.weight".to_string(), norm);

    let params = Params::new(weights).with_quantization(quantization.clone());
    Model::new(&config, &params).unwrap();
    assert_eq!(
        params.finish().unwrap_err().message(),
        "1 array was not used: language_model.model.layers.0.mlp.extra.weight"
    );
    let params = Params::new(renamed).with_quantization(quantization);
    assert_eq!(
        Model::new(&config, &params).err().unwrap().message(),
        "the checkpoint has no array named language_model.model.layers.3.self_attn.q_norm.weight"
    );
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
