//! The loss of every token as `--bin perplexity` computes it ([`qwen35::score`]) against mlx-lm's,
//! on the small model of the repository (four layers with random weights, quantized like the real
//! checkpoint; one attention layer of two key heads of 32 features).
//!
//! `tools/loss_reference.py` wrote mlx-lm's losses of a text of 200 random token ids read in
//! pieces of 48 through its cache: with the plain cache for the float32 and the bfloat16 file, and
//! for the float32 file with `QuantizedKVCache` in 8 and in 4 bits in groups of 32 from the first
//! token. The scoring here reads the same pieces through the batched pass over a paged cache kept
//! the same way. The tolerances are those of the other comparisons with mlx-lm on this model
//! (mlx-rt-models' tests/qwen35/layers.rs and batch.rs): a ten-thousandth of the largest loss in
//! float32, a twentieth in bfloat16, where the two programs round products in other orders; a
//! thousandth with packed keys and values, where a key that falls on the boundary between two
//! levels can be rounded to the other level by a difference in its last bit. On this model packing
//! moves the losses by less than that tolerance (mlx-lm's 8-bit losses are within 6e-4 of its
//! plain ones), so a packed run must also be ten times closer to mlx-lm's packed losses than those
//! are to its plain ones: a scoring that did not pack, or packed otherwise, fails that.
use mlx_rt::serve::BatchModel;
use mlx_rt::{load_safetensors, Error, Parameters, Params, QuantizationConfig, Result};
use qwen35::model::{Config, Model};
use qwen35::score::{score_window, Setting};
use qwen35::served::Served;
use serde_json::Value;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference");
/// The small model, with the tests of mlx-rt-models
const MODELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/mlx-rt-models/tests/qwen35/reference");

fn load(file: &str) -> Result<Served> {
    let (mut arrays, mut metadata) = load_safetensors(format!("{MODELS}/{file}.safetensors"))?;
    arrays.retain(|name, _| !name.starts_with("ref."));
    let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
    let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
    let model = Model::new(&Config::from_json(&config)?, &params)?;
    params.finish()?;
    model.eval()?;
    Served::new(model, [0; 16])
}

fn reference() -> Value {
    let text = std::fs::read_to_string(format!("{DIR}/tiny_losses.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

/// Every run of the reference for `file`, against the scoring here in the same setting.
fn check(file: &str, tolerance_plain: f64, tolerance_packed: f64) {
    let reference = reference();
    let tokens: Vec<u32> = numbers(&reference["tokens"]).iter().map(|&t| t as u32).collect();
    let piece = reference["piece"].as_u64().unwrap() as usize;
    let served = load(file).unwrap();
    let layers = served.layers();
    let mut checked = 0;
    for run in reference["runs"].as_array().unwrap().iter().filter(|r| r["model"] == file) {
        let name = run["setting"].as_str().unwrap();
        let setting = match name {
            "plain" => Setting::plain(),
            packed => Setting::parse(&packed[2..].replace("-g", ":g"), 64).unwrap(),
        };
        assert_eq!(setting.name, name);
        let expected = numbers(&run["losses"]);
        let got = score_window(&served.model, &layers, &tokens, piece, std::slice::from_ref(&setting)).unwrap();
        let got = &got[0].losses;
        assert_eq!(got.len(), expected.len(), "{file} {name}");
        let largest = expected.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let off = got.iter().zip(&expected).map(|(&g, &e)| (g as f64 - e).abs()).fold(0.0, f64::max);
        let mean_got = got.iter().map(|&g| g as f64).sum::<f64>() / got.len() as f64;
        let mean_expected = expected.iter().sum::<f64>() / expected.len() as f64;
        let tolerance = if name == "plain" { tolerance_plain } else { tolerance_packed };
        println!(
            "{file} {name}: {} losses, largest {largest:.3}, off by at most {off:.2e} ({:.2e} of the largest); \
             mean {mean_got:.6} against {mean_expected:.6}",
            got.len(),
            off / largest
        );
        assert!(off <= tolerance * largest, "{file} {name}: off by {off} with the largest loss {largest}");
        if name != "plain" {
            let plain =
                reference["runs"].as_array().unwrap().iter().find(|r| r["model"] == file && r["setting"] == "plain");
            let plain = numbers(&plain.unwrap()["losses"]);
            let packing = plain.iter().zip(&expected).map(|(p, e)| (p - e).abs()).fold(0.0, f64::max);
            println!("{file} {name}: mlx-lm's packed losses are within {packing:.2e} of its plain ones");
            assert!(off * 10.0 < packing, "{file} {name}: off by {off}, where packing moves mlx-lm's by {packing}");
        }
        checked += 1;
    }
    assert!(checked > 0, "no reference run for {file}");
}

#[test]
fn losses_match_mlx_lm_in_float32_plain_and_packed() {
    check("tiny_f32", 1e-4, 1e-3);
}

#[test]
fn losses_match_mlx_lm_in_bfloat16() {
    check("tiny_bf16", 5e-2, 5e-2);
}

/// Taking turns piece by piece with other settings changes nothing of a setting's own losses, and
/// the reference's divergence from itself is zero.
#[test]
fn settings_read_together_give_what_each_gives_alone() {
    let reference = reference();
    let tokens: Vec<u32> = numbers(&reference["tokens"]).iter().map(|&t| t as u32).collect();
    let served = load("tiny_f32").unwrap();
    let layers = served.layers();
    let settings = [Setting::plain(), Setting::plain(), Setting::parse("4:g32", 64).unwrap()];
    let together = score_window(&served.model, &layers, &tokens, 48, &settings).unwrap();
    for (i, setting) in settings.iter().enumerate() {
        let alone = score_window(&served.model, &layers, &tokens, 48, std::slice::from_ref(setting)).unwrap();
        assert_eq!(together[i].losses, alone[0].losses, "setting {i}");
    }
    assert!(together[0].divergence.is_empty());
    assert!(together[1].divergence.iter().all(|&d| d.abs() < 1e-6), "{:?}", together[1].divergence);
    assert!(together[1].same_top.iter().all(|&s| s));
    assert!(together[2].divergence.iter().any(|&d| d > 0.0));
}
