use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rt::{
    dequantize, quantize, random, save_safetensors, Array, Dtype, Embedding, Linear, Parameters, Params, Quantization,
    QuantizationConfig,
};

const FOUR_BITS: Quantization = Quantization::Affine { group_size: 64, bits: 4 };
const EIGHT_BITS: Quantization = Quantization::Affine { group_size: 64, bits: 8 };

/// A directory of this test's own under the system's temporary one, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-rt-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn normal(shape: &[i32], seed: u64) -> Array {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed).unwrap())).unwrap()
}

/// The largest absolute difference between two arrays of one shape.
fn worst(a: &Array, b: &Array) -> f32 {
    assert_eq!(a.shape(), b.shape());
    let (a, b) = (a.astype(Dtype::Float32).unwrap(), b.astype(Dtype::Float32).unwrap());
    a.sub(&b).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap()
}

fn ones(shape: &[i32]) -> Array {
    Array::ones(shape, Dtype::Float32).unwrap()
}

/// A checkpoint of the given names, every array a vector of two ones.
fn named(names: &[&str]) -> HashMap<String, Array> {
    names.iter().map(|name| (name.to_string(), ones(&[2]))).collect()
}

/// Puts a layer packed with `scheme` under `path`, and returns the matrix the packing stands for.
fn insert_packed(arrays: &mut HashMap<String, Array>, path: &str, w: &Array, scheme: Quantization) -> Array {
    let (packed, scales, biases) = quantize(w, scheme).unwrap();
    let unpacked = dequantize(&packed, &scales, biases.as_ref(), scheme).unwrap();
    arrays.insert(format!("{path}.weight"), packed);
    arrays.insert(format!("{path}.scales"), scales);
    if let Some(biases) = biases {
        arrays.insert(format!("{path}.biases"), biases);
    }
    unpacked
}

#[test]
fn arrays_are_taken_by_path_and_what_is_left_is_reported() {
    let params = Params::new(named(&[
        "model.norm.weight",
        "model.layers.0.proj.weight",
        "model.layers.0.proj.bias",
        "model.layers.1.proj.weight",
        "model.layers.10.proj.weight",
        "tower.patch.weight",
        "tower.patch.bias",
        "towering",
    ]));
    assert_eq!(params.path(), "");
    let model = params.sub("model");
    assert_eq!(model.path(), "model");
    let layers = model.sub("layers");
    let first = layers.sub(0).sub("proj");
    assert_eq!(first.path(), "model.layers.0.proj");
    // a path of several steps is the same view
    assert_eq!(params.sub("model.layers.0").sub("proj").path(), first.path());

    assert!(first.contains("weight"));
    assert_eq!(first.take("weight").unwrap().shape(), vec![2]);
    assert!(!first.contains("weight"));
    // every view sees that it is gone
    assert!(!params.contains("model.layers.0.proj.weight"));
    assert_eq!(first.take("weight").unwrap_err().message(), "model.layers.0.proj.weight was already taken");
    assert_eq!(
        first.take("scales").unwrap_err().message(),
        "the checkpoint has no array named model.layers.0.proj.scales"
    );
    assert_eq!(
        layers.sub(7).take("proj.weight").unwrap_err().message(),
        "the checkpoint has no array named model.layers.7.proj.weight"
    );
    assert!(first.take_optional("scales").is_none());
    assert!(first.take_optional("bias").is_some());
    assert!(first.take_optional("bias").is_none());

    // layer 1 is not layer 10, and a name is below a path only at a dot
    assert_eq!(layers.sub(1).names(), ["model.layers.1.proj.weight"]);
    assert_eq!(params.sub("tower").names(), ["tower.patch.bias", "tower.patch.weight"]);
    // an array is at its own path
    assert_eq!(params.sub("towering").names(), ["towering"]);
    assert_eq!(params.sub("towering").take("").unwrap().shape(), vec![2]);

    // a subtree that was emptied is finished; one that was not says what is left
    first.finish().unwrap();
    assert_eq!(layers.sub(1).finish().unwrap_err().message(), "1 array was not used: model.layers.1.proj.weight");
    let left = params.sub("").finish().unwrap_err();
    assert_eq!(
        left.message(),
        "5 arrays were not used: model.layers.1.proj.weight, model.layers.10.proj.weight, model.norm.weight, \
         tower.patch.bias, tower.patch.weight"
    );

    // what is ignored on purpose is not reported, and can still be taken
    params.ignore("tower");
    model.ignore("layers.10");
    assert!(params.sub("tower").finish().is_ok());
    assert_eq!(
        params.sub("").finish().unwrap_err().message(),
        "2 arrays were not used: model.layers.1.proj.weight, model.norm.weight"
    );
    assert!(params.take("tower.patch.bias").is_ok());
    model.take("norm.weight").unwrap();
    layers.take("1.proj.weight").unwrap();
    assert_eq!(params.names(), ["model.layers.10.proj.weight", "tower.patch.weight"]);
    params.finish().unwrap();
}

#[test]
fn a_long_list_of_leftovers_is_cut_short() {
    let names: Vec<String> = (0..30).map(|n| format!("extra.{n:02}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let message = Params::new(named(&names)).finish().unwrap_err().message().to_string();
    assert!(message.starts_with("30 arrays were not used: extra.00, extra.01, "), "{message}");
    assert!(message.ends_with("extra.19 and 10 more"), "{message}");
}

#[test]
fn a_model_directory_is_read_with_all_its_files_and_its_config() {
    let scratch = Scratch::new("params-dir");
    let none = HashMap::new();
    let mut first = HashMap::new();
    let w = normal(&[6, 128], 1);
    let unpacked = insert_packed(&mut first, "model.proj", &w, EIGHT_BITS);
    save_safetensors(scratch.0.join("model-00001-of-00002.safetensors"), &first, &none).unwrap();
    let second = HashMap::from([("model.norm.weight".to_string(), ones(&[6]))]);
    save_safetensors(scratch.0.join("model-00002-of-00002.safetensors"), &second, &none).unwrap();
    std::fs::write(scratch.0.join("notes.txt"), "not weights").unwrap();

    // without a config.json nothing says how the layer is packed
    let params = Params::from_dir(&scratch.0).unwrap();
    assert_eq!(params.names(), ["model.norm.weight", "model.proj.biases", "model.proj.scales", "model.proj.weight"]);
    assert_eq!(params.sub("model.proj").quantization().unwrap(), None);
    let undeclared = Linear::load(&params.sub("model.proj")).err().unwrap();
    assert_eq!(
        undeclared.message(),
        "model.proj has scales, so it is quantized, but no quantization was declared for it"
    );

    std::fs::write(
        scratch.0.join("config.json"),
        r#"{"hidden_size": 128, "quantization": {"group_size": 64, "bits": 8}}"#,
    )
    .unwrap();
    let params = Params::from_dir(&scratch.0).unwrap();
    let proj = Linear::load(&params.sub("model.proj")).unwrap();
    assert_eq!(proj.quantization(), Some(EIGHT_BITS));
    let x = normal(&[3, 128], 2);
    let off = worst(&proj.forward(&x).unwrap(), &x.matmul(&unpacked.transpose().unwrap()).unwrap());
    assert!(off <= 1e-4, "the layer read from the directory is off by {off}");
    assert_eq!(params.take("model.norm.weight").unwrap().to_vec_f32().unwrap(), vec![1.0; 6]);
    params.finish().unwrap();

    // the same files by name
    let files =
        [scratch.0.join("model-00002-of-00002.safetensors"), scratch.0.join("model-00001-of-00002.safetensors")];
    assert_eq!(Params::load(&files).unwrap().names().len(), 4);
    // a name in two files
    save_safetensors(scratch.0.join("again.safetensors"), &second, &none).unwrap();
    let twice = Params::from_dir(&scratch.0).err().unwrap();
    assert!(twice.message().starts_with("model.norm.weight is in "), "{twice}");

    // a directory with no weights, and one that is not there
    let empty = Scratch::new("params-empty");
    assert!(Params::from_dir(&empty.0).err().unwrap().message().ends_with("has no .safetensors file"));
    assert!(Params::from_dir(empty.0.join("missing")).is_err());
    // a config that is not JSON
    std::fs::write(scratch.0.join("config.json"), "{").unwrap();
    std::fs::remove_file(scratch.0.join("again.safetensors")).unwrap();
    assert!(Params::from_dir(&scratch.0).err().unwrap().message().starts_with("config.json: "));
}

/// A model directory packed the way a mixed-precision conversion packs a large checkpoint: 3 bits
/// by default, and entries of 4 to 8 bits in groups of 32, 64 and 128 for the layers that differ,
/// the same entries a second time under the older key. Every layer is read with its own packing
/// from the files and multiplies like the matrix it stands for.
#[test]
fn a_mixed_precision_directory_gives_every_layer_its_own_packing() {
    let packings: [(&str, i32, i32); 7] = [
        ("model.layers.0.mlp.experts", 3, 64),
        ("model.layers.0.mlp.shared.up_proj", 8, 128),
        ("model.layers.0.attn.q_proj", 5, 64),
        ("model.layers.0.attn.o_proj", 4, 64),
        ("model.embed_tokens", 8, 64),
        ("lm_head", 6, 64),
        ("model.layers.0.table", 4, 32),
    ];
    let scratch = Scratch::new("params-mixed");
    let mut arrays = HashMap::new();
    let mut unpacked = HashMap::new();
    let mut entries = serde_json::Map::new();
    for (seed, (path, bits, group_size)) in packings.into_iter().enumerate() {
        let scheme = Quantization::Affine { group_size, bits };
        // bfloat16, as checkpoints store their scales and biases
        let w = normal(&[6, 256], seed as u64 + 1).astype(Dtype::Bfloat16).unwrap();
        unpacked.insert(path, (insert_packed(&mut arrays, path, &w, scheme), scheme));
        entries.insert(path.to_string(), serde_json::json!({"group_size": group_size, "bits": bits}));
    }
    // the experts are the bulk of such a checkpoint and take the default
    entries.remove("model.layers.0.mlp.experts");
    entries.extend(serde_json::json!({"group_size": 64, "bits": 3, "mode": "affine"}).as_object().unwrap().clone());
    let config = serde_json::json!({"quantization": entries.clone(), "quantization_config": entries});
    save_safetensors(scratch.0.join("model.safetensors"), &arrays, &HashMap::new()).unwrap();
    std::fs::write(scratch.0.join("config.json"), config.to_string()).unwrap();

    let params = Params::from_dir(&scratch.0).unwrap();
    let x = normal(&[3, 256], 20).astype(Dtype::Bfloat16).unwrap();
    for (path, (unpacked, scheme)) in &unpacked {
        let view = params.sub(path);
        assert_eq!(view.quantization().unwrap(), Some(*scheme), "{path}");
        let expected = x.matmul(&unpacked.transpose().unwrap()).unwrap();
        if path.ends_with("embed_tokens") || path.ends_with("table") {
            let table = Embedding::load(&view).unwrap();
            assert_eq!(table.quantization(), Some(*scheme));
            let ids = Array::from_slice(&[4u32, 4, 0], &[3]).unwrap();
            assert_eq!(worst(&table.rows(&ids).unwrap(), &unpacked.take(&ids, 0).unwrap()), 0.0, "{path}");
            let off = worst(&table.as_linear(&x).unwrap(), &expected);
            assert!(off <= 0.5, "{path} as a head is off by {off}");
        } else {
            let layer = Linear::load(&view).unwrap();
            assert_eq!(layer.quantization(), Some(*scheme));
            // bfloat16 results of the order of ten, which have a sixteenth as their last place
            let off = worst(&layer.forward(&x).unwrap(), &expected);
            assert!(off <= 0.5, "{path} is off by {off}");
        }
    }
    params.finish().unwrap();

    // a layer whose entry is missing is read with the default and refused: its rows do not have
    // the length 3 bits in groups of 64 give
    let mut entries = entries_without(&config, "lm_head");
    let partial = serde_json::json!({ "quantization": entries.clone() }).to_string();
    let params = Params::from_dir(&scratch.0)
        .unwrap()
        .with_quantization(QuantizationConfig::from_config_json(&partial).unwrap());
    let refused = Linear::load(&params.sub("lm_head")).err().unwrap();
    assert!(refused.message().contains("does config.json give this layer's group size and bits?"), "{refused}");
    // 7 bits is not a packing MLX has: the entry is read, and using the layer is what fails
    entries.insert("lm_head".into(), serde_json::json!({"group_size": 64, "bits": 7}));
    let odd = serde_json::json!({ "quantization": entries }).to_string();
    let params =
        Params::from_dir(&scratch.0).unwrap().with_quantization(QuantizationConfig::from_config_json(&odd).unwrap());
    assert!(Linear::load(&params.sub("lm_head")).is_err());
}

/// The `quantization` entry of `config` without the entry of one layer.
fn entries_without(config: &serde_json::Value, path: &str) -> serde_json::Map<String, serde_json::Value> {
    let mut entries = config["quantization"].as_object().unwrap().clone();
    entries.remove(path).unwrap();
    entries
}

#[test]
fn the_quantization_entry_gives_a_default_and_layers_of_their_own() {
    // as mlx-lm writes it for a mixed-precision conversion
    let config = QuantizationConfig::from_config_json(
        r#"{
            "model_type": "any",
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "model.embed_tokens": {"group_size": 32, "bits": 8},
                "model.layers.0.mlp.down_proj": {"group_size": 64, "bits": 6, "mode": "affine"},
                "model.layers.1.mlp.down_proj": {"mode": "mxfp4"},
                "model.layers.2.mlp.down_proj": {"mode": "nvfp4", "bits": 4, "group_size": 16},
                "model.layers.3.mlp.down_proj": {"mode": "mxfp8", "quantize_input": false}
            },
            "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"}
        }"#,
    )
    .unwrap();
    let of = |path: &str| config.for_path(path).unwrap().unwrap();
    assert_eq!(of("model.layers.0.mlp.up_proj"), FOUR_BITS);
    assert_eq!(of("anything.else"), FOUR_BITS);
    assert_eq!(of("model.embed_tokens"), Quantization::Affine { group_size: 32, bits: 8 });
    assert_eq!(of("model.layers.0.mlp.down_proj"), Quantization::Affine { group_size: 64, bits: 6 });
    assert_eq!(of("model.layers.1.mlp.down_proj"), Quantization::Mxfp4);
    assert_eq!(of("model.layers.2.mlp.down_proj"), Quantization::Nvfp4);
    assert_eq!(of("model.layers.3.mlp.down_proj"), Quantization::Mxfp8);
    // an entry is for its own path, not for what is below or beside it
    assert_eq!(of("model.embed_tokens.weight"), FOUR_BITS);

    // the numbers a mode has when none are given
    let defaults = |mode: &str| {
        let text = format!(r#"{{"quantization": {{"mode": "{mode}"}}}}"#);
        QuantizationConfig::from_config_json(&text).unwrap().for_path("layer").unwrap().unwrap()
    };
    assert_eq!(defaults("affine"), FOUR_BITS);
    assert_eq!((defaults("mxfp4").group_size(), defaults("mxfp4").bits()), (32, 4));
    assert_eq!((defaults("mxfp8").group_size(), defaults("mxfp8").bits()), (32, 8));
    assert_eq!((defaults("nvfp4").group_size(), defaults("nvfp4").bits()), (16, 4));

    // no entry: plain weights
    for text in [r#"{"hidden_size": 8}"#, r#"{"quantization": null}"#] {
        let config = QuantizationConfig::from_config_json(text).unwrap();
        assert_eq!(config, QuantizationConfig::none());
        assert_eq!(config.for_path("layer").unwrap(), None);
    }

    // `true` and `false` instead of an entry, as some conversions write them for the layers their
    // rule was asked about: the default, and not quantized
    let config = QuantizationConfig::from_config_json(
        r#"{"quantization": {"group_size": 64, "bits": 4, "model.norm": false, "model.head": true,
            "model.embed": {"bits": 8}}}"#,
    )
    .unwrap();
    assert_eq!(config.for_path("model.norm").unwrap(), None);
    assert_eq!(config.for_path("model.head").unwrap(), Some(FOUR_BITS));
    assert_eq!(config.for_path("model.embed").unwrap(), Some(EIGHT_BITS));
    assert_eq!(config.for_path("model.other").unwrap(), Some(FOUR_BITS));
    // a layer declared plain that has scales all the same is refused when it is loaded
    let (weight, scales, biases) = quantize(&normal(&[4, 64], 3), FOUR_BITS).unwrap();
    let arrays = HashMap::from([
        ("model.norm.weight".to_string(), weight),
        ("model.norm.scales".to_string(), scales),
        ("model.norm.biases".to_string(), biases.unwrap()),
    ]);
    let refused = Linear::load(&Params::new(arrays).with_quantization(config).sub("model.norm")).err().unwrap();
    assert!(refused.message().contains("no quantization was declared for it"), "{refused}");
    // anything else in the place of an entry is malformed
    for odd in ["3", "\"affine\"", "[4]", "null"] {
        let text = format!(r#"{{"quantization": {{"bits": 4, "model.head": {odd}}}}}"#);
        let error = QuantizationConfig::from_config_json(&text).unwrap_err();
        assert!(error.message().contains("not the entry of a layer"), "{error}");
    }

    // built by hand
    let config = QuantizationConfig::uniform(FOUR_BITS).with_layer("head", EIGHT_BITS);
    assert_eq!(config.for_path("head").unwrap(), Some(EIGHT_BITS));
    assert_eq!(config.for_path("body").unwrap(), Some(FOUR_BITS));
}

#[test]
fn what_the_config_asks_for_and_is_not_read_is_an_error_for_the_layer_that_needs_it() {
    let config = QuantizationConfig::from_config_json(
        r#"{"quantization": {
            "group_size": 64, "bits": 4,
            "a": {"mode": "nvfp4", "global_scale": true},
            "b": {"mode": "nvfp4", "quantize_input": true},
            "c": {"mode": "ternary", "bits": 2},
            "d": {"mode": "mxfp4", "bits": 8},
            "e": {"mode": "mxfp8", "group_size": 64}
        }}"#,
    )
    .unwrap();
    // the layers the model does use are not affected
    assert_eq!(config.for_path("other").unwrap(), Some(FOUR_BITS));
    let why = |path: &str| config.for_path(path).unwrap_err().message().to_string();
    // a scale for each matrix of a stack goes with nvfp4, and is read with the stack
    assert_eq!(config.for_path("a").unwrap(), Some(Quantization::Nvfp4));
    assert_eq!(
        why("b"),
        "the quantization of b: quantize_input is set, and layers that quantize their input are not read"
    );
    assert_eq!(why("c"), "the quantization of c: mode \"ternary\" is not one of affine, mxfp4, mxfp8, nvfp4");
    assert_eq!(
        why("d"),
        "the quantization of d: mode mxfp4 with group size 32 and 8 bits; it has group size 32 and 4 bits"
    );
    assert_eq!(
        why("e"),
        "the quantization of e: mode mxfp8 with group size 64 and 8 bits; it has group size 32 and 8 bits"
    );

    // a default that is not read fails every layer without an entry of its own
    let config =
        QuantizationConfig::from_config_json(r#"{"quantization": {"mode": "bitnet", "x": {"bits": 8}}}"#).unwrap();
    assert!(config.for_path("layer").is_err());
    assert_eq!(config.for_path("x").unwrap(), Some(EIGHT_BITS));

    // layers that quantize their input, switched on for the whole model
    let config = QuantizationConfig::from_config_json(
        r#"{"quantize_activations": true, "quantization": {"mode": "nvfp4", "x": {"mode": "mxfp8"}}}"#,
    )
    .unwrap();
    assert!(config.for_path("layer").unwrap_err().message().contains("quantize_activations"));
    assert!(config.for_path("x").unwrap_err().message().contains("quantize_activations"));

    // a config that is malformed is an error at once
    for text in [
        "not json",
        r#"{"quantization": 4}"#,
        r#"{"quantization": {"bits": "four"}}"#,
        r#"{"quantization": {"bits": 0}}"#,
        r#"{"quantization": {"group_size": 64.5}}"#,
        r#"{"quantization": {"mode": 4}}"#,
        r#"{"quantization": {"bits": 4, "model.head": true}}"#,
        r#"{"quantization": {"bits": 4, "model.head": {"bits": -4}}}"#,
    ] {
        let failed = QuantizationConfig::from_config_json(text).unwrap_err();
        assert!(failed.message().starts_with("config.json: "), "{text}: {failed}");
    }
    let failed = QuantizationConfig::from_config_json(r#"{"quantization": {"model.head": {"bits": -4}}}"#).unwrap_err();
    assert!(failed.message().ends_with("(in the entry of model.head)"), "{failed}");
}

#[test]
fn a_linear_layer_is_plain_or_quantized_as_the_checkpoint_has_it() {
    let w = normal(&[6, 128], 1);
    let bias = normal(&[6], 2);
    let x = normal(&[2, 3, 128], 3);

    let mut arrays = HashMap::new();
    arrays.insert("plain.weight".to_string(), w.clone());
    arrays.insert("biased.weight".to_string(), w.clone());
    arrays.insert("biased.bias".to_string(), bias.clone());
    let unpacked4 = insert_packed(&mut arrays, "four", &w, FOUR_BITS);
    let unpacked8 = insert_packed(&mut arrays, "eight", &w, EIGHT_BITS);
    arrays.insert("eight.bias".to_string(), bias.clone());
    // the default is 4 bits; the 8-bit layer has an entry of its own
    let config = QuantizationConfig::uniform(FOUR_BITS).with_layer("eight", EIGHT_BITS);
    let params = Params::new(arrays).with_quantization(config);

    let product = |w: &Array| x.matmul(&w.transpose().unwrap()).unwrap();

    let plain = Linear::load(&params.sub("plain")).unwrap();
    assert_eq!(plain.quantization(), None);
    assert_eq!(plain.names(), ["weight"]);
    assert_eq!(plain.forward(&x).unwrap().shape(), vec![2, 3, 6]);
    assert_eq!(worst(&plain.forward(&x).unwrap(), &product(&w)), 0.0);

    let biased = Linear::load(&params.sub("biased")).unwrap();
    assert_eq!(biased.names(), ["weight", "bias"]);
    assert_eq!(worst(&biased.forward(&x).unwrap(), &product(&w).add(&bias).unwrap()), 0.0);

    let four = Linear::load(&params.sub("four")).unwrap();
    assert_eq!(four.quantization(), Some(FOUR_BITS));
    assert_eq!(four.names(), ["weight", "scales", "biases"]);
    let off = worst(&four.forward(&x).unwrap(), &product(&unpacked4));
    assert!(off <= 1e-4, "the 4-bit layer is off by {off}");
    // 6 rows: 16 packed words, 2 scales and 2 biases each
    assert_eq!(four.bytes(), 6 * (16 + 2 + 2) * 4);

    let eight = Linear::load(&params.sub("eight")).unwrap();
    assert_eq!(eight.quantization(), Some(EIGHT_BITS));
    assert_eq!(eight.names(), ["weight", "scales", "biases", "bias"]);
    let off = worst(&eight.forward(&x).unwrap(), &product(&unpacked8).add(&bias).unwrap());
    assert!(off <= 1e-4, "the 8-bit layer is off by {off}");
    // and close to the layer that was packed, which 4 bits are not
    let off = worst(&eight.forward(&x).unwrap(), &product(&w).add(&bias).unwrap());
    assert!(off <= 0.5, "the 8-bit layer is off the original by {off}");

    params.finish().unwrap();

    // built from arrays directly
    let (packed, scales, biases) = quantize(&w, FOUR_BITS).unwrap();
    let direct = Linear::quantized(packed, scales, biases, Some(bias.clone()), FOUR_BITS).unwrap();
    assert_eq!(worst(&direct.forward(&x).unwrap(), &four.forward(&x).unwrap().add(&bias).unwrap()), 0.0);
    let direct = Linear::new(w.clone(), Some(bias.clone()));
    assert_eq!(worst(&direct.forward(&x).unwrap(), &biased.forward(&x).unwrap()), 0.0);
}

#[test]
fn a_layer_packed_otherwise_than_declared_is_refused() {
    let w = normal(&[6, 128], 1);
    let load = |packed_as: Quantization, declared: Quantization| {
        let mut arrays = HashMap::new();
        insert_packed(&mut arrays, "model.proj", &w, packed_as);
        let params = Params::new(arrays).with_quantization(QuantizationConfig::uniform(declared));
        Linear::load(&params.sub("model.proj")).map(|_| ()).map_err(|e| e.message().to_string())
    };
    load(FOUR_BITS, FOUR_BITS).unwrap();
    // 8 bits read as 4: the weight says rows of 256, the scales rows of 128
    let wrong = load(EIGHT_BITS, FOUR_BITS).unwrap_err();
    assert!(
        wrong.starts_with("model.proj is not packed as Affine { group_size: 64, bits: 4 }: a weight of shape [6, 32]"),
        "{wrong}"
    );
    assert!(wrong.contains("config.json"), "{wrong}");
    assert!(load(FOUR_BITS, EIGHT_BITS).is_err());
    assert!(load(FOUR_BITS, Quantization::Affine { group_size: 32, bits: 4 }).is_err());
    assert!(load(Quantization::Affine { group_size: 32, bits: 4 }, FOUR_BITS).is_err());
    // a float format read as affine and the other way round: the scales have another element type
    let wrong = load(Quantization::Mxfp4, Quantization::Affine { group_size: 32, bits: 4 }).unwrap_err();
    assert!(wrong.contains("its scales have elements of"), "{wrong}");
    assert!(load(Quantization::Affine { group_size: 32, bits: 4 }, Quantization::Mxfp4).is_err());
    // two float formats that differ in the group size or the bits
    assert!(load(Quantization::Mxfp4, Quantization::Nvfp4).is_err());
    assert!(load(Quantization::Mxfp4, Quantization::Mxfp8).is_err());

    // scales next to a weight that is not packed
    let arrays = HashMap::from([("proj.weight".to_string(), w.clone()), ("proj.scales".to_string(), ones(&[6, 2]))]);
    let params = Params::new(arrays).with_quantization(QuantizationConfig::uniform(FOUR_BITS));
    let wrong = Linear::load(&params.sub("proj")).err().unwrap();
    assert!(wrong.message().contains("not packed uint32"), "{wrong}");

    // affine without its biases
    let mut arrays = HashMap::new();
    insert_packed(&mut arrays, "proj", &w, FOUR_BITS);
    arrays.remove("proj.biases");
    let params = Params::new(arrays).with_quantization(QuantizationConfig::uniform(FOUR_BITS));
    assert!(Linear::load(&params.sub("proj")).err().unwrap().message().ends_with("it has no biases"));

    // a layer whose entry declares what the checkpoint does not have fails by name; its neighbour loads
    let mut arrays = HashMap::new();
    insert_packed(&mut arrays, "a", &w, Quantization::Nvfp4);
    insert_packed(&mut arrays, "b", &w, FOUR_BITS);
    let config = QuantizationConfig::from_config_json(
        r#"{"quantization": {"group_size": 64, "bits": 4, "a": {"mode": "nvfp4", "global_scale": true}}}"#,
    )
    .unwrap();
    let params = Params::new(arrays).with_quantization(config);
    assert!(Linear::load(&params.sub("a")).err().unwrap().message().contains("declares a global_scale for a"));
    Linear::load(&params.sub("b")).unwrap();

    // a layer that is not there at all
    assert_eq!(Linear::load(&params.sub("c")).err().unwrap().message(), "the checkpoint has no array named c.weight");
}

#[test]
fn the_float_formats_load_and_multiply_like_their_unpacked_matrix() {
    let w = normal(&[6, 128], 1);
    let x = normal(&[3, 128], 2);
    let ids = Array::from_i32(&[5, 0, 5], &[3]).unwrap();
    for (name, scheme, tolerance) in [
        ("mxfp4", Quantization::Mxfp4, 5e-2),
        ("mxfp8", Quantization::Mxfp8, 5e-2),
        ("nvfp4", Quantization::Nvfp4, 5e-2),
    ] {
        let mut arrays = HashMap::new();
        let unpacked = insert_packed(&mut arrays, "proj", &w, scheme);
        let table_unpacked = insert_packed(&mut arrays, "table", &w, scheme);
        let config = QuantizationConfig::from_config_json(&format!(r#"{{"quantization": {{"mode": "{name}"}}}}"#));
        let params = Params::new(arrays).with_quantization(config.unwrap());

        let proj = Linear::load(&params.sub("proj")).unwrap();
        assert_eq!(proj.quantization(), Some(scheme));
        assert_eq!(proj.names(), ["weight", "scales"], "{name}");
        let plain = x.matmul(&unpacked.astype(Dtype::Float32).unwrap().transpose().unwrap()).unwrap();
        let off = worst(&proj.forward(&x).unwrap(), &plain);
        println!("params | {name} | x @ W^T against the unpacked matrix | {off:e}");
        assert!(off <= tolerance, "{name}: x @ W^T is off by {off}");

        let table = Embedding::load(&params.sub("table")).unwrap();
        let rows = table.rows(&ids).unwrap();
        assert_eq!(rows.shape(), vec![3, 128]);
        assert_eq!(worst(&rows, &table_unpacked.take(&ids, 0).unwrap()), 0.0, "{name}");
        params.finish().unwrap();
    }
}

#[test]
fn an_embedding_gives_rows_and_serves_as_a_tied_head() {
    // 10 tokens of 64 features
    let w = normal(&[10, 64], 1);
    let ids = Array::from_i32(&[3, 9, 0, 3], &[2, 2]).unwrap();
    let h = normal(&[2, 5, 64], 2);

    let mut arrays = HashMap::from([("plain.weight".to_string(), w.clone())]);
    let unpacked = insert_packed(&mut arrays, "packed", &w, FOUR_BITS);
    let params = Params::new(arrays).with_quantization(QuantizationConfig::uniform(FOUR_BITS));

    let plain = Embedding::load(&params.sub("plain")).unwrap();
    assert_eq!(plain.quantization(), None);
    assert_eq!(plain.names(), ["weight"]);
    let rows = plain.rows(&ids).unwrap();
    assert_eq!(rows.shape(), vec![2, 2, 64]);
    assert_eq!(worst(&rows, &w.take(&ids, 0).unwrap()), 0.0);
    let scores = plain.as_linear(&h).unwrap();
    assert_eq!(scores.shape(), vec![2, 5, 10]);
    assert_eq!(worst(&scores, &h.matmul(&w.transpose().unwrap()).unwrap()), 0.0);

    let packed = Embedding::load(&params.sub("packed")).unwrap();
    assert_eq!(packed.quantization(), Some(FOUR_BITS));
    assert_eq!(packed.names(), ["weight", "scales", "biases"]);
    let rows = packed.rows(&ids).unwrap();
    assert_eq!(rows.shape(), vec![2, 2, 64]);
    assert_eq!(worst(&rows, &unpacked.take(&ids, 0).unwrap()), 0.0);
    let off = worst(&packed.as_linear(&h).unwrap(), &h.matmul(&unpacked.transpose().unwrap()).unwrap());
    assert!(off <= 1e-4, "the packed table as a head is off by {off}");
    params.finish().unwrap();

    let (weight, scales, biases) = quantize(&w, FOUR_BITS).unwrap();
    let direct = Embedding::quantized(weight, scales, biases, FOUR_BITS).unwrap();
    assert_eq!(worst(&direct.rows(&ids).unwrap(), &rows), 0.0);
    assert_eq!(worst(&Embedding::new(w.clone()).rows(&ids).unwrap(), &w.take(&ids, 0).unwrap()), 0.0);
}

/// A model in miniature, with the kinds of field a real one has.
struct Block {
    norm: Array,
    proj: Linear,
    gate: Option<Linear>,
}

impl Parameters for Block {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.norm.parameters_under("norm.weight", visit);
        self.proj.parameters_under("proj", visit);
        self.gate.parameters_under("gate", visit);
    }
}

struct Tiny {
    embedding: Embedding,
    blocks: Vec<Block>,
    /// Something computed at load time, not in the checkpoint
    scale: Array,
}

impl Parameters for Tiny {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.embedding.parameters_under("embed", visit);
        self.blocks.parameters_under("blocks", visit);
        self.scale.parameters_under("scale", visit);
    }
}

#[test]
fn a_models_arrays_are_visited_with_their_names() {
    let mut arrays = HashMap::new();
    arrays.insert("embed.weight".to_string(), normal(&[10, 64], 1));
    for block in 0..2 {
        arrays.insert(format!("blocks.{block}.norm.weight"), ones(&[64]));
        insert_packed(&mut arrays, &format!("blocks.{block}.proj"), &normal(&[64, 64], 2), FOUR_BITS);
    }
    arrays.insert("blocks.1.gate.weight".to_string(), normal(&[64, 64], 3));
    arrays.insert("blocks.1.gate.bias".to_string(), normal(&[64], 4));
    let mut in_checkpoint: Vec<String> = arrays.keys().cloned().collect();
    in_checkpoint.sort();

    let params = Params::new(arrays).with_quantization(QuantizationConfig::uniform(FOUR_BITS));
    let load_block = |params: Params| Block {
        norm: params.take("norm.weight").unwrap(),
        proj: Linear::load(&params.sub("proj")).unwrap(),
        gate: params.contains("gate.weight").then(|| Linear::load(&params.sub("gate")).unwrap()),
    };
    let tiny = Tiny {
        embedding: Embedding::load(&params.sub("embed")).unwrap(),
        blocks: (0..2).map(|block| load_block(params.sub("blocks").sub(block))).collect(),
        // lazy until the model is evaluated
        scale: ones(&[1]).add(&ones(&[1])).unwrap(),
    };
    params.finish().unwrap();

    let names = tiny.names();
    assert_eq!(
        names,
        [
            "embed.weight",
            "blocks.0.norm.weight",
            "blocks.0.proj.weight",
            "blocks.0.proj.scales",
            "blocks.0.proj.biases",
            "blocks.1.norm.weight",
            "blocks.1.proj.weight",
            "blocks.1.proj.scales",
            "blocks.1.proj.biases",
            "blocks.1.gate.weight",
            "blocks.1.gate.bias",
            "scale",
        ]
    );
    // the names are the checkpoint's, plus what the model made itself
    let mut sorted: Vec<String> = names.iter().filter(|name| *name != "scale").cloned().collect();
    sorted.sort();
    assert_eq!(sorted, in_checkpoint);

    let arrays = tiny.arrays();
    assert_eq!(arrays.len(), names.len());
    assert_eq!(arrays[0].shape(), vec![10, 64]);
    assert_eq!(arrays[11].shape(), vec![1]);
    // float32 throughout, and uint32 for the packed elements: 4 bytes each
    let block = 64 + 64 * (8 + 1 + 1);
    assert_eq!(tiny.bytes(), 4 * (10 * 64 + 2 * block + 64 * 64 + 64 + 1));
    tiny.eval().unwrap();
    assert_eq!(tiny.scale.to_vec_f32().unwrap(), vec![2.0]);

    // the pieces on their own
    assert_eq!(tiny.blocks[0].names(), ["norm.weight", "proj.weight", "proj.scales", "proj.biases"]);
    assert_eq!(tiny.scale.names(), [""]);
    assert_eq!(None::<Linear>.names(), Vec::<String>::new());
    let pair = [ones(&[2]), ones(&[3])];
    assert_eq!(pair.names(), ["0", "1"]);
    assert_eq!(pair.bytes(), 20);
    let boxed: Box<dyn Parameters> = Box::new(Linear::new(ones(&[2, 2]), None));
    assert_eq!(boxed.names(), ["weight"]);
    let mut seen = Vec::new();
    boxed.parameters_under("head", &mut |name, array| seen.push((name.to_string(), array.shape())));
    assert_eq!(seen, [("head.weight".to_string(), vec![2, 2])]);
}
