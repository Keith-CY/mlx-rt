//! The registry on the small models of `tests/qwen35/reference` and `tests/gemma4/reference`:
//! each checkpoint goes to the loader of its `model_type`, and what a loader gives is the model
//! built by hand, with the same fingerprint (the names of its blocks in a cache); a loader of
//! another crate is registered beside this crate's, or in place of one.
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use mlx_rt::serve::BatchModel;
use mlx_rt::{memory, weights_fingerprint, Error, Parameters, Params};
use mlx_rt_models::gemma4::vision::{Vision, VisionConfig};
use mlx_rt_models::{gemma4, qwen35, Checkpoint, ImageTokens, LoadOptions, Loaded, Registry};

const QWEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen35/reference/tiny_f32.safetensors");
const ADAPTERS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen35/reference/adapters");
const GEMMA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/gemma4/reference/text_f32.safetensors");
const GEMMA_VISION: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/gemma4/reference/vision_f32.safetensors");

fn failure(loaded: mlx_rt::Result<Loaded>) -> String {
    loaded.err().expect("the load failed").to_string()
}

/// Called first by every test that loads: a buffer MLX keeps in its cache can be larger than the
/// array it is reused for, and the bytes of two loads of the same model are compared here.
fn without_the_cache() {
    memory::set_cache_limit(0).unwrap();
}

/// The `model_type`s of the architectures compiled in, in the registry's order.
fn builtin_types() -> Vec<&'static str> {
    let mut types = Vec::new();
    if cfg!(feature = "embedding_gemma2") {
        types.push("embedding_gemma2");
    }
    types.extend(["gemma4", "gemma4_text", "prism_hadamard_qwen35", "qwen3_5", "qwen3_5_text"]);
    if cfg!(feature = "qwen3_asr") {
        types.push("qwen3_asr");
    }
    if cfg!(feature = "qwen4") {
        types.extend(["qwen4_exp", "qwen4_moe", "qwen4_moe_text"]);
    }
    types
}

#[test]
fn builtin_has_every_model_type_of_both() {
    let registry = Registry::builtin();
    let types: Vec<&str> = registry.model_types().collect();
    assert_eq!(types, builtin_types());
    assert_eq!(qwen35::MODEL_TYPES, ["qwen3_5", "qwen3_5_text", "prism_hadamard_qwen35"]);
    assert_eq!(gemma4::MODEL_TYPES, ["gemma4", "gemma4_text"]);
    assert!(Registry::new().model_types().next().is_none());
}

#[test]
fn qwen_is_the_model_built_by_hand() {
    without_the_cache();
    let loaded = Registry::builtin().load(QWEN, &LoadOptions::default()).unwrap();
    assert!(loaded.vision.is_none());
    assert!(loaded.adapters.is_empty());

    let checkpoint = Checkpoint::open(QWEN).unwrap();
    assert_eq!(checkpoint.model_type, "qwen3_5");
    let config = qwen35::model::Config::from_json(&checkpoint.config).unwrap();
    let model = qwen35::model::Model::new(&config, &checkpoint.params).unwrap();
    checkpoint.params.finish().unwrap();
    model.eval().unwrap();
    let by_hand = qwen35::served::Served::new(model, weights_fingerprint(QWEN).unwrap()).unwrap();

    let model = &loaded.model;
    assert_eq!(model.fingerprint(), by_hand.fingerprint());
    assert_eq!(model.weight_bytes(), by_hand.weight_bytes());
    assert_eq!(model.layers().len(), by_hand.layers().len());
    assert!(model.keeps_state_inside() && model.settles_state());
}

#[test]
fn qwen_loads_the_adapters_asked_for() {
    without_the_cache();
    let options = LoadOptions {
        adapters: vec![
            ("lora".into(), PathBuf::from(ADAPTERS).join("lora")),
            ("dora".into(), PathBuf::from(ADAPTERS).join("dora")),
        ],
    };
    let loaded = Registry::builtin().load(QWEN, &options).unwrap();
    let names: Vec<&str> = loaded.adapters.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(names, ["lora", "dora"]);
    assert_eq!(loaded.adapters[1].dir, PathBuf::from(ADAPTERS).join("dora"));
    assert!(loaded.adapters.iter().all(|a| a.bytes > 0));

    let missing = LoadOptions { adapters: vec![("none".into(), PathBuf::from(ADAPTERS).join("none"))] };
    let error = failure(Registry::builtin().load(QWEN, &missing));
    assert!(error.starts_with("adapter none: "), "{error}");
}

#[test]
fn gemma_with_and_without_its_tower() {
    without_the_cache();
    let registry = Registry::builtin();
    let text = registry.load(GEMMA, &LoadOptions::default()).unwrap();
    assert!(text.vision.is_none());
    assert!(!text.model.keeps_state_inside() && !text.model.settles_state());

    let loaded = registry.load(GEMMA_VISION, &LoadOptions::default()).unwrap();
    let vision = loaded.vision.as_ref().expect("the checkpoint has a vision tower");
    let checkpoint = Checkpoint::open(GEMMA_VISION).unwrap();
    assert_eq!(checkpoint.model_type, "gemma4");
    let config = VisionConfig::from_json(&checkpoint.config).unwrap().unwrap();
    let tokens =
        ImageTokens { image: config.image_token, begin: config.begin_image_token, end: config.end_image_token };
    assert_eq!(vision.reader.tokens(), tokens);

    // the tower's weights are counted with the model's
    let model =
        gemma4::model::Model::new(&gemma4::model::Config::from_json(&checkpoint.config).unwrap(), &checkpoint.params)
            .unwrap();
    let tower = Vision::new(&config, &checkpoint.params).unwrap();
    model.eval().unwrap();
    tower.eval().unwrap();
    let text_alone = gemma4::served::Served::new(model, weights_fingerprint(GEMMA_VISION).unwrap()).unwrap();
    let text_bytes = text_alone.weight_bytes();
    let by_hand = text_alone.with_more_weights(&tower).unwrap();
    assert_eq!(loaded.model.fingerprint(), by_hand.fingerprint());
    assert_eq!(loaded.model.weight_bytes(), by_hand.weight_bytes());
    assert!(by_hand.weight_bytes() > text_bytes);

    let options = LoadOptions { adapters: vec![("lora".into(), PathBuf::from(ADAPTERS).join("lora"))] };
    assert_eq!(failure(registry.load(GEMMA, &options)), "adapter lora: adapters are served for Qwen3.5 only");
}

#[test]
fn a_model_type_without_a_loader() {
    without_the_cache();
    let checkpoint = |model_type: &str| Checkpoint {
        path: PathBuf::from("somewhere"),
        config: format!(r#"{{"model_type": "{model_type}"}}"#),
        model_type: model_type.to_string(),
        params: Params::new(Default::default()),
    };
    let registry = Registry::builtin();
    let error = registry.load_checkpoint(checkpoint("llama"), &LoadOptions::default()).err().unwrap().to_string();
    assert_eq!(
        error,
        format!("somewhere: no loader for model_type llama (there are loaders for: {})", builtin_types().join(", "))
    );
    let error = registry.load_checkpoint(checkpoint(""), &LoadOptions::default()).err().unwrap().to_string();
    assert_eq!(error, "somewhere: the configuration has no model_type");
    assert!(failure(Registry::new().load(QWEN, &LoadOptions::default())).contains("no loader for model_type qwen3_5"));
}

#[test]
fn a_loader_of_another_crate() {
    without_the_cache();
    // one that keeps a note of what it loads, and leaves the rest to this crate's
    let seen = Arc::new(Mutex::new(Vec::new()));
    let note = seen.clone();
    let mine = move |checkpoint: Checkpoint, options: &LoadOptions| {
        note.lock().unwrap().push(checkpoint.model_type.clone());
        qwen35::load(checkpoint, options)
    };

    // beside the built-in ones, under a model_type of its own: here the small model's, renamed
    let mut registry = Registry::builtin();
    assert!(registry.register("mine", mine.clone()).is_none());
    let checkpoint = Checkpoint { model_type: "mine".into(), ..Checkpoint::open(QWEN).unwrap() };
    registry.load_checkpoint(checkpoint, &LoadOptions::default()).unwrap();
    assert_eq!(*seen.lock().unwrap(), ["mine"]);

    // in place of a built-in one
    assert!(registry.register("qwen3_5", mine).is_some());
    registry.load(QWEN, &LoadOptions::default()).unwrap();
    assert_eq!(*seen.lock().unwrap(), ["mine", "qwen3_5"]);
    registry.load(GEMMA, &LoadOptions::default()).unwrap();
    assert_eq!(seen.lock().unwrap().len(), 2);

    // a loader's own failure is the load's
    registry.register("qwen3_5", |_: Checkpoint, _: &LoadOptions| Err(Error::new("not today")));
    assert_eq!(failure(registry.load(QWEN, &LoadOptions::default())), "not today");
}
