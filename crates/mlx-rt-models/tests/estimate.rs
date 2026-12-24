//! What a checkpoint holds once loaded, told from the headers of its files, against the models
//! the loaders build of the small checkpoints of this crate's tests; and the errors of the check,
//! on checkpoints written here as headers with no weights behind them.
use std::path::{Path, PathBuf};

use mlx_rt::{Dtype, Parameters};
use mlx_rt_models::embedding_gemma2::{self, Towers};
use mlx_rt_models::estimate::is_under;
use mlx_rt_models::gemma4::vision::{Vision, VisionConfig};
use mlx_rt_models::{
    gemma4, qwen35, qwen3_asr, CheckError, Checkpoint, CheckpointFiles, Held, LoadEstimate, LoadOptions, Loaded,
    PartKind, Registry,
};
use serde_json::Value;

const QWEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen35/reference/tiny_f32.safetensors");
const QWEN_BF16: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen35/reference/tiny_bf16.safetensors");
const QWEN_TIED: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen35/reference/tiny_tied_f32.safetensors");
const ADAPTERS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen35/reference/adapters");
const GEMMA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/gemma4/reference/text_f32.safetensors");
const GEMMA_VISION: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/gemma4/reference/vision_bf16.safetensors");
const ASR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen3_asr/reference/tiny_q8.safetensors");
const EMBEDDING: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/embedding_gemma2/reference/tiny_f32.safetensors");
const EMBEDDING_AUDIO: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/embedding_gemma2/reference/tiny_audio_bf16.safetensors");

fn estimate(path: &str) -> LoadEstimate {
    Registry::builtin().estimate(path, &LoadOptions::default()).unwrap()
}

/// The bytes of the arrays of the part of `kind` held as `held`.
fn part(estimate: &LoadEstimate, kind: PartKind, held: Held) -> u64 {
    estimate.part(kind, held).map_or(0, |part| part.bytes)
}

#[test]
fn the_headers_are_the_arrays_loading_reads() {
    let files = CheckpointFiles::open(QWEN).unwrap();
    let checkpoint = Checkpoint::open(QWEN).unwrap();
    assert_eq!(files.model_type, checkpoint.model_type);
    assert_eq!(files.config, checkpoint.config);
    // the same names, the references of the tests left out of both
    let names: Vec<&str> = files.arrays.iter().map(|array| array.name.as_str()).collect();
    assert_eq!(names, checkpoint.params.names());
    assert!(!names.is_empty() && names.iter().all(|name| !name.starts_with("ref.")));
    // each array where the file has it, of the bytes its shape needs
    let size = std::fs::metadata(QWEN).unwrap().len();
    assert_eq!(files.file_bytes, size);
    for array in &files.arrays {
        assert_eq!(array.bytes, array.shape.iter().product::<u64>() * array.dtype.size() as u64, "{}", array.name);
        assert!(array.offset + array.bytes <= size && array.file == Path::new(QWEN), "{}", array.name);
        let loaded = checkpoint.params.take(&array.name).unwrap();
        assert_eq!(loaded.dtype(), Some(array.dtype), "{}", array.name);
        assert_eq!(loaded.shape().iter().map(|&n| n as u64).collect::<Vec<_>>(), array.shape, "{}", array.name);
    }
    assert!(files.has("language_model.model.norm.weight") && !files.has("language_model.model.norm"));
    assert_eq!(files.under("language_model.model.norm").count(), 1);
    assert!(is_under("a.b.weight", "a.b") && is_under("a.b", "a.b") && is_under("a.b", ""));
    assert!(!is_under("a.bc.weight", "a.b") && !is_under("a", "a.b"));
}

#[test]
fn qwen35_holds_what_the_model_built_from_it_does() {
    for path in [QWEN, QWEN_BF16, QWEN_TIED] {
        let checkpoint = Checkpoint::open(path).unwrap();
        let config = qwen35::model::Config::from_json(&checkpoint.config).unwrap();
        let model = qwen35::model::Model::new(&config, &checkpoint.params).unwrap();
        let estimate = estimate(path);
        let files = CheckpointFiles::open(path).unwrap();
        // the model's arrays by name: those of the files at the bytes the files have for them
        let mut held = std::collections::BTreeMap::new();
        model.parameters(&mut |name, array| {
            held.insert(name.to_string(), (array.len() * array.dtype().unwrap().size()) as u64);
        });
        for array in files.arrays.iter().filter(|array| held.contains_key(&array.name)) {
            assert_eq!(held[&array.name], array.bytes, "{}", array.name);
        }
        // what the model computed when it was built (a layer's constants) is not in the files,
        // and takes the place of the arrays it was computed from
        let computed: u64 = held.iter().filter(|(name, _)| !files.has(name)).map(|(_, bytes)| bytes).sum();
        let read = |name: &str| !is_under(name, "vision_tower") && !is_under(name, "language_model.lm_head");
        let replaced: Vec<&mlx_rt_models::StoredArray> =
            files.arrays.iter().filter(|array| read(&array.name) && !held.contains_key(&array.name)).collect();
        assert!(replaced.iter().all(|array| array.name.ends_with(".A_log")), "{path}");
        let replaced: u64 = replaced.iter().map(|array| array.bytes).sum();
        assert_eq!(estimate.resident_bytes() + computed - replaced, model.bytes() as u64, "{path}");
        assert!(computed > 0 && computed * 100 < model.bytes() as u64, "{computed} bytes computed, {path}");
        assert_eq!(estimate.resident_bytes(), part(&estimate, PartKind::Model, Held::Memory));
        assert_eq!((estimate.in_files_bytes(), estimate.kept_bytes()), (0, 0));
        assert_eq!(estimate.held_bytes(), estimate.resident_bytes());
        // every array is in one part
        assert_eq!(estimate.parts.iter().map(|part| part.arrays).sum::<usize>(), files.arrays.len());
        assert_eq!(
            estimate.resident_bytes() + estimate.unread_bytes(),
            files.arrays.iter().map(|array| array.bytes).sum::<u64>()
        );
        assert_eq!(estimate.model_type, files.model_type);
        assert!(estimate.file_bytes > estimate.resident_bytes());
    }
}

#[test]
fn adapters_count_at_the_bytes_of_their_files() {
    let dir = PathBuf::from(ADAPTERS).join("lora");
    let options = LoadOptions { adapters: vec![("lora".into(), dir.clone())] };
    let with = Registry::builtin().estimate(QWEN, &options).unwrap();
    let adapters = with.part(PartKind::Adapters, Held::Memory).expect("the adapter's part");
    assert!(adapters.bytes > 0 && adapters.arrays > 0);
    assert!(adapters.bytes < mlx_rt::safetensors_dir_bytes(&dir));
    assert_eq!(with.resident_bytes(), estimate(QWEN).resident_bytes() + adapters.bytes);
    // the architectures that take none refuse them as their loaders do
    let refused = Registry::builtin().estimate(GEMMA, &options).unwrap_err();
    assert_eq!(refused, CheckError::refused("adapter lora: adapters are served for Qwen3.5 only"));
    let missing = LoadOptions { adapters: vec![("none".into(), PathBuf::from(ADAPTERS).join("none"))] };
    let Err(CheckError::Refused { reason }) = Registry::builtin().estimate(QWEN, &missing) else {
        panic!("an adapter that is not there was estimated");
    };
    assert!(reason.starts_with("adapter none: ") && reason.contains("adapters.safetensors"), "{reason}");
}

#[test]
fn gemma4_holds_the_text_model_and_its_tower() {
    let checkpoint = Checkpoint::open(GEMMA).unwrap();
    let config = gemma4::model::Config::from_json(&checkpoint.config).unwrap();
    let model = gemma4::model::Model::new(&config, &checkpoint.params).unwrap();
    let text = estimate(GEMMA);
    assert_eq!(text.resident_bytes(), model.bytes() as u64);
    assert!(text.part(PartKind::VisionTower, Held::Memory).is_none());

    let checkpoint = Checkpoint::open(GEMMA_VISION).unwrap();
    let config = gemma4::model::Config::from_json(&checkpoint.config).unwrap();
    let model = gemma4::model::Model::new(&config, &checkpoint.params).unwrap();
    let tower =
        Vision::new(&VisionConfig::from_json(&checkpoint.config).unwrap().unwrap(), &checkpoint.params).unwrap();
    let both = estimate(GEMMA_VISION);
    assert_eq!(part(&both, PartKind::Model, Held::Memory), model.bytes() as u64);
    assert_eq!(part(&both, PartKind::VisionTower, Held::Memory), tower.bytes() as u64);
    assert_eq!(both.resident_bytes(), (model.bytes() + tower.bytes()) as u64);
}

#[test]
fn qwen3_asr_holds_the_decoder_and_the_tower_when_it_is_opened() {
    let checkpoint = Checkpoint::open(ASR).unwrap();
    let model =
        qwen3_asr::Model::new(&qwen3_asr::Config::from_json(&checkpoint.config).unwrap(), &checkpoint.params).unwrap();
    let tower =
        qwen3_asr::Encoder::new(&qwen3_asr::AudioConfig::from_json(&checkpoint.config).unwrap(), &checkpoint.params)
            .unwrap();
    // the registry's loader builds the decoder alone
    let decoder = estimate(ASR);
    assert_eq!(decoder.resident_bytes(), model.bytes() as u64);
    assert_eq!(part(&decoder, PartKind::AudioTower, Held::Unread), tower.bytes() as u64);
    assert_eq!(decoder.unread_bytes(), tower.bytes() as u64);
    // `open` builds both
    let speech = qwen3_asr::estimate_speech(&CheckpointFiles::open(ASR).unwrap()).unwrap();
    assert_eq!(speech.resident_bytes(), (model.bytes() + tower.bytes()) as u64);
    assert_eq!(speech.unread_bytes(), 0);
}

#[test]
fn embedding_gemma2_holds_the_towers_it_is_opened_with() {
    for path in [EMBEDDING, EMBEDDING_AUDIO] {
        let files = CheckpointFiles::open(path).unwrap();
        let mut held = Vec::new();
        for towers in [Towers::NONE, Towers::default(), Towers::ALL] {
            let model = embedding_gemma2::Model::from_checkpoint_with(Checkpoint::open(path).unwrap(), towers).unwrap();
            let estimate = embedding_gemma2::estimate_with(&files, towers).unwrap();
            assert_eq!(estimate.resident_bytes(), model.bytes() as u64, "{path} {towers:?}");
            held.push(estimate.resident_bytes());
        }
        // what the registry estimates is what `Model::open` builds
        assert_eq!(estimate(path).resident_bytes(), held[1]);
        assert!(held[0] <= held[1] && held[1] <= held[2]);
    }
    // the checkpoint with an audio tower holds more with it
    let files = CheckpointFiles::open(EMBEDDING_AUDIO).unwrap();
    let all = embedding_gemma2::estimate_with(&files, Towers::ALL).unwrap();
    let audio = all.part(PartKind::AudioTower, Held::Memory).expect("the audio tower's part");
    assert!(audio.bytes > 0 && all.unread_bytes() == 0);
    let default = embedding_gemma2::estimate_with(&files, Towers::default()).unwrap();
    assert_eq!(part(&default, PartKind::AudioTower, Held::Unread), audio.bytes);
}

#[test]
fn an_estimate_prints_its_parts() {
    let text = estimate(ASR).to_string();
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines[0].starts_with("qwen3_asr: weights of ") && lines[0].ends_with(" unread"), "{text}");
    assert!(lines.iter().any(|line| line.starts_with("  model: ") && line.ends_with("in memory")), "{text}");
    assert!(lines.iter().any(|line| line.starts_with("  audio tower: ") && line.ends_with("unread")), "{text}");
}

/// An array of a header: name, the header's name for its element type, shape, bytes.
type Entry = (String, String, Vec<u64>, u64);

/// The arrays of a checkpoint as a header lists them.
fn entries(files: &CheckpointFiles) -> Vec<Entry> {
    let name = |dtype: Dtype| dtype.safetensors_name().unwrap().to_string();
    files.arrays.iter().map(|a| (a.name.clone(), name(a.dtype), a.shape.clone(), a.bytes)).collect()
}

/// A safetensors file of these arrays, with zeros for their values.
fn write_file(path: &Path, arrays: &[Entry]) {
    let mut header = serde_json::Map::new();
    let mut at = 0u64;
    for (name, dtype, shape, bytes) in arrays {
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes]}),
        );
        at += bytes;
    }
    let header = Value::Object(header).to_string();
    let mut data = (header.len() as u64).to_le_bytes().to_vec();
    data.extend_from_slice(header.as_bytes());
    data.resize(data.len() + at as usize, 0);
    std::fs::write(path, data).unwrap();
}

/// A checkpoint directory with this configuration and these arrays.
fn write(test: &str, config: &Value, arrays: &[Entry]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mlx-rt-estimate-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    write_file(&dir.join("model.safetensors"), arrays);
    dir
}

/// Sets `key` wherever the configuration has it.
fn set(config: &mut Value, key: &str, value: &Value) {
    match config {
        Value::Object(entries) => {
            for (name, entry) in entries.iter_mut() {
                match name == key {
                    true => *entry = value.clone(),
                    false => set(entry, key, value),
                }
            }
        }
        Value::Array(entries) => entries.iter_mut().for_each(|entry| set(entry, key, value)),
        _ => {}
    }
}

/// The small Qwen3.5's configuration and arrays.
fn qwen() -> (Value, Vec<Entry>) {
    let files = CheckpointFiles::open(QWEN).unwrap();
    (serde_json::from_str(&files.config).unwrap(), entries(&files))
}

fn check(dir: &Path) -> Result<LoadEstimate, CheckError> {
    let checked = Registry::builtin().estimate(dir, &LoadOptions::default());
    let _ = std::fs::remove_dir_all(dir);
    checked
}

#[test]
fn a_directory_of_headers_is_estimated_as_the_file_it_was_written_from() {
    let (config, arrays) = qwen();
    let dir = write("same", &config, &arrays);
    let files = CheckpointFiles::open(&dir).unwrap();
    assert_eq!(files.file_bytes, std::fs::metadata(dir.join("model.safetensors")).unwrap().len());
    let from_headers = check(&dir).unwrap();
    assert_eq!(from_headers.parts, estimate(QWEN).parts);
}

#[test]
fn a_model_type_without_a_loader_or_an_estimator() {
    let (mut config, arrays) = qwen();
    config["model_type"] = "other".into();
    let Err(CheckError::UnknownModelType { model_type, known }) = check(&write("unknown", &config, &arrays)) else {
        panic!("an unknown model_type was estimated");
    };
    assert_eq!(model_type, "other");
    assert!(known.iter().any(|known| known == "qwen3_5") && known.iter().any(|known| known == "gemma4"));

    config.as_object_mut().unwrap().remove("model_type");
    assert_eq!(check(&write("untyped", &config, &arrays)), Err(CheckError::NoModelType));

    // a loader another crate registered, without an estimator beside it
    let mut registry = Registry::builtin();
    registry.register("mine", |_, _: &LoadOptions| -> mlx_rt::Result<Loaded> { Err(mlx_rt::Error::new("unused")) });
    config["model_type"] = "mine".into();
    let dir = write("mine", &config, &arrays);
    let refused = registry.estimate(&dir, &LoadOptions::default());
    assert_eq!(refused, Err(CheckError::NoEstimator { model_type: "mine".into() }));
    // and with one: the checkpoint sorted as it says
    registry.register_estimator("mine", |files, _| Ok(files.sorted(|_| (PartKind::Model, Held::Memory))));
    let estimate = registry.estimate(&dir, &LoadOptions::default()).unwrap();
    assert_eq!(estimate.resident_bytes(), arrays.iter().map(|array| array.3).sum::<u64>());
    assert!(registry.estimator("mine").is_some() && registry.estimator("other").is_none());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn an_element_type_that_is_not_read() {
    let (config, mut arrays) = qwen();
    arrays.push(("language_model.model.extra".into(), "F8_E4M3".into(), vec![4], 4));
    let Err(CheckError::ElementType { array, file, element_type }) = check(&write("dtype", &config, &arrays)) else {
        panic!("an element type that is not read was estimated");
    };
    assert_eq!((array.as_str(), element_type.as_str()), ("language_model.model.extra", "F8_E4M3"));
    assert_eq!(file.file_name().unwrap(), "model.safetensors");
    assert_eq!(Dtype::from_safetensors("F8_E4M3"), None);
    assert_eq!(Dtype::from_safetensors("BF16"), Some(Dtype::Bfloat16));
    assert_eq!(Dtype::Bfloat16.safetensors_name(), Some("BF16"));
}

#[test]
fn a_quantization_the_loader_does_not_read() {
    let (config, arrays) = qwen();
    let packed = arrays.iter().find(|array| array.0.ends_with(".scales")).expect("a packed layer").0.clone();
    let layer_of = |error: CheckError| match error {
        CheckError::Quantization { layer, reason } => (layer, reason),
        other => panic!("{other}"),
    };

    // a mode that is not read
    let mut wrong = config.clone();
    wrong["quantization"]["mode"] = "tiled".into();
    set(&mut wrong["quantization"], "mode", &"tiled".into());
    let (layer, reason) = layer_of(check(&write("mode", &wrong, &arrays)).unwrap_err());
    assert!(arrays.iter().any(|array| array.0 == format!("{layer}.scales")));
    assert!(reason.contains("tiled"), "{reason}");

    // a scheme the arrays are not packed with
    let mut wrong = config.clone();
    set(&mut wrong["quantization"], "bits", &3.into());
    let (_, reason) = layer_of(check(&write("bits", &wrong, &arrays)).unwrap_err());
    assert!(reason.contains("do not have rows of the same length"), "{reason}");

    // packed arrays and no quantization declared
    let mut wrong = config.clone();
    wrong.as_object_mut().unwrap().remove("quantization");
    let (_, reason) = layer_of(check(&write("undeclared", &wrong, &arrays)).unwrap_err());
    assert!(reason.contains("no quantization was declared"), "{reason}");

    // packed elements of another type, and scales without their weight
    let mut wrong = arrays.clone();
    let weight = wrong.iter_mut().find(|array| array.0 == format!("{}.weight", packed.trim_end_matches(".scales")));
    weight.unwrap().1 = "I32".into();
    let (_, reason) = layer_of(check(&write("weight", &config, &wrong)).unwrap_err());
    assert!(reason.contains("not packed uint32"), "{reason}");
    let mut wrong = arrays.clone();
    wrong.retain(|array| array.0 != format!("{}.weight", packed.trim_end_matches(".scales")));
    assert!(matches!(check(&write("lone", &config, &wrong)), Err(CheckError::Missing { .. })));

    // what the loader leaves unread is not checked
    let mut more = arrays.clone();
    more.push(("vision_tower.proj.weight".into(), "F32".into(), vec![2, 2], 16));
    more.push(("vision_tower.proj.scales".into(), "F32".into(), vec![2, 7], 56));
    let estimate = check(&write("unread", &config, &more)).unwrap();
    assert_eq!(part(&estimate, PartKind::VisionTower, Held::Unread), 72);
}

#[test]
fn shapes_that_are_not_the_configurations() {
    let (config, arrays) = qwen();
    let layers = config["text_config"]["num_hidden_layers"].as_u64().unwrap();

    let mut wrong = config.clone();
    set(&mut wrong, "vocab_size", &7.into());
    let Err(CheckError::Shape { array, expected, .. }) = check(&write("vocab", &wrong, &arrays)) else {
        panic!("an embedding table of another size was estimated");
    };
    assert_eq!(array, "language_model.model.embed_tokens.weight");
    assert!(expected.starts_with("7 rows of "), "{expected}");

    let mut wrong = config.clone();
    set(&mut wrong, "hidden_size", &8.into());
    assert!(matches!(check(&write("hidden", &wrong, &arrays)), Err(CheckError::Shape { .. })));

    // a layer more than the files have, and one fewer
    let mut wrong = config.clone();
    set(&mut wrong, "num_hidden_layers", &(layers + 1).into());
    let missing = check(&write("more", &wrong, &arrays));
    assert_eq!(missing, Err(CheckError::Missing { array: format!("language_model.model.layers.{layers}") }));
    let mut wrong = config.clone();
    set(&mut wrong, "num_hidden_layers", &(layers - 1).into());
    let Err(CheckError::Unused { arrays: unused }) = check(&write("fewer", &wrong, &arrays)) else {
        panic!("a layer the configuration does not have was estimated");
    };
    let last = format!("language_model.model.layers.{}", layers - 1);
    assert!(!unused.is_empty() && unused.iter().all(|name| is_under(name, &last)), "{unused:?}");

    // no embedding table
    let mut wrong = arrays.clone();
    wrong.retain(|array| !is_under(&array.0, "language_model.model.embed_tokens"));
    let missing = check(&write("table", &config, &wrong));
    assert_eq!(missing, Err(CheckError::Missing { array: "language_model.model.embed_tokens.weight".into() }));
}

#[test]
fn files_that_are_not_read() {
    let (config, arrays) = qwen();
    let files = |checked: Result<LoadEstimate, CheckError>| match checked {
        Err(CheckError::Files { path, reason }) => (path, reason),
        other => panic!("{other:?}"),
    };

    // no weight file
    let dir = write("none", &config, &arrays);
    std::fs::remove_file(dir.join("model.safetensors")).unwrap();
    let (path, reason) = files(check(&dir));
    assert!(reason.contains("no .safetensors file") && path == dir, "{reason}");

    // a file that is not one
    let dir = write("garbage", &config, &arrays);
    std::fs::write(dir.join("model.safetensors"), b"not a safetensors file").unwrap();
    files(check(&dir));

    // an array of other bytes than its shape needs
    let mut wrong = arrays.clone();
    wrong[0].3 += 4;
    let (_, reason) = files(check(&write("size", &config, &wrong)));
    assert!(reason.contains(&wrong[0].0), "{reason}");

    // a name in two files
    let dir = write("twice", &config, &arrays);
    write_file(&dir.join("more.safetensors"), &arrays[..1]);
    let (path, reason) = files(check(&dir));
    assert!(reason.contains(&arrays[0].0) && path.file_name().unwrap() != "config.json", "{reason}");

    // no configuration, and one that is not the architecture's
    let dir = write("unconfigured", &config, &arrays);
    std::fs::remove_file(dir.join("config.json")).unwrap();
    assert!(matches!(check(&dir), Err(CheckError::Config { .. })));
    let mut wrong = config.clone();
    wrong["text_config"].as_object_mut().unwrap().remove("num_hidden_layers");
    assert!(matches!(check(&write("config", &wrong, &arrays)), Err(CheckError::Config { .. })));

    // a second file is read with the first
    let dir = write("two", &config, &arrays[1..]);
    write_file(&dir.join("first.safetensors"), &arrays[..1]);
    let two = CheckpointFiles::open(&dir).unwrap();
    assert_eq!(two.arrays.iter().map(|a| &a.name).collect::<Vec<_>>(), arrays.iter().map(|a| &a.0).collect::<Vec<_>>());
    assert_eq!(two.get(&arrays[0].0).unwrap().file.file_name().unwrap(), "first.safetensors");
    assert_eq!(check(&dir).unwrap().parts, estimate(QWEN).parts);
}
