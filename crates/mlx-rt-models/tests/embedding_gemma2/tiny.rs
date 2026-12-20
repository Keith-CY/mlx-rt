//! The EmbeddingGemma 2 encoder against mlx-vlm's Python implementation, on a model small enough
//! to keep in the repository: six layers of width 64, four that see a window of 4 positions on
//! either side and two that see every position with wider heads and one key head, each layer with
//! its own input of width 48, vectors of width 40, and the vision tower of the small Gemma 4
//! model. Random weights, not quantized, as the real checkpoint.
//!
//! `tools/embedding_gemma2/tiny_reference.py` wrote the weights and mlx-vlm's results: the
//! vectors of four rows of 3 to 20 tokens, each alone and the four in one padded batch; for the
//! longest, every layer's output; and for an image file, the tower's embeddings, the vector of
//! the image alone and of a row with text around it; and Pillow's resizes of the image to a few
//! sizes.
use std::collections::{BTreeSet, HashMap};

use mlx_rt::{load_safetensors, Array, Dtype, Parameters, Result, Worker};
use mlx_rt_models::embedding_gemma2::{Config, LayerConfig, Model, IMAGE_BUDGETS, MODEL_TYPES};
use mlx_rt_models::gemma4::image::{decode, prepare, resize, Rgb};
use mlx_rt_models::{LoadOptions, Registry};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/embedding_gemma2/reference");

/// The rows of the reference, and which of them has its layers recorded.
const ROWS: usize = 4;
const TRACED: usize = 3;

/// The model of a reference file, the file's recorded arrays (`ref.*`) and the names of its
/// weights.
fn load(file: &str) -> Result<(Model, HashMap<String, Array>, BTreeSet<String>)> {
    let path = format!("{DIR}/{file}");
    let (mut arrays, _) = load_safetensors(&path)?;
    let names: Vec<String> = arrays.keys().filter(|k| k.starts_with("ref.")).cloned().collect();
    let recorded = names.into_iter().map(|k| (k.clone(), arrays.remove(&k).unwrap())).collect();
    Ok((Model::open(&path)?, recorded, arrays.into_keys().collect()))
}

fn floats(array: &Array) -> Result<Vec<f32>> {
    array.astype(Dtype::Float32)?.to_vec_f32()
}

fn tokens(recorded: &HashMap<String, Array>, name: &str) -> Result<Vec<u32>> {
    Ok(recorded[name].to_vec_i32()?.into_iter().map(|t| t as u32).collect())
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().all(|x| x.is_finite()), "a value that is not a number");
    a.iter().zip(b).fold(0f32, |worst, (x, y)| worst.max((x - y).abs()))
}

/// The cosine of the angle between two vectors.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt())
}

/// The vectors of the rows, each alone and all in one batch, against mlx-vlm's: the largest
/// difference of an element (of vectors of length one, 40 wide) and the smallest cosine.
fn vectors_match(file: &str, tolerance: f32, cosine_bar: f64) {
    let worker = Worker::spawn("embeddings").unwrap();
    let path = file.to_string();
    let (off, least) = worker
        .run(move || {
            let (model, recorded, _) = load(&path)?;
            let rows: Vec<Vec<u32>> =
                (0..ROWS).map(|row| tokens(&recorded, &format!("ref.tokens.{row}"))).collect::<Result<_>>()?;
            let (mut off, mut least) = (0f32, 1f64);
            let mut check = |got: &[f32], expected: &[f32]| {
                let length = got.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
                assert!((length - 1.0).abs() < 1e-5, "a vector of length {length}");
                off = off.max(worst(got, expected));
                least = least.min(cosine(got, expected));
            };
            for (row, tokens) in rows.iter().enumerate() {
                let got = model.embed_tokens(&[tokens])?;
                assert_eq!(got.shape(), vec![1, model.config.embedding_dim]);
                assert_eq!(got.dtype(), Some(Dtype::Float32));
                check(&floats(&got)?, &floats(&recorded[&format!("ref.vector.{row}")])?);
            }
            let batch = model.embed_tokens(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>())?;
            assert_eq!(batch.shape(), recorded["ref.vectors.batch"].shape());
            let width = model.config.embedding_dim as usize;
            let (got, expected) = (floats(&batch)?, floats(&recorded["ref.vectors.batch"])?);
            for row in 0..ROWS {
                let range = row * width..(row + 1) * width;
                check(&got[range.clone()], &expected[range.clone()]);
                // and a row in a batch is the row alone
                check(&got[range], &floats(&recorded[&format!("ref.vector.{row}")])?);
            }
            Ok((off, least))
        })
        .unwrap();
    println!("{file}: vectors within {off}, cosine at least {least:.9}");
    assert!(off <= tolerance, "{file}: vectors off by {off} (allowed {tolerance})");
    assert!(least >= cosine_bar, "{file}: cosine {least} (at least {cosine_bar})");
}

#[test]
fn float32_vectors_match_mlx_vlm() {
    vectors_match("tiny_f32.safetensors", 1e-5, 1.0 - 1e-9);
}

/// In bfloat16 every operation rounds by a part in 256, and the reference ran on the CPU, whose
/// operations round differently from a GPU's; the float32 test holds the model to 1e-5.
#[test]
fn bfloat16_vectors_match_mlx_vlm() {
    vectors_match("tiny_bf16.safetensors", 0.02, 0.999);
}

/// The embeddings, every layer's output and the vector of the longest row against mlx-vlm's: the
/// largest difference at each, over the mean size of that output's elements.
fn layers_match(file: &str, tolerance: f32) {
    let worker = Worker::spawn("embeddings").unwrap();
    let path = file.to_string();
    let off = worker
        .run(move || {
            let (model, recorded, _) = load(&path)?;
            let outputs = model.layer_outputs(&tokens(&recorded, &format!("ref.tokens.{TRACED}"))?)?;
            assert_eq!(outputs.len(), model.config.layers.len() + 1);
            let mut off = Vec::new();
            for (index, got) in outputs.iter().enumerate() {
                let expected = &recorded[&format!("ref.layer.{index}")];
                assert_eq!(got.shape(), expected.shape());
                assert_eq!(got.dtype(), expected.dtype());
                let (got, expected) = (floats(got)?, floats(expected)?);
                let size = expected.iter().map(|x| x.abs()).sum::<f32>() / expected.len() as f32;
                off.push(worst(&got, &expected) / size);
            }
            Ok(off)
        })
        .unwrap();
    println!("{file}: the embeddings and each layer's output within {off:?} of their mean size");
    for (index, off) in off.iter().enumerate() {
        assert!(*off <= tolerance, "{file}: output {index} off by {off} of its mean size (allowed {tolerance})");
    }
}

#[test]
fn float32_layers_match_mlx_vlm() {
    layers_match("tiny_f32.safetensors", 1e-4);
}

#[test]
fn bfloat16_layers_match_mlx_vlm() {
    layers_match("tiny_bf16.safetensors", 0.25);
}

/// An image from its file: the tower's embeddings, the vector of the image alone and the vector
/// of a row with text around the image.
fn image_matches(file: &str, features_bar: f32, tolerance: f32, cosine_bar: f64) {
    let worker = Worker::spawn("embeddings").unwrap();
    let path = file.to_string();
    let (features, off, least) = worker
        .run(move || {
            let (model, recorded, _) = load(&path)?;
            let image = decode(&recorded["ref.image.file"].to_vec::<u8>()?)?;
            let prepared = prepare(&image, &model.image_options(70)?)?;
            assert_eq!((prepared.height, prepared.width, prepared.soft_tokens), (84, 108, 63));
            assert_eq!(model.image_row(prepared.soft_tokens)?, tokens(&recorded, "ref.image.tokens")?);

            let pixels = Array::from_f32(&prepared.pixels, &[3, prepared.height as i32, prepared.width as i32])?;
            let got = model.vision().expect("a vision tower").encode(&pixels)?;
            assert_eq!(got.shape(), recorded["ref.image.features"].shape());
            let features = worst(&floats(&got)?, &floats(&recorded["ref.image.features"])?);

            let alone = floats(&model.embed_image(&prepared)?)?;
            let expected = floats(&recorded["ref.image.vector"])?;
            assert_eq!(alone.len(), model.config.embedding_dim as usize);
            let (mut off, mut least) = (worst(&alone, &expected), cosine(&alone, &expected));
            let mixed = floats(&model.embed_with_images(&tokens(&recorded, "ref.mixed.tokens")?, &[&prepared])?)?;
            let expected = floats(&recorded["ref.mixed.vector"])?;
            off = off.max(worst(&mixed, &expected));
            least = least.min(cosine(&mixed, &expected));
            Ok((features, off, least))
        })
        .unwrap();
    println!("{file}: the tower's embeddings within {features}, the vectors within {off}, cosine at least {least:.9}");
    assert!(features <= features_bar, "{file}: the tower's embeddings off by {features} (allowed {features_bar})");
    assert!(off <= tolerance, "{file}: vectors off by {off} (allowed {tolerance})");
    assert!(least >= cosine_bar, "{file}: cosine {least} (at least {cosine_bar})");
}

/// The reference's tower read the image padded to the 630 patches of its size, the padding
/// masked; here the tower reads the image's 567 patches alone.
#[test]
fn float32_image_matches_mlx_vlm() {
    image_matches("tiny_f32.safetensors", 1e-4, 1e-5, 1.0 - 1e-9);
}

#[test]
fn bfloat16_image_matches_mlx_vlm() {
    image_matches("tiny_bf16.safetensors", 0.0625, 0.02, 0.999);
}

/// The image resized as Pillow resizes it, byte for byte, at sizes where Pillow resamples the
/// columns before the rows (the height shrinks by more than twice what the width does) and at
/// one where it resamples the rows first.
#[test]
fn an_image_is_resized_in_the_order_of_pillows_passes() {
    let recorded = load_safetensors(format!("{DIR}/tiny_f32.safetensors")).unwrap().0;
    let image = decode(&recorded["ref.image.file"].to_vec::<u8>().unwrap()).unwrap();
    assert_eq!((image.width, image.height), (61, 45));
    for (height, width) in [(24usize, 60usize), (30, 72), (24, 36)] {
        let expected = &recorded[&format!("ref.resized.{height}x{width}")];
        assert_eq!(expected.shape(), vec![height as i32, width as i32, 3]);
        let got = resize(&image, width, height);
        assert_eq!((got.width, got.height), (width, height));
        assert!(got.data == expected.to_vec::<u8>().unwrap(), "resized to {width} by {height}");
    }
}

/// Images of different sizes in one call: each row of the batch is the image alone.
#[test]
fn images_in_a_batch_are_the_images_alone() {
    let worker = Worker::spawn("embeddings").unwrap();
    let off = worker
        .run(|| {
            let (model, recorded, _) = load("tiny_f32.safetensors")?;
            let options = model.image_options(70)?;
            let first = prepare(&decode(&recorded["ref.image.file"].to_vec::<u8>()?)?, &options)?;
            // a second image of made-up pixels, of the first shape among these that gives another
            // number of soft tokens than the first image's
            let second = [(60usize, 60usize), (48, 64), (90, 40)]
                .into_iter()
                .filter_map(|(width, height)| {
                    let data = (0..width * height * 3).map(|i| ((i * 37 + i / 7) % 251) as u8).collect();
                    prepare(&Rgb { width, height, data }, &options).ok()
                })
                .find(|image| image.soft_tokens != first.soft_tokens)
                .expect("an image of another number of soft tokens");
            let images = [&first, &second, &first];
            let together = model.embed_images(&images)?;
            assert_eq!(together.shape(), vec![3, model.config.embedding_dim]);
            assert_eq!(together.dtype(), Some(Dtype::Float32));
            let mut off = 0f32;
            for (row, image) in images.iter().enumerate() {
                off = off.max(worst(&floats(&together.at(0, row as i32)?)?, &floats(&model.embed_image(image)?)?));
            }
            assert!(model.embed_images(&[]).is_err());
            Ok(off)
        })
        .unwrap();
    println!("images in a batch within {off} of the images alone");
    assert!(off <= 1e-5, "images in a batch off by {off}");
}

#[test]
fn the_model_names_its_arrays_as_the_checkpoint_does() {
    let worker = Worker::spawn("embeddings").unwrap();
    worker
        .run(|| {
            let (model, _, weights) = load("tiny_f32.safetensors")?;
            let mut names = BTreeSet::new();
            model.parameters(&mut |name, _| {
                names.insert(name.to_string());
            });
            assert_eq!(names, weights);
            Ok(())
        })
        .unwrap();
}

/// What is not a row the encoder takes is refused with an error, and so is the model where a
/// generating one is asked for.
#[test]
fn what_is_not_taken_is_refused() {
    let worker = Worker::spawn("embeddings").unwrap();
    worker
        .run(|| {
            let (model, recorded, _) = load("tiny_f32.safetensors")?;
            let message = |result: Result<Array>| match result {
                Err(error) => error.message().to_string(),
                Ok(_) => panic!("an error"),
            };
            assert!(message(model.embed_tokens(&[])).contains("no rows"));
            assert!(message(model.embed_tokens(&[&[2, 17, 1], &[]])).contains("without tokens"));
            assert!(message(model.embed_tokens(&[&[2, 256, 1]])).contains("vocabulary"));
            assert!(message(model.embed_tokens(&[&[2, 250, 1]])).contains("image placeholder"));
            assert!(message(model.embed_tokens(&[&[2, 252, 1]])).contains("video or audio"));
            assert!(message(model.embed_tokens(&[&[2, 253, 1]])).contains("video or audio"));

            let image = decode(&recorded["ref.image.file"].to_vec::<u8>()?)?;
            let prepared = prepare(&image, &model.image_options(70)?)?;
            let short = model.image_row(prepared.soft_tokens - 1)?;
            assert!(message(model.embed_with_images(&short, &[&prepared])).contains("62 image placeholders"));
            assert!(message(model.embed_with_images(&[2, 17, 1], &[])).contains("0 image placeholders"));
            for budget in IMAGE_BUDGETS {
                assert_eq!(model.image_options(budget)?.soft_tokens, budget);
            }
            assert!(model.image_options(256).is_err());
            Ok(())
        })
        .unwrap();

    assert_eq!(MODEL_TYPES, ["embedding_gemma2"]);
    let loaded = Registry::builtin().load(format!("{DIR}/tiny_f32.safetensors"), &LoadOptions::default());
    let message = loaded.err().expect("an error").to_string();
    assert!(message.contains("is an encoder") && message.contains("embedding_gemma2::Model::open"), "{message}");
}

/// The numbers of the published checkpoint's `config.json` the encoder reads (its `layer_types`
/// left out, which are the pattern the reader fills in).
const PUBLISHED: &str = r#"{"model_type": "embedding_gemma2", "image_token_id": 258880, "audio_token_id": 258881,
    "video_token_id": 258884, "boi_token_id": 255999, "eoi_token_id": 258882,
    "text_config": {"attention_bias": false, "bos_token_id": 2, "embedding_dim": 768, "eos_token_id": 1,
        "head_dim": 256, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 512,
        "hidden_size_per_layer_input": 512, "intermediate_size": 2048, "model_type": "embedding_gemma2_text",
        "num_attention_heads": 4, "num_hidden_layers": 24, "num_key_value_heads": 2, "pad_token_id": 0,
        "per_layer_config": {"05": {"head_dim": 512, "num_key_value_heads": 1},
            "11": {"head_dim": 512, "num_key_value_heads": 1}, "17": {"head_dim": 512, "num_key_value_heads": 1},
            "23": {"head_dim": 512, "num_key_value_heads": 1}},
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"full_attention": {"rope_theta": 1000000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
        "sliding_window": 512, "vocab_size": 262144}}"#;

#[test]
fn config_is_read() {
    let config = Config::from_json(PUBLISHED).unwrap();
    assert_eq!((config.hidden_size, config.intermediate_size, config.vocab_size), (512, 2048, 262144));
    assert_eq!((config.embedding_dim, config.per_layer_input, config.window), (768, 512, 512));
    assert_eq!((config.pad_token, config.bos_token, config.eos_token), (0, 2, 1));
    assert_eq!((config.image_token, config.other_media_tokens.as_slice()), (Some(258880), &[258884, 258881][..]));
    assert_eq!(config.layers.len(), 24);
    let sliding = LayerConfig { sliding: true, heads: 4, kv_heads: 2, head_dim: 256, rope_base: 10_000.0 };
    let full = LayerConfig { sliding: false, heads: 4, kv_heads: 1, head_dim: 512, rope_base: 1_000_000.0 };
    for (index, layer) in config.layers.iter().enumerate() {
        assert_eq!(layer, if index % 6 == 5 { &full } else { &sliding }, "layer {index}");
    }

    // without the entry, the layers that see every position are sized as mlx-vlm sizes them
    let from = r#""per_layer_config": {"05": {"head_dim": 512, "num_key_value_heads": 1},
            "11": {"head_dim": 512, "num_key_value_heads": 1}, "17": {"head_dim": 512, "num_key_value_heads": 1},
            "23": {"head_dim": 512, "num_key_value_heads": 1}},"#;
    assert!(PUBLISHED.contains(from));
    assert_eq!(Config::from_json(&PUBLISHED.replace(from, "")).unwrap(), config);
    // the last layer sees every position whatever the list says
    let types = format!(r#""layer_types": [{}], "sliding_window": 512"#, vec![r#""sliding_attention""#; 24].join(", "));
    let all_sliding = Config::from_json(&PUBLISHED.replace(r#""sliding_window": 512"#, &types)).unwrap();
    assert_eq!(all_sliding.layers.iter().filter(|layer| !layer.sliding).count(), 1);
    assert!(!all_sliding.layers[23].sliding && all_sliding.layers[23].rope_base == 1_000_000.0);

    let refused = |from: &str, to: &str| {
        assert!(PUBLISHED.contains(from));
        Config::from_json(&PUBLISHED.replace(from, to)).unwrap_err().message().to_string()
    };
    assert!(refused(r#""attention_bias": false"#, r#""attention_bias": true"#).contains("biases"));
    assert!(refused("gelu_pytorch_tanh", "silu").contains("activation"));
    assert!(refused(r#""rope_type": "default"}}"#, r#""rope_type": "proportional"}}"#).contains("rotary"));
    assert!(refused(r#""05": {"head_dim": 512"#, r#""24": {"head_dim": 512"#).contains("layer 24"));
    assert!(refused(r#""05": {"head_dim": 512"#, r#""05": {"head_dim": 511"#).contains("layer 5"));
    assert!(refused(r#""embedding_dim": 768, "#, "").contains("embedding_dim"));
    assert!(Config::from_json(r#"{"model_type": "embedding_gemma2"}"#).unwrap_err().message().contains("text_config"));
}
