//! The vision tower against mlx-vlm's Python implementation, on a tower small enough to keep in
//! the repository: two layers of two heads of 48 features, patches of 4 by 4 pixels over 2 frames
//! merged 2 by 2, a position table of 6 by 6, random weights, not quantized, as the real
//! checkpoint's tower is.
//!
//! `tools/qwen4/vision_reference.py` wrote the weights, the pixels of an image of 32 by 40 pixels
//! (a grid of 8 by 10 patches, over which the position table is stretched), the rows mlx-vlm's
//! processor lays them out in, and the embeddings of the image's 20 soft tokens.
//!
//! Ignored unless asked for, `a_real_tower_matches_mlx_vlm` is the same comparison for a real
//! checkpoint, with the time and the memory an image takes:
//!
//! - `MLX_RT_QWEN4_MODEL`: the checkpoint's directory.
//! - `MLX_RT_QWEN4_VISION_REFERENCE`: the directory `tools/qwen4/vision_check.py` wrote, with the
//!   PNG files of a few synthetic images and mlx-vlm's embeddings of each, from the weights as
//!   shipped and from the weights cast to float32.
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use mlx_rt::{load_safetensors, memory, Array, Dtype, Error, Parameters, Params, Result, Worker};
use mlx_rt_models::qwen4::image::{decode, prepare, ImageOptions};
use mlx_rt_models::qwen4::vision::{Vision, VisionConfig};
use mlx_rt_models::{ImageEncoder, ImageTokens, PreparedImage};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen4/reference");

/// The tower of a reference file, the file's recorded arrays (`ref.*`) and the names of its
/// weights.
fn load(file: &str) -> Result<(Vision, HashMap<String, Array>, BTreeSet<String>)> {
    let (mut arrays, mut metadata) = load_safetensors(format!("{DIR}/{file}"))?;
    let names: Vec<String> = arrays.keys().filter(|k| k.starts_with("ref.")).cloned().collect();
    let recorded = names.into_iter().map(|k| (k.clone(), arrays.remove(&k).unwrap())).collect();
    let weights = arrays.keys().cloned().collect();
    let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
    let params = Params::new(arrays);
    let vision_config = VisionConfig::from_json(&config)?.ok_or_else(|| Error::new("no vision tower"))?;
    let vision = Vision::new(&vision_config, &params)?;
    params.finish()?;
    vision.eval()?;
    Ok((vision, recorded, weights))
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0f32, |worst, (x, y)| worst.max((x - y).abs()))
}

/// The embeddings from the image and from the processor's rows, each against mlx-vlm's.
fn embeddings_match(file: &str, tolerance: f32) {
    let worker = Worker::spawn("vision").unwrap();
    let path = file.to_string();
    let (from_image, from_rows, expected) = worker
        .run(move || {
            let (vision, recorded, _) = load(&path)?;
            let floats = |array: &Array| array.astype(Dtype::Float32)?.to_vec_f32();
            let expected = &recorded["ref.embeddings"];
            let from_image = vision.encode(&recorded["ref.pixels"])?;
            assert_eq!(from_image.shape(), expected.shape());
            assert_eq!(from_image.dtype(), expected.dtype());
            let grid = recorded["ref.grid"].to_vec_i32()?;
            let from_rows = vision.encode_rows(&recorded["ref.rows"], grid[1], grid[2])?;
            assert_eq!(from_rows.shape(), expected.shape());
            Ok((floats(&from_image)?, floats(&from_rows)?, floats(expected)?))
        })
        .unwrap();
    let (image, rows) = (worst(&from_image, &expected), worst(&from_rows, &expected));
    println!("{file}: embeddings within {image} from the image, {rows} from the processor's rows");
    assert!(image <= tolerance, "{file}: embeddings off by {image} (allowed {tolerance})");
    assert!(rows <= tolerance, "{file}: embeddings from rows off by {rows} (allowed {tolerance})");
}

#[test]
fn float32_embeddings_match_mlx_vlm() {
    embeddings_match("vision_f32.safetensors", 1e-5);
}

/// The embeddings are of size 1, where bfloat16 steps by 1/128 to 1/256: a few steps. The
/// reference ran on the CPU, whose bfloat16 operations round differently from a GPU's; the
/// float32 test holds the tower to 1e-5.
#[test]
fn bfloat16_embeddings_match_mlx_vlm() {
    embeddings_match("vision_bf16.safetensors", 0.03125);
}

#[test]
fn the_tower_names_its_arrays_as_the_checkpoint_does() {
    let worker = Worker::spawn("vision").unwrap();
    worker
        .run(|| {
            let (vision, _, weights) = load("vision_f32.safetensors")?;
            let mut names = BTreeSet::new();
            vision.parameters(&mut |name, _| {
                names.insert(name.to_string());
            });
            assert_eq!(names, weights);
            Ok(())
        })
        .unwrap();
}

/// A prepared image through the registry's trait is the image's pixels through the tower.
#[test]
fn a_prepared_image_is_encoded() {
    let worker = Worker::spawn("vision").unwrap();
    worker
        .run(|| {
            let (vision, recorded, _) = load("vision_f32.safetensors")?;
            let pixels = &recorded["ref.pixels"];
            let shape = pixels.shape();
            let image = PreparedImage {
                height: shape[1] as usize,
                width: shape[2] as usize,
                pixels: pixels.to_vec_f32()?,
                soft_tokens: 20,
                places: None,
            };
            let got = ImageEncoder::encode(&vision, &image)?;
            assert_eq!(got.shape(), vec![20, 40]);
            assert_eq!(got.to_vec_f32()?, vision.encode(pixels)?.to_vec_f32()?);
            // sides that are not whole merge blocks are refused
            assert!(vision.encode(&Array::from_f32(&[0.0; 3 * 8 * 12], &[3, 8, 12])?).is_err());
            assert!(vision.encode_rows(&recorded["ref.rows"], 10, 8).is_ok());
            assert!(vision.encode_rows(&recorded["ref.rows"], 5, 16).is_err());
            Ok(())
        })
        .unwrap();
}

/// The numbers of the published checkpoint's `config.json` the tower reads.
const PUBLISHED: &str = r#"{"model_type": "qwen4_moe", "image_token_id": 248056, "video_token_id": 248057,
    "vision_start_token_id": 248053, "vision_end_token_id": 248054,
    "vision_config": {"deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152, "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 4304,
        "model_type": "qwen4_moe_vision", "num_heads": 16, "num_position_embeddings": 2304,
        "out_hidden_size": 2048, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2}}"#;

#[test]
fn config_is_read() {
    let config = VisionConfig::from_json(PUBLISHED).unwrap().unwrap();
    assert_eq!((config.layers, config.hidden_size, config.heads, config.head_dim()), (27, 1152, 16, 72));
    assert_eq!((config.patch_size, config.temporal_patch_size, config.merge), (16, 2, 2));
    assert_eq!((config.position_embeddings, config.grid_side(), config.out_hidden_size), (2304, 48, 2048));
    assert_eq!(config.tokens(), ImageTokens { image: 248056, begin: 248053, end: 248054 });

    assert_eq!(VisionConfig::from_json(r#"{"model_type": "qwen4_moe_text"}"#).unwrap(), None);
    let refused = |from: &str, to: &str| {
        assert!(PUBLISHED.contains(from));
        VisionConfig::from_json(&PUBLISHED.replace(from, to)).unwrap_err().message().to_string()
    };
    assert!(refused(r#""deepstack_visual_indexes": []"#, r#""deepstack_visual_indexes": [8, 16]"#)
        .contains("deepstack_visual_indexes"));
    assert!(refused("gelu_pytorch_tanh", "silu").contains("activation"));
    assert!(refused(r#""in_channels": 3"#, r#""in_channels": 1"#).contains("channels"));
    assert!(refused(r#""num_position_embeddings": 2304"#, r#""num_position_embeddings": 2300"#).contains("square"));
    assert!(refused(r#""num_heads": 16"#, r#""num_heads": 7"#).contains("heads"));
    assert!(refused(r#""depth": 27"#, r#""depth": 0"#).contains("depth"));
    assert!(refused(r#""image_token_id": 248056, "#, "").contains("image_token_id"));
}

/// The tower of a checkpoint directory, as shipped or with its arrays cast to float32.
fn real_tower(dir: &Path, config: &VisionConfig, float32: bool) -> Result<Vision> {
    let mut arrays = HashMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let file = entry.unwrap().path();
        if file.extension().is_some_and(|e| e == "safetensors") {
            for (name, array) in load_safetensors(&file)?.0 {
                if name.starts_with("vision_tower.") {
                    arrays.insert(name, if float32 { array.astype(Dtype::Float32)? } else { array });
                }
            }
        }
    }
    let params = Params::new(arrays);
    let vision = Vision::new(config, &params)?;
    params.finish()?;
    vision.eval()?;
    Ok(vision)
}

/// The embeddings of each image of the reference, from the file to the tower's output, against
/// mlx-vlm's. With the weights in float32 the two compute the same function to float32's rounding
/// over 27 layers: within 1e-4 on average of the embeddings' mean size (measured: 2.1e-5 at most
/// for any element). As shipped the weights are bfloat16, in which every operation rounds by a
/// part in 256 and the two order their attention sums differently. mlx-vlm's own bfloat16
/// embeddings are 0.0014 to 0.0025 on average from its float32 ones, 3 to 5 % of their mean size,
/// and 0.34 at the worst element; the tower here is 0.0012 to 0.0020 from mlx-vlm's bfloat16, so
/// the bar is on the mean difference, 6 % of the mean size, and the largest is printed.
#[test]
#[ignore = "needs a real checkpoint and mlx-vlm's embeddings: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_VISION_REFERENCE"]
fn a_real_tower_matches_mlx_vlm() {
    let directory =
        |variable: &str| PathBuf::from(std::env::var(variable).unwrap_or_else(|_| panic!("set {variable}")));
    let dir = directory("MLX_RT_QWEN4_MODEL");
    let reference = directory("MLX_RT_QWEN4_VISION_REFERENCE").join("vision.safetensors");
    let worker = Worker::spawn("vision").unwrap();
    worker
        .run(move || {
            let text = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
            let config = VisionConfig::from_json(&text("config.json"))?.expect("a vision tower");
            let (patch, merge) = (config.patch_size as usize, config.merge as usize);
            let options = ImageOptions::new(patch, merge, config.temporal_patch_size as usize)
                .with_preprocessor_config(&text("preprocessor_config.json"))?;
            let recorded = load_safetensors(&reference)?.0;
            let images = recorded.keys().filter(|name| name.starts_with("file.")).count();
            assert!(images > 0);
            for (label, key, float32, bar) in
                [("as shipped", "embeddings", false, 0.06f32), ("float32", "embeddings32", true, 1e-4)]
            {
                let vision = real_tower(&dir, &config, float32)?;
                println!("{label}: the tower's weights are {:.2} GiB", vision.bytes() as f64 / (1u64 << 30) as f64);
                for index in 0..images {
                    let source = decode(&recorded[&format!("file.{index}")].to_vec::<u8>()?)?;
                    let image = prepare(&source, &options)?;
                    let grid = recorded[&format!("grid.{index}")].to_vec_i32()?;
                    assert_eq!(vec![1, (image.height / patch) as i32, (image.width / patch) as i32], grid);
                    let pixels = Array::from_f32(&image.pixels, &[3, image.height as i32, image.width as i32])?;
                    // once for MLX to build its kernels and read the weights, then measured
                    vision.encode(&pixels)?.eval()?;
                    memory::clear_cache()?;
                    let before = memory::active()?;
                    memory::reset_peak()?;
                    let start = Instant::now();
                    let got = vision.encode(&pixels)?;
                    got.eval()?;
                    let seconds = start.elapsed().as_secs_f64();
                    let peak = memory::peak()?;

                    let expected = &recorded[&format!("{key}.{index}")];
                    assert_eq!(got.shape(), expected.shape());
                    assert_eq!(got.shape()[0] as usize, image.soft_tokens);
                    let got = got.astype(Dtype::Float32)?.to_vec_f32()?;
                    let expected = expected.astype(Dtype::Float32)?.to_vec_f32()?;
                    let count = got.len() as f64;
                    let mean = got.iter().zip(&expected).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / count;
                    let size = expected.iter().map(|y| y.abs() as f64).sum::<f64>() / count;
                    println!(
                        "{label}: {} by {} to {} by {}, {} soft tokens: off by {} at most, {mean:.6} on average \
                         (embeddings {size:.4} on average); {seconds:.3} s, peak {:.2} GiB, {:.2} GiB over the weights",
                        source.width,
                        source.height,
                        image.width,
                        image.height,
                        image.soft_tokens,
                        worst(&got, &expected),
                        peak as f64 / (1u64 << 30) as f64,
                        peak.saturating_sub(before) as f64 / (1u64 << 30) as f64,
                    );
                    assert!(mean <= bar as f64 * size, "{label}, image {index}: off by {mean} on average of {size}");
                }
            }
            Ok(())
        })
        .unwrap();
}
