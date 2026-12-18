//! The EmbeddingGemma 2 encoder on a real checkpoint (`google/embeddinggemma-2`) against mlx-vlm's
//! vectors, and its speed. Ignored unless asked for:
//!
//! - `MLX_RT_EMBEDDING_GEMMA2_MODEL`: the checkpoint's directory.
//! - `MLX_RT_EMBEDDING_GEMMA2_REFERENCE`: the directory `tools/embedding_gemma2/reference.py`
//!   wrote, with the token ids of its texts, its image files, and mlx-vlm's results from the
//!   weights as shipped (bfloat16) and from the weights cast to float32.
//!
//! ```text
//! cargo test --release -p mlx-rt-models --test embedding_gemma2_real -- --ignored --nocapture --test-threads 1
//! ```
//!
//! With the weights in float32 the two implementations compute the same function to float32's
//! rounding, and the bars are tight. As shipped the weights are bfloat16, in which every
//! operation rounds by a part in 256: the frequencies of the rotary encoding, a step of float32
//! from the reference's, are enough to land a long text's vector apart by what the reference's
//! own bfloat16 vectors are from its float32 ones, and the bars are of that size.
//! `docs/embedding-gemma2.md` has the numbers measured.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mlx_rt::{load_safetensors, memory, Array, Dtype, Parameters, Params, Result, Worker};
use mlx_rt_models::embedding_gemma2::{Config, Model};
use mlx_rt_models::gemma4::image::{decode, prepare, Rgb};
use mlx_rt_models::gemma4::vision::VisionConfig;

fn directory(variable: &str) -> PathBuf {
    PathBuf::from(std::env::var(variable).unwrap_or_else(|_| panic!("set {variable}")))
}

/// The model of a checkpoint directory, as shipped or with its arrays cast to float32.
fn model(dir: &Path, float32: bool) -> Result<Model> {
    if !float32 {
        return Model::open(dir);
    }
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let mut arrays = HashMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let file = entry.unwrap().path();
        if file.extension().is_some_and(|e| e == "safetensors") {
            for (name, array) in load_safetensors(&file)?.0 {
                if ["language_model.", "vision_tower.", "embed_vision."].iter().any(|part| name.starts_with(part)) {
                    arrays.insert(name, array.astype(Dtype::Float32)?);
                }
            }
        }
    }
    let params = Params::new(arrays);
    let model = Model::new(&Config::from_json(&config)?, VisionConfig::from_json(&config)?.as_ref(), &params)?;
    params.finish()?;
    model.eval()?;
    Ok(model)
}

fn floats(array: &Array) -> Result<Vec<f32>> {
    array.astype(Dtype::Float32)?.to_vec_f32()
}

fn tokens(array: &Array) -> Result<Vec<u32>> {
    Ok(array.to_vec_i32()?.into_iter().map(|t| t as u32).collect())
}

/// The largest difference of an element; the values must be numbers.
fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().all(|x| x.is_finite()), "a value that is not a number");
    a.iter().zip(b).fold(0f32, |worst, (x, y)| worst.max((x - y).abs()))
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt())
}

/// The largest difference and the smallest cosine seen.
struct Spread {
    off: f32,
    least: f64,
}

impl Spread {
    fn new() -> Spread {
        Spread { off: 0.0, least: 1.0 }
    }

    fn add(&mut self, got: &[f32], expected: &[f32]) -> (f32, f64) {
        let (off, cosine) = (worst(got, expected), cosine(got, expected));
        self.off = self.off.max(off);
        self.least = self.least.min(cosine);
        (off, cosine)
    }

    fn hold(&self, what: &str, tolerance: f32, cosine_bar: f64) {
        println!("{what}: within {}, cosine at least {:.9}", self.off, self.least);
        assert!(self.off <= tolerance, "{what}: off by {} (allowed {tolerance})", self.off);
        assert!(self.least >= cosine_bar, "{what}: cosine {} (at least {cosine_bar})", self.least);
    }
}

/// The vectors of the reference's texts, each alone and those of its batch together, and every
/// layer's output for one text, against mlx-vlm's.
///
/// The bars, of vectors of length one and 768 wide (an element is 0.036 at the root of its mean
/// square): float32 within 2e-5 and a cosine of 1 - 1e-7; bfloat16 within 0.005 and a cosine of
/// 0.9995, a few times what was measured. The layers' outputs are held, float32 only: their mean
/// difference to 1e-3 of their mean size, their largest to 1e-3 of their largest element.
#[test]
#[ignore = "needs a real checkpoint and mlx-vlm's vectors: MLX_RT_EMBEDDING_GEMMA2_MODEL, MLX_RT_EMBEDDING_GEMMA2_REFERENCE"]
fn texts_match_mlx_vlm() {
    let dir = directory("MLX_RT_EMBEDDING_GEMMA2_MODEL");
    let reference = directory("MLX_RT_EMBEDDING_GEMMA2_REFERENCE").join("reference.safetensors");
    let worker = Worker::spawn("embeddings").unwrap();
    worker
        .run(move || {
            let recorded = load_safetensors(&reference)?.0;
            let texts = recorded.keys().filter(|name| name.starts_with("tokens.")).count();
            assert!(texts > 0);
            let rows: Vec<Vec<u32>> =
                (0..texts).map(|index| tokens(&recorded[&format!("tokens.{index}")])).collect::<Result<_>>()?;
            let batch: Vec<usize> = recorded["batch"].to_vec_i32()?.into_iter().map(|i| i as usize).collect();
            let traced = recorded["traced"].to_vec_i32()?[0] as usize;
            for (label, suffix, float32, tolerance, cosine_bar, layer_bar) in [
                ("as shipped", "", false, 0.005f32, 0.9995f64, None),
                ("float32", "32", true, 2e-5, 1.0 - 1e-7, Some(1e-3f32)),
            ] {
                let model = model(&dir, float32)?;
                println!("{label}: the weights are {:.2} GiB", model.bytes() as f64 / (1u64 << 30) as f64);
                let width = model.config.embedding_dim as usize;

                let mut alone = Spread::new();
                for (index, row) in rows.iter().enumerate() {
                    let got = floats(&model.embed_tokens(&[row])?)?;
                    let (off, cosine) = alone.add(&got, &floats(&recorded[&format!("vector{suffix}.{index}")])?);
                    println!("{label}: text {index}, {} tokens: within {off}, cosine {cosine:.9}", row.len());
                }
                alone.hold(&format!("{label}: the texts alone"), tolerance, cosine_bar);

                let together: Vec<&[u32]> = batch.iter().map(|&index| rows[index].as_slice()).collect();
                let got = floats(&model.embed_tokens(&together)?)?;
                let expected = floats(&recorded[&format!("vectors{suffix}.batch")])?;
                assert_eq!(got.len(), expected.len());
                let (mut batched, mut from_alone) = (Spread::new(), Spread::new());
                for (place, &index) in batch.iter().enumerate() {
                    let range = place * width..(place + 1) * width;
                    batched.add(&got[range.clone()], &expected[range.clone()]);
                    from_alone.add(&got[range], &floats(&model.embed_tokens(&[&rows[index]])?)?);
                }
                batched.hold(&format!("{label}: the batch of {} texts", batch.len()), tolerance, cosine_bar);
                from_alone.hold(&format!("{label}: a row in the batch from the row alone"), tolerance, cosine_bar);

                let outputs = model.layer_outputs(&rows[traced])?;
                assert_eq!(outputs.len(), model.config.layers.len() + 1);
                for (index, got) in outputs.iter().enumerate() {
                    let expected = &recorded[&format!("layer{suffix}.{index}")];
                    assert_eq!(got.shape(), expected.shape());
                    assert_eq!(got.dtype(), expected.dtype());
                    let (got, expected) = (floats(got)?, floats(expected)?);
                    let count = got.len() as f64;
                    let mean = got.iter().zip(&expected).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / count;
                    let size = expected.iter().map(|y| y.abs() as f64).sum::<f64>() / count;
                    let largest = expected.iter().fold(0f32, |largest, y| largest.max(y.abs()));
                    let off = worst(&got, &expected);
                    println!(
                        "{label}: text {traced}, output {index}: off by {off} at most, {mean:.7} on average \
                         (elements {size:.4} on average, {largest} at most)"
                    );
                    if let Some(bar) = layer_bar {
                        assert!(
                            mean <= bar as f64 * size,
                            "{label}: output {index} off by {mean} on average of {size}"
                        );
                        assert!(off <= bar * largest, "{label}: output {index} off by {off} of at most {largest}");
                    }
                }
            }
            Ok(())
        })
        .unwrap();
}

/// The vectors of the reference's image files at its budgets, from the file to the vector, and
/// of a row with text around an image, against mlx-vlm's; and the tower's embeddings, printed.
///
/// A PNG file's pixels are Pillow's. A JPEG file's are not ([`mlx_rt_models::image`]: decoders
/// round differently), which moves the vector by more than float32's rounding: the bar for those
/// files is the wider one. From the pixels Pillow read, every image is resized to the bytes of
/// mlx-vlm's processor, and the vectors are held to the PNG files' bar: float32 within 1e-4 and
/// a cosine of 1 - 1e-6, bfloat16 within 0.005 and 0.9995.
#[test]
#[ignore = "needs a real checkpoint and mlx-vlm's vectors: MLX_RT_EMBEDDING_GEMMA2_MODEL, MLX_RT_EMBEDDING_GEMMA2_REFERENCE"]
fn images_match_mlx_vlm() {
    let dir = directory("MLX_RT_EMBEDDING_GEMMA2_MODEL");
    let reference = directory("MLX_RT_EMBEDDING_GEMMA2_REFERENCE").join("reference.safetensors");
    let worker = Worker::spawn("embeddings").unwrap();
    worker
        .run(move || {
            let recorded = load_safetensors(&reference)?.0;
            let images = recorded.keys().filter(|name| name.starts_with("image.file.")).count();
            assert!(images > 0);
            for (label, suffix, float32, png_bar, jpeg_bar) in [
                ("as shipped", "", false, (0.005f32, 0.9995f64), (0.01f32, 0.999f64)),
                ("float32", "32", true, (1e-4, 1.0 - 1e-6), (0.01, 0.999)),
            ] {
                let model = model(&dir, float32)?;
                let tower = model.vision().expect("a vision tower");
                let (mut png, mut jpeg, mut pillow) = (Spread::new(), Spread::new(), Spread::new());
                for index in 0..images {
                    let file = recorded[&format!("image.file.{index}")].to_vec::<u8>()?;
                    let is_png = file.starts_with(b"\x89PNG");
                    let source = decode(&file)?;
                    // what Pillow read from the file
                    let read = &recorded[&format!("image.pixels.{index}")];
                    assert_eq!(read.shape(), vec![source.height as i32, source.width as i32, 3]);
                    let read = Rgb { width: source.width, height: source.height, data: read.to_vec::<u8>()? };
                    if float32 {
                        let apart = source.data.iter().zip(&read.data).map(|(x, y)| x.abs_diff(*y));
                        println!(
                            "image {index}: the file's bytes within {} of Pillow's, {:.3} on average",
                            apart.clone().max().unwrap_or(0),
                            apart.map(|d| d as f64).sum::<f64>() / read.data.len() as f64,
                        );
                    }
                    for budget in recorded[&format!("image.budgets.{index}")].to_vec_i32()? {
                        let image = prepare(&source, &model.image_options(budget as usize)?)?;
                        let pixels = Array::from_f32(&image.pixels, &[3, image.height as i32, image.width as i32])?;
                        let features = tower.encode(&pixels)?;
                        let expected = &recorded[&format!("image.features{suffix}.{index}.{budget}")];
                        assert_eq!(features.shape(), expected.shape());
                        let (features, expected) = (floats(&features)?, floats(expected)?);
                        let count = features.len() as f64;
                        let mean =
                            features.iter().zip(&expected).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / count;
                        let size = expected.iter().map(|y| y.abs() as f64).sum::<f64>() / count;
                        let tower_off = worst(&features, &expected);

                        let got = floats(&model.embed_image(&image)?)?;
                        let expected = floats(&recorded[&format!("image.vector{suffix}.{index}.{budget}")])?;
                        let (off, cosine) = if is_png { &mut png } else { &mut jpeg }.add(&got, &expected);
                        // from the pixels Pillow read: the resize against the processor's, and the
                        // vector, which for a JPEG file leaves the decoder out
                        let image = prepare(&read, &model.image_options(budget as usize)?)?;
                        let resized = &recorded[&format!("image.resized.{index}.{budget}")];
                        assert_eq!(resized.shape(), vec![image.height as i32, image.width as i32, 3]);
                        let resized = resized.to_vec::<u8>()?;
                        let plane = image.height * image.width;
                        let (mut differing, mut furthest) = (0usize, 0u8);
                        for (place, expected) in resized.iter().enumerate() {
                            let got = (image.pixels[(place % 3) * plane + place / 3] * 255.0).round() as u8;
                            differing += (got != *expected) as usize;
                            furthest = furthest.max(got.abs_diff(*expected));
                        }
                        let (from_read, _) = pillow.add(&floats(&model.embed_image(&image)?)?, &expected);
                        println!(
                            "{label}: image {index} at {budget} from Pillow's pixels: {differing} of {} resized bytes \
                             differ from the processor's, by {furthest} at most; the vector within {from_read}",
                            resized.len(),
                        );
                        println!(
                            "{label}: {} image {index}, {} by {} to {} by {}, {} of {budget} soft tokens: the vector \
                             within {off}, cosine {cosine:.9}; the tower's embeddings off by {tower_off} at most, \
                             {mean:.6} on average (elements {size:.4} on average)",
                            if is_png { "PNG" } else { "JPEG" },
                            source.width,
                            source.height,
                            image.width,
                            image.height,
                            image.soft_tokens,
                        );
                    }
                }
                png.hold(&format!("{label}: the PNG files"), png_bar.0, png_bar.1);
                jpeg.hold(&format!("{label}: the JPEG files"), jpeg_bar.0, jpeg_bar.1);
                pillow.hold(&format!("{label}: every file from Pillow's pixels"), png_bar.0, png_bar.1);

                // text around the first image at the checkpoint's own budget
                let source = decode(&recorded["image.file.0"].to_vec::<u8>()?)?;
                let image = prepare(&source, &model.image_options(280)?)?;
                let got = floats(&model.embed_with_images(&tokens(&recorded["mixed.tokens"])?, &[&image])?)?;
                let mut mixed = Spread::new();
                mixed.add(&got, &floats(&recorded[&format!("mixed.vector{suffix}")])?);
                mixed.hold(&format!("{label}: text around an image"), png_bar.0, png_bar.1);
            }
            Ok(())
        })
        .unwrap();
}

/// A row of `length` tokens that are not special ones, between the first and the last token.
fn row(length: usize, seed: usize) -> Vec<u32> {
    let mut row = vec![2u32];
    row.extend((0..length - 2).map(|i| 1000 + ((i + 1) * (7919 + 2 * seed) % 200_000) as u32));
    row.push(1);
    row
}

/// Texts a second for rows of one length in batches of a few sizes, and images a second at each
/// budget, with the peak of MLX's memory over the weights: the best of 5 calls after 2. Nothing
/// is asserted.
#[test]
#[ignore = "needs a real checkpoint: MLX_RT_EMBEDDING_GEMMA2_MODEL"]
fn speed() {
    let dir = directory("MLX_RT_EMBEDDING_GEMMA2_MODEL");
    let worker = Worker::spawn("embeddings").unwrap();
    worker
        .run(move || {
            let model = Model::open(&dir)?;
            let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
            println!("the weights are {:.3} GiB", gib(model.bytes()));
            let measure = |call: &dyn Fn() -> Result<Array>| -> Result<(f64, usize, usize)> {
                for _ in 0..2 {
                    call()?.eval()?;
                }
                memory::clear_cache()?;
                let before = memory::active()?;
                memory::reset_peak()?;
                let mut best = f64::INFINITY;
                for _ in 0..5 {
                    let start = Instant::now();
                    call()?.eval()?;
                    best = best.min(start.elapsed().as_secs_f64());
                }
                let peak = memory::peak()?;
                Ok((best, peak, peak.saturating_sub(before)))
            };
            for length in [16usize, 128, 512, 2048] {
                for batch in [1usize, 8, 32] {
                    let rows: Vec<Vec<u32>> = (0..batch).map(|seed| row(length, seed)).collect();
                    let rows: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
                    let (best, peak, over) = measure(&|| model.embed_tokens(&rows))?;
                    println!(
                        "{length} tokens, batch {batch}: {:.1} texts a second, {:.1} ms a call, peak {:.2} GiB, \
                         {:.2} GiB over the weights",
                        batch as f64 / best,
                        best * 1000.0,
                        gib(peak),
                        gib(over),
                    );
                }
            }
            // a smooth image with a square of another colour, 1024 by 768
            let (width, height) = (1024usize, 768usize);
            let mut data = Vec::with_capacity(width * height * 3);
            for y in 0..height {
                for x in 0..width {
                    let inside = (300..600).contains(&x) && (200..500).contains(&y);
                    data.extend([(x * 255 / width) as u8, (y * 255 / height) as u8, if inside { 220 } else { 40 }]);
                }
            }
            let source = Rgb { width, height, data };
            for budget in [70usize, 280, 1120] {
                let image = prepare(&source, &model.image_options(budget)?)?;
                let (best, peak, over) = measure(&|| model.embed_image(&image))?;
                println!(
                    "an image of {} soft tokens (budget {budget}): {:.1} images a second, {:.1} ms a call, peak \
                     {:.2} GiB, {:.2} GiB over the weights",
                    image.soft_tokens,
                    1.0 / best,
                    best * 1000.0,
                    gib(peak),
                    gib(over),
                );
            }
            Ok(())
        })
        .unwrap();
}
