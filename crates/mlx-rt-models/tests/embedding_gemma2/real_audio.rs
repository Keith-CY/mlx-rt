//! The audio side of EmbeddingGemma 2 on a real checkpoint (`google/embeddinggemma-2`) against
//! mlx-vlm's results, and its speed. Ignored unless asked for:
//!
//! - `MLX_RT_EMBEDDING_GEMMA2_MODEL`: the checkpoint's directory.
//! - `MLX_RT_EMBEDDING_GEMMA2_REFERENCE`: the directory `tools/embedding_gemma2/reference_audio.py`
//!   wrote, with its made-up sounds, mlx-vlm's features of them, and the tower's embeddings and
//!   the vectors from the weights as shipped (bfloat16) and from the weights cast to float32.
//!
//! ```text
//! cargo test --release -p mlx-rt-models --test embedding_gemma2_real_audio -- --ignored --nocapture --test-threads 1
//! ```
//!
//! The tower computes in float32 whatever the weights' type; the text encoder after it runs in
//! the weights' type. `docs/embedding-gemma2.md` has the numbers measured.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mlx_rt::{load_safetensors, memory, Array, Dtype, Parameters, Params, Result, Worker};
use mlx_rt_models::embedding_gemma2::features::{Extractor, Features};
use mlx_rt_models::embedding_gemma2::{AudioConfig, Config, Model, Towers};

fn directory(variable: &str) -> PathBuf {
    PathBuf::from(std::env::var(variable).unwrap_or_else(|_| panic!("set {variable}")))
}

/// The text encoder and the audio tower of a checkpoint directory, as shipped or with its arrays
/// cast to float32.
fn model(dir: &Path, float32: bool) -> Result<Model> {
    if !float32 {
        return Model::open_with(dir, Towers { vision: false, audio: true });
    }
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let mut arrays = HashMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let file = entry.unwrap().path();
        if file.extension().is_some_and(|e| e == "safetensors") {
            for (name, array) in load_safetensors(&file)?.0 {
                if ["language_model.", "audio_tower.", "embed_audio."].iter().any(|part| name.starts_with(part)) {
                    arrays.insert(name, array.astype(Dtype::Float32)?);
                }
            }
        }
    }
    let params = Params::new(arrays);
    let audio = AudioConfig::from_json(&config)?.expect("an audio tower");
    let model = Model::new(&Config::from_json(&config)?, None, &params)?.with_audio(&audio, &params)?;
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

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().all(|x| x.is_finite()), "a value that is not a number");
    a.iter().zip(b).fold(0f32, |worst, (x, y)| worst.max((x - y).abs()))
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt())
}

fn recorded_features(recorded: &HashMap<String, Array>, sound: usize) -> Result<Features> {
    let array = &recorded[&format!("sound.{sound}.features")];
    let shape = array.shape();
    Ok(Features { frames: shape[0] as usize, mel_bins: shape[1] as usize, values: floats(array)? })
}

fn sounds(recorded: &HashMap<String, Array>) -> usize {
    (0..).take_while(|sound| recorded.contains_key(&format!("sound.{sound}.samples"))).count()
}

/// What one model's comparison found, over the sounds.
#[derive(Debug)]
struct Found {
    /// The features made here against the reference's: the largest difference
    features: f32,
    /// The tower's embeddings from the reference's features: the largest difference over the
    /// embeddings' mean size, and the smallest cosine of a row
    embeddings: f32,
    rows: f64,
    /// The vectors from the reference's features: the largest difference, the smallest cosine
    vectors: f32,
    cosine: f64,
    /// The vectors from the samples, the features made here
    from_samples: f32,
    from_samples_cosine: f64,
}

fn compare(float32: bool) -> Found {
    let (dir, reference) = (directory("MLX_RT_EMBEDDING_GEMMA2_MODEL"), directory("MLX_RT_EMBEDDING_GEMMA2_REFERENCE"));
    let worker = Worker::spawn("embeddings").unwrap();
    worker
        .run(move || {
            let (recorded, _) = load_safetensors(reference.join("reference_audio.safetensors"))?;
            let model = model(&dir, float32)?;
            let extractor = Extractor::new(&model.feature_options()?)?;
            let suffix = if float32 { "32" } else { "" };
            let hidden = model.config.hidden_size as usize;
            let mut found = Found {
                features: 0.0,
                embeddings: 0.0,
                rows: 1.0,
                vectors: 0.0,
                cosine: 1.0,
                from_samples: 0.0,
                from_samples_cosine: 1.0,
            };
            let audio = model.audio().expect("the audio tower");
            for sound in 0..sounds(&recorded) {
                let samples = floats(&recorded[&format!("sound.{sound}.samples")])?;
                let features = recorded_features(&recorded, sound)?;
                let made = extractor.log_mel(&samples)?;
                assert_eq!((made.frames, made.mel_bins), (features.frames, features.mel_bins), "sound {sound}");
                let features_off = worst(&made.values, &features.values);
                found.features = found.features.max(features_off);

                let expected = &recorded[&format!("sound.{sound}.embeddings{suffix}")];
                let got = audio.encode(&features)?;
                assert_eq!(got.shape(), expected.shape(), "sound {sound}");
                let (got, expected) = (floats(&got)?, floats(expected)?);
                let size = expected.iter().map(|x| x.abs()).sum::<f32>() / expected.len() as f32;
                let embeddings_off = worst(&got, &expected) / size;
                let rows =
                    got.chunks(hidden).zip(expected.chunks(hidden)).map(|(a, b)| cosine(a, b)).fold(1.0, f64::min);
                found.embeddings = found.embeddings.max(embeddings_off);
                found.rows = found.rows.min(rows);

                let row = tokens(&recorded[&format!("sound.{sound}.tokens")])?;
                assert_eq!(model.audio_row(features.soft_tokens())?, row, "sound {sound}");
                let vector = floats(&recorded[&format!("sound.{sound}.vector{suffix}")])?;
                let from_features = floats(&model.embed_audio(&features)?)?;
                let from_samples = floats(&model.embed_audio(&made)?)?;
                let (off, cos) = (worst(&from_features, &vector), cosine(&from_features, &vector));
                let (off_samples, cos_samples) = (worst(&from_samples, &vector), cosine(&from_samples, &vector));
                println!(
                    "sound {sound}: {} samples, {} frames, {} soft tokens; features within {features_off}; embeddings \
                     within {embeddings_off} of their mean size, rows' cosine at least {rows:.9}; vector within {off}, \
                     cosine {cos:.9}; from the samples within {off_samples}, cosine {cos_samples:.9}",
                    samples.len(),
                    features.frames,
                    features.soft_tokens()
                );
                found.vectors = found.vectors.max(off);
                found.cosine = found.cosine.min(cos);
                found.from_samples = found.from_samples.max(off_samples);
                found.from_samples_cosine = found.from_samples_cosine.min(cos_samples);
            }
            let mixed: Vec<Features> = recorded["mixed.sounds"]
                .to_vec_i32()?
                .into_iter()
                .map(|sound| recorded_features(&recorded, sound as usize))
                .collect::<Result<_>>()?;
            let row = tokens(&recorded["mixed.tokens"])?;
            let got = floats(&model.embed_with_audio(&row, &mixed.iter().collect::<Vec<_>>())?)?;
            let expected = floats(&recorded[&format!("mixed.vector{suffix}")])?;
            let (off, cos) = (worst(&got, &expected), cosine(&got, &expected));
            println!("text around two sounds: vector within {off}, cosine {cos:.9}");
            found.vectors = found.vectors.max(off);
            found.cosine = found.cosine.min(cos);
            Ok(found)
        })
        .unwrap()
}

/// With the weights in float32: features to 2e-4 (logarithms; 6.2e-5 measured), the tower's
/// embeddings to 1e-3 of their mean size (identical measured), vectors (of length one, 768 wide)
/// within 2e-5 and a cosine of 1 - 1e-7 (3.0e-7 measured).
#[test]
#[ignore = "needs a real checkpoint and mlx-vlm's results: MLX_RT_EMBEDDING_GEMMA2_MODEL, MLX_RT_EMBEDDING_GEMMA2_REFERENCE"]
fn float32_sounds_match_mlx_vlm() {
    let found = compare(true);
    println!("float32: {found:?}");
    assert!(found.features <= 2e-4, "{found:?}");
    assert!(found.embeddings <= 1e-3 && found.rows >= 1.0 - 1e-6, "{found:?}");
    assert!(found.vectors <= 2e-5 && found.cosine >= 1.0 - 1e-7, "{found:?}");
    assert!(found.from_samples <= 1e-4 && found.from_samples_cosine >= 1.0 - 1e-6, "{found:?}");
}

/// With the weights as shipped the tower still computes in float32, and is held as the float32
/// model's; the text encoder rounds every operation by a part in 256, and the vectors are held
/// as the texts' and images' are: within 0.005 and a cosine of 0.9995 from the reference's
/// features (0.0027 and 0.99993 measured), within 0.01 from the samples (0.0041 measured), whose
/// features differ in their last bits.
#[test]
#[ignore = "needs a real checkpoint and mlx-vlm's results: MLX_RT_EMBEDDING_GEMMA2_MODEL, MLX_RT_EMBEDDING_GEMMA2_REFERENCE"]
fn bfloat16_sounds_match_mlx_vlm() {
    let found = compare(false);
    println!("bfloat16: {found:?}");
    assert!(found.features <= 2e-4, "{found:?}");
    assert!(found.embeddings <= 1e-3 && found.rows >= 1.0 - 1e-6, "{found:?}");
    assert!(found.vectors <= 0.005 && found.cosine >= 0.9995, "{found:?}");
    assert!(found.from_samples <= 0.01 && found.from_samples_cosine >= 0.9995, "{found:?}");
}

/// How long a sound takes: its features on the host, and its vector on the GPU, the second of
/// three runs and after.
#[test]
#[ignore = "needs a real checkpoint and mlx-vlm's results: MLX_RT_EMBEDDING_GEMMA2_MODEL, MLX_RT_EMBEDDING_GEMMA2_REFERENCE"]
fn speed_of_sounds() {
    let (dir, reference) = (directory("MLX_RT_EMBEDDING_GEMMA2_MODEL"), directory("MLX_RT_EMBEDDING_GEMMA2_REFERENCE"));
    let worker = Worker::spawn("embeddings").unwrap();
    worker
        .run(move || {
            let (recorded, _) = load_safetensors(reference.join("reference_audio.safetensors"))?;
            let before = memory::active()?;
            let model = model(&dir, false)?;
            println!("the text encoder and the audio tower: {:.0} MB", (memory::active()? - before) as f64 / 1e6);
            let extractor = Extractor::new(&model.feature_options()?)?;
            for sound in 0..sounds(&recorded) {
                let samples = floats(&recorded[&format!("sound.{sound}.samples")])?;
                let started = Instant::now();
                let features = extractor.log_mel(&samples)?;
                let host = started.elapsed();
                let mut runs = Vec::new();
                for _ in 0..4 {
                    let started = Instant::now();
                    model.embed_audio(&features)?.eval()?;
                    runs.push(started.elapsed().as_secs_f64() * 1e3);
                }
                let seconds = samples.len().min(480_000) as f64 / 16000.0;
                let best = runs[1..].iter().cloned().fold(f64::MAX, f64::min);
                println!(
                    "{seconds:.2} s of sound, {} soft tokens: features {:.1} ms, vector {best:.1} ms (first run {:.1} ms): \
                     {:.0} times as fast as the sound",
                    features.soft_tokens(),
                    host.as_secs_f64() * 1e3,
                    runs[0],
                    seconds * 1e3 / (host.as_secs_f64() * 1e3 + best)
                );
            }
            Ok(())
        })
        .unwrap();
}
