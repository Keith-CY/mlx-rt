//! The audio side of EmbeddingGemma 2 against mlx-vlm's Python implementation, on a model small
//! enough to keep in the repository: a text encoder of three layers of width 64 and an audio
//! tower of two conformer blocks of width 32 whose linear layers cut their inputs and outputs.
//! Random weights, in float32 and in bfloat16, the type of the real checkpoint.
//!
//! `tools/embedding_gemma2/tiny_audio_reference.py` wrote the weights and mlx-vlm's results for
//! four made-up sounds of 400 to 16,128 samples: the log-mel features, the tower's embeddings,
//! the vector of each sound alone, and the vector of a row with text around two of the sounds.
use std::collections::HashMap;

use mlx_rt::{load_safetensors, Array, Dtype, Parameters, Result, Worker};
use mlx_rt_models::embedding_gemma2::features::{Extractor, FeatureOptions, Features};
use mlx_rt_models::embedding_gemma2::{Model, Towers};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/embedding_gemma2/reference");
const SOUNDS: usize = 4;

/// The model of a reference file with its audio tower, the file's recorded arrays (`ref.*`) and
/// how many arrays of weights it has.
fn load(file: &str) -> Result<(Model, HashMap<String, Array>, usize)> {
    let path = format!("{DIR}/{file}");
    let (mut arrays, _) = load_safetensors(&path)?;
    let names: Vec<String> = arrays.keys().filter(|k| k.starts_with("ref.")).cloned().collect();
    let recorded = names.into_iter().map(|k| (k.clone(), arrays.remove(&k).unwrap())).collect();
    Ok((Model::open_with(&path, Towers::ALL)?, recorded, arrays.len()))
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

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt())
}

/// The reference's features of a sound, as the tower takes them.
fn recorded_features(recorded: &HashMap<String, Array>, sound: usize) -> Result<Features> {
    let array = &recorded[&format!("ref.sound.{sound}.features")];
    let shape = array.shape();
    Ok(Features { frames: shape[0] as usize, mel_bins: shape[1] as usize, values: floats(array)? })
}

/// The features of each sound against the reference's extractor.
#[test]
fn features_match_the_reference() {
    let worker = Worker::spawn("embeddings").unwrap();
    let sounds = worker
        .run(|| {
            let (arrays, _) = load_safetensors(format!("{DIR}/tiny_audio_f32.safetensors"))?;
            (0..SOUNDS)
                .map(|sound| {
                    let expected = &arrays[&format!("ref.sound.{sound}.features")];
                    Ok((floats(&arrays[&format!("ref.sound.{sound}.samples")])?, expected.shape(), floats(expected)?))
                })
                .collect::<Result<Vec<_>>>()
        })
        .unwrap();
    let extractor = Extractor::new(&FeatureOptions::default()).unwrap();
    let mut off = 0f32;
    for (sound, (samples, shape, expected)) in sounds.iter().enumerate() {
        let features = extractor.log_mel(samples).unwrap();
        assert_eq!(vec![features.frames as i32, features.mel_bins as i32], *shape, "sound {sound}");
        assert_eq!(features.frames, extractor.frames(samples.len()));
        assert_eq!(features.soft_tokens(), extractor.soft_tokens(samples.len()));
        off = off.max(worst(&features.values, expected));
        // 16-bit samples: the same sound to a part in 65,536
        let pcm: Vec<i16> = samples.iter().map(|s| (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16).collect();
        let rounded = extractor.log_mel_pcm16(&pcm).unwrap();
        assert_eq!(rounded.frames, features.frames);
    }
    println!("features within {off} of the reference's (logarithms, -6.9 to about 4)");
    // the transform here is double precision, the reference's single
    assert!(off <= 2e-4, "features off by {off}");
}

/// What the comparison of one file found: the largest differences and the smallest cosines.
#[derive(Debug, Default)]
struct Found {
    /// The tower's embeddings from the reference's features, over their mean size
    embeddings: f32,
    /// The rows of those embeddings: the smallest cosine
    rows: f64,
    /// The vectors from the reference's features
    vectors: f32,
    /// The vectors from the samples, the features made here
    from_samples: f32,
    cosine: f64,
}

fn sounds_match(file: &str) -> Found {
    let worker = Worker::spawn("embeddings").unwrap();
    let path = file.to_string();
    worker
        .run(move || {
            let (model, recorded, weights) = load(&path)?;
            // every array of the file is one of the model's
            let mut visited = 0;
            model.parameters(&mut |_, _| visited += 1);
            assert_eq!(visited, weights, "arrays of the model against arrays of the file");
            let extractor = Extractor::new(&model.feature_options()?)?;
            let width = model.config.embedding_dim as usize;
            let mut found = Found { rows: 1.0, cosine: 1.0, ..Found::default() };
            let mut check = |got: &Array, expected: &[f32], from_samples: bool| -> Result<()> {
                assert_eq!(got.shape(), vec![width as i32]);
                assert_eq!(got.dtype(), Some(Dtype::Float32));
                let got = floats(got)?;
                let length = got.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
                assert!((length - 1.0).abs() < 1e-5, "a vector of length {length}");
                let off = worst(&got, expected);
                match from_samples {
                    true => found.from_samples = found.from_samples.max(off),
                    false => found.vectors = found.vectors.max(off),
                }
                found.cosine = found.cosine.min(cosine(&got, expected));
                Ok(())
            };
            let audio = model.audio().expect("the audio tower");
            let (mut embeddings_off, mut rows) = (0f32, 1f64);
            for sound in 0..SOUNDS {
                let features = recorded_features(&recorded, sound)?;
                let expected = &recorded[&format!("ref.sound.{sound}.embeddings")];
                let got = audio.encode(&features)?;
                assert_eq!(got.shape(), expected.shape(), "sound {sound}");
                assert_eq!(got.dtype(), Some(Dtype::Float32));
                let (got, expected) = (floats(&got)?, floats(expected)?);
                let size = expected.iter().map(|x| x.abs()).sum::<f32>() / expected.len() as f32;
                embeddings_off = embeddings_off.max(worst(&got, &expected) / size);
                let hidden = model.config.hidden_size as usize;
                for (a, b) in got.chunks(hidden).zip(expected.chunks(hidden)) {
                    rows = rows.min(cosine(a, b));
                }

                let row = tokens(&recorded, &format!("ref.sound.{sound}.tokens"))?;
                assert_eq!(model.audio_row(features.soft_tokens())?, row, "sound {sound}");
                let vector = floats(&recorded[&format!("ref.sound.{sound}.vector")])?;
                check(&model.embed_audio(&features)?, &vector, false)?;
                let samples = floats(&recorded[&format!("ref.sound.{sound}.samples")])?;
                check(&model.embed_audio(&extractor.log_mel(&samples)?)?, &vector, true)?;
            }
            // the sounds' rows in one padded batch
            let all: Vec<Features> =
                (0..SOUNDS).map(|sound| recorded_features(&recorded, sound)).collect::<Result<_>>()?;
            let together = model.embed_sounds(&all.iter().collect::<Vec<_>>())?;
            assert_eq!(together.shape(), vec![SOUNDS as i32, width as i32]);
            for sound in 0..SOUNDS {
                let vector = floats(&recorded[&format!("ref.sound.{sound}.vector")])?;
                check(&together.at(0, sound as i32)?, &vector, false)?;
            }
            assert!(model.embed_sounds(&[]).is_err());
            // text around two sounds, which the reference ran as one padded batch
            let mixed: Vec<Features> = recorded["ref.mixed.sounds"]
                .to_vec_i32()?
                .into_iter()
                .map(|sound| recorded_features(&recorded, sound as usize))
                .collect::<Result<_>>()?;
            let row = tokens(&recorded, "ref.mixed.tokens")?;
            let got = model.embed_with_audio(&row, &mixed.iter().collect::<Vec<_>>())?;
            check(&got, &floats(&recorded["ref.mixed.vector"])?, false)?;

            // what is refused: a row whose placeholders are not the sounds', and a sound in a
            // row of text
            assert!(model.embed_with_audio(&row, &[&mixed[0]]).is_err());
            assert!(model.embed_with_audio(&row[..row.len() - 1], &[]).is_err());
            assert!(model.embed_tokens(&[&row]).is_err());
            found.embeddings = embeddings_off;
            found.rows = rows;
            Ok(found)
        })
        .unwrap()
}

#[test]
fn float32_sounds_match_mlx_vlm() {
    let found = sounds_match("tiny_audio_f32.safetensors");
    println!("float32: {found:?}");
    assert!(found.embeddings <= 1e-4, "{found:?}");
    assert!(found.rows >= 1.0 - 1e-8, "{found:?}");
    assert!(found.vectors <= 1e-5, "{found:?}");
    assert!(found.from_samples <= 1e-4, "{found:?}");
    assert!(found.cosine >= 1.0 - 1e-8, "{found:?}");
}

/// The tower computes in float32 whatever the weights' type, so its embeddings are held as
/// closely as the float32 model's; the text encoder after it runs in bfloat16, where every
/// operation rounds by a part in 256, and the reference ran on the CPU.
#[test]
fn bfloat16_sounds_match_mlx_vlm() {
    let found = sounds_match("tiny_audio_bf16.safetensors");
    println!("bfloat16: {found:?}");
    assert!(found.embeddings <= 1e-4, "{found:?}");
    assert!(found.rows >= 1.0 - 1e-8, "{found:?}");
    assert!(found.vectors <= 0.02, "{found:?}");
    assert!(found.from_samples <= 0.02, "{found:?}");
    assert!(found.cosine >= 0.999, "{found:?}");
}

/// A model opened as before has no audio tower, and says so; the file's audio weights are left
/// alone.
#[test]
fn the_tower_is_built_only_when_asked_for() {
    let worker = Worker::spawn("embeddings").unwrap();
    worker
        .run(|| {
            let path = format!("{DIR}/tiny_audio_f32.safetensors");
            let model = Model::open(&path)?;
            assert!(model.audio().is_none());
            assert!(model.feature_options().is_err());
            assert!(model.audio_row(3).is_err());
            let silence = Features { mel_bins: 128, frames: 4, values: vec![0.0; 4 * 128] };
            assert!(model.embed_audio(&silence).is_err());
            assert_eq!(Towers::default(), Towers { vision: true, audio: false });
            // the text encoder is the same with and without the tower
            let with = Model::open_with(&path, Towers::ALL)?;
            let none = Model::open_with(&path, Towers::NONE)?;
            let row: &[u32] = &[2, 40, 41, 42, 1];
            let expected = model.embed_tokens(&[row])?.to_vec_f32()?;
            assert_eq!(with.embed_tokens(&[row])?.to_vec_f32()?, expected);
            assert_eq!(none.embed_tokens(&[row])?.to_vec_f32()?, expected);
            Ok(())
        })
        .unwrap();
}
