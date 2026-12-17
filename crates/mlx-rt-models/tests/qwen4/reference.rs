//! A real Qwen4 checkpoint against the reference implementation's exported outputs. Ignored
//! unless asked for: the tests need the checkpoint and the export, named by two environment
//! variables, and tens of gigabytes of memory.
//!
//! - `MLX_RT_QWEN4_MODEL`: the checkpoint's directory (`config.json` and its safetensors files).
//! - `MLX_RT_QWEN4_REFERENCE`: a directory with `meta.json` and `ref.safetensors`, exported by
//!   `tools/qwen4/reference.py --float32` (every floating-point weight cast to float32): for each
//!   prompt its tokens, the hyper state after every layer at every position (`p{i}.layer{j}`),
//!   the scores after the last position (`p{i}.logits`), the tokens a greedy continuation picks,
//!   how close each of the reference's own discrete choices was (`p{i}.expert_gap`,
//!   `p{i}.block_gap`), for a long prompt the blocks its queries selected (`p{i}.blocks`), and
//!   the rows of the n-gram table that short token sequences read.
//! - `MLX_RT_QWEN4_REFERENCE_SHIPPED` (optional): the same prompts exported without `--float32`,
//!   the checkpoint as shipped, for the bar of `as_shipped_against_the_float32_reference`.
//!
//! Why float32 against float32: the checkpoint's weights are bfloat16, in which every step
//! rounds by a few thousandths, and two implementations that order their operations differently
//! drift apart over forty layers until the most probable token can differ; the reference itself
//! does not agree with its own float32 run. Cast to float32, both compute the same function to
//! float32's rounding, and what is left are discrete choices at near ties (the eighth and ninth
//! expert of a token, the last block a query selects), which the long prompts are checked around.
#![allow(clippy::type_complexity)]
#[path = "common.rs"]
mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use common::Alone;
use mlx_rt::serve::GroupRead;
use mlx_rt::{dequantize, load_safetensors, Array, Dtype, Params, QuantizationConfig, Result, StoredArrays};
use mlx_rt_models::qwen4::config::Config;
use mlx_rt_models::qwen4::hash::NgramHash;
use mlx_rt_models::qwen4::model::{Mixer, Model};

fn directory(variable: &str) -> PathBuf {
    PathBuf::from(std::env::var(variable).unwrap_or_else(|_| panic!("set {variable}")))
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    files.sort();
    files
}

/// The checkpoint's arrays by name, not read yet.
fn arrays(dir: &Path) -> HashMap<String, Array> {
    files(dir).iter().flat_map(|file| load_safetensors(file).unwrap().0).collect()
}

/// The model with every half-precision array cast to float32, as the reference export had it.
fn load_float32(dir: &Path) -> Result<Model> {
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let wide = arrays(dir)
        .into_iter()
        .map(|(name, array)| match array.dtype() {
            Some(Dtype::Bfloat16 | Dtype::Float16) => Ok((name, array.astype(Dtype::Float32)?)),
            _ => Ok((name, array)),
        })
        .collect::<Result<HashMap<_, _>>>()?;
    let params = Params::new(wide).with_quantization(QuantizationConfig::from_config_json(&config)?);
    let model = Model::load(&Config::from_json(&config)?, &params, &StoredArrays::from_dir(dir)?)?;
    params.finish()?;
    mlx_rt::Parameters::eval(&model)?;
    Ok(model)
}

struct Prompt {
    name: String,
    tokens: Vec<u32>,
    greedy: Vec<u32>,
}

fn meta(reference: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(reference.join("meta.json")).unwrap()).unwrap()
}

fn ids(value: &serde_json::Value) -> Vec<u32> {
    value.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
}

fn prompts(reference: &Path) -> Vec<Prompt> {
    prompts_of(reference, true)
}

/// The prompts of an export made in float32 (`float32`) or as shipped.
fn prompts_of(reference: &Path, float32: bool) -> Vec<Prompt> {
    let meta = meta(reference);
    assert_eq!(meta["float32"].as_bool(), Some(float32), "the reference's float32 flag is not {float32}");
    meta["prompts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            assert_eq!(p["positions"].as_str(), Some("all"));
            Prompt {
                name: p["name"].as_str().unwrap().to_string(),
                tokens: ids(&p["tokens"]),
                greedy: ids(&p["greedy"]),
            }
        })
        .collect()
}

fn scalar(array: &Array) -> f32 {
    array.astype(Dtype::Float32).unwrap().reshape(&[]).unwrap().item::<f32>().unwrap()
}

fn floats(array: &Array) -> Vec<f32> {
    array.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap()
}

fn argmax(row: &[f32]) -> usize {
    row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

/// `sum(p * (log p - log q))` for the distributions of two rows of scores.
fn divergence(p: &[f32], q: &[f32]) -> f64 {
    let log_softmax = |row: &[f32]| -> Vec<f64> {
        let most = row.iter().copied().fold(f32::MIN, f32::max) as f64;
        let total: f64 = row.iter().map(|&x| (x as f64 - most).exp()).sum();
        row.iter().map(|&x| x as f64 - most - total.ln()).collect()
    };
    let (p, q) = (log_softmax(p), log_softmax(q));
    p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum()
}

/// The greedy continuation of what `alone` has read, from the scores `logits`.
fn continue_greedy(model: &Model, alone: &mut Alone, mut logits: Array, count: usize) -> Vec<u32> {
    let mut tokens = Vec::new();
    for _ in 0..count {
        let token = argmax(&floats(&logits)) as u32;
        tokens.push(token);
        logits = alone.read(model, &[token]).unwrap().0;
    }
    tokens
}

/// The rows the n-gram layer reads from the real table's files against the rows of its parts
/// loaded by MLX and unpacked, bit for bit: the rows a text hashes to, with end-of-sequence
/// tokens in it, and the first and last rows of parts. Loading the model also checks the
/// checkpoint's stored constants of the hash against those computed from the configuration.
#[test]
#[ignore = "needs a real checkpoint: MLX_RT_QWEN4_MODEL"]
fn the_real_tables_rows() {
    let dir = directory("MLX_RT_QWEN4_MODEL");
    let config = Config::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let model = common::load(&dir).unwrap();
    let layer = config.table_layers[0] as usize;
    let table = &model.layers[layer].table.as_ref().unwrap().0.table;
    let hash = NgramHash::new(&config, 0);
    let eos = config.eos_token;
    let text: Vec<u32> = (0..600u32).map(|i| if i % 97 == 50 { eos } else { (i * 7919 + 13) % 240_000 }).collect();
    let mut rows = Vec::new();
    hash.rows_of(&[], &text, &mut rows);
    let parts = config.ngram_parts as u64;
    let total = hash.rows().div_ceil(config.ngram_vocab_divisor as u64) * config.ngram_vocab_divisor as u64;
    let (base, extra) = (total / parts, total % parts);
    let boundary = extra * (base + 1);
    rows.extend([0, base - 1, base, base + 1, boundary.max(1) - 1, boundary, total - 1, hash.rows() - 1]);
    let read = floats(&table.take(&rows, model.dtype).unwrap());
    let width = table.width() as usize;
    let stored = arrays(&dir);
    let scheme = mlx_rt::Quantization::Affine { group_size: 32, bits: 4 };
    let mut differing = 0;
    for (at, &row) in rows.iter().enumerate() {
        let (part, local) = match row < boundary {
            true => (row / (base + 1), row % (base + 1)),
            false => (extra + (row - boundary) / base, (row - boundary) % base),
        };
        let name = format!("language_model.model.layers.{layer}.ple.ple_embedding.ngram_embedding.shards.{part}");
        let index = Array::from_i32(&[local as i32], &[1]).unwrap();
        let piece = |what: &str| stored[&format!("{name}.{what}")].take(&index, 0).unwrap();
        let expected = floats(&dequantize(&piece("weight"), &piece("scales"), Some(&piece("biases")), scheme).unwrap());
        let got = &read[at * width..(at + 1) * width];
        differing += usize::from(got.iter().zip(&expected).any(|(a, b)| a.to_bits() != b.to_bits()));
    }
    println!(
        "{} rows of {} values read from the files, {differing} differ from the table unpacked by MLX",
        rows.len(),
        width
    );
    assert_eq!(differing, 0);
    assert!(read.iter().any(|&x| x != 0.0));
    println!("the table: {:.2} GB left in the files", model.table_bytes() as f64 / 1e9);
}

/// The rows of the n-gram table that token sequences read, against the rows the reference read
/// for them: sequences with end-of-sequence tokens inside, at the start, twice in a row and at
/// the end, each read whole and read in two spans (the second span given the tokens before it).
#[test]
#[ignore = "needs a real checkpoint's configuration and the reference's export: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn the_references_rows() {
    let (dir, reference) = (directory("MLX_RT_QWEN4_MODEL"), directory("MLX_RT_QWEN4_REFERENCE"));
    let config = Config::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let hash = NgramHash::new(&config, 0);
    let meta = meta(&reference);
    let Some(cases) = meta["rows"].as_array().filter(|cases| !cases.is_empty()) else {
        println!("this export has no rows of the table: nothing checked");
        return;
    };
    let (mut checked, mut with_eos) = (0, 0);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let tokens = ids(&case["tokens"]);
        let split = case["split"].as_u64().unwrap() as usize;
        assert_eq!(
            case["split_equal"].as_bool(),
            Some(true),
            "{name}: the reference's two calls read other rows than its one"
        );
        let want: Vec<u64> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap().iter().map(|id| id.as_u64().unwrap()))
            .collect();
        assert_eq!(want.len(), tokens.len() * hash.heads(), "{name}");
        let mut whole = Vec::new();
        hash.rows_of(&[], &tokens, &mut whole);
        assert_eq!(whole, want, "{name}: read whole");
        let mut pieces = Vec::new();
        hash.rows_of(&[], &tokens[..split], &mut pieces);
        hash.rows_of(&tokens[..split], &tokens[split..], &mut pieces);
        assert_eq!(pieces, want, "{name}: read in two spans from position {split}");
        checked += want.len();
        with_eos += usize::from(tokens.contains(&config.eos_token));
    }
    println!(
        "{} sequences ({with_eos} with end-of-sequence tokens), {checked} rows: all equal to the reference's",
        cases.len()
    );
    assert!(with_eos > 0);
}

/// A prompt with an image in float32, against the float32 reference
/// (`tools/qwen4/image_reference.py`): from the reference's embeddings of the image, placed by its
/// rows and columns, the scores after the prompt and the greedy continuation. The same prompt
/// with the image's tokens counted one after another, as text is, is reported beside it: what the
/// places are worth. Required: the same most probable token, the same greedy continuation, and a
/// divergence of at most 5e-3 (most prompts are within 1e-6; one where the two sides pick another
/// expert or block at a near tie is further off, as for text).
#[test]
#[ignore = "needs a real checkpoint and the reference's export: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_IMAGE_REFERENCE"]
fn float32_with_an_image_against_the_reference() {
    use mlx_rt::serve::Placement;
    use mlx_rt_models::qwen4::image::grid_places;

    let (dir, reference) = (directory("MLX_RT_QWEN4_MODEL"), directory("MLX_RT_QWEN4_IMAGE_REFERENCE"));
    let model = load_float32(&dir).unwrap();
    let (expected, _) = load_safetensors(reference.join("image.safetensors")).unwrap();
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference.join("image.json")).unwrap()).unwrap();
    assert_eq!(meta["float32"].as_bool(), Some(true));
    let ids = |value: &serde_json::Value| -> Vec<u32> {
        value.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
    };
    let mut failed = Vec::new();
    for (i, case) in meta["cases"].as_array().unwrap().iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        let (tokens, greedy) = (ids(&case["tokens"]), ids(&case["greedy"]));
        let start = case["start"].as_u64().unwrap() as usize;
        let (rows, columns) = (case["rows"].as_u64().unwrap() as usize, case["columns"].as_u64().unwrap() as usize);
        let embeddings = &expected[&format!("c{i}.embeddings")];
        let theirs = floats(&expected[&format!("c{i}.logits")]);
        let places = grid_places(rows, columns);
        let placement = Placement { start: start as i32, offsets: places.offsets, advance: places.advance as i32 };
        let run = |placement: Option<Placement>| {
            let mut alone = Alone::sized(&model, 32, tokens.len().div_ceil(32) as u32 + 2);
            alone.image = Some((start, embeddings.clone(), placement));
            let (logits, _) = alone.read(&model, &tokens).unwrap();
            let ours = floats(&logits);
            let off = ours.iter().zip(&theirs).fold(0f32, |worst, (a, b)| worst.max((a - b).abs()));
            let same_top = argmax(&ours) == argmax(&theirs);
            let continued = continue_greedy(&model, &mut alone, logits, greedy.len());
            let same = continued.iter().zip(&greedy).take_while(|(a, b)| a == b).count();
            (off, same_top, divergence(&theirs, &ours), same)
        };
        let (off, same_top, kl, same) = run(Some(placement));
        let (flat_off, flat_top, flat_kl, flat_same) = run(None);
        println!(
            "{name} ({} tokens, an image of {rows} by {columns}): scores off by {off:.3e}, most probable token {}, \
             KL(reference || ours) {kl:.3e}, greedy tokens equal: {same} of {}; counted as text: scores off by \
             {flat_off:.3e}, most probable token {}, KL {flat_kl:.3e}, greedy tokens equal: {flat_same}",
            tokens.len(),
            if same_top { "the same" } else { "another" },
            greedy.len(),
            if flat_top { "the same" } else { "another" },
        );
        if !same_top || same != greedy.len() || kl > 5e-3 {
            failed.push(name.to_string());
        }
    }
    assert!(failed.is_empty(), "apart from the reference: {failed:?}");
}

/// In float32, against the float32 reference. Prompts of up to 512 tokens: the hyper state after
/// every layer within a thousandth of the reference's largest value, the same most probable
/// token, the same greedy continuation. Longer prompts: the first four layers (three gated delta
/// layers, one of them with the n-gram layer, and the first attention layer) within the same
/// bound while that attention layer reads every position, and within a hundredth once it selects
/// blocks; after them a position where the two sides picked
/// another expert or block at a near tie differs from there on, so what is reported is how many
/// positions stay within the bound at the last layer, and what is required is that the last
/// layer's difference stays small against its values.
#[test]
#[ignore = "needs a real checkpoint and the reference's export: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn float32_against_the_reference() {
    let (dir, reference) = (directory("MLX_RT_QWEN4_MODEL"), directory("MLX_RT_QWEN4_REFERENCE"));
    let model = load_float32(&dir).unwrap();
    assert_eq!(model.dtype, Dtype::Float32);
    let (expected, _) = load_safetensors(reference.join("ref.safetensors")).unwrap();
    let layers = model.layers.len();
    for (i, prompt) in prompts(&reference).iter().enumerate() {
        let count = prompt.tokens.len();
        let strict = count <= 512;
        let mut alone = Alone::sized(&model, 32, count.div_ceil(32) as u32 + 2);
        // per layer: the largest difference over the reference's largest value; at the last
        // layer also the share of positions within the bound and the relative RMS difference
        let mut ratios = vec![0.0f32; layers];
        let (mut within, mut rms) = (0.0f32, 0.0f32);
        let mut boundary = |index: usize, built: &[&Array]| -> Result<()> {
            mlx_rt::eval_all(built)?;
            let got = built[built.len() - 1];
            let want = &expected[&format!("p{i}.layer{index}")];
            assert_eq!(got.shape(), want.shape(), "{}: layer {index}", prompt.name);
            let difference = got.sub(want)?;
            let scale = scalar(&want.abs()?.max(None, false)?);
            ratios[index] = scalar(&difference.abs()?.max(None, false)?) / scale;
            if index == layers - 1 {
                let rows = floats(&difference.abs()?.max(Some(1), false)?);
                within = rows.iter().filter(|&&d| d <= 1e-3 * scale).count() as f32 / rows.len() as f32;
                rms = (scalar(&difference.square()?.mean(None, false)?) / scalar(&want.square()?.mean(None, false)?))
                    .sqrt();
            }
            Ok(())
        };
        let (logits, _) = alone.read_with(&model, &prompt.tokens, Some(&mut boundary)).unwrap();
        let (got, want) = (floats(&logits), floats(&expected[&format!("p{i}.logits")]));
        let (worst_layer, worst) = ratios.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        let early = ratios[..4.min(layers)].iter().copied().fold(0.0, f32::max);
        let greedy = continue_greedy(&model, &mut alone, logits, prompt.greedy.len());
        let same = greedy.iter().zip(&prompt.greedy).take_while(|(a, b)| a == b).count();
        println!(
            "{} ({count} tokens): largest difference over the reference's largest value, first four layers {early:.2e}, \
             all layers {worst:.2e} (layer {worst_layer}); last layer: {:.1} % of positions within 1e-3, relative RMS \
             {rms:.2e}; scores off by {:.3e}, most probable token {}; greedy tokens equal: {same} of {}",
            prompt.name,
            100.0 * within,
            common::worst(&got, &want),
            if argmax(&got) == argmax(&want) { "the same" } else { "another" },
            prompt.greedy.len(),
        );
        // a prompt whose first attention layer selects blocks has near ties in the first four
        // layers too (three positions of 16,126 in one such prompt); the layer-by-layer test is
        // the one that holds every position to the bound or to a tie
        let early_bound = if count > model.config.scorer_budget as usize { 1e-2 } else { 1e-3 };
        assert!(early < early_bound, "{}: the first four layers are off by {early}", prompt.name);
        assert!(rms < 0.3, "{}: the last layer's relative RMS difference is {rms}", prompt.name);
        if strict {
            assert!(worst < 1e-3, "{}: layer {worst_layer} is off by {worst}", prompt.name);
            assert_eq!(argmax(&got), argmax(&want), "{}: another most probable token", prompt.name);
            assert_eq!(greedy, prompt.greedy, "{}: another greedy continuation", prompt.name);
        }
        mlx_rt::memory::clear_cache().unwrap();
    }
}

/// The long prompts layer by layer, each layer reading the reference's output of the layer
/// before, so that a discrete choice that went the other way in one layer is seen there and
/// nowhere else. A position may be further than a thousandth of the reference's largest value
/// only if one of the layer's choices at that position was close: the probability of the last
/// expert picked within `EXPERT_GAP` of the best one left out, or the score of the last block
/// selected within `BLOCK_GAP` of the best one left out. Such positions are counted and listed
/// by layer; every other position, of every layer, must be within the bound.
///
/// Where the export has the blocks the reference's queries selected (`p{i}.blocks`), the blocks
/// ours select are compared with them, query by query: two sets may differ only at a query whose
/// last block was within `BLOCK_GAP` of the best one left out, on either side.
///
/// The prompt is read whole, or `piece` tokens at a time with the selected keys and values read
/// as `read` says.
fn long_prompts_layer_by_layer(piece: Option<usize>, read: GroupRead) {
    const EXPERT_GAP: f32 = 1e-5;
    const BLOCK_GAP: f32 = 1e-4;
    let (dir, reference) = (directory("MLX_RT_QWEN4_MODEL"), directory("MLX_RT_QWEN4_REFERENCE"));
    let mut model = load_float32(&dir).unwrap();
    for layer in &mut model.layers {
        if let Mixer::Qsa { layer, .. } = &mut layer.mixer {
            layer.read = read;
        }
    }
    let (ratio, top) = (model.config.scorer_ratio as usize, model.config.top_blocks() as usize);
    let (expected, _) = load_safetensors(reference.join("ref.safetensors")).unwrap();
    for (i, prompt) in prompts(&reference).iter().enumerate().filter(|(_, p)| p.tokens.len() > 512) {
        let count = prompt.tokens.len();
        let mut alone = Alone::sized(&model, 32, count.div_ceil(32) as u32 + 2);
        let (mut listed, mut unexplained) = (Vec::new(), Vec::new());
        let (mut close, mut selecting, mut worst_far) = (0usize, 0usize, 0.0f32);
        // how close the reference's own choices were, if the export has them: [layers, tokens]
        // and [attention layers, tokens]
        let rows_of = |name: String| -> Option<Vec<f32>> { expected.get(&name).map(floats) };
        let (their_experts, their_blocks) = (rows_of(format!("p{i}.expert_gap")), rows_of(format!("p{i}.block_gap")));
        // the blocks the reference's queries selected: [attention layers, tokens, top], ascending, -1 for none
        let their_picks = expected.get(&format!("p{i}.blocks")).map(|blocks| {
            assert_eq!(blocks.shape()[1..], [count as i32, top as i32]);
            blocks.astype(Dtype::Int32).unwrap().to_vec_i32().unwrap()
        });
        let attention_layers: Vec<usize> = match &meta(&reference)["attention_layers"] {
            serde_json::Value::Array(layers) => layers.iter().map(|layer| layer.as_u64().unwrap() as usize).collect(),
            _ => Vec::new(),
        };
        let mut by_their_gap_only = 0usize;
        // queries whose blocks were compared, those with another set, and those of them with no close score
        let (mut compared, mut other_sets, mut other_unexplained) = (0usize, 0usize, Vec::new());
        let mut from = 0usize;
        for tokens in prompt.tokens.chunks(piece.unwrap_or(count)) {
            let len = tokens.len();
            let mut visit = |index: usize,
                             out: Array,
                             probe: mlx_rt_models::qwen4::model::Probe<'_>|
             -> Result<Array> {
                let whole = &expected[&format!("p{i}.layer{index}")];
                let scale = scalar(&whole.abs()?.max(None, false)?);
                let want = match len == count {
                    true => whole.clone(),
                    false => whole.range(0, from as i32..(from + len) as i32)?,
                };
                let off = floats(&out.sub(&want)?.abs()?.max(Some(1), false)?);
                let experts = floats(probe.experts.as_ref().expect("every layer has experts"));
                let blocks = probe.blocks.as_ref().map(floats);
                selecting += blocks.iter().flatten().filter(|gap| gap.is_finite()).count();
                let attention = attention_layers.iter().position(|&layer| layer == index);
                let their_gap =
                    |position: usize| attention.zip(their_blocks.as_ref()).map(|(a, gap)| gap[a * count + position]);
                let mut far = Vec::new();
                for at in 0..len {
                    let position = from + at;
                    let ours = experts[at] <= EXPERT_GAP || blocks.as_ref().is_some_and(|b| b[at] <= BLOCK_GAP);
                    let theirs = their_experts.as_ref().is_some_and(|gap| gap[index * count + position] <= EXPERT_GAP)
                        || their_gap(position).is_some_and(|gap| gap <= BLOCK_GAP);
                    let near = ours || theirs;
                    by_their_gap_only += usize::from(theirs && !ours && off[at] > 1e-3 * scale);
                    close += usize::from(near);
                    if off[at] > 1e-3 * scale {
                        far.push(position);
                        worst_far = worst_far.max(off[at] / scale);
                        if !near {
                            let block = blocks.as_ref().map(|b| b[at]);
                            unexplained.push(format!(
                                    "layer {index} position {position}: off by {:.2e}, expert gap {:.2e}, block gap {block:?}",
                                    off[at] / scale,
                                    experts[at]
                                ));
                        }
                    }
                }
                if !far.is_empty() {
                    listed.push(format!("layer {index}: {far:?}"));
                }
                if let Some((a, theirs)) = attention.zip(their_picks.as_ref()) {
                    // ours: what the layer listed, or every complete block for a span that selected nothing
                    let picked = probe.picked.as_ref().map(|picked| {
                        assert_eq!(picked.shape(), [len as i32, top as i32]);
                        picked.to_vec_i32().unwrap()
                    });
                    for at in 0..len {
                        let position = from + at;
                        let complete = (position + 1) / ratio;
                        let mut ours: Vec<i32> = match &picked {
                            Some(picked) => {
                                picked[at * top..(at + 1) * top].iter().copied().filter(|&b| b >= 0).collect()
                            }
                            None => Vec::new(),
                        };
                        if ours.is_empty() && complete <= top {
                            ours = (0..complete as i32).collect();
                        }
                        ours.sort_unstable();
                        let row = &theirs[(a * count + position) * top..(a * count + position + 1) * top];
                        let wanted: Vec<i32> = row.iter().copied().filter(|&b| b >= 0).collect();
                        compared += 1;
                        if ours != wanted {
                            other_sets += 1;
                            let gap = blocks.as_ref().map(|b| b[at]);
                            let near = gap.is_some_and(|gap| gap <= BLOCK_GAP)
                                || their_gap(position).is_some_and(|gap| gap <= BLOCK_GAP);
                            if !near {
                                let only = |a: &[i32], b: &[i32]| -> Vec<i32> {
                                    a.iter().copied().filter(|x| b.binary_search(x).is_err()).collect()
                                };
                                other_unexplained.push(format!(
                                    "layer {index} position {position}: ours only {:?}, the reference's only {:?}, \
                                         gap {gap:?}, the reference's {:?}",
                                    only(&ours, &wanted),
                                    only(&wanted, &ours),
                                    their_gap(position)
                                ));
                            }
                        }
                    }
                }
                // the next layer reads what the reference's read
                Ok(want)
            };
            alone.read_layerwise(&model, tokens, &mut visit).unwrap();
            from += len;
        }
        let far: usize = listed.iter().map(|line| line.matches(',').count() + 1).sum();
        println!(
            "{} ({count} tokens, {} layers, {}): {far} of {} (layer, position) pairs further than 1e-3 (the furthest \
             {worst_far:.2e}), {} of them with no choice within the thresholds on either side ({by_their_gap_only} close \
             on the reference's side only); {close} pairs had such a choice; {selecting} queries selected blocks",
            prompt.name,
            model.layers.len(),
            match piece {
                Some(piece) => format!("{piece} tokens at a time, {read:?}"),
                None => format!("read whole, {read:?}"),
            },
            count * model.layers.len(),
            unexplained.len(),
        );
        for line in &listed {
            println!("  {line}");
        }
        println!(
            "  blocks: {compared} queries compared with the reference's, {other_sets} with another set, {} of them \
             with no score within {BLOCK_GAP:e}",
            other_unexplained.len()
        );
        assert!(
            unexplained.is_empty(),
            "{}: {} positions differ with no close choice:\n{}",
            prompt.name,
            unexplained.len(),
            unexplained.join("\n")
        );
        assert!(
            other_unexplained.is_empty(),
            "{}: {} queries selected other blocks than the reference's with no close score:\n{}",
            prompt.name,
            other_unexplained.len(),
            other_unexplained.join("\n")
        );
        assert!(their_picks.is_none() || compared == count * attention_layers.len());
        mlx_rt::memory::clear_cache().unwrap();
    }
}

/// [`long_prompts_layer_by_layer`] with each prompt read whole.
#[test]
#[ignore = "needs a real checkpoint and the reference's export: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn float32_long_prompts_layer_by_layer() {
    long_prompts_layer_by_layer(None, GroupRead::Auto);
}

/// [`long_prompts_layer_by_layer`] with each prompt read 2,048 tokens at a time, as a server
/// reads one, and every selecting chunk's keys and values read in place: the cache a chunk reads
/// was written by the chunks before it.
#[test]
#[ignore = "needs a real checkpoint and the reference's export: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn float32_long_prompts_layer_by_layer_in_chunks() {
    long_prompts_layer_by_layer(Some(2048), GroupRead::InPlace(None));
}

/// The checkpoint as shipped (bfloat16) against the float32 reference: not bits, but how far the
/// answer moves. Reported per prompt: whether the most probable token is the same, the
/// divergence of the two distributions, the largest difference in the scores, and how many
/// greedy tokens agree before the first that differs. A prompt of up to 512 tokens must keep its
/// most probable token unless the reference's two best are close.
#[test]
#[ignore = "needs a real checkpoint and the reference's export: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn as_shipped_against_the_float32_reference() {
    let (dir, reference) = (directory("MLX_RT_QWEN4_MODEL"), directory("MLX_RT_QWEN4_REFERENCE"));
    let model = common::load(&dir).unwrap();
    assert_eq!(model.dtype, Dtype::Bfloat16);
    let (expected, _) = load_safetensors(reference.join("ref.safetensors")).unwrap();
    let last = model.layers.len() - 1;
    // the reference run as shipped, if there is an export of it: prompts by name
    let shipped = std::env::var("MLX_RT_QWEN4_REFERENCE_SHIPPED").ok().map(PathBuf::from).map(|dir| {
        let (arrays, _) = load_safetensors(dir.join("ref.safetensors")).unwrap();
        (prompts_of(&dir, false), arrays)
    });
    // per prompt: (ours, the reference's own) for the divergence, the top token kept, greedy tokens kept
    let mut bar: Vec<[(f64, f64); 3]> = Vec::new();
    for (i, prompt) in prompts(&reference).iter().enumerate() {
        let count = prompt.tokens.len();
        let mut alone = Alone::sized(&model, 32, count.div_ceil(32) as u32 + 2);
        let (logits, hidden) = alone.read(&model, &prompt.tokens).unwrap();
        let want_hidden = &expected[&format!("p{i}.layer{last}")];
        let difference = hidden.astype(Dtype::Float32).unwrap().sub(want_hidden).unwrap();
        let rms = (scalar(&difference.square().unwrap().mean(None, false).unwrap())
            / scalar(&want_hidden.square().unwrap().mean(None, false).unwrap()))
        .sqrt();
        let (got, want) = (floats(&logits), floats(&expected[&format!("p{i}.logits")]));
        let kl = divergence(&want, &got);
        let best = argmax(&want);
        let mut sorted = want.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let margin = sorted[0] - sorted[1];
        let greedy = continue_greedy(&model, &mut alone, logits, prompt.greedy.len());
        let same = greedy.iter().zip(&prompt.greedy).take_while(|(a, b)| a == b).count();
        println!(
            "{} ({count} tokens): most probable token {} (the reference's margin {margin:.3}); KL(reference || ours) \
             {kl:.3e}; scores off by {:.3}; last layer relative RMS {rms:.3e}; greedy tokens equal: {same} of {}",
            prompt.name,
            if argmax(&got) == best { "the same" } else { "another" },
            common::worst(&got, &want),
            prompt.greedy.len(),
        );
        if let Some((theirs, arrays)) = &shipped {
            let j = theirs.iter().position(|p| p.name == prompt.name).expect("the same prompts in both exports");
            assert_eq!(theirs[j].tokens, prompt.tokens);
            let own = floats(&arrays[&format!("p{j}.logits")]);
            let their_kl = divergence(&want, &own);
            let their_same = theirs[j].greedy.iter().zip(&prompt.greedy).take_while(|(a, b)| a == b).count();
            let both = greedy.iter().zip(&theirs[j].greedy).take_while(|(a, b)| a == b).count();
            println!(
                "  the reference as shipped against its float32 run: most probable token {}; KL {their_kl:.3e}; scores off \
                 by {:.3}; greedy tokens equal: {their_same} of {}. Ours against the reference as shipped: KL(theirs || \
                 ours) {:.3e}; greedy tokens equal: {both}",
                if argmax(&own) == best { "the same" } else { "another" },
                common::worst(&own, &want),
                prompt.greedy.len(),
                divergence(&own, &got),
            );
            let share = |same: usize| same as f64 / prompt.greedy.len().max(1) as f64;
            bar.push([
                (kl, their_kl),
                (f64::from(argmax(&got) == best), f64::from(argmax(&own) == best)),
                (share(same), share(their_same)),
            ]);
        }
        assert!(kl < 0.2, "{}: the distribution moved by {kl}", prompt.name);
        if count <= 512 && margin > 1.0 {
            assert_eq!(argmax(&got), best, "{}: another most probable token", prompt.name);
        }
        mlx_rt::memory::clear_cache().unwrap();
    }
    if !bar.is_empty() {
        let mean = |which: usize, side: fn(&(f64, f64)) -> f64| {
            bar.iter().map(|row| side(&row[which])).sum::<f64>() / bar.len() as f64
        };
        let (ours, theirs): (fn(&(f64, f64)) -> f64, fn(&(f64, f64)) -> f64) = (|pair| pair.0, |pair| pair.1);
        println!(
            "over {} prompts, against the float32 reference, ours / the reference as shipped: mean KL {:.3e} / {:.3e}; \
             most probable token kept {:.0} % / {:.0} %; greedy tokens kept before the first other one {:.0} % / {:.0} %",
            bar.len(),
            mean(0, ours),
            mean(0, theirs),
            100.0 * mean(1, ours),
            100.0 * mean(1, theirs),
            100.0 * mean(2, ours),
            100.0 * mean(2, theirs),
        );
        // no worse than the reference's own disagreement between its two runs, with room for the
        // few prompts the means are over
        assert!(mean(0, ours) <= 1.5 * mean(0, theirs) + 1e-3, "the distributions moved more than the reference's own");
        assert!(
            mean(1, ours) * bar.len() as f64 + 1.0 >= mean(1, theirs) * bar.len() as f64,
            "the top token is kept less often"
        );
    }
}

/// As shipped, what the order the experts' (token, expert) pairs of a step are computed in does
/// to a step of a few tokens: the pairs in the order of their experts from 3 tokens on
/// ([`Config::experts_sorted_from`], the default), or only from 9 on, so that no step here is.
/// Each prompt but its last tokens is read, then those as one step with every token sampled, as
/// a step with proposed tokens is. The scores of every position of every step are the same bits
/// in both orders. (A model that never puts the pairs in order reads the prompt itself
/// otherwise, and its scores round apart from these by as much as two float32 and bfloat16 runs
/// do; that is not what the setting changes for a step.) Also reported per size of step: the
/// mean divergence of what each of the step's positions predicts from this model's own float32
/// run of the same step, how often the most probable token is the float32 run's, and for the
/// step's last position the same against the reference's float32 scores.
#[test]
#[ignore = "needs a real checkpoint and the reference's export: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn as_shipped_steps_by_the_order_of_the_experts() {
    let (dir, reference) = (directory("MLX_RT_QWEN4_MODEL"), directory("MLX_RT_QWEN4_REFERENCE"));
    let (expected, _) = load_safetensors(reference.join("ref.safetensors")).unwrap();
    let prompts: Vec<(usize, Prompt)> =
        prompts(&reference).into_iter().enumerate().filter(|(_, p)| (40..=4096).contains(&p.tokens.len())).collect();
    assert!(!prompts.is_empty());
    const CUTS: usize = 4;
    let sizes = [1usize, 3, 4, 6, 7, 8];
    // per size of step, per prompt, per position of the step: its scores
    let run = |model: &Model| -> Vec<Vec<Vec<Vec<f32>>>> {
        let read = |size: usize, tokens: &[u32]| -> Vec<Vec<f32>> {
            let (before, step) = tokens.split_at(tokens.len() - size);
            let mut alone = Alone::sized(model, 32, tokens.len().div_ceil(32) as u32 + 2);
            alone.read(model, before).unwrap();
            let scores = match size {
                1 => alone.read(model, step).unwrap().0,
                _ => alone.read_checked(model, step).unwrap().0,
            };
            let flat = floats(&scores.astype(Dtype::Float32).unwrap());
            assert_eq!(flat.len() % size, 0);
            let rows = flat.chunks(flat.len() / size).map(<[f32]>::to_vec).collect();
            mlx_rt::memory::clear_cache().unwrap();
            rows
        };
        // each prompt whole, and without its last 5, 10 and 15 tokens
        let cut = |prompt: &Prompt, size: usize| -> Vec<Vec<f32>> {
            (0..CUTS).flat_map(|cut| read(size, &prompt.tokens[..prompt.tokens.len() - 5 * cut])).collect()
        };
        sizes.iter().map(|&size| prompts.iter().map(|(_, prompt)| cut(prompt, size)).collect()).collect()
    };
    let exact = run(&load_float32(&dir).unwrap());
    let in_order = {
        let model = common::load(&dir).unwrap();
        assert!(model.config.experts_sorted_from <= 3 && model.dtype == Dtype::Bfloat16);
        run(&model)
    };
    let by_token = run(&common::load_with(&dir, |config| config.experts_sorted_from = 9).unwrap());
    for (s, &size) in sizes.iter().enumerate() {
        // how many positions' scores are not the same bits in the two orders
        let bits = |rows: &[f32]| -> Vec<u32> { rows.iter().map(|value| value.to_bits()).collect() };
        let (mut positions, mut other, mut furthest) = (0usize, 0usize, 0f32);
        for (in_order, by_token) in in_order[s].iter().flatten().zip(by_token[s].iter().flatten()) {
            positions += 1;
            other += (bits(in_order) != bits(by_token)) as usize;
            furthest = in_order.iter().zip(by_token).fold(furthest, |most, (a, b)| most.max((a - b).abs()));
        }
        println!("a step of {size}: {other} of {positions} positions' scores are other bits by the order");
        assert_eq!(other, 0, "a step of {size}: {furthest} apart at most");
        for (name, shipped) in [("experts in order", &in_order), ("in the order of the tokens", &by_token)] {
            let (mut rows, mut sum, mut worst, mut same) = (0usize, 0f64, 0f64, 0usize);
            let (mut last_sum, mut last_same, mut last_exact) = (0f64, 0usize, 0f64);
            for (p, (i, _)) in prompts.iter().enumerate() {
                for (exact, shipped) in exact[s][p].iter().zip(&shipped[s][p]) {
                    let kl = divergence(exact, shipped);
                    rows += 1;
                    sum += kl;
                    worst = worst.max(kl);
                    same += (argmax(exact) == argmax(shipped)) as usize;
                }
                // the whole prompt's step comes first
                let want = floats(&expected[&format!("p{i}.logits")]);
                let got = &shipped[s][p][size - 1];
                last_sum += divergence(&want, got);
                last_same += (argmax(&want) == argmax(got)) as usize;
                last_exact += divergence(&want, &exact[s][p][size - 1]);
            }
            let count = prompts.len() as f64;
            println!(
                "a step of {size}, {name}: from this model in float32 over {rows} positions, mean divergence {:.4e}, the \
                 most {:.4e}, most probable token the same at {same}; the last position from the reference's float32 \
                 scores over {} prompts, mean divergence {:.4e}, most probable token the same at {last_same} (this \
                 model in float32 from the reference: {:.3e})",
                sum / rows as f64,
                worst,
                prompts.len(),
                last_sum / count,
                last_exact / count,
            );
        }
    }
}

/// As shipped, the gated delta layers' convolution over a piece of a prompt as one kernel
/// ([`Config::span_conv`], the default) against the concatenation, MLX's convolution and the
/// activation: each prompt read in chunks of 2,048 tokens, in pieces of 257 and of 5, by both.
/// The scores and the hyper state that every piece returns are the same bits.
#[test]
#[ignore = "needs a real checkpoint and the reference's export: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn as_shipped_the_span_convolution_changes_no_bit() {
    let (dir, reference) = (directory("MLX_RT_QWEN4_MODEL"), directory("MLX_RT_QWEN4_REFERENCE"));
    let prompts: Vec<Prompt> =
        prompts(&reference).into_iter().filter(|p| (40..=4200).contains(&p.tokens.len())).collect();
    assert!(!prompts.is_empty());
    let bits = |array: &Array| -> Vec<u32> {
        floats(&array.astype(Dtype::Float32).unwrap()).iter().map(|value| value.to_bits()).collect()
    };
    // per prompt, per size of piece, per piece: the bits of its scores and of its hyper state
    let run = |model: &Model| -> Vec<Vec<Vec<(Vec<u32>, Vec<u32>)>>> {
        prompts
            .iter()
            .map(|prompt| {
                [2048usize, 257, 5]
                    .iter()
                    .map(|&piece| {
                        // the small pieces over the prompt's first tokens only
                        let tokens = match piece {
                            5 => &prompt.tokens[..prompt.tokens.len().min(60)],
                            _ => &prompt.tokens[..],
                        };
                        let mut alone = Alone::sized(model, 32, tokens.len().div_ceil(32) as u32 + 2);
                        let read = tokens
                            .chunks(piece)
                            .map(|tokens| {
                                let (scores, hidden) = alone.read(model, tokens).unwrap();
                                (bits(&scores), bits(&hidden))
                            })
                            .collect();
                        mlx_rt::memory::clear_cache().unwrap();
                        read
                    })
                    .collect()
            })
            .collect()
    };
    let one_kernel = {
        let model = common::load(&dir).unwrap();
        assert!(model.config.span_conv && model.dtype == Dtype::Bfloat16);
        run(&model)
    };
    let plain = run(&common::load_with(&dir, |config| config.span_conv = false).unwrap());
    let (mut pieces, mut other) = (0usize, 0usize);
    for (a, b) in one_kernel.iter().flatten().flatten().zip(plain.iter().flatten().flatten()) {
        pieces += 1;
        other += (a != b) as usize;
    }
    println!("{} prompts, {pieces} pieces: {other} return other bits by the convolution's kernel", prompts.len());
    assert!(pieces > 0);
    assert_eq!(other, 0);
}
