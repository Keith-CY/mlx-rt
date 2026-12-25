//! A small Qwen4 for the tests: every kind of layer of the real checkpoint at small sizes, with
//! random weights packed as the real one's are (affine, several widths, the n-gram table in 4
//! bits), written to a directory as a checkpoint in either layout of names. And a sequence read
//! alone through a paged cache, which the tests compare the batcher's answers to.
#![allow(dead_code)]
use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rt::serve::{Batch, BatchSequence, PagedCache, Placement};
use mlx_rt::{eval_all, quantize, random, save_safetensors, Array, Dtype, Quantization, Result, StoredArrays};
use mlx_rt_models::qwen4::config::Config;
use mlx_rt_models::qwen4::model::Model;
use mlx_rt_models::Checkpoint;

/// Wide enough for the hyper-connections' kernels, which take streams of more than 64 values
pub const HIDDEN: i32 = 128;
pub const STREAMS: i32 = 4;
pub const WIDE: i32 = HIDDEN * STREAMS;
pub const LOW: i32 = 64;
pub const VOCAB: i32 = 300;
pub const EOS: u32 = 299;
/// The positions of a cache block in the tests: a multiple of the scorer's block of 4
pub const BLOCK: i32 = 8;
/// The longest sequence whose queries all read every position (a budget of 16, blocks of 4)
pub const DENSE: usize = 19;
pub const TABLE_HEADS: usize = 4;
pub const TABLE_WIDTH: i32 = 32;
/// The primes from 50 on: the rows of each hash head's table
pub const HEAD_ROWS: [i32; TABLE_HEADS] = [53, 59, 61, 67];
/// Their sum rounded up to a multiple of 64
pub const TABLE_ROWS: i32 = 256;
pub const TABLE_PARTS: i32 = 3;

/// How a test checkpoint names and stores its arrays.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Names {
    /// mlx-vlm's layout; with `separate`, the first layer's inject projections are packed in
    /// other widths than their down projections, as some of the real checkpoint's are
    Vlm { separate: bool },
    /// mlx-lm's layout
    Lm,
}

fn config_json(quantization: &serde_json::Value) -> String {
    serde_json::json!({
        "model_type": "qwen4_moe",
        "quantization": quantization,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": HIDDEN, "num_hidden_layers": 4, "vocab_size": VOCAB, "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "hc_count": STREAMS, "hc_lowrank": LOW,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "type": "default",
                "mrope_section": [2, 1, 1], "mrope_interleaved": true},
            "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16,
            "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "output_gate_type": "sigmoid",
            "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 16, "indexer_compress_ratio": 4,
            "indexer_kv_heads": 1,
            "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 50,
            "make_ngram_vocab_size_divisible_by": 64, "split_ngram_parts": TABLE_PARTS,
            "ple_embed_dim": TABLE_WIDTH * TABLE_HEADS as i32, "ple_conv_kernel_size": 4,
            "eos_token_id": EOS, "tie_word_embeddings": false,
            "mtp_num_hidden_layers": 1
        }
    })
    .to_string()
}

/// The arrays of a checkpoint being written, and the entries of its `quantization`.
struct Writer {
    arrays: HashMap<String, Array>,
    packed: serde_json::Map<String, serde_json::Value>,
    dtype: Dtype,
    names: Names,
    seed: u64,
    /// Names are written as given, without the layout's prefix: the head's, beside the model
    raw: bool,
}

impl Writer {
    fn name(&self, name: &str) -> String {
        if self.raw {
            return name.to_string();
        }
        match self.names {
            Names::Vlm { .. } => format!("language_model.{name}"),
            Names::Lm => name.to_string(),
        }
    }

    /// Random values that depend on the array's name alone, so that both layouts get the same.
    fn random(&mut self, name: &str, shape: &[i32], scale: f32) -> Array {
        let seed = name.bytes().fold(self.seed, |hash, byte| (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3));
        random::normal(shape, Dtype::Float32, 0.0, scale, Some(&random::key(seed).unwrap())).unwrap()
    }

    fn plain(&mut self, name: &str, array: Array) {
        let name = self.name(name);
        self.arrays.insert(name, array.astype(self.dtype).unwrap());
    }

    /// A packed matrix: its weight, scales and biases under `name`, and its entry in the config.
    fn packed(&mut self, name: &str, array: &Array, bits: i32, group_size: i32) {
        let name = self.name(name);
        let scheme = Quantization::Affine { group_size, bits };
        let (weight, scales, biases) = quantize(&array.astype(self.dtype).unwrap(), scheme).unwrap();
        self.arrays.insert(format!("{name}.weight"), weight);
        self.arrays.insert(format!("{name}.scales"), scales);
        self.arrays.insert(format!("{name}.biases"), biases.unwrap());
        self.packed.insert(name, serde_json::json!({"group_size": group_size, "bits": bits, "mode": "affine"}));
    }

    fn linear(&mut self, name: &str, outputs: i32, inputs: i32, bits: i32) {
        let weight = self.random(name, &[outputs, inputs], (inputs as f32).powf(-0.5));
        self.packed(name, &weight, bits, 64);
    }

    /// A norm's weight: stored as its difference from one, or as it multiplies.
    fn norm(&mut self, name: &str, dims: i32) {
        let weight = self.random(name, &[dims], 0.1);
        let stored = match self.names {
            Names::Vlm { .. } => weight,
            Names::Lm => weight.add(&Array::scalar(1.0f32).unwrap()).unwrap(),
        };
        self.plain(&format!("{name}.weight"), stored);
    }

    fn hyper(&mut self, name: &str, injects: bool, separate: bool) {
        self.norm(&format!("{name}.hc_norm"), WIDE);
        let down = self.random(&format!("{name}.input_mix_weight_down"), &[LOW, WIDE], (WIDE as f32).powf(-0.5));
        let inject = self.random(&format!("{name}.block_inject_weight"), &[STREAMS, WIDE], (WIDE as f32).powf(-0.5));
        match (injects, self.names) {
            (false, _) => self.packed(&format!("{name}.input_mix_weight_down"), &down, 5, 64),
            (true, Names::Vlm { .. }) => {
                self.packed(&format!("{name}.input_mix_weight_down"), &down, 5, 64);
                self.packed(&format!("{name}.block_inject_weight"), &inject, if separate { 6 } else { 5 }, 64);
            }
            (true, Names::Lm) => {
                let both = mlx_rt::concatenate(&[&down, &inject], 0).unwrap();
                self.packed(&format!("{name}.input_mix_weight_down"), &both, 5, 64);
            }
        }
        self.linear(&format!("{name}.input_mix_weight_up"), WIDE, LOW, 6);
    }

    fn delta(&mut self, name: &str) {
        self.linear(&format!("{name}.in_proj_qkv"), 128, HIDDEN, 6);
        self.linear(&format!("{name}.in_proj_z"), 64, HIDDEN, 8);
        self.linear(&format!("{name}.in_proj_a"), 4, HIDDEN, 8);
        self.linear(&format!("{name}.in_proj_b"), 4, HIDDEN, 8);
        self.linear(&format!("{name}.out_proj"), HIDDEN, 64, 8);
        let conv = self.random(&format!("{name}.conv1d.weight"), &[128, 4, 1], 0.5);
        self.plain(&format!("{name}.conv1d.weight"), conv);
        let a_log = self.random(&format!("{name}.A_log"), &[4], 0.5);
        self.plain(&format!("{name}.A_log"), a_log);
        let dt_bias = self.random(&format!("{name}.dt_bias"), &[4], 0.5);
        self.plain(&format!("{name}.dt_bias"), dt_bias);
        // the gated delta layer's own norm is stored as it multiplies in both layouts
        let norm =
            self.random(&format!("{name}.norm.weight"), &[16], 0.1).add(&Array::scalar(1.0f32).unwrap()).unwrap();
        self.plain(&format!("{name}.norm.weight"), norm);
    }

    fn attention(&mut self, name: &str) {
        self.linear(&format!("{name}.q_proj"), 4 * 32 * 2, HIDDEN, 5);
        self.linear(&format!("{name}.k_proj"), 2 * 32, HIDDEN, 6);
        self.linear(&format!("{name}.v_proj"), 2 * 32, HIDDEN, 8);
        self.linear(&format!("{name}.o_proj"), HIDDEN, 4 * 32, 5);
        self.norm(&format!("{name}.q_norm"), 32);
        self.norm(&format!("{name}.k_norm"), 32);
        self.linear(&format!("{name}.indexer.index_qk_proj"), 3 * 16, HIDDEN, 8);
        self.norm(&format!("{name}.indexer.q_layernorm"), 16);
        self.norm(&format!("{name}.indexer.k_layernorm"), 16);
    }

    fn experts(&mut self, name: &str) {
        let router = self.random(&format!("{name}.gate.weight"), &[8, HIDDEN], 0.5);
        self.plain(&format!("{name}.gate.weight"), router);
        for (part, outputs, inputs) in [("gate_proj", 64, HIDDEN), ("up_proj", 64, HIDDEN), ("down_proj", HIDDEN, 64)] {
            let stack = format!("{name}.switch_mlp.{part}");
            let weight = self.random(&stack, &[8, outputs, inputs], (inputs as f32).powf(-0.5));
            self.packed(&stack, &weight, 4, 64);
            self.linear(&format!("{name}.shared_expert.{part}"), outputs, inputs, 8);
        }
        self.linear(&format!("{name}.shared_expert_gate"), 1, HIDDEN, 8);
    }

    fn table(&mut self, name: &str) {
        let embed = TABLE_WIDTH * TABLE_HEADS as i32;
        self.linear(&format!("{name}.key_proj"), WIDE, embed, 5);
        self.linear(&format!("{name}.value_proj"), HIDDEN, embed, 5);
        for norm in ["norm_key", "norm_query", "norm_conv"] {
            self.norm(&format!("{name}.{norm}"), WIDE);
        }
        let conv = self.random(&format!("{name}.conv1d.weight"), &[WIDE, 4, 1], 0.5);
        self.plain(&format!("{name}.conv1d.weight"), conv);
        let rows = self.random(&format!("{name}.table"), &[TABLE_ROWS, TABLE_WIDTH], 1.0);
        let table = format!("{name}.ple_embedding.ngram_embedding");
        let parts: Vec<(String, i32)> = match self.names {
            Names::Vlm { .. } => {
                let (base, extra) = (TABLE_ROWS / TABLE_PARTS, TABLE_ROWS % TABLE_PARTS);
                (0..TABLE_PARTS).map(|i| (format!("{table}.shards.{i}"), base + i32::from(i < extra))).collect()
            }
            Names::Lm => HEAD_ROWS.iter().enumerate().map(|(head, &rows)| (format!("{table}.{head}"), rows)).collect(),
        };
        let mut first = 0;
        for (part, count) in parts {
            self.packed(&part, &rows.range(0, first..first + count).unwrap(), 4, 32);
            first += count;
        }
    }
}

/// Writes the small model's checkpoint into a directory of its own under the system's temporary
/// directory, named after `test`, and returns the directory. `dtype` is the element type of its
/// plain arrays and of the scales of its packed ones.
pub fn write(test: &str, dtype: Dtype, names: Names) -> PathBuf {
    write_with(test, dtype, names, false)
}

/// [`write`], with a multi-token-prediction head (`mtp.*`) like the real checkpoint's when `mtp`
/// is set, and otherwise one array under that name that no loader may read.
pub fn write_with(test: &str, dtype: Dtype, names: Names, mtp: bool) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mlx-rt-qwen4-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut w = Writer {
        arrays: HashMap::new(),
        packed: serde_json::Map::new(),
        dtype,
        names,
        seed: 0xcbf2_9ce4_8422_2325,
        raw: false,
    };
    let separate = names == Names::Vlm { separate: true };
    let embedding = w.random("model.embed_tokens", &[VOCAB, HIDDEN], 1.0);
    w.packed("model.embed_tokens", &embedding, 8, 64);
    let head = w.random("lm_head", &[VOCAB, HIDDEN], 0.3);
    w.packed("lm_head", &head, 6, 64);
    w.hyper("model.hyper_connection_mixer", false, false);
    for layer in 0..4 {
        let at = format!("model.layers.{layer}");
        w.hyper(&format!("{at}.attn_hyper_connection"), true, separate && layer == 0);
        w.hyper(&format!("{at}.mlp_hyper_connection"), true, separate && layer == 0);
        match layer {
            3 => w.attention(&format!("{at}.self_attn")),
            _ => w.delta(&format!("{at}.linear_attn")),
        }
        if layer == 1 {
            w.table(&format!("{at}.ple"));
        }
        w.experts(&format!("{at}.mlp"));
    }
    // what a published checkpoint has beside the text model: never read
    if mtp {
        w.raw = true;
        w.norm("mtp.pre_fc_norm_embedding", HIDDEN);
        w.norm("mtp.pre_fc_norm_hidden", WIDE);
        w.linear("mtp.fc_embedding", HIDDEN, HIDDEN, 4);
        w.linear("mtp.fc_hidden", HIDDEN, HIDDEN, 4);
        w.hyper("mtp.layers.0.attn_hyper_connection", true, false);
        w.hyper("mtp.layers.0.mlp_hyper_connection", true, false);
        w.attention("mtp.layers.0.self_attn");
        w.experts("mtp.layers.0.mlp");
        w.hyper("mtp.hyper_connection_mixer", false, false);
        w.raw = false;
    } else {
        w.arrays.insert("mtp.fc_hidden.weight".into(), Array::zeros(&[2, 2], dtype).unwrap());
    }
    w.arrays.insert("vision_tower.patch_embed.weight".into(), Array::zeros(&[2, 2], dtype).unwrap());
    let mut quantization = w.packed;
    quantization.insert("group_size".into(), 64.into());
    quantization.insert("bits".into(), 4.into());
    quantization.insert("mode".into(), "affine".into());
    std::fs::write(dir.join("config.json"), config_json(&serde_json::Value::Object(quantization))).unwrap();
    save_safetensors(dir.join("model.safetensors"), &w.arrays, &HashMap::new()).unwrap();
    dir
}

/// The model of a checkpoint directory, evaluated.
pub fn load(dir: &std::path::Path) -> Result<Model> {
    load_with(dir, |_| ())
}

/// [`load`] with the configuration changed by `change` before the model is built.
pub fn load_with(dir: &std::path::Path, change: impl FnOnce(&mut Config)) -> Result<Model> {
    let Checkpoint { config, params, .. } = Checkpoint::open(dir)?;
    let mut config = Config::from_json(&config)?;
    change(&mut config);
    let model = Model::load(&config, &params, &StoredArrays::from_dir(dir)?)?;
    params.finish()?;
    mlx_rt::Parameters::eval(&model)?;
    Ok(model)
}

/// [`load`] with the checkpoint's multi-token-prediction head.
pub fn load_with_head(dir: &std::path::Path) -> Result<Model> {
    load_head_with(dir, |_| ())
}

/// [`load_with_head`] with the configuration changed by `change` before the model is built.
pub fn load_head_with(dir: &std::path::Path, change: impl FnOnce(&mut Config)) -> Result<Model> {
    let Checkpoint { config, params, .. } = Checkpoint::open(dir)?;
    let mut config = Config::from_json(&config)?;
    change(&mut config);
    let model = Model::load_with(&config, &params, &StoredArrays::from_dir(dir)?, true)?;
    params.finish()?;
    mlx_rt::Parameters::eval(&model)?;
    Ok(model)
}

/// A prompt of `length` tokens that depends on `seed`, with an end-of-sequence token here and
/// there, which the n-gram layer's contexts stop at.
pub fn prompt(length: usize, seed: u32) -> Vec<u32> {
    (0..length as u32)
        .map(|i| match (i + seed) % 23 == 11 {
            true => EOS,
            false => (i * 31 + seed * 17 + 3) % (VOCAB as u32 - 1),
        })
        .collect()
}

/// What [`Alone::snapshot`] takes: per block of the sequence what the cache holds of it, and the
/// state of the layers that keep one.
pub struct Snapshot {
    pub blocks: Vec<Vec<Array>>,
    pub state: Vec<Array>,
}

/// One sequence read alone through a paged cache of its own.
pub struct Alone {
    pub cache: PagedCache,
    block: i32,
    table: Vec<u32>,
    tokens: Vec<u32>,
    /// An image in the sequence: the position of its first token, its embeddings and, for a
    /// model that places its tokens on several axes, where they are
    #[allow(dead_code)]
    pub image: Option<(usize, Array, Option<Placement>)>,
}

impl Alone {
    pub fn new(model: &Model) -> Alone {
        Alone::sized(model, BLOCK, 64)
    }

    /// With a cache of `blocks` blocks of `block` positions.
    pub fn sized(model: &Model, block: i32, blocks: u32) -> Alone {
        let cache = PagedCache::new(model.served_layers(), block, blocks, 1).unwrap();
        Alone { cache, block, table: Vec::new(), tokens: Vec::new(), image: None }
    }

    /// Reads `tokens` after those read before, in one step, and returns the scores of the token
    /// that follows them and the hyper state of every token read, both evaluated.
    pub fn read(&mut self, model: &Model, tokens: &[u32]) -> Result<(Array, Array)> {
        self.read_with(model, tokens, None)
    }

    /// [`Alone::read`] with a call after every layer ([`Model::hidden_with_boundaries`]).
    pub fn read_with(
        &mut self,
        model: &Model,
        tokens: &[u32],
        boundary: Option<mlx_rt_models::qwen4::model::Boundary<'_>>,
    ) -> Result<(Array, Array)> {
        let position = self.tokens.len();
        while self.table.len() * (self.block as usize) < position + tokens.len() {
            self.table.push(self.cache.allocate().expect("a free block"));
        }
        let mut batch = Batch::new(self.block);
        batch.push(BatchSequence {
            tokens,
            position: position as i32,
            table: &self.table,
            slot: 0,
            fresh: position == 0,
            sample: true,
            bidirectional: &[],
        })?;
        batch.set_history(0, &self.tokens[position.saturating_sub(model.config.context())..])?;
        if let Some((start, rows, placement)) = &self.image {
            if (position..position + tokens.len()).contains(start) {
                batch.add_embeddings(0, start - position, rows.clone())?;
            }
            if let Some(placement) = placement {
                batch.set_placements(0, std::slice::from_ref(placement))?;
            }
        }
        let (logits, hidden) = {
            let mut view = self.cache.view(&batch)?;
            let hidden = model.hidden_with_boundaries(&batch, &mut view, boundary)?;
            (model.final_logits(&hidden.take(batch.sample_rows()?, 0)?)?, hidden)
        };
        let mut arrays = self.cache.arrays();
        arrays.extend(self.cache.state_arrays());
        arrays.extend([&logits, &hidden]);
        eval_all(&arrays)?;
        self.tokens.extend_from_slice(tokens);
        Ok((logits, hidden))
    }

    /// What a prefix is resumed from, as the batcher keeps it and the disk tier writes it: the
    /// blocks of the positions read, and the state after them, copied and evaluated.
    pub fn snapshot(&self) -> Result<Snapshot> {
        let blocks = self.table.iter().map(|&block| self.cache.read_block(block)).collect::<Result<Vec<_>>>()?;
        let state = self.cache.read_state(0)?;
        let arrays: Vec<&Array> = blocks.iter().flatten().chain(&state).collect();
        eval_all(&arrays)?;
        Ok(Snapshot { blocks, state })
    }

    /// A sequence that has read `tokens`, made of the snapshot another took after reading them:
    /// nothing of them is computed.
    pub fn resumed(model: &Model, tokens: &[u32], snapshot: &Snapshot) -> Result<Alone> {
        let mut alone = Alone::new(model);
        for arrays in &snapshot.blocks {
            let block = alone.cache.allocate().expect("a free block");
            alone.cache.write_block(block, arrays)?;
            alone.table.push(block);
        }
        alone.cache.write_state(0, &snapshot.state)?;
        alone.tokens = tokens.to_vec();
        Ok(alone)
    }

    /// Reads `tokens` as a step with proposed tokens does: every token sampled, the state kept
    /// after each but the last. The scores after each token, and the states kept, in order.
    pub fn read_checked(&mut self, model: &Model, tokens: &[u32]) -> Result<(Array, Vec<Vec<Array>>)> {
        let position = self.tokens.len();
        while self.table.len() * (self.block as usize) < position + tokens.len() {
            self.table.push(self.cache.allocate().expect("a free block"));
        }
        let mut batch = Batch::new(self.block);
        batch.push(BatchSequence {
            tokens,
            position: position as i32,
            table: &self.table,
            slot: 0,
            fresh: position == 0,
            sample: true,
            bidirectional: &[],
        })?;
        batch.set_history(0, &self.tokens[position.saturating_sub(model.config.context())..])?;
        batch.sample_every(0)?;
        batch.keep_state(0, &(1..tokens.len()).collect::<Vec<_>>())?;
        let logits = {
            let mut view = self.cache.view(&batch)?;
            let hidden = model.hidden_batch(&batch, &mut view)?;
            model.final_logits(&hidden.take(batch.sample_rows()?, 0)?)?
        };
        let kept: Vec<Vec<Array>> = self.cache.take_kept()?.into_iter().map(|(_, _, state)| state).collect();
        let mut arrays = self.cache.arrays();
        arrays.extend(self.cache.state_arrays());
        arrays.extend(kept.iter().flatten());
        arrays.push(&logits);
        eval_all(&arrays)?;
        self.tokens.extend_from_slice(tokens);
        Ok((logits, kept))
    }

    /// Reads `tokens` as a piece of a prompt whose state is kept after each token but the last:
    /// the positions one after the other, each state made in the pass itself. The states, in
    /// order, evaluated.
    pub fn read_kept(&mut self, model: &Model, tokens: &[u32]) -> Result<Vec<Vec<Array>>> {
        let position = self.tokens.len();
        while self.table.len() * (self.block as usize) < position + tokens.len() {
            self.table.push(self.cache.allocate().expect("a free block"));
        }
        let mut batch = Batch::new(self.block);
        batch.push(BatchSequence {
            tokens,
            position: position as i32,
            table: &self.table,
            slot: 0,
            fresh: position == 0,
            sample: true,
            bidirectional: &[],
        })?;
        batch.set_history(0, &self.tokens[position.saturating_sub(model.config.context())..])?;
        batch.keep_state(0, &(1..tokens.len()).collect::<Vec<_>>())?;
        let logits = {
            let mut view = self.cache.view(&batch)?;
            let hidden = model.hidden_batch(&batch, &mut view)?;
            model.final_logits(&hidden.take(batch.sample_rows()?, 0)?)?
        };
        let kept: Vec<Vec<Array>> = self.cache.take_kept()?.into_iter().map(|(_, _, state)| state).collect();
        let mut arrays = self.cache.arrays();
        arrays.extend(self.cache.state_arrays());
        arrays.extend(kept.iter().flatten());
        arrays.push(&logits);
        eval_all(&arrays)?;
        self.tokens.extend_from_slice(tokens);
        Ok(kept)
    }

    /// Reads `tokens` after those read so far with [`Model::hidden_layerwise`]; the cache is left
    /// as the layers wrote it from the hyper states `visit` returned.
    pub fn read_layerwise(
        &mut self,
        model: &Model,
        tokens: &[u32],
        visit: &mut dyn FnMut(usize, Array, mlx_rt_models::qwen4::model::Probe<'_>) -> Result<Array>,
    ) -> Result<()> {
        let position = self.tokens.len();
        while self.table.len() * (self.block as usize) < position + tokens.len() {
            self.table.push(self.cache.allocate().expect("a free block"));
        }
        let mut batch = Batch::new(self.block);
        batch.push(BatchSequence {
            tokens,
            position: position as i32,
            table: &self.table,
            slot: 0,
            fresh: position == 0,
            sample: true,
            bidirectional: &[],
        })?;
        batch.set_history(0, &self.tokens[position.saturating_sub(model.config.context())..])?;
        let hidden = {
            let mut view = self.cache.view(&batch)?;
            model.hidden_layerwise(&batch, &mut view, visit, None, false)?
        };
        let mut arrays = self.cache.arrays();
        arrays.extend(self.cache.state_arrays());
        arrays.push(&hidden);
        eval_all(&arrays)?;
        self.tokens.extend_from_slice(tokens);
        Ok(())
    }

    /// Greedy tokens after `prompt`, read in pieces of `piece` tokens, and the scores each was
    /// picked from.
    pub fn greedy(model: &Model, prompt: &[u32], piece: usize, count: usize) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        let mut alone = Alone::new(model);
        let mut logits = None;
        for tokens in prompt.chunks(piece) {
            logits = Some(alone.read(model, tokens)?.0);
        }
        let mut logits = logits.expect("a prompt of at least one token");
        let (mut tokens, mut scores) = (Vec::new(), Vec::new());
        for _ in 0..count {
            let token = logits.argmax(Some(-1), false)?.reshape(&[])?.item::<u32>()?;
            scores.push(logits.astype(Dtype::Float32)?.to_vec_f32()?);
            tokens.push(token);
            logits = alone.read(model, &[token])?.0;
        }
        Ok((tokens, scores))
    }
}

/// The largest difference between two lists of numbers of one length.
pub fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}
