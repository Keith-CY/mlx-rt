//! A DFlash2 draft model beside a Qwen4 model: a small model of its own files that, from hidden
//! states the model computed anyway, guesses the next several tokens of a sequence in one pass.
//! The batcher has the model check them in the sequence's next step
//! ([`mlx_rt::serve::BatchModel::draft`]): a step whose first `n` guesses hold gives `n + 1`
//! tokens.
//!
//! After `DFlash2DraftModel` of the reference implementation (z-lab/dflash, `dflash/model.py` and
//! `dflash/model_mlx.py`; MIT license, Copyright (c) 2026 Z Lab,
//! https://github.com/z-lab/dflash). The weights are a checkpoint of their own (a directory with
//! `config.json` and `model.safetensors`); it has no embedding table and no output head and uses
//! the model's.
//!
//! The checkpoint this was written and measured with is `incoai/Qwen4-35B-A3B-DFlash2` on the
//! Hugging Face Hub (Apache-2.0; revision `c5a9152602aa9af9165e518f1df3aa09688217fe`, whose
//! `model.safetensors` is 790,326,328 bytes of bfloat16 with the SHA-256
//! `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1`), a draft for
//! Qwen4-35B-A3B. No file of it is part of this repository.
//!
//! # What the draft computes
//!
//! **Context.** For every position the model has read, the draft takes the stream the mixer of
//! five of the model's layers reads there (the layer after each of `target_layer_ids`: what the
//! layers up to that id made of the position), side by side, through one projection and a norm.
//! Each of its own layers keeps a key and a value of that per position, the key turned by the
//! position: the draft never reads a token of the context itself.
//!
//! **Block.** To guess the tokens after the sequence's last, the draft reads that token and a
//! mask token for every guess, at the positions they would have. Each layer attends from the
//! block to the context's keys within a window and to the block itself up to each position,
//! then an MLP; before and after each of the two, a convolution over the block's positions whose
//! kernel is a fixed one plus one computed from the position's own features. The model's output
//! head gives scores of the token at each masked position.
//!
//! **Path.** The positions were scored side by side, so the best token of each need not follow
//! the best of the one before. A selector goes through them in order: of the 16 best tokens of a
//! position it takes the one whose score, plus a term between the token taken before it and the
//! candidate (two tables of token vectors and a projection of the position's features), is the
//! highest. Which is "the highest" is the request's to say: the draft takes each token through
//! the batcher's pick, so that a request that samples is guessed with its own draw.
//!
//! # Where its state is
//!
//! Per row of the batcher's state pools ([`mlx_rt::serve::Span::slot`]), outside the paged
//! cache: the keys and values of the last positions the model read in that row, and the tokens
//! at them. Positions a step read behind guesses that did not hold are dropped when the next
//! draft is made or the next span arrives. A context is used only if its tokens are the
//! sequence's, so a row taken over by another request starts again. Positions the model did not
//! read in this row (a prefix found in the cache) have no context: the draft then sees less of
//! the sequence than it was trained to, and guesses worse until the window has filled.
//!
//! What a guess is worth is the batcher's to measure; a guess is never handed out unchecked.
//! The draft itself can end its guesses where it is unsure ([`Dflash::set_floor`]) and leave a
//! sequence alone for a while whose guesses do not hold ([`Dflash::set_rest`]).
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::Path;

use mlx_rt::fast::{rms_norm, rope, scaled_dot_product_attention, Mask};
use mlx_rt::nn::silu;
use mlx_rt::serve::{Batch, Pick};
use mlx_rt::{
    concatenate, eval_all, quantize, Array, Dtype, Embedding, Error, Linear, Parameters, Params, Quantization, Result,
};
use serde_json::Value;

use crate::profile::mark;

/// The scores of a position are searched for their best in buckets of this many tokens
/// ([`best_of`]).
const BUCKET: i32 = 64;

/// The `count` best of each row of `scores`, `[rows, width]`: their places, int32 or uint32
/// `[rows, count]`, and their scores, in no order. Where two scores are equal, either may be
/// among them.
///
/// A partition of every row is a sort of it, and a row is a vocabulary. Here the rows are cut
/// into buckets of [`BUCKET`]: the `count` best scores are in the `count` buckets whose best
/// score is highest (a bucket left out has `count` buckets before it whose best beats all of
/// its own), so only those are partitioned.
fn best_of(scores: &Array, count: i32) -> Result<(Array, Array)> {
    let (rows, width) = (scores.shape()[0], scores.shape()[1]);
    let buckets = width / BUCKET;
    if width % BUCKET != 0 || buckets <= count {
        let places = scores.argpartition(-count, -1)?.range(1, width - count..)?;
        let best = scores.take_along_axis(&places, -1)?;
        return Ok((places, best));
    }
    let highest = scores.reshape(&[rows, buckets, BUCKET])?.max(Some(-1), false)?;
    let chosen = highest.argpartition(-count, -1)?.range(1, buckets - count..)?.astype(Dtype::Int32)?;
    let within = Array::arange(0.0, BUCKET as f64, 1.0, Dtype::Int32)?.reshape(&[1, 1, BUCKET])?;
    let places = chosen
        .mul(&Array::scalar(BUCKET)?)?
        .reshape(&[rows, count, 1])?
        .add(&within)?
        .reshape(&[rows, count * BUCKET])?;
    let among = scores.take_along_axis(&places, -1)?;
    let best = among.argpartition(-count, -1)?.range(1, count * BUCKET - count..)?;
    Ok((places.take_along_axis(&best, -1)?, among.take_along_axis(&best, -1)?))
}

/// The numbers of a draft checkpoint's `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftConfig {
    pub hidden_size: i32,
    pub layers: i32,
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub norm_eps: f32,
    pub rope_base: f32,
    /// A position attends to the context less than this many positions before it
    pub window: i32,
    /// The tokens of a block the draft was trained with: the last token and `block_size - 1`
    /// guesses
    pub block_size: i32,
    /// The model's layers whose result the context is made of, counted from zero
    pub target_layers: Vec<i32>,
    pub mask_token: u32,
    /// The positions a convolution reaches over, and the features that share a computed kernel
    pub conv_kernel: i32,
    pub conv_group: i32,
    /// The candidates of a position the selector chooses among; 0 for a draft without a selector
    pub selector_top_k: i32,
    pub output_multiplier: f32,
    pub embedding_scale: f32,
}

impl DraftConfig {
    pub fn from_json(text: &str) -> Result<DraftConfig> {
        let json: Value =
            serde_json::from_str(text).map_err(|e| Error::new(format!("the draft's config.json: {e}")))?;
        let own = json.get("dflash_config").cloned().unwrap_or(Value::Null);
        let int = |value: &Value, name: &str| value.get(name).and_then(Value::as_i64);
        let float = |value: &Value, name: &str| value.get(name).and_then(Value::as_f64);
        let need = |name: &str| {
            int(&json, name)
                .ok_or_else(|| Error::new(format!("the draft's config.json has no {name}")))
                .map(|n| n as i32)
        };
        let architectures: Vec<&str> = json
            .get("architectures")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        if !architectures.contains(&"DFlash2DraftModel") {
            return Err(Error::new(format!("the draft's architectures are {architectures:?}, not DFlash2DraftModel")));
        }
        let layers = need("num_hidden_layers")?;
        let kinds: Vec<&str> =
            json.get("layer_types").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect();
        if kinds.len() != layers as usize || kinds.iter().any(|&kind| kind != "sliding_attention") {
            return Err(Error::new(format!("the draft's layer_types are {kinds:?}: only sliding_attention is read")));
        }
        if json.get("is_causal").and_then(Value::as_bool) != Some(true) {
            return Err(Error::new("the draft's is_causal is not true"));
        }
        if json.get("has_embed_tokens").and_then(Value::as_bool) == Some(true) {
            return Err(Error::new("a draft with an embedding table of its own is not read"));
        }
        let softcap = float(&own, "final_logit_softcapping").or(float(&json, "final_logit_softcapping"));
        if softcap.is_some_and(|cap| cap > 0.0) {
            return Err(Error::new("a draft with final_logit_softcapping is not read"));
        }
        let rope = json.get("rope_parameters").or(json.get("rope_scaling")).cloned().unwrap_or(Value::Null);
        if rope.get("rope_type").and_then(Value::as_str).is_some_and(|kind| kind != "default") {
            return Err(Error::new("the draft's rope_type is not default"));
        }
        if float(&rope, "partial_rotary_factor").is_some_and(|factor| factor != 1.0) {
            return Err(Error::new("the draft's partial_rotary_factor is not 1"));
        }
        let target_layers: Vec<i32> = own
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::new("the draft's config.json has no dflash_config.target_layer_ids"))?
            .iter()
            .filter_map(Value::as_i64)
            .map(|id| id as i32)
            .collect();
        let config = DraftConfig {
            hidden_size: need("hidden_size")?,
            layers,
            heads: need("num_attention_heads")?,
            kv_heads: need("num_key_value_heads")?,
            head_dim: need("head_dim")?,
            norm_eps: float(&json, "rms_norm_eps").unwrap_or(1e-6) as f32,
            rope_base: float(&json, "rope_theta").or(float(&rope, "rope_theta")).unwrap_or(10000.0) as f32,
            window: need("sliding_window")?,
            block_size: int(&own, "block_size").or(int(&json, "block_size")).unwrap_or(16) as i32,
            target_layers,
            mask_token: int(&own, "mask_token_id")
                .ok_or_else(|| Error::new("the draft's config.json has no dflash_config.mask_token_id"))?
                as u32,
            conv_kernel: int(&own, "conv_kernel_size").unwrap_or(0) as i32,
            conv_group: int(&own, "conv_group_size").unwrap_or(0) as i32,
            selector_top_k: int(&own, "selector_top_k").unwrap_or(0) as i32,
            output_multiplier: float(&own, "output_multiplier").unwrap_or(1.0) as f32,
            embedding_scale: float(&own, "input_embedding_scale").unwrap_or(1.0) as f32,
        };
        if config.target_layers.is_empty() || config.target_layers.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(Error::new(format!("the draft's target_layer_ids {:?} do not rise", config.target_layers)));
        }
        if config.conv_kernel < 1 || config.conv_group < 1 || config.hidden_size % config.conv_group != 0 {
            return Err(Error::new("the draft's convolutions have no kernel or a group that does not divide"));
        }
        if config.window < 2 || config.block_size < 2 || config.heads % config.kv_heads != 0 {
            return Err(Error::new("the draft's window, block or heads cannot be"));
        }
        Ok(config)
    }
}

/// A convolution over a block's positions, each feature with itself at the positions before:
/// the kernel is a fixed one per feature plus one computed per position and group of features.
/// It runs before a branch and after it, with two kernels from one projection.
struct Conv {
    /// `[2, kernel, hidden]`: before the branch, and after it
    base: Array,
    project: Linear,
    kernel: i32,
    group: i32,
}

impl Conv {
    fn load(params: &Params, config: &DraftConfig, dtype: Dtype, bits: Option<i32>) -> Result<Conv> {
        Ok(Conv {
            base: params.take("base_kernel")?.astype(dtype)?,
            project: linear(&params.sub("kernel_projection"), dtype, bits)?,
            kernel: config.conv_kernel,
            group: config.conv_group,
        })
    }

    /// `x`, `[positions, hidden]`, through the first kernel, and the second kernel computed from
    /// it for [`Conv::after`].
    fn before(&self, x: &Array) -> Result<(Array, Array)> {
        let groups = x.shape()[1] / self.group;
        let computed = self.project.forward(x)?.unflatten(-1, &[2, self.kernel, groups])?;
        Ok((self.convolve(x, &computed.at(1, 0)?, 0)?, computed.at(1, 1)?))
    }

    fn after(&self, x: &Array, computed: &Array) -> Result<Array> {
        self.convolve(x, computed, 1)
    }

    /// `computed` is `[positions, kernel, groups]`: the kernel of each position's output.
    fn convolve(&self, x: &Array, computed: &Array, which: i32) -> Result<Array> {
        let (positions, hidden) = (x.shape()[0], x.shape()[1]);
        let groups = hidden / self.group;
        let grouped = x.reshape(&[positions, groups, self.group])?;
        let base = self.base.at(0, which)?;
        let mut out: Option<Array> = None;
        for offset in 0..self.kernel.min(positions) {
            // the position `offset` before each, nothing before the block's first
            let values = match offset {
                0 => grouped.clone(),
                _ => {
                    let head = Array::zeros(&[offset, groups, self.group], x.dtype().unwrap_or(Dtype::Float32))?;
                    concatenate(&[&head, &grouped.range(0, 0..positions - offset)?], 0)?
                }
            };
            let fixed = base.at(0, offset)?.reshape(&[1, groups, self.group])?;
            let kernel = fixed.add(&computed.at(1, offset)?.expand_dims(-1)?)?;
            let term = kernel.mul(&values)?;
            out = Some(match out {
                Some(out) => out.add(&term)?,
                None => term,
            });
        }
        out.ok_or_else(|| Error::new("a convolution over no position"))?.reshape(&[positions, hidden])
    }
}

impl Parameters for Conv {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        visit("base_kernel", &self.base);
        self.project.parameters_under("kernel_projection", visit);
    }
}

struct DraftLayer {
    input_norm: Array,
    post_norm: Array,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Array,
    k_norm: Array,
    gate: Linear,
    up: Linear,
    down: Linear,
    attention_conv: Conv,
    mlp_conv: Conv,
}

impl Parameters for DraftLayer {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        visit("input_layernorm.weight", &self.input_norm);
        visit("post_attention_layernorm.weight", &self.post_norm);
        for (name, layer) in [("q_proj", &self.q), ("k_proj", &self.k), ("v_proj", &self.v), ("o_proj", &self.o)] {
            layer.parameters_under(&format!("self_attn.{name}"), visit);
        }
        visit("self_attn.q_norm.weight", &self.q_norm);
        visit("self_attn.k_norm.weight", &self.k_norm);
        for (name, layer) in [("gate_proj", &self.gate), ("up_proj", &self.up), ("down_proj", &self.down)] {
            layer.parameters_under(&format!("mlp.{name}"), visit);
        }
        self.attention_conv.parameters_under("attention_conv", visit);
        self.mlp_conv.parameters_under("mlp_conv", visit);
    }
}

/// Chooses one token per position among the best of its scores, each with the one before it.
struct Selector {
    hidden: Linear,
    /// `[vocabulary, rank]` each, read by row
    predecessor: Array,
    successor: Array,
    top_k: i32,
}

impl Parameters for Selector {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.hidden.parameters_under("hidden_projection", visit);
        visit("predecessor_codebook", &self.predecessor);
        visit("successor_codebook", &self.successor);
    }
}

/// The elements of a group that shares a scale, where the draft's matrices are packed
const PACKED_GROUP: i32 = 64;

/// A projection without bias, its weight as `dtype`, or with `bits` packed to that many bits an
/// element (where its inputs are whole groups).
fn linear(params: &Params, dtype: Dtype, bits: Option<i32>) -> Result<Linear> {
    let weight = params.take("weight")?;
    match bits.filter(|_| weight.ndim() == 2 && weight.shape()[1] % PACKED_GROUP == 0) {
        Some(bits) => {
            let scheme = Quantization::Affine { group_size: PACKED_GROUP, bits };
            let (packed, scales, biases) = quantize(&weight.astype(Dtype::Float32)?, scheme)?;
            let scales = scales.astype(dtype)?;
            let biases = biases.map(|biases| biases.astype(dtype)).transpose()?;
            Linear::quantized(packed, scales, biases, None, scheme)
        }
        None => Ok(Linear::new(weight.astype(dtype)?, None)),
    }
}

/// What a sequence's row has of the positions the model read in it.
#[derive(Default)]
struct Context {
    /// The position of the first row kept
    start: i32,
    /// The tokens at the positions from `start` on
    tokens: Vec<u32>,
    /// Per draft layer, `[1, kv_heads, covered - start, head_dim]`; empty before the first
    keys: Vec<Array>,
    values: Vec<Array>,
    /// The position after the last with a key
    covered: i32,
    /// What the model computed at the positions after, in order and without a gap
    pending: Vec<Pending>,
    /// The guesses handed out last and not yet held against the sequence: its length then, the
    /// tokens, and whether the first of them was given
    last: Option<(usize, Vec<u32>, bool)>,
    /// What the drafts of late were worth ([`Dflash::set_rest`]): the guesses that held beyond a
    /// given first, each draft counting half of what is left; nothing before the first
    gain: Option<f32>,
    /// The calls yet to pass without a draft, and how many the rest they belong to has
    resting: u32,
    rest: u32,
}

struct Pending {
    position: i32,
    len: i32,
    /// Per target layer, `[len, hidden]`
    taps: Vec<Array>,
}

impl Context {
    fn at(position: i32) -> Context {
        Context { start: position, covered: position, ..Context::default() }
    }

    fn end(&self) -> i32 {
        self.pending.last().map_or(self.covered, |last| last.position + last.len)
    }

    /// Drops the positions from `position` on.
    fn truncate(&mut self, position: i32) -> Result<()> {
        self.tokens.truncate((position - self.start).max(0) as usize);
        self.pending.retain(|pending| pending.position < position);
        if let Some(last) = self.pending.last_mut() {
            let len = position - last.position;
            if len < last.len {
                last.taps = last.taps.iter().map(|tap| tap.range(0, 0..len)).collect::<Result<_>>()?;
                last.len = len;
            }
        }
        if self.covered > position {
            let rows = position - self.start;
            for array in self.keys.iter_mut().chain(self.values.iter_mut()) {
                *array = array.range(2, 0..rows)?;
            }
            self.covered = position;
        }
        Ok(())
    }

    /// Drops the positions before `from`, where nothing is lost by it: whole pieces not yet
    /// projected, and keys.
    fn trim(&mut self, from: i32) -> Result<()> {
        if from <= self.start {
            return Ok(());
        }
        // whole pieces not yet projected, and every key before them
        while self.pending.len() > 1 && self.pending[0].position + self.pending[0].len <= from {
            let gone = self.pending.remove(0);
            (self.keys, self.values) = (Vec::new(), Vec::new());
            self.covered = gone.position + gone.len;
            self.tokens.drain(..(self.covered - self.start) as usize);
            self.start = self.covered;
        }
        let drop = (from.min(self.covered) - self.start).max(0);
        if drop > 0 && !self.keys.is_empty() {
            for array in self.keys.iter_mut().chain(self.values.iter_mut()) {
                *array = array.range(2, drop..)?;
            }
            self.tokens.drain(..drop as usize);
            self.start += drop;
        }
        Ok(())
    }
}

/// The best token of `scores`: a [`Pick`] for a request that does not sample.
pub fn greedy(_ask: usize, _after: usize, scores: &Array) -> Result<Array> {
    scores.argmax(Some(-1), false)?.astype(Dtype::Uint32)
}

/// A sequence a draft is asked for ([`Dflash::draft`]).
pub struct Drafted<'a> {
    /// The sequence's row in the state pools
    pub slot: u32,
    /// The sequence so far; the last token is the one the model reads next
    pub tokens: &'a [u32],
    /// The most tokens to guess
    pub most: usize,
    /// The first of them, where something better than the draft has guessed it (the model's own
    /// head): the draft goes on from it
    pub first: Option<u32>,
}

/// The draft model, and what it keeps of the sequences the model is reading.
pub struct Dflash {
    pub config: DraftConfig,
    /// The model's layers whose mixer's input the context is made of: one after each target
    taps: Vec<usize>,
    fc: Linear,
    hidden_norm: Array,
    norm: Array,
    layers: Vec<DraftLayer>,
    selector: Option<Selector>,
    contexts: RefCell<HashMap<u32, Context>>,
    /// See [`Dflash::set_floor`]
    floor: Cell<f32>,
    /// See [`Dflash::set_rest`]
    rest: Cell<f32>,
}

impl Parameters for Dflash {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.fc.parameters_under("fc", visit);
        visit("hidden_norm.weight", &self.hidden_norm);
        visit("norm.weight", &self.norm);
        for (index, layer) in self.layers.iter().enumerate() {
            layer.parameters_under(&format!("layers.{index}"), visit);
        }
        if let Some(selector) = &self.selector {
            selector.parameters_under("candidate_selector", visit);
        }
    }
}

impl Dflash {
    /// The draft of the directory `dir`, for a model of `model_layers` layers, `hidden` features
    /// and `vocabulary` tokens whose streams are of `dtype`: the draft computes in that type.
    pub fn load(dir: &Path, model_layers: i32, hidden: i32, vocabulary: i32, dtype: Dtype) -> Result<Dflash> {
        Dflash::load_packed(dir, model_layers, hidden, vocabulary, dtype, None)
    }

    /// [`Dflash::load`]; with `bits` (2 to 8), the matrices of the draft's layers are packed to
    /// that many bits an element as they are read, in groups of 64 with a scale and a bias each.
    /// A draft's pass is mostly one reading of its matrices, so a packed draft guesses faster;
    /// its guesses are not those of the draft as stored, and may hold more or less often. The
    /// tokens a request gets are the model's either way: a guess is only ever checked.
    pub fn load_packed(
        dir: &Path,
        model_layers: i32,
        hidden: i32,
        vocabulary: i32,
        dtype: Dtype,
        bits: Option<i32>,
    ) -> Result<Dflash> {
        if bits.is_some_and(|bits| !(2..=8).contains(&bits)) {
            return Err(Error::new("a draft is packed to between 2 and 8 bits an element"));
        }
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let config = DraftConfig::from_json(&text)?;
        let params = Params::from_dir(dir)?;
        let draft = Dflash::build(config, &params, model_layers, hidden, vocabulary, dtype, bits)?;
        params.finish()?;
        draft.eval()?;
        Ok(draft)
    }

    pub fn from_params(
        config: DraftConfig,
        params: &Params,
        model_layers: i32,
        hidden: i32,
        vocabulary: i32,
        dtype: Dtype,
    ) -> Result<Dflash> {
        Dflash::build(config, params, model_layers, hidden, vocabulary, dtype, None)
    }

    fn build(
        config: DraftConfig,
        params: &Params,
        model_layers: i32,
        hidden: i32,
        vocabulary: i32,
        dtype: Dtype,
        bits: Option<i32>,
    ) -> Result<Dflash> {
        if config.hidden_size != hidden {
            return Err(Error::new(format!(
                "the draft has {} features and the model {hidden}: not this model's draft",
                config.hidden_size
            )));
        }
        if config.target_layers.iter().any(|&id| id < 0 || id + 1 >= model_layers) {
            return Err(Error::new(format!(
                "the draft reads layers {:?} of a model of {model_layers}",
                config.target_layers
            )));
        }
        if config.mask_token as i32 >= vocabulary {
            return Err(Error::new("the draft's mask token is not in the model's vocabulary"));
        }
        let weight = |params: &Params| params.take("weight")?.astype(dtype);
        let mut layers = Vec::with_capacity(config.layers as usize);
        for index in 0..config.layers {
            let at = params.sub("layers").sub(index);
            let (attention, mlp) = (at.sub("self_attn"), at.sub("mlp"));
            layers.push(DraftLayer {
                input_norm: weight(&at.sub("input_layernorm"))?,
                post_norm: weight(&at.sub("post_attention_layernorm"))?,
                q: linear(&attention.sub("q_proj"), dtype, bits)?,
                k: linear(&attention.sub("k_proj"), dtype, bits)?,
                v: linear(&attention.sub("v_proj"), dtype, bits)?,
                o: linear(&attention.sub("o_proj"), dtype, bits)?,
                q_norm: weight(&attention.sub("q_norm"))?,
                k_norm: weight(&attention.sub("k_norm"))?,
                gate: linear(&mlp.sub("gate_proj"), dtype, bits)?,
                up: linear(&mlp.sub("up_proj"), dtype, bits)?,
                down: linear(&mlp.sub("down_proj"), dtype, bits)?,
                attention_conv: Conv::load(&at.sub("attention_conv"), &config, dtype, bits)?,
                mlp_conv: Conv::load(&at.sub("mlp_conv"), &config, dtype, bits)?,
            });
        }
        let selector = match config.selector_top_k {
            0 => None,
            top_k => {
                let at = params.sub("candidate_selector");
                // the tables stay as stored: they are read a few rows at a time
                Some(Selector {
                    hidden: linear(&at.sub("hidden_projection"), Dtype::Float32, None)?,
                    predecessor: at.take("predecessor_codebook")?,
                    successor: at.take("successor_codebook")?,
                    top_k: top_k.min(vocabulary),
                })
            }
        };
        Ok(Dflash {
            taps: config.target_layers.iter().map(|&id| id as usize + 1).collect(),
            fc: linear(&params.sub("fc"), dtype, bits)?,
            hidden_norm: weight(&params.sub("hidden_norm"))?,
            norm: weight(&params.sub("norm"))?,
            layers,
            selector,
            contexts: RefCell::new(HashMap::new()),
            floor: Cell::new(0.0),
            rest: Cell::new(0.0),
            config,
        })
    }

    /// Guesses end where the draft's own chance that all of them so far hold falls below
    /// `floor`: the product of the shares its scores give the tokens taken. A guess is a row of
    /// the model's next step, which costs whether it holds or not. 0, as loaded, ends none.
    pub fn set_floor(&self, floor: f32) {
        self.floor.set(floor.clamp(0.0, 1.0));
    }

    /// A sequence whose drafts of late held fewer than `tokens` guesses (beyond a first that was
    /// given, [`Drafted::first`]) goes without a draft for 2 steps, then is drafted once more;
    /// each time the drafts hold no more, for twice as many steps, up to 32, and each time they
    /// do, the next rest is half as long. A draft costs its own pass and a row of the next step
    /// per guess: where the sequence is one the draft cannot guess, a step without it is the
    /// faster one, and where it can again, the next try finds out. 0, as loaded, never rests.
    pub fn set_rest(&self, tokens: f32) {
        self.rest.set(tokens.max(0.0));
    }

    /// Holds the last guesses of `context` against `tokens`, the sequence now, and says whether
    /// this call goes without a draft ([`Dflash::set_rest`]).
    fn rests(&self, context: &mut Context, tokens: &[u32]) -> bool {
        let rest = self.rest.get();
        let last = context.last.take();
        if rest <= 0.0 {
            return false;
        }
        if let Some((from, guesses, given)) = last {
            let after = tokens.get(from..).unwrap_or(&[]);
            let held = guesses.iter().zip(after).take_while(|(guess, token)| guess == token).count();
            let gain = 0.5 * context.gain.unwrap_or(2.0 * rest) + 0.5 * held.saturating_sub(given as usize) as f32;
            context.gain = Some(gain);
            match gain < rest {
                true => {
                    context.rest = (2 * context.rest).clamp(2, 32);
                    context.resting = context.rest;
                }
                // one draft that held does not make the next rest a short one
                false => context.rest /= 2,
            }
        }
        if context.resting == 0 {
            return false;
        }
        context.resting -= 1;
        if context.resting == 0 {
            // the draft after the rest is judged by itself
            context.gain = Some(rest);
        }
        true
    }

    /// The model's layers whose mixer's input the draft reads, rising.
    pub fn taps(&self) -> &[usize] {
        &self.taps
    }

    /// The most tokens a draft guesses at once: as many as the draft was trained to.
    pub fn most(&self) -> usize {
        self.config.block_size as usize - 1
    }

    /// Keeps what the model computed in a pass over `batch`: `taps[i]` is the input of the mixer
    /// of layer [`Dflash::taps`]`[i]` for every token of the batch, `[tokens, hidden]`. The
    /// arrays are held as they are, to be read once the pass has been evaluated.
    pub fn record(&self, batch: &Batch, taps: &[Array]) -> Result<()> {
        if taps.len() != self.taps.len() {
            return Err(Error::new(format!("{} hidden states for a draft that reads {}", taps.len(), self.taps.len())));
        }
        let ids = batch.token_ids();
        let mut contexts = self.contexts.borrow_mut();
        for span in batch.spans() {
            let context = contexts.entry(span.slot).or_default();
            match context.start <= span.position && span.position <= context.end() {
                true => context.truncate(span.position)?,
                false => *context = Context::at(span.position),
            }
            let (start, end) = (span.start as i32, (span.start + span.len) as i32);
            context.pending.push(Pending {
                position: span.position,
                len: span.len as i32,
                taps: taps.iter().map(|tap| tap.range(0, start..end)).collect::<Result<_>>()?,
            });
            context.tokens.extend(&ids[span.start..span.start + span.len]);
            // what a block at the span's first position could not see: the span's own rows may
            // yet be dropped, and a block then starts where they were
            context.trim(span.position - (self.config.window - 1))?;
        }
        Ok(())
    }

    /// Forgets the row `slot`.
    pub fn forget(&self, slot: u32) {
        self.contexts.borrow_mut().remove(&slot);
    }

    /// The keys and values of what is pending in `context`, appended.
    fn project(&self, context: &mut Context) -> Result<()> {
        if context.pending.is_empty() {
            return Ok(());
        }
        let config = &self.config;
        let pending = std::mem::take(&mut context.pending);
        let rows: i32 = pending.iter().map(|p| p.len).sum();
        let first = pending[0].position;
        let mut side: Vec<Array> = Vec::with_capacity(self.taps.len());
        for tap in 0..self.taps.len() {
            let pieces: Vec<&Array> = pending.iter().map(|p| &p.taps[tap]).collect();
            side.push(match pieces.len() {
                1 => pieces[0].clone(),
                _ => concatenate(&pieces, 0)?,
            });
        }
        let features = concatenate(&side.iter().collect::<Vec<_>>(), -1)?;
        let x = rms_norm(&self.fc.forward(&features)?, Some(&self.hidden_norm), config.norm_eps)?;
        let heads = |a: Array| a.reshape(&[1, rows, config.kv_heads, config.head_dim])?.transpose_axes(&[0, 2, 1, 3]);
        let had = !context.keys.is_empty();
        for (index, layer) in self.layers.iter().enumerate() {
            let keys = heads(layer.k.forward(&x)?)?;
            let keys = rms_norm(&keys, Some(&layer.k_norm), config.norm_eps)?;
            let keys = rope(&keys, config.head_dim, false, config.rope_base, 1.0, first)?;
            let values = heads(layer.v.forward(&x)?)?;
            match had {
                true => {
                    context.keys[index] = concatenate(&[&context.keys[index], &keys], 2)?;
                    context.values[index] = concatenate(&[&context.values[index], &values], 2)?;
                }
                false => {
                    context.keys.push(keys);
                    context.values.push(values);
                }
            }
        }
        if let Some(keys) = context.keys.last() {
            mark("draft: context", keys)?;
        }
        context.covered = first + rows;
        // a block at the context's end sees no further back
        context.trim(context.covered - (config.window - 1))
    }

    /// The guesses of the tokens after each of `asked`, in order: up to [`Drafted::most`] and
    /// [`Dflash::most`], none for a sequence whose row has no context that is its own.
    /// `embedding` and `head` are the model's; `pick(i, after, scores)` is the token the request
    /// of `asked[i]` takes from scores over the vocabulary at its guess `after`
    /// ([`mlx_rt::serve::BatchModel::draft`]; [`greedy`] for the best). Evaluates.
    pub fn draft(
        &self,
        embedding: &Embedding,
        head: &Linear,
        asked: &[Drafted<'_>],
        pick: Pick<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        let mut contexts = self.contexts.borrow_mut();
        let mut paths: Vec<Option<(Array, Array)>> = Vec::with_capacity(asked.len());
        for (index, ask) in asked.iter().enumerate() {
            let most = ask.most.min(self.most());
            let Some((&anchor, before)) = ask.tokens.split_last() else {
                paths.push(None);
                continue;
            };
            let position = before.len() as i32;
            let usable = most > 0
                && contexts.get(&ask.slot).is_some_and(|context| {
                    context.start < position
                        && position <= context.end()
                        && context.tokens[..(position - context.start) as usize] == before[context.start as usize..]
                });
            if !usable {
                // another request's row, or positions the model did not read in it
                if contexts.get(&ask.slot).is_some_and(|context| position <= context.end()) && most > 0 {
                    contexts.remove(&ask.slot);
                }
                paths.push(None);
                continue;
            }
            let context = contexts.get_mut(&ask.slot).ok_or_else(|| Error::new("a context went"))?;
            if self.rests(context, ask.tokens) {
                paths.push(None);
                continue;
            }
            context.truncate(position)?;
            self.project(context)?;
            let mut pick = |after: usize, scores: &Array| pick(index, after, scores);
            paths.push(Some(self.block(
                (embedding, head),
                context,
                (anchor, position),
                most as i32,
                ask.first,
                &mut pick,
            )?));
        }
        let mut arrays: Vec<&Array> = paths.iter().flatten().flat_map(|(path, chances)| [path, chances]).collect();
        for ask in asked {
            if let Some(context) = contexts.get(&ask.slot) {
                arrays.extend(context.keys.iter().chain(&context.values));
            }
        }
        eval_all(&arrays)?;
        let floor = self.floor.get();
        paths
            .iter()
            .zip(asked)
            .map(|(path, ask)| match path {
                Some((path, chances)) => {
                    let mut tokens = path.to_vec::<u32>()?;
                    if floor > 0.0 {
                        let mut all = 0.0;
                        let chances = chances.to_vec::<f32>()?;
                        let held = chances.iter().take_while(|&&chance| {
                            all += chance;
                            all >= floor.ln()
                        });
                        tokens.truncate(held.count());
                    }
                    if let Some(context) = contexts.get_mut(&ask.slot) {
                        context.last = Some((ask.tokens.len(), tokens.clone(), ask.first.is_some()));
                    }
                    Ok(tokens)
                }
                None => Ok(Vec::new()),
            })
            .collect()
    }

    /// The tokens guessed after `anchor` at `position`, `[guesses]`, and the logarithm of the
    /// share the draft's scores give each, not computed yet.
    fn block(
        &self,
        (embedding, head): (&Embedding, &Linear),
        context: &Context,
        (anchor, position): (u32, i32),
        guesses: i32,
        first: Option<u32>,
        pick: &mut dyn FnMut(usize, &Array) -> Result<Array>,
    ) -> Result<(Array, Array)> {
        let config = &self.config;
        let len = guesses + 1;
        let mut ids = vec![config.mask_token as i32; len as usize];
        ids[0] = anchor as i32;
        let mut x = embedding.rows(&Array::from_i32(&ids, &[len])?)?;
        if config.embedding_scale != 1.0 {
            x = x.mul_scalar(config.embedding_scale)?;
        }
        let dtype = self.norm.dtype().unwrap_or(Dtype::Float32);
        let mut x = x.astype(dtype)?;
        let rows = context.covered - context.start;
        // a position sees the context less than a window before it, and the block up to itself
        let mut seen = Vec::with_capacity((len * (rows + len)) as usize);
        for query in 0..len {
            seen.extend((0..rows).map(|key| (rows + query - key < config.window) as i32));
            seen.extend((0..len).map(|key| (key <= query) as i32));
        }
        let mask = Array::from_i32(&seen, &[1, 1, len, rows + len])?.ne(&Array::scalar(0i32)?)?;
        let scale = (config.head_dim as f32).powf(-0.5);
        let heads = |a: Array, heads: i32| a.reshape(&[1, len, heads, config.head_dim])?.transpose_axes(&[0, 2, 1, 3]);
        for (index, layer) in self.layers.iter().enumerate() {
            let normed = rms_norm(&x, Some(&layer.input_norm), config.norm_eps)?;
            let (inner, kernel) = layer.attention_conv.before(&normed)?;
            let queries =
                rms_norm(&heads(layer.q.forward(&inner)?, config.heads)?, Some(&layer.q_norm), config.norm_eps)?;
            let queries = rope(&queries, config.head_dim, false, config.rope_base, 1.0, position)?;
            let keys =
                rms_norm(&heads(layer.k.forward(&inner)?, config.kv_heads)?, Some(&layer.k_norm), config.norm_eps)?;
            let keys = rope(&keys, config.head_dim, false, config.rope_base, 1.0, position)?;
            let values = heads(layer.v.forward(&inner)?, config.kv_heads)?;
            let keys = concatenate(&[&context.keys[index], &keys], 2)?;
            let values = concatenate(&[&context.values[index], &values], 2)?;
            let attended = scaled_dot_product_attention(&queries, &keys, &values, scale, Mask::Array(&mask))?;
            let attended = attended.transpose_axes(&[0, 2, 1, 3])?.reshape(&[len, config.heads * config.head_dim])?;
            x = x.add(&layer.attention_conv.after(&layer.o.forward(&attended)?, &kernel)?)?;
            let normed = rms_norm(&x, Some(&layer.post_norm), config.norm_eps)?;
            let (inner, kernel) = layer.mlp_conv.before(&normed)?;
            let mlp = layer.down.forward(&silu(&layer.gate.forward(&inner)?)?.mul(&layer.up.forward(&inner)?)?)?;
            x = x.add(&layer.mlp_conv.after(&mlp, &kernel)?)?;
        }
        let hidden = rms_norm(&x.range(0, 1..)?, Some(&self.norm), config.norm_eps)?;
        mark("draft: layers", &hidden)?;
        let mut logits = head.forward(&hidden)?.astype(Dtype::Float32)?;
        if config.output_multiplier != 1.0 {
            logits = logits.mul_scalar(config.output_multiplier)?;
        }
        mark("draft: head", &logits)?;
        let Some(selector) = &self.selector else {
            let path: Vec<Array> = (0..guesses)
                .map(|at| match first.filter(|_| at == 0) {
                    Some(first) => Array::from_i32(&[first as i32], &[1]),
                    None => pick(at as usize, &logits.at(0, at)?)?.reshape(&[1]),
                })
                .collect::<Result<_>>()?;
            let path = concatenate(&path.iter().collect::<Vec<_>>(), 0)?.astype(Dtype::Uint32)?;
            let taken = logits.take_along_axis(&path.reshape(&[guesses, 1])?, -1)?;
            let mut chances = taken.sub(&logits.logsumexp(Some(-1), true)?)?.reshape(&[guesses])?;
            if first.is_some() {
                // given: not held against what follows
                chances = concatenate(&[&Array::from_f32(&[0.0], &[1])?, &chances.range(0, 1..)?], 0)?;
            }
            return Ok((path, chances));
        };
        let vocabulary = logits.shape()[1];
        let (candidates, unary) = best_of(&logits, selector.top_k)?;
        mark("draft: candidates", &unary)?;
        let projected = selector.hidden.forward(&hidden.astype(Dtype::Float32)?)?;
        let floor = Array::full(&[vocabulary], f32::NEG_INFINITY)?;
        let mut before = Array::from_i32(&[anchor as i32], &[1])?;
        let mut path: Vec<Array> = Vec::with_capacity(guesses as usize);
        let mut chances: Vec<Array> = Vec::with_capacity(guesses as usize);
        for at in 0..guesses {
            let choices = candidates.at(0, at)?;
            let from = selector.predecessor.take(&before, 0)?.astype(Dtype::Float32)?;
            let to = selector.successor.take(&choices, 0)?.astype(Dtype::Float32)?;
            let edges = from.mul(&projected.at(0, at)?)?.mul(&to)?.sum(Some(-1), false)?;
            // the position's scores over the vocabulary: its candidates', nothing for the rest
            let among = unary.at(0, at)?.add(&edges)?;
            let scores = floor.scatter(&[&choices], &among.reshape(&[selector.top_k, 1])?, &[0])?;
            match first.filter(|_| at == 0) {
                // given: not held against what follows
                Some(first) => {
                    before = Array::from_i32(&[first as i32], &[1])?;
                    chances.push(Array::from_f32(&[0.0], &[1])?);
                }
                None => {
                    before = pick(at as usize, &scores)?.reshape(&[1])?;
                    chances.push(scores.take(&before, 0)?.sub(&among.logsumexp(Some(-1), true)?)?);
                }
            }
            path.push(before.clone());
        }
        let path = concatenate(&path.iter().collect::<Vec<_>>(), 0)?.astype(Dtype::Uint32)?;
        mark("draft: path", &path)?;
        Ok((path, concatenate(&chances.iter().collect::<Vec<_>>(), 0)?))
    }

    /// Runs one draft over a context of zeros and drops it: the first draft of a process
    /// compiles the GPU's kernels for the draft's operations, which takes longer than a hundred
    /// drafts after it, and a model loaded with a draft does that here, not in its first
    /// request. `embedding` and `head` are the model's.
    pub fn warm(&self, embedding: &Embedding, head: &Linear) -> Result<()> {
        let dtype = self.norm.dtype().unwrap_or(Dtype::Float32);
        let rows = 4;
        let features = self.config.hidden_size;
        let taps: Vec<Array> =
            (0..self.taps.len()).map(|_| Array::zeros(&[rows, features], dtype)).collect::<Result<_>>()?;
        for first in [None, Some(0)] {
            let mut context = Context::at(0);
            context.pending.push(Pending { position: 0, len: rows, taps: taps.clone() });
            self.project(&mut context)?;
            let mut pick = |_: usize, scores: &Array| greedy(0, 0, scores);
            let (path, chances) =
                self.block((embedding, head), &context, (0, rows), self.most() as i32, first, &mut pick)?;
            eval_all(&[&path, &chances])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The best of each row found through buckets are those a partition of the whole row finds.
    #[test]
    fn the_best_of_a_row_through_buckets() {
        for (rows, width, count) in [(3, 64 * 40, 16), (1, 64 * 17, 16), (2, 64 * 40, 1), (2, 100, 16), (2, 64 * 8, 16)]
        {
            // scores that repeat nowhere in a row, the best spread and some side by side
            let values: Vec<f32> = (0..rows * width)
                .map(|i| {
                    let (row, at) = (i / width, i % width);
                    let spread = ((at * 7919 + row * 131) % width) as f32;
                    if at / 3 == 5 + row {
                        1e6 + at as f32
                    } else {
                        spread
                    }
                })
                .collect();
            let scores = Array::from_f32(&values, &[rows, width]).unwrap();
            let (places, best) = best_of(&scores, count).unwrap();
            assert_eq!((places.shape(), best.shape()), (vec![rows, count], vec![rows, count]));
            let places = places.astype(Dtype::Int32).unwrap().to_vec::<i32>().unwrap();
            let best = best.to_vec::<f32>().unwrap();
            for row in 0..rows as usize {
                let own = &values[row * width as usize..(row + 1) * width as usize];
                let mut sorted = own.to_vec();
                sorted.sort_by(|a, b| b.total_cmp(a));
                let mut found: Vec<f32> = best[row * count as usize..(row + 1) * count as usize].to_vec();
                found.sort_by(|a, b| b.total_cmp(a));
                assert_eq!(found, sorted[..count as usize], "{rows} rows of {width}, the best {count}");
                for (place, score) in places.iter().zip(&best).skip(row * count as usize).take(count as usize) {
                    assert_eq!(own[*place as usize], *score);
                }
            }
        }
    }
}
