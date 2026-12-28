//! The Qwen3.5 text model: token ids in, logits out, with a cache so a prompt is read once and
//! every later token costs one step.
//!
//! Written from the public Python implementation in mlx-lm (MIT license, Copyright Apple Inc.,
//! <https://github.com/ml-explore/mlx-lm>): `mlx_lm/models/qwen3_5.py`, `qwen3_next.py`,
//! `gated_delta.py`, `cache.py` and `activations.py`, version 0.32.2. The checkpoint this is run
//! with, `mlx-community/Qwen3.5-9B-4bit`, was converted by mlx-vlm (MIT license,
//! <https://github.com/Blaizzy/mlx-vlm>), whose weight names are the ones read here.
//!
//! The model is a stack of layers on a residual stream. Three layers out of four mix positions
//! with a "gated delta" rule: a recurrence over a fixed-size state, linear in the length of the
//! text. Every fourth layer is ordinary causal attention with rotary positions. Each layer then
//! has a gated MLP. The matrices are read as the checkpoint has them, quantized or plain; the vision
//! tower in the checkpoint is not loaded.
//!
//! Loading uses the library's helpers: every loader gets its own subtree of the checkpoint as a
//! [`Params`] and takes its arrays from it by their short names, [`Linear`] and [`Embedding`] read
//! a layer in whichever form it is stored, and each struct lists its arrays once, in its
//! [`Parameters`] implementation.
//!
//! One sequence at a time: the batch axis is there and has length one.
use std::path::Path;

use mlx_rt::fast::{rms_norm, rope, rope_dynamic, scaled_dot_product_attention, Frequencies, Mask};
use mlx_rt::lora::{AdaptedLinear, AdapterRows, AdapterSet};
use mlx_rt::serve::{Attend, Batch, CacheView, LayerCache as ServedLayer};
use mlx_rt::{concatenate, conv1d, Array, Compiled, Cx, Dtype, Embedding, Error, Linear, Parameters, Params, Result};
use serde_json::Value;

use super::conv_step::{conv_span_parts, conv_step};
pub use super::delta_kernel::Recurrence;
use crate::profile::mark;

/// The numbers of `config.json` the text model depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub hidden_size: i32,
    pub layers: i32,
    pub vocab_size: i32,
    pub norm_eps: f32,
    /// Layer `i` is attention when `i + 1` is a multiple of this, gated delta otherwise.
    pub full_attention_interval: i32,
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    /// How many features of a head the rotary encoding turns; the rest are left as they are.
    pub rope_dims: i32,
    pub rope_base: f32,
    pub delta_key_heads: i32,
    pub delta_value_heads: i32,
    pub delta_key_dim: i32,
    pub delta_value_dim: i32,
    pub conv_kernel: i32,
    /// Whether the output head is the embedding table (`tie_word_embeddings`): the checkpoint
    /// then has no `lm_head`, and the scores of the tokens are read off the table's own arrays.
    pub tied_embeddings: bool,
    /// How the gated delta layers run their recurrence: mlx-lm's kernels by default, which is
    /// what the Python reference computes. Not in `config.json`.
    pub recurrence: Recurrence,
}

impl Config {
    /// Reads the text of a `config.json`. The text model's numbers are under `text_config` when
    /// the checkpoint has a vision tower as well, at the top level when it has not. How the
    /// weights are quantized is not read here: [`Params::from_dir`] reads that part.
    pub fn from_json(text: &str) -> Result<Config> {
        let root: Value = serde_json::from_str(text).map_err(|e| Error::new(format!("config.json: {e}")))?;
        let model = root.get("text_config").unwrap_or(&root);
        let int = |key: &str| -> Result<i32> {
            model[key].as_i64().map(|v| v as i32).ok_or_else(|| Error::new(format!("config.json: no integer {key}")))
        };
        if model["num_experts"].as_i64().unwrap_or(0) > 0 {
            return Err(Error::new("config.json: the mixture-of-experts variant is not written here"));
        }
        let rope = &model["rope_parameters"];
        match rope["rope_type"].as_str().or(rope["type"].as_str()) {
            None | Some("default") => {}
            Some(other) => return Err(Error::new(format!("config.json: rotary encoding of type {other}"))),
        }
        let heads = int("num_attention_heads")?;
        let hidden_size = int("hidden_size")?;
        let head_dim = match model["head_dim"].as_i64() {
            Some(dim) => dim as i32,
            None => hidden_size / heads,
        };
        let partial = rope["partial_rotary_factor"].as_f64().unwrap_or(0.25);
        Ok(Config {
            hidden_size,
            layers: int("num_hidden_layers")?,
            vocab_size: int("vocab_size")?,
            norm_eps: model["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            full_attention_interval: model["full_attention_interval"].as_i64().unwrap_or(4) as i32,
            heads,
            kv_heads: int("num_key_value_heads")?,
            head_dim,
            rope_dims: (head_dim as f64 * partial) as i32,
            rope_base: rope["rope_theta"].as_f64().unwrap_or(100000.0) as f32,
            delta_key_heads: int("linear_num_key_heads")?,
            delta_value_heads: int("linear_num_value_heads")?,
            delta_key_dim: int("linear_key_head_dim")?,
            delta_value_dim: int("linear_value_head_dim")?,
            conv_kernel: int("linear_conv_kernel_dim")?,
            tied_embeddings: model["tie_word_embeddings"].as_bool().unwrap_or(false),
            recurrence: Recurrence::default(),
        })
    }

    /// Whether layer `index` is a gated delta layer rather than attention.
    pub fn is_delta(&self, index: i32) -> bool {
        (index + 1) % self.full_attention_interval != 0
    }
}

/// Token ids as the model takes them: an int32 array of shape `[1, length]`.
pub fn token_ids(tokens: &[i32]) -> Result<Array> {
    Array::from_i32(tokens, &[1, tokens.len() as i32])
}

/// `x * sigmoid(x)`.
fn silu(x: &Array) -> Result<Array> {
    x.mul(&x.sigmoid()?)
}

/// The element-wise chains of a layer, each compiled so that it runs as one kernel instead of one
/// per operation. They are the ones mlx-lm compiles (`swiglu` and `precise_swiglu` in
/// `activations.py`, `compute_g` in `gated_delta.py`, and `silu` in MLX's `nn`), all without a
/// fixed shape: one recording serves a prompt of any length and every decode step.
///
/// One set per model, shared by its layers. Like the arrays it belongs to the thread that made it.
#[derive(Clone)]
pub(crate) struct Fused {
    /// `silu(x)`
    silu: Compiled,
    /// `silu(gate) * x`: the gated MLP's activation
    swiglu: Compiled,
    /// `silu(gate) * x` computed in float32 and brought back to the element type of `gate`
    precise_swiglu: Compiled,
    /// `exp(fade * softplus(a + dt_bias))` for the inputs `a, dt_bias, zero, fade`: how much of a
    /// gated delta layer's memory stays
    stay: Compiled,
    /// `x * sigmoid(gate)` for the inputs `x, gate`: the attention's gated output
    gated: Compiled,
    /// `sigmoid(gate) * x` computed in float32 and brought back to the element type of `gate`:
    /// the gated norm of a gated delta layer whose output gate is a sigmoid
    precise_sigmoid: Compiled,
}

impl Fused {
    pub(crate) fn new() -> Result<Fused> {
        Ok(Fused {
            silu: Compiled::shapeless(|inputs| Ok(vec![silu(&inputs[0])?]))?,
            swiglu: Compiled::shapeless(|inputs| Ok(vec![silu(&inputs[0])?.mul(&inputs[1])?]))?,
            precise_swiglu: Compiled::shapeless(|inputs| {
                let (gate, x) = (&inputs[0], &inputs[1]);
                let dtype = gate.dtype().ok_or_else(|| Error::new("the gate has no usable element type"))?;
                Ok(vec![silu(&gate.astype(Dtype::Float32)?)?.mul(&x.astype(Dtype::Float32)?)?.astype(dtype)?])
            })?,
            stay: Compiled::shapeless(|inputs| {
                let (a, dt_bias, zero, fade) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3]);
                Ok(vec![fade.mul(&a.add(dt_bias)?.logaddexp(zero)?)?.exp()?])
            })?,
            gated: Compiled::shapeless(|inputs| Ok(vec![inputs[0].mul(&inputs[1].sigmoid()?)?]))?,
            precise_sigmoid: Compiled::shapeless(|inputs| {
                let (gate, x) = (&inputs[0], &inputs[1]);
                let dtype = gate.dtype().ok_or_else(|| Error::new("the gate has no usable element type"))?;
                Ok(vec![gate.astype(Dtype::Float32)?.sigmoid()?.mul(&x.astype(Dtype::Float32)?)?.astype(dtype)?])
            })?,
        })
    }
}

/// Calls a compiled function that has one output.
fn fused(function: &Compiled, inputs: &[&Array]) -> Result<Array> {
    function.call(inputs)?.pop().ok_or_else(|| Error::new("a compiled function returned nothing"))
}

/// What a gated delta layer carries from one call to the next.
#[derive(Default)]
pub struct DeltaState {
    /// The last `kernel - 1` inputs of the convolution, `[1, kernel - 1, channels]`, in the
    /// element type of the hidden states or in one that holds their values exactly; a call keeps
    /// the type it finds
    conv: Option<Array>,
    /// The memory of the recurrence, `[1, value_heads, value_dim, key_dim]`, float32
    memory: Option<Array>,
}

/// What an attention layer carries: the keys and values of every position so far.
///
/// The two arrays are `[1, kv_heads, room, head_dim]` with room for more positions than are
/// filled. A step writes its position into the room that is there; only when the room runs out
/// is a larger array made and the old one copied over. This is `KVCache` of mlx-lm's `cache.py`,
/// room added `KeyValues::ROOM` positions at a time as there.
#[derive(Default)]
pub struct KeyValues {
    keys: Option<Array>,
    values: Option<Array>,
    /// How many positions of the room are filled
    positions: i32,
}

impl KeyValues {
    /// Positions of room added whenever it runs out.
    const ROOM: i32 = 256;

    /// Appends the keys and values of new positions, `[1, kv_heads, length, head_dim]`, and
    /// returns those of every position so far, the new ones included.
    fn append(&mut self, keys: &Array, values: &Array) -> Result<(Array, Array)> {
        let filled = self.positions;
        let total = filled + keys.shape()[2];
        let room = self.keys.as_ref().map_or(0, |held| held.shape()[2]);
        let held = |held: &Option<Array>, new: &Array| -> Result<Array> {
            if total <= room {
                return held.clone().ok_or_else(|| Error::new("an attention cache holds keys without values"));
            }
            // enough whole blocks for what arrives, after what is filled
            let more = (total - filled + Self::ROOM - 1) / Self::ROOM * Self::ROOM;
            let mut shape = new.shape();
            shape[2] = more;
            let dtype = new.dtype().ok_or_else(|| Error::new("the keys have no usable element type"))?;
            let empty = Array::zeros(&shape, dtype)?;
            match held {
                Some(held) => concatenate(&[&held.range(2, ..filled)?, &empty], 2),
                None => Ok(empty),
            }
        };
        let keys = held(&self.keys, keys)?.with_range(2, filled..total, keys)?;
        let values = held(&self.values, values)?.with_range(2, filled..total, values)?;
        let filled_part = (keys.range(2, ..total)?, values.range(2, ..total)?);
        // Replacing the arrays ends the last handles to them as they were. That leaves the writes
        // above as their only users, and MLX then writes the new positions into the buffers that
        // are there instead of copying them.
        self.keys = Some(keys);
        self.values = Some(values);
        self.positions = total;
        Ok(filled_part)
    }
}

/// One layer's part of a [`Cache`].
pub enum LayerCache {
    Delta(DeltaState),
    Attention(KeyValues),
}

/// Everything the model remembers about the text it has read so far. One per conversation.
pub struct Cache {
    layers: Vec<LayerCache>,
    tokens: usize,
}

impl Cache {
    /// An empty cache for a model of this configuration.
    pub fn new(config: &Config) -> Cache {
        let layers = (0..config.layers)
            .map(|index| match config.is_delta(index) {
                true => LayerCache::Delta(DeltaState::default()),
                false => LayerCache::Attention(KeyValues::default()),
            })
            .collect();
        Cache { layers, tokens: 0 }
    }

    /// How many tokens have been read into it.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn layer_mut(&mut self, index: usize) -> Option<&mut LayerCache> {
        self.layers.get_mut(index)
    }
}

/// The arrays a cache holds, which a step evaluates when it is done (`cache.arrays()`): left lazy,
/// each would keep the graph of every step before it alive.
impl Parameters for Cache {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.layers.parameters(visit);
    }
}

impl Parameters for LayerCache {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        match self {
            LayerCache::Delta(state) => {
                state.conv.parameters_under("conv", visit);
                state.memory.parameters_under("memory", visit);
            }
            LayerCache::Attention(kv) => {
                kv.keys.parameters_under("keys", visit);
                kv.values.parameters_under("values", visit);
            }
        }
    }
}

/// The linear layer `name` of the subtree `params`, as a layer that the adapters of `adapters` can
/// change: adapters name it by its path in the checkpoint.
fn adapted(params: &Params, name: &str, adapters: &AdapterSet) -> Result<AdaptedLinear> {
    let layer = params.sub(name);
    adapters.linear(layer.path(), Linear::load(&layer)?)
}

/// The adapters of a batch's sequences, for the layers of a forward pass.
pub struct BatchAdapters<'a> {
    set: &'a AdapterSet,
    /// The adapter of every token, for the layers that see the flat tokens
    tokens: AdapterRows,
    /// The adapter of every span
    spans: Vec<Option<u32>>,
}

impl<'a> BatchAdapters<'a> {
    /// The adapters the batch's spans name ([`Batch::set_adapter`]), of the set `set`.
    pub fn new(set: &'a AdapterSet, batch: &Batch) -> Result<BatchAdapters<'a>> {
        if !batch.has_adapters() {
            return Ok(BatchAdapters { set, tokens: AdapterRows::none(), spans: Vec::new() });
        }
        Ok(BatchAdapters {
            set,
            tokens: set.rows(&batch.token_adapters())?,
            spans: batch.spans().iter().map(|span| span.adapter).collect(),
        })
    }

    /// The adapters of the spans `spans`, one row per span.
    fn of_spans(&self, spans: std::ops::Range<usize>) -> Result<AdapterRows> {
        match self.tokens.is_none() {
            true => Ok(AdapterRows::none()),
            false => self.set.rows(&self.spans[spans]),
        }
    }
}

/// Causal attention with grouped keys and values, a per-feature gate on its output, and rotary
/// positions on the first features of every head.
pub struct Attention {
    q_proj: AdaptedLinear,
    k_proj: AdaptedLinear,
    v_proj: AdaptedLinear,
    o_proj: AdaptedLinear,
    q_norm: Array,
    k_norm: Array,
    heads: i32,
    kv_heads: i32,
    scale: f32,
    rope_dims: i32,
    rope_base: f32,
    eps: f32,
    fused: Fused,
}

impl Attention {
    fn load(params: &Params, config: &Config, fused: &Fused, adapters: &AdapterSet) -> Result<Attention> {
        Ok(Attention {
            q_proj: adapted(params, "q_proj", adapters)?,
            k_proj: adapted(params, "k_proj", adapters)?,
            v_proj: adapted(params, "v_proj", adapters)?,
            o_proj: adapted(params, "o_proj", adapters)?,
            q_norm: params.take("q_norm.weight")?,
            k_norm: params.take("k_norm.weight")?,
            heads: config.heads,
            kv_heads: config.kv_heads,
            scale: (config.head_dim as f64).powf(-0.5) as f32,
            rope_dims: config.rope_dims,
            rope_base: config.rope_base,
            eps: config.norm_eps,
            fused: fused.clone(),
        })
    }

    /// `x` is `[1, length, hidden]`, the positions that follow those already in `cache`.
    pub fn forward(&self, x: &Array, cache: &mut KeyValues) -> Result<Array> {
        let (batch, length) = (x.shape()[0], x.shape()[1]);
        // the query projection is twice as wide: the second half of every head is the gate
        let halves = self.q_proj.base().forward(x)?.reshape(&[batch, length, self.heads, -1])?.split(2, -1)?;
        let [queries, gate]: [Array; 2] =
            halves.try_into().map_err(|_| Error::new("the query projection did not split in two"))?;
        let gate = gate.reshape(&[batch, length, -1])?;

        // [batch, heads, length, head_dim]
        let by_head = |x: &Array, heads: i32| x.reshape(&[batch, length, heads, -1]);
        let queries = rms_norm(&queries, Some(&self.q_norm), self.eps)?.transpose_axes(&[0, 2, 1, 3])?;
        let keys = rms_norm(&by_head(&self.k_proj.base().forward(x)?, self.kv_heads)?, Some(&self.k_norm), self.eps)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let values = by_head(&self.v_proj.base().forward(x)?, self.kv_heads)?.transpose_axes(&[0, 2, 1, 3])?;

        let queries = rope(&queries, self.rope_dims, false, self.rope_base, 1.0, cache.positions)?;
        let keys = rope(&keys, self.rope_dims, false, self.rope_base, 1.0, cache.positions)?;
        let (keys, values) = cache.append(&keys, &values)?;

        // one new position sees everything before it; several need the causal mask among themselves
        let mask = if length > 1 { Mask::Causal } else { Mask::None };
        let mixed = scaled_dot_product_attention(&queries, &keys, &values, self.scale, mask)?;

        let mixed = mixed.transpose_axes(&[0, 2, 1, 3])?.reshape(&[batch, length, -1])?;
        self.o_proj.base().forward(&fused(&self.fused.gated, &[&mixed, &gate])?)
    }
}

impl Attention {
    /// [`Attention::forward`] for the flat tokens of a batch: `x` is `[tokens, hidden]`,
    /// `positions` `[tokens]`, and the keys and values go to the batch's paged cache.
    pub fn forward_batch(
        &self,
        x: &Array,
        positions: &Array,
        cache: &mut CacheView<'_>,
        layer: usize,
    ) -> Result<Array> {
        self.forward_batch_adapted(x, positions, cache, layer, &AdapterRows::none())
    }

    /// [`Attention::forward_batch`] with the adapter of every token in `rows`.
    pub fn forward_batch_adapted(
        &self,
        x: &Array,
        positions: &Array,
        cache: &mut CacheView<'_>,
        layer: usize,
        rows: &AdapterRows,
    ) -> Result<Array> {
        let tokens = x.shape()[0];
        let halves = self.q_proj.forward(x, rows)?.reshape(&[tokens, self.heads, -1])?.split(2, -1)?;
        let [queries, gate]: [Array; 2] =
            halves.try_into().map_err(|_| Error::new("the query projection did not split in two"))?;
        let gate = gate.reshape(&[tokens, -1])?;
        let queries = rms_norm(&queries, Some(&self.q_norm), self.eps)?;
        let keys = rms_norm(
            &self.k_proj.forward(x, rows)?.reshape(&[tokens, self.kv_heads, -1])?,
            Some(&self.k_norm),
            self.eps,
        )?;
        let values = self.v_proj.forward(x, rows)?.reshape(&[tokens, self.kv_heads, -1])?;
        // every token at its own position: a batch of tokens of length one
        let turn = |x: &Array, heads: i32| -> Result<Array> {
            let shape = x.shape();
            let turned = rope_dynamic(
                &x.reshape(&[tokens, heads, 1, shape[2]])?,
                self.rope_dims,
                false,
                Frequencies::Base(self.rope_base),
                1.0,
                positions,
            )?;
            turned.reshape(&shape)
        };
        let queries = turn(&queries, self.heads)?;
        let keys = turn(&keys, self.kv_heads)?;
        let mixed = cache.attend(layer, &queries, &keys, &values, &Attend::new(self.scale))?;
        self.o_proj.forward(&fused(&self.fused.gated, &[&mixed.reshape(&[tokens, -1])?, &gate])?, rows)
    }
}

impl Parameters for Attention {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.q_proj.parameters_under("q_proj", visit);
        self.k_proj.parameters_under("k_proj", visit);
        self.v_proj.parameters_under("v_proj", visit);
        self.o_proj.parameters_under("o_proj", visit);
        self.q_norm.parameters_under("q_norm.weight", visit);
        self.k_norm.parameters_under("k_norm.weight", visit);
    }
}

/// The gated delta rule: linear attention as a recurrence.
///
/// Every value head keeps a matrix, its memory, that maps keys to values. At each position the
/// memory fades by a gate, is corrected so that the position's key maps closer to its value (the
/// delta rule, with a learned step size), and is then read with the position's query. Queries,
/// keys and values come from one projection followed by a short causal convolution over
/// positions.
pub struct GatedDelta {
    in_proj_qkv: AdaptedLinear,
    in_proj_z: AdaptedLinear,
    in_proj_a: AdaptedLinear,
    in_proj_b: AdaptedLinear,
    out_proj: AdaptedLinear,
    /// `[channels, kernel, 1]`: one filter per channel
    conv: Array,
    /// `-exp(A_log)`, float32: how fast each value head forgets
    fade: Array,
    dt_bias: Array,
    /// Zero, as an array of the model's element type: made once, where making it in every step
    /// would be a small GPU operation per layer
    zero: Array,
    /// The scales of the queries and keys after their normalization, as its weights: vectors of
    /// one value in the model's element type. The normalization multiplies by its weight in that
    /// type, as a multiplication after it would, in the same kernel.
    q_scale: Array,
    k_scale: Array,
    norm: Array,
    key_heads: i32,
    value_heads: i32,
    key_dim: i32,
    value_dim: i32,
    kernel: i32,
    eps: f32,
    /// See [`DeltaDims::span_conv`]
    span_conv: bool,
    /// See [`DeltaDims::kept_apart`]
    kept_apart: bool,
    /// The eps of the reference's unit-length normalization, in the terms of rms_norm
    norm_eps: f32,
    recurrence: Recurrence,
    /// The output is gated by `sigmoid(z)`, not `silu(z)`
    sigmoid_gate: bool,
    fused: Fused,
}

/// The sizes of a gated delta layer, for the models that have such layers under a configuration
/// of their own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeltaDims {
    pub(crate) key_heads: i32,
    pub(crate) value_heads: i32,
    pub(crate) key_dim: i32,
    pub(crate) value_dim: i32,
    pub(crate) kernel: i32,
    pub(crate) eps: f32,
    pub(crate) recurrence: Recurrence,
    /// Whether the output is gated by `sigmoid(z)` in place of `silu(z)`
    pub(crate) sigmoid_gate: bool,
    /// Whether the states after proposed tokens are computed apart from the step's own pass
    /// ([`GatedDelta::forward_spans`])
    pub(crate) kept_apart: bool,
    /// Whether the convolution over the positions of a piece of a prompt, and of a step with
    /// proposed tokens, is one kernel ([`conv_span_parts`]) in place of a concatenation, MLX's
    /// convolution and the activation
    pub(crate) span_conv: bool,
}

impl GatedDelta {
    fn load(params: &Params, config: &Config, fused: &Fused, adapters: &AdapterSet) -> Result<GatedDelta> {
        let dims = DeltaDims {
            key_heads: config.delta_key_heads,
            value_heads: config.delta_value_heads,
            key_dim: config.delta_key_dim,
            value_dim: config.delta_value_dim,
            kernel: config.conv_kernel,
            eps: config.norm_eps,
            recurrence: config.recurrence,
            sigmoid_gate: false,
            kept_apart: false,
            span_conv: false,
        };
        GatedDelta::load_dims(params, &dims, fused, adapters)
    }

    /// The layer at `params` with the sizes `config`.
    pub(crate) fn load_dims(
        params: &Params,
        config: &DeltaDims,
        fused: &Fused,
        adapters: &AdapterSet,
    ) -> Result<GatedDelta> {
        if config.value_heads % config.key_heads != 0 {
            return Err(Error::new("the value heads of a gated delta layer must be a multiple of its key heads"));
        }
        let dt_bias = params.take("dt_bias")?;
        let dtype = dt_bias
            .dtype()
            .ok_or_else(|| Error::new(format!("{}.dt_bias has no usable element type", params.path())))?;
        // Queries and keys get unit length. rms_norm divides by the root of the mean square, so
        // the root of the dimension is put back, and the scale of the read-out goes into the query.
        let inv_scale = (config.key_dim as f64).powf(-0.5);
        let constant = |value: f64| Array::scalar(value as f32)?.astype(dtype);
        let scale = |value: f64| Array::full(&[config.key_dim], value as f32)?.astype(dtype);
        Ok(GatedDelta {
            in_proj_qkv: adapted(params, "in_proj_qkv", adapters)?,
            in_proj_z: adapted(params, "in_proj_z", adapters)?,
            in_proj_a: adapted(params, "in_proj_a", adapters)?,
            in_proj_b: adapted(params, "in_proj_b", adapters)?,
            out_proj: adapted(params, "out_proj", adapters)?,
            conv: params.take("conv1d.weight")?,
            fade: params.take("A_log")?.astype(Dtype::Float32)?.exp()?.neg()?,
            dt_bias,
            zero: constant(0.0)?,
            q_scale: scale(inv_scale * inv_scale)?,
            k_scale: scale(inv_scale)?,
            norm_eps: (1e-6 * inv_scale * inv_scale) as f32,
            norm: params.take("norm.weight")?,
            key_heads: config.key_heads,
            value_heads: config.value_heads,
            key_dim: config.key_dim,
            value_dim: config.value_dim,
            kernel: config.kernel,
            eps: config.eps,
            recurrence: config.recurrence,
            sigmoid_gate: config.sigmoid_gate,
            kept_apart: config.kept_apart,
            span_conv: config.span_conv,
            fused: fused.clone(),
        })
    }

    /// `x` is `[1, length, hidden]`, the positions that follow those already in `cache`.
    pub fn forward(&self, x: &Array, cache: &mut DeltaState) -> Result<Array> {
        Ok(self.forward_keeping(x, cache, &[], &AdapterRows::none())?.0)
    }

    /// [`GatedDelta::forward`], giving as well the state after the first `n` positions for each
    /// `n` of `kept_at` (in order, each between 1 and the length less one), one for each row of
    /// `x`, each in buffers of its own: the recurrence runs in parts that end there, the rest of
    /// the layer once over all the positions. `rows` has the adapter of each sequence of `x`,
    /// `[sequences, length, hidden]`.
    pub fn forward_keeping(
        &self,
        x: &Array,
        cache: &mut DeltaState,
        kept_at: &[usize],
        rows: &AdapterRows,
    ) -> Result<(Array, Vec<Vec<DeltaState>>)> {
        self.forward_keeping_apart(x, cache, kept_at, rows, false)
    }

    /// [`GatedDelta::forward_keeping`]; with `apart`, the states at `kept_at` are for a caller
    /// that reads at most one of them, once the step's tokens are known (a span with proposed
    /// tokens): the recurrence runs once over all the positions, and each kept state is a
    /// recurrence of its own from the memory the call began with, computed only if it is read.
    fn forward_keeping_apart(
        &self,
        x: &Array,
        cache: &mut DeltaState,
        kept_at: &[usize],
        rows: &AdapterRows,
        apart: bool,
    ) -> Result<(Array, Vec<Vec<DeltaState>>)> {
        let (batch, length) = (x.shape()[0], x.shape()[1]);
        let projected = self.project(x, rows)?;
        let (gated, kept) = self.mix(&projected, batch, length, cache, kept_at, apart)?;
        mark("delta: gated norm", &gated)?;
        let out = self.out_proj.forward(&gated.reshape(&[batch, length, -1])?, rows)?;
        mark("delta: out_proj", &out)?;
        Ok((out, kept))
    }

    /// The four input projections of `x`, `[rows, ..., hidden]`: the convolution's input, the
    /// gate of the output, and what the decay and the step size are made of. `rows` has the
    /// adapter of each row of `x`'s first axis: of each sequence, or of each token for flat
    /// tokens.
    fn project(&self, x: &Array, rows: &AdapterRows) -> Result<Projected> {
        let qkv = self.in_proj_qkv.forward(x, rows)?;
        mark("delta: in_proj_qkv", &qkv)?;
        let z = self.in_proj_z.forward(x, rows)?;
        mark("delta: in_proj_z", &z)?;
        let a = self.in_proj_a.forward(x, rows)?;
        let b = self.in_proj_b.forward(x, rows)?;
        mark("delta: in_proj_a", &a)?;
        mark("delta: in_proj_b", &b)?;
        Ok(Projected { qkv, z, a, b })
    }

    /// The layer between its projections, for `batch` sequences of `length` positions each: the
    /// convolution, the recurrence from the state in `cache` (which it updates) and the gated
    /// norm of its output, `[batch, length, value_heads, value_dim]`, before the output projection.
    fn mix(
        &self,
        projected: &Projected,
        batch: i32,
        length: i32,
        cache: &mut DeltaState,
        kept_at: &[usize],
        apart: bool,
    ) -> Result<(Array, Vec<Vec<DeltaState>>)> {
        let Projected { qkv, z, a, b } = projected;
        let z = z.reshape(&[batch, length, self.value_heads, self.value_dim])?;
        let a = a.reshape(&[batch, length, self.value_heads])?;
        let b = b.reshape(&[batch, length, self.value_heads])?;
        // the width spelled out: a projection already of this shape (every call but those of
        // `forward_checking`) is used as it is, with no reshape added to the graph
        let channels = 2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim;
        let qkv = qkv.reshape(&[batch, length, channels])?;
        let (q, k, v, stay, step, conv_input) = self.convolve(&qkv, &a, &b, cache)?;
        for built in [&q, &k, &v, &stay, &step] {
            mark("delta: convolution, norms", built)?;
        }

        // the recurrence over the positions of this call, from the memory the last call left
        let mut kept = Vec::with_capacity(kept_at.len());
        let kept_type = cache.conv.as_ref().and_then(Array::dtype).unwrap_or(Dtype::Float32);
        let keep = self.kernel - 1;
        let (read, memory) = match kept_at {
            [] => self.recurrence.run(&q, &k, &v, &stay, &step, cache.memory.as_ref(), None)?,
            _ if apart => {
                let conv_input =
                    conv_input.as_ref().ok_or_else(|| Error::new("a call of one position keeps no state inside it"))?;
                for end in kept_at.iter().map(|&end| end as i32) {
                    // the positions before `end` again, from the memory the call began with: the
                    // same operations on the same values as the first `end` positions of the run
                    // over all of them
                    let part = |a: &Array| a.slice_axis(1, 0, end, 1);
                    let (q, k, v, stay, step) = (part(&q)?, part(&k)?, part(&v)?, part(&stay)?, part(&step)?);
                    let (_, after) = self.recurrence.run(&q, &k, &v, &stay, &step, cache.memory.as_ref(), None)?;
                    let conv = conv_input.slice_axis(1, end, end + keep, 1)?.contiguous()?.astype(kept_type)?;
                    let mut rows = Vec::with_capacity(batch as usize);
                    for row in 0..batch {
                        rows.push(match batch {
                            1 => DeltaState { conv: Some(conv.clone()), memory: Some(after.clone()) },
                            _ => {
                                let index = Array::from_i32(&[row], &[1])?;
                                DeltaState { conv: Some(conv.take(&index, 0)?), memory: Some(after.take(&index, 0)?) }
                            }
                        });
                    }
                    kept.push(rows);
                }
                self.recurrence.run(&q, &k, &v, &stay, &step, cache.memory.as_ref(), None)?
            }
            _ => {
                let (mut reads, mut memory, mut from) = (Vec::new(), cache.memory.clone(), 0);
                for end in kept_at.iter().map(|&end| end as i32).chain(std::iter::once(length)) {
                    let part = |a: &Array| a.slice_axis(1, from, end, 1);
                    let (q, k, v, stay, step) = (part(&q)?, part(&k)?, part(&v)?, part(&stay)?, part(&step)?);
                    let (read, mut after) = self.recurrence.run(&q, &k, &v, &stay, &step, memory.as_ref(), None)?;
                    if end < length {
                        // the convolution's inputs before `end`: rows `end` to `end + keep` of its input
                        let conv_input = conv_input
                            .as_ref()
                            .ok_or_else(|| Error::new("a call of one position keeps no state inside it"))?;
                        let conv = conv_input.slice_axis(1, end, end + keep, 1)?.astype(kept_type)?;
                        // each row's state in buffers of its own, and the next part reads the rows
                        // of the memory joined again: so they are copied as this part ends, not
                        // at the end of the step with the part's memory of every row held until
                        // then, and a row kept does not hold the others
                        let mut rows = Vec::with_capacity(batch as usize);
                        for row in 0..batch {
                            let index = Array::from_i32(&[row], &[1])?;
                            let state =
                                DeltaState { conv: Some(conv.take(&index, 0)?), memory: Some(after.take(&index, 0)?) };
                            rows.push(state);
                        }
                        if batch > 1 {
                            let memories: Vec<&Array> = rows.iter().filter_map(|row| row.memory.as_ref()).collect();
                            after = concatenate(&memories, 0)?;
                        } else if let Some(memory) = &rows[0].memory {
                            after = memory.clone();
                        }
                        kept.push(rows);
                    }
                    reads.push(read);
                    memory = Some(after);
                    from = end;
                }
                let memory = memory.ok_or_else(|| Error::new("no memory"))?;
                (concatenate(&reads.iter().collect::<Vec<_>>(), 1)?, memory)
            }
        };
        mark("delta: recurrence", &read)?;
        cache.memory = Some(memory);
        Ok((self.gate(&read, &z)?, kept))
    }

    /// The short convolution over `qkv`, `[batch, length, channels]`, after the inputs kept in
    /// `cache` (whose kept inputs it updates), split into queries, keys and values and normalized;
    /// with the decay and the step size from `a` and `b`, `[batch, length, value_heads]`. Also the
    /// convolution's whole input (the kept inputs, then `qkv`) where it is more than one position.
    #[allow(clippy::type_complexity)]
    fn convolve(
        &self,
        qkv: &Array,
        a: &Array,
        b: &Array,
        cache: &mut DeltaState,
    ) -> Result<(Array, Array, Array, Array, Array, Option<Array>)> {
        let (batch, length) = (qkv.shape()[0], qkv.shape()[1]);
        let dtype = qkv.dtype().ok_or_else(|| Error::new("the hidden states have no usable element type"))?;
        let keys_width = self.key_heads * self.key_dim;
        let channels = 2 * keys_width + self.value_heads * self.value_dim;

        // The convolution looks back over `kernel - 1` earlier positions: those of the previous
        // call, or zeros at the start of the text. One new position after earlier ones is one
        // kernel, which computes the same as the operations below.
        let keep = self.kernel - 1;
        // The state is kept in the type it was found in; `conv_input` is what the states kept
        // inside the call are cut from (a call of one position keeps none).
        let kept_type = cache.conv.as_ref().and_then(Array::dtype).unwrap_or(dtype);
        let split = |mixed: Array| -> Result<[Array; 3]> {
            mixed
                .split_at(&[keys_width, 2 * keys_width], -1)?
                .try_into()
                .map_err(|_| Error::new("the convolution's output did not split in three"))
        };
        let (parts, last, conv_input) = match &cache.conv {
            Some(earlier) if length == 1 => {
                let (mixed, last) = conv_step(earlier, qkv, &self.conv)?;
                (split(mixed)?, last, None)
            }
            earlier => {
                let conv_input = match earlier {
                    Some(earlier) => concatenate(&[&earlier.astype(dtype)?, qkv], 1)?,
                    None => concatenate(&[&Array::zeros(&[batch, keep, channels], dtype)?, qkv], 1)?,
                };
                if self.span_conv {
                    // one kernel over the kept inputs and the new ones where they are: the
                    // concatenation above is built only if a state inside the call is cut from
                    // it, or if the call is shorter than what is kept (a step with one or two
                    // proposed tokens), whose last inputs are partly those kept before
                    let zeros;
                    let before = match earlier {
                        Some(earlier) => earlier,
                        None => {
                            zeros = Array::zeros(&[batch, keep, channels], dtype)?;
                            &zeros
                        }
                    };
                    let parts = conv_span_parts(before, qkv, &self.conv, keys_width)?;
                    let last = match length >= keep {
                        true => qkv.slice_axis(1, length - keep, length, 1)?,
                        false => conv_input.slice_axis(1, length, keep + length, 1)?,
                    };
                    let last = last.contiguous()?.astype(kept_type)?;
                    (parts, last, Some(conv_input))
                } else {
                    // a copy, so the cache does not keep the whole prompt's projection alive
                    let last = conv_input.slice_axis(1, -keep, keep + length, 1)?.contiguous()?.astype(kept_type)?;
                    let mixed = fused(&self.fused.silu, &[&conv1d(&conv_input, &self.conv, 1, 0, 1, channels)?])?;
                    (split(mixed)?, last, Some(conv_input))
                }
            }
        };
        cache.conv = Some(last);

        let [q, k, v] = parts;
        let q = q.reshape(&[batch, length, self.key_heads, self.key_dim])?;
        let k = k.reshape(&[batch, length, self.key_heads, self.key_dim])?;
        let v = v.reshape(&[batch, length, self.value_heads, self.value_dim])?;

        let q = rms_norm(&q, Some(&self.q_scale), self.norm_eps)?;
        let k = rms_norm(&k, Some(&self.k_scale), self.norm_eps)?;

        // how much of the memory stays, in (0, 1): exp(-exp(A_log) * softplus(a + dt_bias))
        let stay = fused(&self.fused.stay, &[a, &self.dt_bias, &self.zero, &self.fade])?;
        // the step size of the correction
        let step = b.sigmoid()?;
        Ok((q, k, v, stay, step, conv_input))
    }

    /// The recurrence's output `read` normalized per head and gated by `z` in float32.
    fn gate(&self, read: &Array, z: &Array) -> Result<Array> {
        let normed = rms_norm(read, Some(&self.norm), self.eps)?;
        match self.sigmoid_gate {
            true => fused(&self.fused.precise_sigmoid, &[z, &normed]),
            false => fused(&self.fused.precise_swiglu, &[z, &normed]),
        }
    }
}

/// The input projections of a gated delta layer ([`GatedDelta::project`]).
struct Projected {
    qkv: Array,
    z: Array,
    a: Array,
    b: Array,
}

impl GatedDelta {
    /// The shapes of what the layer keeps per sequence, for a paged cache: the convolution's last
    /// inputs and the memory, both kept in float32.
    pub(crate) fn state_shapes(&self) -> Vec<Vec<i32>> {
        let channels = 2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim;
        vec![vec![self.kernel - 1, channels], vec![self.value_heads, self.value_dim, self.key_dim]]
    }

    /// [`GatedDelta::forward`] for the flat tokens of a batch, `x` `[tokens, hidden]`, with the
    /// state of every sequence in the batch's cache. The decoding sequences (the leading spans of
    /// one token) run as one batch of length one; the other spans as batches of the spans of one
    /// length that follow each other and keep the state at the same places, in parts that end where
    /// the batcher keeps the state ([`Span::keep`](mlx_rt::serve::Span::keep)).
    pub fn forward_batch(&self, x: &Array, batch: &Batch, cache: &mut CacheView<'_>, layer: usize) -> Result<Array> {
        self.forward_batch_adapted(x, batch, cache, layer, None)
    }

    /// [`GatedDelta::forward_batch`] with the adapters of the batch's sequences.
    pub fn forward_batch_adapted(
        &self,
        x: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        layer: usize,
        adapters: Option<&BatchAdapters<'_>>,
    ) -> Result<Array> {
        if batch.spans().iter().any(|span| span.every) {
            return self.forward_checking(x, batch, cache, layer, adapters);
        }
        self.forward_spans(x, batch, cache, layer, adapters)
    }

    /// [`GatedDelta::forward_batch_adapted`] with every span read as a piece of a prompt is: the
    /// state is kept where the batcher asks for it and nothing is put aside for a settling. What
    /// a model that does not settle its state calls.
    pub(crate) fn forward_spans(
        &self,
        x: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        layer: usize,
        adapters: Option<&BatchAdapters<'_>>,
    ) -> Result<Array> {
        let hidden = x.shape()[1];
        // the adapters of the sequences of a run: one row per sequence
        let rows_of = |spans: std::ops::Range<i32>| match adapters {
            Some(adapters) => adapters.of_spans(spans.start as usize..spans.end as usize),
            None => Ok(AdapterRows::none()),
        };
        let [conv, memory]: [Array; 2] =
            cache.state(layer)?.try_into().map_err(|_| Error::new("a gated delta layer keeps two arrays"))?;
        let spans = batch.spans();
        let decoding = spans.iter().take_while(|span| span.len == 1).count() as i32;
        let mut outputs = Vec::new();
        let (mut convs, mut memories) = (Vec::new(), Vec::new());
        // per place the state is kept, per row: the arrays of the state there
        type Kept = Vec<Vec<Vec<Array>>>;
        let mut run =
            |x: &Array, rows: std::ops::Range<i32>, length: i32, keep: &[usize], apart: bool| -> Result<Kept> {
                let count = rows.end - rows.start;
                // the convolution's inputs as kept, in float32, which holds the values of the stream's type
                let adapters_of_rows = rows_of(rows.clone())?;
                let mut state =
                    DeltaState { conv: Some(conv.range(0, rows.clone())?), memory: Some(memory.range(0, rows)?) };
                let x = x.reshape(&[count, length, hidden])?;
                let (out, kept) = self.forward_keeping_apart(&x, &mut state, keep, &adapters_of_rows, apart)?;
                outputs.push(out.reshape(&[count * length, hidden])?);
                // every state comes back with its convolution's inputs in the type they were given in
                let parts = |state: DeltaState| -> Result<Vec<Array>> {
                    let conv = state.conv.ok_or_else(|| Error::new("no convolution state"))?;
                    Ok(vec![conv, state.memory.ok_or_else(|| Error::new("no memory"))?])
                };
                let [conv, memory]: [Array; 2] = parts(state)?.try_into().map_err(|_| Error::new("no state"))?;
                convs.push(conv);
                memories.push(memory);
                kept.into_iter().map(|rows| rows.into_iter().map(parts).collect()).collect()
            };
        if decoding > 0 {
            run(&x.range(0, ..decoding)?, 0..decoding, 1, &[], false)?;
        }
        // the other spans, those of one length and the same places to keep the state next to each
        // other as one batch: prompts read together get equal pieces of a step
        let mut i = decoding as usize;
        while i < spans.len() {
            // a span with proposed tokens is read on from one of its kept states at most
            let (length, keep, every) = (spans[i].len, &spans[i].keep, spans[i].every);
            let alike = |span: &&mlx_rt::serve::Span| span.len == length && span.keep == *keep && span.every == every;
            let count = spans[i..].iter().take_while(alike).count();
            let start = spans[i].start as i32;
            let (rows, length) = (i as i32..(i + count) as i32, length as i32);
            let apart = every && self.kept_apart;
            let kept = run(&x.range(0, start..start + count as i32 * length)?, rows, length, keep, apart)?;
            for (&after, states) in keep.iter().zip(kept) {
                for (row, state) in states.into_iter().enumerate() {
                    cache.keep_state(layer, i + row, after, state)?;
                }
            }
            i += count;
        }
        let join = |arrays: &[Array]| -> Result<Array> {
            match arrays.len() {
                1 => Ok(arrays[0].clone()),
                _ => concatenate(&arrays.iter().collect::<Vec<_>>(), 0),
            }
        };
        cache.set_state(layer, vec![join(&convs)?, join(&memories)?])?;
        join(&outputs)
    }
}

/// Where the gated delta layers of a step put aside what they share
/// ([`CacheView::put_aside`]): the gather that pads the spans with proposed tokens.
const PADDING: usize = usize::MAX;

/// A step with proposed tokens (speculative decoding): spans of a decoding sequence's last token
/// and the tokens proposed after it, which sample at every token ([`Span::every`](mlx_rt::serve::Span::every)).
///
/// The four input projections and the output projection run once over all the step's tokens,
/// so the weights are read once whatever the spans' lengths. The spans with proposed tokens run
/// their convolution and recurrence as one batch, each padded at its end to the longest of them:
/// what comes after a span's last token changes nothing before it, and its state after the
/// padding is not kept. Which state is kept is known once the step's tokens are picked:
/// [`GatedDelta::settle`] runs the recurrence of those spans again from the state they started
/// from, with every position after the last accepted one left out (a decay of one and a step
/// size of zero leave the memory as it was, bit for bit), and takes the convolution's inputs
/// there. The other spans run as [`GatedDelta::forward_batch`] runs them.
impl GatedDelta {
    fn forward_checking(
        &self,
        x: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        layer: usize,
        adapters: Option<&BatchAdapters<'_>>,
    ) -> Result<Array> {
        let [conv, memory]: [Array; 2] =
            cache.state(layer)?.try_into().map_err(|_| Error::new("a gated delta layer keeps two arrays"))?;
        let spans = batch.spans();
        let tokens = x.shape()[0];
        // the projections see the flat tokens: the adapter of every token, those of a span with
        // proposed tokens included ([`Batch::token_adapters`])
        let none = AdapterRows::none();
        let token_rows = adapters.map_or(&none, |adapters| &adapters.tokens);
        let projected = self.project(x, token_rows)?;
        let rows = |p: &Projected, from: i32, to: i32| -> Result<Projected> {
            Ok(Projected {
                qkv: p.qkv.range(0, from..to)?,
                z: p.z.range(0, from..to)?,
                a: p.a.range(0, from..to)?,
                b: p.b.range(0, from..to)?,
            })
        };
        let (mut gated, mut convs, mut memories) = (Vec::new(), Vec::new(), Vec::new());
        let mut aside = None;
        // which entry of `convs` and `memories` is that of the spans with proposed tokens
        let mut checked_at = None;
        // spans of one length side by side: their output before the output projection, their
        // state, and the states kept inside them
        let run = |from: i32, count: i32, length: i32, slots: std::ops::Range<i32>, keep: &[usize]| {
            let mut state =
                DeltaState { conv: Some(conv.range(0, slots.clone())?), memory: Some(memory.range(0, slots)?) };
            let part = rows(&projected, from, from + count * length)?;
            let (out, kept) = self.mix(&part, count, length, &mut state, keep, false)?;
            let conv = state.conv.ok_or_else(|| Error::new("no convolution state"))?;
            let memory = state.memory.ok_or_else(|| Error::new("no memory"))?;
            Ok::<_, Error>((out.reshape(&[count * length, -1])?, conv, memory, kept))
        };
        // the decoding sequences of one token
        let decoding = spans.iter().take_while(|span| span.len == 1).count();
        if decoding > 0 {
            let (out, conv, memory, _) = run(0, decoding as i32, 1, 0..decoding as i32, &[])?;
            gated.push(out);
            convs.push(conv);
            memories.push(memory);
        }
        // those with proposed tokens, padded to the longest; after the others of one token, as
        // the batcher lays them out
        let checking = spans[decoding..].iter().take_while(|span| span.every).count();
        if spans[decoding + checking..].iter().any(|span| span.every) {
            return Err(Error::new("spans that sample at every token come after the decoding sequences of one token"));
        }
        if checking > 0 {
            let (from, to) = (decoding, decoding + checking);
            let longest = spans[from..to].iter().map(|span| span.len).max().unwrap_or(1) as i32;
            let count = checking as i32;
            let first = spans[from].start as i32;
            let last = (spans[to - 1].start + spans[to - 1].len) as i32;
            // where each padded position reads from, and where each real one is among them; made
            // by the first gated delta layer of the step and put aside for the others
            let same = spans[from..to].iter().all(|span| span.len as i32 == longest);
            let gather = match (same, cache.aside(PADDING).map(<[Array]>::to_vec)) {
                (true, _) => None,
                (false, Some(made)) => Some(made),
                (false, None) => {
                    let (mut padded, mut real) = (Vec::new(), Vec::new());
                    for (j, span) in spans[from..to].iter().enumerate() {
                        for t in 0..longest as usize {
                            padded.push(if t < span.len { (span.start + t) as i32 } else { tokens });
                            if t < span.len {
                                real.push(j as i32 * longest + t as i32);
                            }
                        }
                    }
                    let made = vec![
                        Array::from_i32(&padded, &[padded.len() as i32])?,
                        Array::from_i32(&real, &[real.len() as i32])?,
                    ];
                    cache.put_aside(PADDING, made.clone());
                    Some(made)
                }
            };
            let pad = |a: &Array, shape: &[i32]| -> Result<Array> {
                match &gather {
                    None => a.range(0, first..last)?.reshape(shape),
                    Some(gather) => {
                        let zeros = Array::zeros(&[1, a.shape()[1]], a.dtype().unwrap_or(Dtype::Bfloat16))?;
                        concatenate(&[a, &zeros], 0)?.take(&gather[0], 0)?.reshape(shape)
                    }
                }
            };
            let qkv = pad(&projected.qkv, &[count, longest, -1])?;
            let a = pad(&projected.a, &[count, longest, self.value_heads])?;
            let b = pad(&projected.b, &[count, longest, self.value_heads])?;
            let slots = from as i32..to as i32;
            // the memory these spans start from, which the settling reads again at the step's end:
            // in a buffer of its own where other spans are in the step, as a view of the step's
            // memory would hold every row of it until then
            let memory_in = match to - from == spans.len() {
                true => memory.clone(),
                false => memory.take(&Array::arange(from as f64, to as f64, 1.0, Dtype::Int32)?, 0)?,
            };
            let mut state = DeltaState { conv: Some(conv.range(0, slots)?), memory: Some(memory_in.clone()) };
            let (q, k, v, decay, step, conv_input) = self.convolve(&qkv, &a, &b, &mut state)?;
            let conv_input = conv_input.ok_or_else(|| Error::new("no convolution input"))?;
            let (read, _) = self.recurrence.run(&q, &k, &v, &decay, &step, Some(&memory_in), None)?;
            // the real positions' outputs, in the order of the step's tokens
            let read = read.reshape(&[count * longest, self.value_heads, self.value_dim])?;
            let read = match &gather {
                None => read,
                Some(gather) => read.take(&gather[1], 0)?,
            };
            let z = projected.z.range(0, first..last)?.reshape(&[last - first, self.value_heads, self.value_dim])?;
            gated.push(self.gate(&read, &z)?.reshape(&[last - first, -1])?);
            // until the step's tokens say which positions stay ([`GatedDelta::settle`]): the
            // memory the spans started from, the convolution's inputs after the padding
            let conv_after = state.conv.ok_or_else(|| Error::new("no convolution state"))?;
            checked_at = Some(convs.len());
            convs.push(conv_after.clone());
            memories.push(memory_in.clone());
            aside = Some(vec![q, k, v, decay, step, memory_in, conv_input, conv_after]);
        }
        // the other spans: pieces of prompts, as `forward_batch` reads them
        let mut i = decoding + checking;
        while i < spans.len() {
            let (length, keep) = (spans[i].len, &spans[i].keep);
            let count = spans[i..].iter().take_while(|span| span.len == length && span.keep == *keep).count();
            let slots = i as i32..(i + count) as i32;
            let (out, conv, memory, kept) = run(spans[i].start as i32, count as i32, length as i32, slots, keep)?;
            gated.push(out);
            convs.push(conv);
            memories.push(memory);
            for (&after, states) in keep.iter().zip(kept) {
                for (row, state) in states.into_iter().enumerate() {
                    let parts = [state.conv, state.memory];
                    let state = parts
                        .into_iter()
                        .map(|part| part.ok_or_else(|| Error::new("no state")))
                        .collect::<Result<Vec<_>>>()?;
                    cache.keep_state(layer, i + row, after, state)?;
                }
            }
            i += count;
        }
        let join = |arrays: &[Array]| -> Result<Array> {
            match arrays.len() {
                1 => Ok(arrays[0].clone()),
                _ => concatenate(&arrays.iter().collect::<Vec<_>>(), 0),
            }
        };
        if let (Some(mut aside), Some(at)) = (aside, checked_at) {
            // the state of the other spans as this step leaves it, part by part, which the
            // settling joins to that of the spans with proposed tokens; not the state of all the
            // spans joined here, a copy of every row's memory that would be held to the step's end
            for (i, (conv, memory)) in convs.iter().zip(&memories).enumerate() {
                if i != at {
                    aside.extend([conv.clone(), memory.clone()]);
                }
            }
            cache.put_aside(layer, aside);
        }
        // the state until the settling replaces it, as it does after every such step: then
        // nothing reads these joins, and they are never evaluated
        cache.set_state(layer, vec![join(&convs)?, join(&memories)?])?;
        self.out_proj.forward(&join(&gated)?, token_rows)
    }

    /// The state of the spans with proposed tokens after their first tokens that stay
    /// ([`Settling`]), from what [`GatedDelta::forward_checking`] put aside, joined to the state
    /// of the other spans in one copy.
    fn settle(&self, cache: &mut CacheView<'_>, layer: usize, settling: &Settling) -> Result<()> {
        let Some(aside) = cache.aside(layer) else { return Ok(()) };
        if aside.len() < 8 || aside.len() % 2 != 0 {
            return Err(Error::new("not what a gated delta layer put aside"));
        }
        let (checked, others) = aside.split_at(8);
        let [q, k, v, decay, step, memory_in, conv_input, conv]: [Array; 8] =
            checked.to_vec().try_into().map_err(|_| Error::new("not what a gated delta layer put aside"))?;
        // the other spans' parts, in the order of the spans: the decoding sequences of one token,
        // which run as one part, before those with proposed tokens; the rest after them
        let others: Vec<&[Array]> = others.chunks(2).collect();
        let Settling { from, staying, at, one, zero } = settling;
        let (before, after) = others.split_at(usize::from(*from > 0).min(others.len()));
        let typed = |a: &Array, like: &Array| match (a.dtype(), like.dtype()) {
            (x, y) if x == y => Ok(a.clone()),
            (_, Some(dtype)) => a.astype(dtype),
            (_, None) => Ok(a.clone()),
        };
        let decay = mlx_rt::where_(staying, &decay, &typed(one, &decay)?)?;
        let step = mlx_rt::where_(staying, &step, &typed(zero, &step)?)?;
        let (_, settled) = self.recurrence.run(&q, &k, &v, &decay, &step, Some(&memory_in), None)?;
        // the convolution's inputs before the first position that does not stay
        let settled_conv = typed(&conv_input.take_along_axis(at, 1)?, &conv)?;
        let joined = |entry: usize, rows: &Array| -> Result<Array> {
            let mut parts: Vec<&Array> = before.iter().map(|part| &part[entry]).collect();
            parts.push(rows);
            parts.extend(after.iter().map(|part| &part[entry]));
            match parts.len() {
                1 => Ok(rows.clone()),
                _ => concatenate(&parts, 0),
            }
        };
        cache.set_state(layer, vec![joined(0, &settled_conv)?, joined(1, &settled)?])
    }
}

/// What every gated delta layer's [`GatedDelta::settle`] needs of a step, made once: where the
/// spans with proposed tokens start (`from`, after those of one token), which of their positions
/// stay (`[spans, longest, 1]`, bool), the rows of the convolution's input that are its state
/// after the last that stays (`[spans, kernel - 1, 1]`), and the decay and step size of a
/// position left out.
struct Settling {
    from: usize,
    staying: Array,
    at: Array,
    one: Array,
    zero: Array,
}

impl Settling {
    /// For `stay`, how many tokens of each span of `batch` stay (int32 `[spans]`); none without
    /// spans with proposed tokens.
    fn new(batch: &Batch, stay: &Array, keep: i32) -> Result<Option<Settling>> {
        let spans = batch.spans();
        let from = spans.iter().take_while(|span| span.len == 1).count();
        let to = from + spans[from..].iter().take_while(|span| span.every).count();
        if to == from {
            return Ok(None);
        }
        let count = (to - from) as i32;
        let longest = spans[from..to].iter().map(|span| span.len).max().unwrap_or(1) as i32;
        let stay = stay.range(0, from as i32..to as i32)?.reshape(&[count, 1])?;
        let positions = Array::arange(0.0, longest as f64, 1.0, Dtype::Int32)?.reshape(&[1, longest])?;
        let staying = positions.lt(&stay)?.reshape(&[count, longest, 1])?;
        let taps = Array::arange(0.0, keep as f64, 1.0, Dtype::Int32)?.reshape(&[1, keep])?;
        let at = taps.add(&stay)?.reshape(&[count, keep, 1])?;
        let (one, zero) = (Array::scalar(1.0f32)?, Array::scalar(0.0f32)?);
        Ok(Some(Settling { from, staying, at, one, zero }))
    }
}

/// The checkpoint's arrays under their names there, then what was computed from them at load
/// time: `fade` in place of `A_log`, and the constants.
impl Parameters for GatedDelta {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.in_proj_qkv.parameters_under("in_proj_qkv", visit);
        self.in_proj_z.parameters_under("in_proj_z", visit);
        self.in_proj_a.parameters_under("in_proj_a", visit);
        self.in_proj_b.parameters_under("in_proj_b", visit);
        self.out_proj.parameters_under("out_proj", visit);
        self.conv.parameters_under("conv1d.weight", visit);
        self.dt_bias.parameters_under("dt_bias", visit);
        self.norm.parameters_under("norm.weight", visit);
        self.fade.parameters_under("fade", visit);
        self.zero.parameters_under("zero", visit);
        self.q_scale.parameters_under("q_scale", visit);
        self.k_scale.parameters_under("k_scale", visit);
    }
}

/// The gated MLP: `down(silu(gate(x)) * up(x))`.
struct Mlp {
    gate_proj: AdaptedLinear,
    up_proj: AdaptedLinear,
    down_proj: AdaptedLinear,
    fused: Fused,
}

impl Mlp {
    fn load(params: &Params, fused: &Fused, adapters: &AdapterSet) -> Result<Mlp> {
        Ok(Mlp {
            gate_proj: adapted(params, "gate_proj", adapters)?,
            up_proj: adapted(params, "up_proj", adapters)?,
            down_proj: adapted(params, "down_proj", adapters)?,
            fused: fused.clone(),
        })
    }

    /// `rows` has the adapter of each row of `x`: of each token, for flat tokens.
    fn forward(&self, x: &Array, rows: &AdapterRows) -> Result<Array> {
        let gated = fused(&self.fused.swiglu, &[&self.gate_proj.forward(x, rows)?, &self.up_proj.forward(x, rows)?])?;
        self.down_proj.forward(&gated, rows)
    }
}

impl Parameters for Mlp {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.gate_proj.parameters_under("gate_proj", visit);
        self.up_proj.parameters_under("up_proj", visit);
        self.down_proj.parameters_under("down_proj", visit);
    }
}

/// How a layer mixes positions.
pub enum Mixer {
    Delta(GatedDelta),
    Attention(Attention),
}

/// One layer: the mixer and the MLP, each on a normalized copy of the stream and added back.
pub struct Layer {
    pub mixer: Mixer,
    input_norm: Array,
    post_norm: Array,
    mlp: Mlp,
    eps: f32,
}

impl Layer {
    /// `params` is the layer's subtree of the checkpoint, `index` its place in the stack.
    fn load(params: &Params, index: i32, config: &Config, fused: &Fused, adapters: &AdapterSet) -> Result<Layer> {
        let mixer = match config.is_delta(index) {
            true => Mixer::Delta(GatedDelta::load(&params.sub("linear_attn"), config, fused, adapters)?),
            false => Mixer::Attention(Attention::load(&params.sub("self_attn"), config, fused, adapters)?),
        };
        Ok(Layer {
            mixer,
            input_norm: params.take("input_layernorm.weight")?,
            post_norm: params.take("post_attention_layernorm.weight")?,
            mlp: Mlp::load(&params.sub("mlp"), fused, adapters)?,
            eps: config.norm_eps,
        })
    }

    pub fn forward(&self, x: &Array, cache: &mut LayerCache) -> Result<Array> {
        let normed = self.mixer_input(x)?;
        let mixed = match (&self.mixer, cache) {
            (Mixer::Delta(delta), LayerCache::Delta(state)) => delta.forward(&normed, state)?,
            (Mixer::Attention(attention), LayerCache::Attention(kv)) => attention.forward(&normed, kv)?,
            _ => return Err(Error::new("the cache was made for a model with other layers")),
        };
        self.after_mixer(x, &mixed)
    }

    /// The stream `x` normalized: what the layer's mixer reads.
    pub fn mixer_input(&self, x: &Array) -> Result<Array> {
        rms_norm(x, Some(&self.input_norm), self.eps)
    }

    /// The stream after the layer: the mixer's output `mixed` added to `x`, then the MLP's.
    pub fn after_mixer(&self, x: &Array, mixed: &Array) -> Result<Array> {
        let h = x.add(mixed)?;
        h.add(&self.mlp.forward(&rms_norm(&h, Some(&self.post_norm), self.eps)?, &AdapterRows::none())?)
    }

    /// [`Layer::forward`] for the flat tokens of a batch, `x` `[tokens, hidden]` at `positions`,
    /// with the batch's paged cache; `index` is the layer's place in the stack.
    pub fn forward_batch(
        &self,
        x: &Array,
        positions: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        index: usize,
    ) -> Result<Array> {
        self.forward_batch_adapted(x, positions, batch, cache, index, None)
    }

    /// [`Layer::forward_batch`] with the adapters of the batch's sequences.
    pub fn forward_batch_adapted(
        &self,
        x: &Array,
        positions: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        index: usize,
        adapters: Option<&BatchAdapters<'_>>,
    ) -> Result<Array> {
        let none = AdapterRows::none();
        let tokens = adapters.map_or(&none, |adapters| &adapters.tokens);
        let normed = rms_norm(x, Some(&self.input_norm), self.eps)?;
        let mixed = match &self.mixer {
            Mixer::Attention(attention) => attention.forward_batch_adapted(&normed, positions, cache, index, tokens)?,
            Mixer::Delta(delta) => delta.forward_batch_adapted(&normed, batch, cache, index, adapters)?,
        };
        let mid = x.add(&mixed)?;
        mid.add(&self.mlp.forward(&rms_norm(&mid, Some(&self.post_norm), self.eps)?, tokens)?)
    }
}

impl Parameters for Layer {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        match &self.mixer {
            Mixer::Delta(delta) => delta.parameters_under("linear_attn", visit),
            Mixer::Attention(attention) => attention.parameters_under("self_attn", visit),
        }
        self.input_norm.parameters_under("input_layernorm.weight", visit);
        self.post_norm.parameters_under("post_attention_layernorm.weight", visit);
        self.mlp.parameters_under("mlp", visit);
    }
}

/// What [`Model::hidden_with_boundaries`] calls after each layer: the layer's index, then the
/// arrays the pass has built up to there (the layer's cache state and the stream).
pub type Boundary<'a> = &'a mut dyn FnMut(usize, &[&Array]) -> Result<()>;

pub struct Model {
    pub config: Config,
    embedding: Embedding,
    pub layers: Vec<Layer>,
    norm: Array,
    /// `None` when the head is the embedding table ([`Config::tied_embeddings`])
    head: Option<Linear>,
    /// The adapters loaded beside the weights: every linear layer of the model's layers is one
    /// of its layers, under its path in the checkpoint
    pub adapters: AdapterSet,
}

impl Parameters for Model {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.embedding.parameters_under("language_model.model.embed_tokens", visit);
        self.layers.parameters_under("language_model.model.layers", visit);
        self.norm.parameters_under("language_model.model.norm.weight", visit);
        if let Some(head) = &self.head {
            head.parameters_under("language_model.lm_head", visit);
        }
    }
}

impl Model {
    /// Builds the model from a checkpoint, taking the text model's arrays out of `params`. What
    /// is left there afterwards the model does not know: [`Params::finish`] reports it. The
    /// arrays are read from disk when first used, or all at once by `model.eval()`.
    ///
    /// With [`Config::tied_embeddings`] the head is the embedding table, in the one copy the
    /// embedding has: a quantized table's weight, scales and biases serve both. An `lm_head` in
    /// such a checkpoint is left unread, as mlx-lm leaves it.
    pub fn new(config: &Config, params: &Params) -> Result<Model> {
        Model::with_adapters(config, params, AdapterSet::new())
    }

    /// [`Model::new`] with the set its adapters are loaded into ([`Model::adapters`]). The
    /// linear layers of the attention, gated delta and MLP parts can be adapted: what mlx-lm's
    /// `linear_to_lora_layers` converts by default. A batch's spans name their adapters
    /// ([`Batch::set_adapter`]); the passes over one sequence with a cache of its own
    /// ([`Model::hidden`]) run the model without adapters.
    pub fn with_adapters(config: &Config, params: &Params, adapters: AdapterSet) -> Result<Model> {
        let fused = Fused::new()?;
        let text = params.sub("language_model");
        let body = text.sub("model");
        let layers = body.sub("layers");
        Ok(Model {
            config: config.clone(),
            embedding: Embedding::load(&body.sub("embed_tokens"))?,
            layers: (0..config.layers)
                .map(|index| Layer::load(&layers.sub(index), index, config, &fused, &adapters))
                .collect::<Result<_>>()?,
            norm: body.take("norm.weight")?,
            head: match config.tied_embeddings {
                true => {
                    text.ignore("lm_head");
                    None
                }
                false => Some(Linear::load(&text.sub("lm_head"))?),
            },
            adapters,
        })
    }

    /// The model of a directory with `config.json` and the `.safetensors` files, with its weights
    /// read into memory. An array of the checkpoint that the text model has no use for is an
    /// error, except for the vision tower, which is left unread. The checkpoint is read as
    /// [`crate::Checkpoint::open`] and the loader of the registry read it: a ternary pack of
    /// Prism ML (`prism_hadamard_qwen35`) with its rotations, and the ternary matrices of a
    /// checkpoint that declares no quantization packed.
    pub fn from_dir(dir: &Path) -> Result<Model> {
        let crate::Checkpoint { config: text, params, .. } = crate::Checkpoint::open(dir)?;
        let params = super::load::declare_rotations(&text, params)?;
        params.ignore("vision_tower");
        let model = Model::new(&Config::from_json(&text)?, &params)?;
        params.finish()?;
        // from disk now rather than in the middle of the first forward pass
        model.eval()?;
        Ok(model)
    }

    /// The rows of the embedding table for `ids`, shaped `[1, length]`: `[1, length, hidden]`.
    pub fn embed(&self, ids: &Array) -> Result<Array> {
        let shape = ids.shape();
        if shape.len() != 2 || shape[0] != 1 || shape[1] == 0 {
            return Err(Error::new(format!("token ids of shape {shape:?}; the model takes [1, length]")));
        }
        self.embedding.rows(ids)
    }

    /// Runs the tokens `ids`, shaped `[1, length]`, which follow what `cache` has already seen,
    /// through the layers. Returns the normalized hidden state of every one of them,
    /// `[1, length, hidden]`. With `trace`, the stream is also recorded as it goes: after the
    /// embedding, after every layer, and normalized.
    ///
    /// The ids are an array rather than numbers so that a step can start from the token the step
    /// before picked while that one is still being computed.
    pub fn hidden(&self, ids: &Array, cache: &mut Cache, trace: Option<&mut Vec<Array>>) -> Result<Array> {
        self.hidden_with_boundaries(ids, cache, trace, None)
    }

    /// [`Model::hidden`] in a step on a worker that lets more urgent tasks in between two layers:
    /// after every layer but the last, [`Cx::yield_point`] with what the pass has built up to
    /// there. After the last layer comes the evaluation at the end of the step anyway; and in a
    /// chunk of a prompt that is not its last, the stream after the last layer is not needed, so
    /// evaluating it there would only cost.
    ///
    /// If the task is cancelled meanwhile, the error of the yield point comes back, with some
    /// layers of the cache having read the tokens and the others not: the cache is to be thrown
    /// away then.
    pub fn hidden_yielding(&self, ids: &Array, cache: &mut Cache, cx: &mut Cx<'_>) -> Result<Array> {
        let last = self.layers.len().saturating_sub(1);
        let mut boundary = |index: usize, built: &[&Array]| match index < last {
            true => cx.yield_point(built),
            false => Ok(()),
        };
        self.hidden_with_boundaries(ids, cache, None, Some(&mut boundary))
    }

    /// [`Model::hidden`] with a call at every layer boundary: after layer `index` has been built,
    /// `boundary(index, arrays)` gets the stream as that layer leaves it and what the layer wrote
    /// to its part of the cache. Evaluating them there computes the pass so far and leaves the GPU
    /// idle before the next layer is built, which is where a forward pass can let other work in:
    /// [`Model::hidden_yielding`] does, and `sched_bench` measures what evaluating at every
    /// boundary costs.
    pub fn hidden_with_boundaries(
        &self,
        ids: &Array,
        cache: &mut Cache,
        mut trace: Option<&mut Vec<Array>>,
        mut boundary: Option<Boundary<'_>>,
    ) -> Result<Array> {
        if cache.layers.len() != self.layers.len() {
            return Err(Error::new("the cache was made for a model with another number of layers"));
        }
        let mut record = |h: &Array| {
            if let Some(trace) = trace.as_mut() {
                trace.push(h.clone());
            }
        };
        let mut h = self.embed(ids)?;
        record(&h);
        for (index, (layer, state)) in self.layers.iter().zip(&mut cache.layers).enumerate() {
            h = layer.forward(&h, state)?;
            record(&h);
            if let Some(boundary) = boundary.as_mut() {
                let mut built = state.arrays();
                built.push(&h);
                boundary(index, &built)?;
            }
        }
        cache.tokens += ids.shape()[1] as usize;
        let h = rms_norm(&h, Some(&self.norm), self.config.norm_eps)?;
        record(&h);
        Ok(h)
    }

    /// What each layer keeps, for a paged cache ([`mlx_rt::serve`]): attention layers their keys
    /// and values in `dtype`, gated delta layers their state.
    pub fn served_layers(&self, dtype: Dtype) -> Vec<ServedLayer> {
        self.layers
            .iter()
            .map(|layer| match &layer.mixer {
                Mixer::Attention(_) => ServedLayer::Attention {
                    kv_heads: self.config.kv_heads,
                    head_dim: self.config.head_dim,
                    dtype,
                    window: None,
                },
                Mixer::Delta(delta) => ServedLayer::State { shapes: delta.state_shapes(), dtype: Dtype::Float32 },
            })
            .collect()
    }

    /// The logits of the sampling rows of a batch of several sequences, read with a paged cache:
    /// what [`mlx_rt::serve::BatchModel::forward`] asks for. A batch with a prompt in it lets more
    /// urgent tasks in between the layers.
    pub fn forward_batch(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let last = self.layers.len().saturating_sub(1);
        let mut boundary = |index: usize, built: &[&Array]| match index < last {
            true => cx.yield_point(built),
            false => Ok(()),
        };
        let boundary: Option<Boundary<'_>> = match batch.has_prompt() {
            true => Some(&mut boundary),
            false => None,
        };
        self.forward_batch_with_boundaries(batch, cache, boundary)
    }

    /// [`Model::forward_batch`] with a call at every layer boundary, as
    /// [`Model::hidden_with_boundaries`] has: after layer `index` has been built,
    /// `boundary(index, arrays)` gets what the layer wrote to the cache and the stream as the layer
    /// leaves it.
    pub fn forward_batch_with_boundaries(
        &self,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        boundary: Option<Boundary<'_>>,
    ) -> Result<Array> {
        let h = self.hidden_batch(batch, cache, boundary)?;
        let rows = h.take(batch.sample_rows()?, 0)?;
        self.final_logits(&rows)
    }

    /// The batched pass of [`Model::forward_batch_with_boundaries`] up to the last layer: the
    /// stream of every token of the batch as the last layer leaves it, `[tokens, hidden]`, before
    /// the final norm. What scoring every position of a text takes (`score` of the repository's
    /// `examples/qwen35`).
    pub fn hidden_batch(
        &self,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        mut boundary: Option<Boundary<'_>>,
    ) -> Result<Array> {
        let ids = batch.tokens()?;
        let positions = batch.positions()?;
        let mut h = batch.with_embeddings(&self.embedding.rows(ids)?)?;
        let adapters = BatchAdapters::new(&self.adapters, batch)?;
        for (index, layer) in self.layers.iter().enumerate() {
            h = layer.forward_batch_adapted(&h, positions, batch, cache, index, Some(&adapters))?;
            if let Some(boundary) = boundary.as_mut() {
                let mut built = cache.layer_arrays(index);
                built.push(&h);
                boundary(index, &built)?;
            }
        }
        Ok(h)
    }

    /// After [`Model::forward_batch`] of a step with proposed tokens, the state of its gated delta
    /// layers for those spans as it was after their first `stay` tokens
    /// ([`mlx_rt::serve::BatchModel::settle_state`]).
    pub fn settle_batch(&self, batch: &Batch, cache: &mut CacheView<'_>, stay: &Array) -> Result<()> {
        let Some(settling) = Settling::new(batch, stay, self.config.conv_kernel - 1)? else { return Ok(()) };
        for (index, layer) in self.layers.iter().enumerate() {
            if let Mixer::Delta(delta) = &layer.mixer {
                delta.settle(cache, index, &settling)?;
            }
        }
        Ok(())
    }

    /// The scores of the next token for hidden states as the last layer leaves them, of any shape
    /// `[..., hidden]`: normalized, then the head.
    pub fn final_logits(&self, hidden: &Array) -> Result<Array> {
        self.logits(&rms_norm(hidden, Some(&self.norm), self.config.norm_eps)?)
    }

    /// The scores of every token of the vocabulary to come next, for hidden states of any shape
    /// `[..., hidden]`.
    pub fn logits(&self, hidden: &Array) -> Result<Array> {
        match &self.head {
            Some(head) => head.forward(hidden),
            None => self.embedding.as_linear(hidden),
        }
    }

    /// Reads the tokens `ids` into the cache and returns the scores of what follows the last of
    /// them: `[1, vocabulary]`. The head runs on the last position only; a prompt's other positions
    /// predict tokens that are already known.
    pub fn next_logits(&self, ids: &Array, cache: &mut Cache) -> Result<Array> {
        let hidden = self.hidden(ids, cache, None)?;
        self.logits(&hidden.at(1, -1)?)
    }
}

#[cfg(test)]
mod tests {
    use mlx_rt::eval_all;

    use super::*;

    /// Keys of `length` positions whose value says which position they are; the values are their
    /// negatives. Two heads of three features.
    fn positions(first: i32, length: i32) -> (Array, Array) {
        let mut data = Vec::new();
        for head in 0..2 {
            for position in first..first + length {
                data.extend((0..3).map(|feature| (head * 10000 + position * 10 + feature) as f32));
            }
        }
        let keys = Array::from_f32(&data, &[1, 2, length, 3]).unwrap();
        let values = keys.neg().unwrap();
        (keys, values)
    }

    #[test]
    fn the_attention_cache_grows_by_blocks_and_keeps_every_position() {
        let mut cache = KeyValues::default();
        let mut total = 0;
        // A prompt, single steps, a chunk that ends exactly on a block, a step into a new block,
        // and a chunk larger than a block: that one gets whole blocks after the 257 filled
        // positions, as in mlx-lm.
        for (length, room) in [(3, 256), (1, 256), (1, 256), (251, 256), (1, 512), (300, 769), (1, 769)] {
            let (keys, values) = positions(total, length);
            let (all_keys, all_values) = cache.append(&keys, &values).unwrap();
            total += length;
            assert_eq!(cache.positions, total);
            assert_eq!(all_keys.shape(), vec![1, 2, total, 3]);
            assert_eq!(cache.keys.as_ref().unwrap().shape(), vec![1, 2, room, 3]);
            assert_eq!(cache.values.as_ref().unwrap().shape(), vec![1, 2, room, 3]);
            let (expected_keys, expected_values) = positions(0, total);
            assert_eq!(all_keys.to_vec_f32().unwrap(), expected_keys.to_vec_f32().unwrap());
            assert_eq!(all_values.to_vec_f32().unwrap(), expected_values.to_vec_f32().unwrap());
            // evaluated as a step does it, on some rounds only
            if total % 2 == 0 {
                eval_all(&[cache.keys.as_ref().unwrap(), cache.values.as_ref().unwrap()]).unwrap();
            }
        }
    }
}
