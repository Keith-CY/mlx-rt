//! LastKV (10L -> 1L shared global KV cache) operators for Qwen4 (`ZefanCai/LastKV-Qwen4-Preview`)
//! on Apple Silicon MLX (`mlx-rt`).
//!
//! Implements exact numerical equivalents of `Zefan-Cai/LastKV`'s vLLM/Triton operators:
//! - 3-mode zone partitioning (`blend`, `sliding_1c`, `sliding_1c_blend_1c`) with `sink_tokens`
//!   and `DONOR_AFTER_CONSUMER` causality guard (for consumer layers `L3..L23` preceding donor `L27`
//!   vs trailing consumer layers `L31..L39`).
//! - RoPE-equivariant Cross-Head Dual-Subspace Query projection (`xh_dual_q`: `mk_rope_a/b` +
//!   `mk_nope` + bounded SwiGLU `DynQ` rank-128 residual).
//! - Cross-Head Dual-Subspace Value output combine (`xh_combine`: `mv_hi`/`mv_lo` + bounded `DynO`
//!   rank-128 residual + sigmoid output gate).
//! - Exact Online-Softmax 2-way LSE merge (`merge_lse_2way`) and multi-zone consumer attention
//!   (`lastkv_consumer_attend`).
//! - Bounded `O(1)` Sink + Sliding Window consumer KV cache (`BoundedSinkWindowKv`), reducing
//!   global QSA KV cache from 10 layers (`20 KiB/tok` BF16) to 1 donor layer (`2 KiB/tok` BF16,
//!   `-90.0%` / `10.0x` asymptotic compression).

use std::collections::BTreeMap;
use std::path::Path;

use mlx_rt::{concatenate, load_safetensors, where_, Array, Dtype, Error, Result};
use serde_json::Value;

/// How a LastKV consumer layer partitions historical positions between its own local KV
/// and the shared donor layer's global KV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrevChunkMode {
    /// Chunk-aligned `[0..(t-1)C)` donor, `[(t-1)C..tC)` alpha-blended, `[tC..i]` own.
    Blend,
    /// Shift-invariant 2-zone: `0 <= i - j < C` own (+ `j < sink_tokens`), `i - j >= C` donor.
    Sliding1c,
    /// Shift-invariant 3-zone: `1C` own + `1C` alpha-blended + far donor (+ `j < sink_tokens`).
    Sliding1cBlend1c,
}

impl PrevChunkMode {
    pub fn parse(text: &str) -> Result<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "blend" | "replace_source" => Ok(Self::Blend),
            "sliding_1c" => Ok(Self::Sliding1c),
            "sliding_1c_blend_1c" => Ok(Self::Sliding1cBlend1c),
            other => Err(Error::new(format!(
                "unsupported lastkv_prev_chunk_mode {other:?}; expected blend, sliding_1c, or sliding_1c_blend_1c"
            ))),
        }
    }
}

/// Parsed `lastkv_*` fields from `config.json`'s `text_config`.
#[derive(Debug, Clone, PartialEq)]
pub struct LastKvConfig {
    pub chunk_size: i32,
    pub sink_tokens: i32,
    pub donor_layers: Vec<i32>,
    /// Consumer layer index -> donor layer index (sorted by consumer layer id).
    pub consumer_to_donor: BTreeMap<i32, i32>,
    pub prev_chunk_mode: PrevChunkMode,
    pub use_prev_chunk_blend: bool,
    pub keep_own_indexer: bool,
    pub use_cross_head_dual_donor: bool,
    pub use_dyn_adapter: bool,
    pub dyn_rank: i32,
    pub use_kv_adapter: bool,
    pub alphas_path: String,
}

impl LastKvConfig {
    /// Extracts `LastKvConfig` from `text_config` (or top-level `config.json`), returning
    /// `Ok(None)` for standard Full-KV Qwen4 checkpoints.
    pub fn from_json_value(tc: &Value) -> Result<Option<Self>> {
        let Some(donors_val) = tc.get("lastkv_donor_layers").and_then(Value::as_array) else {
            return Ok(None);
        };
        if donors_val.is_empty() {
            return Ok(None);
        }
        let donor_layers: Vec<i32> = donors_val.iter().filter_map(|v| v.as_i64().map(|n| n as i32)).collect();
        let mut consumer_to_donor = BTreeMap::new();
        if let Some(map) = tc.get("lastkv_consumer_to_donor").and_then(Value::as_object) {
            for (k, v) in map {
                let c: i32 = k
                    .parse()
                    .map_err(|_| Error::new(format!("invalid consumer layer key {k:?} in lastkv_consumer_to_donor")))?;
                let d = v.as_i64().ok_or_else(|| Error::new(format!("invalid donor layer for consumer {c}")))? as i32;
                consumer_to_donor.insert(c, d);
            }
        }
        let chunk_size = tc.get("lastkv_chunk_size").and_then(Value::as_i64).unwrap_or(2048) as i32;
        let sink_tokens = tc.get("lastkv_sink_tokens").and_then(Value::as_i64).unwrap_or(0) as i32;
        let prev_chunk_mode = match tc.get("lastkv_prev_chunk_mode").and_then(Value::as_str) {
            Some(mode) => PrevChunkMode::parse(mode)?,
            None => PrevChunkMode::Blend,
        };
        let use_prev_chunk_blend = tc
            .get("lastkv_use_prev_chunk_blend")
            .and_then(Value::as_bool)
            .unwrap_or(prev_chunk_mode != PrevChunkMode::Sliding1c);
        let keep_own_indexer = tc.get("lastkv_keep_own_indexer").and_then(Value::as_bool).unwrap_or(true);
        let use_cross_head_dual_donor =
            tc.get("lastkv_use_cross_head_dual_donor").and_then(Value::as_bool).unwrap_or(true);
        let use_dyn_adapter = tc.get("lastkv_use_dyn_adapter").and_then(Value::as_bool).unwrap_or(false);
        let dyn_rank = tc.get("lastkv_dyn_rank").and_then(Value::as_i64).unwrap_or(128) as i32;
        let use_kv_adapter = tc.get("lastkv_use_kv_adapter").and_then(Value::as_bool).unwrap_or(true);
        let alphas_path =
            tc.get("lastkv_alphas_path").and_then(Value::as_str).unwrap_or("lastkv_alphas.safetensors").to_string();

        Ok(Some(Self {
            chunk_size,
            sink_tokens,
            donor_layers,
            consumer_to_donor,
            prev_chunk_mode,
            use_prev_chunk_blend,
            keep_own_indexer,
            use_cross_head_dual_donor,
            use_dyn_adapter,
            dyn_rank,
            use_kv_adapter,
            alphas_path,
        }))
    }

    /// Sorted consumer layer indices (`[3, 7, 11, 15, 19, 23, 31, 35, 39]`), matching the
    /// row order of tensors inside `lastkv_alphas.safetensors`.
    pub fn consumer_layers(&self) -> Vec<i32> {
        self.consumer_to_donor.keys().copied().collect()
    }

    /// Index (`0..N_consumers`) of `layer` inside `lastkv_alphas.safetensors`, if it is a consumer.
    pub fn consumer_index(&self, layer: i32) -> Option<usize> {
        self.consumer_to_donor.keys().position(|&c| c == layer)
    }

    /// Donor layer index for consumer `layer`, if `layer` is a consumer.
    pub fn donor_for(&self, layer: i32) -> Option<i32> {
        self.consumer_to_donor.get(&layer).copied()
    }

    /// Whether the donor layer runs AFTER this consumer layer in the forward pass.
    /// For donor `L27`: `true` for `L3, L7, L11, L15, L19, L23`; `false` for `L31, L35, L39`.
    pub fn donor_after_consumer(&self, layer: i32) -> bool {
        self.donor_for(layer).is_some_and(|donor| donor > layer)
    }

    /// Maximum rolling window tokens retained per consumer layer beside `sink_tokens`.
    pub fn own_window_tokens(&self) -> i32 {
        match self.prev_chunk_mode {
            PrevChunkMode::Sliding1c => self.chunk_size,
            PrevChunkMode::Blend | PrevChunkMode::Sliding1cBlend1c => 2 * self.chunk_size,
        }
    }

    /// Exact bounded KV capacity per consumer layer (`sink_tokens + own_window_tokens`).
    pub fn consumer_kv_cap(&self) -> i32 {
        self.sink_tokens + self.own_window_tokens()
    }

    /// Theoretical and concrete global QSA KV memory comparison vs standard Full-KV.
    pub fn kv_memory_comparison(
        &self,
        total_qsa_layers: usize,
        kv_heads: usize,
        head_dim: usize,
        bytes_per_elem: usize,
        context_tokens: usize,
        concurrency: usize,
    ) -> KvMemoryComparison {
        // 2 tensors (K and V) per layer
        let bytes_per_tok_layer = 2 * kv_heads * head_dim * bytes_per_elem;
        let full_kv_bytes = total_qsa_layers * context_tokens * bytes_per_tok_layer * concurrency;
        let n_donors = self.donor_layers.len();
        let n_consumers = total_qsa_layers.saturating_sub(n_donors);
        let consumer_eff_toks = context_tokens.min(self.consumer_kv_cap() as usize);
        let lastkv_donor_bytes = n_donors * context_tokens * bytes_per_tok_layer * concurrency;
        let lastkv_consumer_bytes = n_consumers * consumer_eff_toks * bytes_per_tok_layer * concurrency;
        let lastkv_total_bytes = lastkv_donor_bytes + lastkv_consumer_bytes;
        let compression_ratio =
            if lastkv_total_bytes > 0 { full_kv_bytes as f64 / lastkv_total_bytes as f64 } else { 1.0 };
        KvMemoryComparison {
            context_tokens,
            concurrency,
            full_kv_bytes,
            lastkv_donor_bytes,
            lastkv_consumer_bytes,
            lastkv_total_bytes,
            compression_ratio,
            reduction_pct: (1.0 - (lastkv_total_bytes as f64 / full_kv_bytes.max(1) as f64)) * 100.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KvMemoryComparison {
    pub context_tokens: usize,
    pub concurrency: usize,
    pub full_kv_bytes: usize,
    pub lastkv_donor_bytes: usize,
    pub lastkv_consumer_bytes: usize,
    pub lastkv_total_bytes: usize,
    pub compression_ratio: f64,
    pub reduction_pct: f64,
}

/// Pre-packed adapter weights for one LastKV consumer layer (`H_kv = 2`, `H_q = 16`, `D = 256`,
/// `rope_d = 64`, `nope_d = 192`).
#[derive(Clone)]
pub struct ConsumerAdapter {
    pub layer_id: i32,
    pub donor_layer_id: i32,
    pub donor_after_consumer: bool,
    pub alpha_k: [f32; 2],
    pub alpha_v: [f32; 2],
    pub alpha_idx: f32,
    /// `[2, 2, 32]` float32 (`[h_in, h_out, half_r]`)
    pub mk_rope_a_hi: Array,
    /// `[2, 2, 32]` float32
    pub mk_rope_b_hi: Array,
    /// Pre-permuted `[2, 192, 384]` (`work_dt`) for single batched matmul
    pub mk_nope_hi_bmm: Array,
    /// Pre-permuted `[2, 512, 256]` (`work_dt`) for single batched matmul
    pub mv_hi_bmm: Array,
    pub mk_rope_a_lo: Option<Array>,
    pub mk_rope_b_lo: Option<Array>,
    pub mk_nope_lo_bmm: Option<Array>,
    pub mv_lo_bmm: Option<Array>,
    /// `[16, 192, 2 * R]` concatenated `[dynq_w1, dynq_w3]`
    pub dynq_w13: Option<Array>,
    /// `[16, R, 384]`
    pub dynq_w2: Option<Array>,
    /// `[16, 512, R]`
    pub dyno_w1: Option<Array>,
    /// `[16, 192, R]`
    pub dyno_wq: Option<Array>,
    /// `[16, R, 256]`
    pub dyno_w2: Option<Array>,
    pub rope_d: i32,
    pub head_dim: i32,
    pub work_dtype: Dtype,
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Pre-permutes `mk_nope` `[384, 384]` -> `[2, 192, 384]` matching
/// `mk_nope.view(2, nope_d, 2, nope_d).permute(2, 3, 0, 1).reshape(2, nope_d, 2 * nope_d)`.
fn pack_mk_nope(mk_nope: &Array, work_dtype: Dtype) -> Result<Array> {
    let shape = mk_nope.shape();
    if shape.len() != 2 || shape[0] != shape[1] || shape[0] % 2 != 0 {
        return Err(Error::new(format!("unexpected mk_nope shape {shape:?}")));
    }
    let nope_d = shape[0] / 2;
    mk_nope
        .astype(work_dtype)?
        .reshape(&[2, nope_d, 2, nope_d])?
        .transpose_axes(&[2, 3, 0, 1])?
        .reshape(&[2, nope_d, 2 * nope_d])?
        .contiguous()
}

/// Pre-permutes `mv` `[512, 512]` -> `[2, 512, 256]` matching
/// `mv.view(2, D, 2, D).permute(2, 0, 1, 3).reshape(2, 2 * D, D)`.
fn pack_mv(mv: &Array, work_dtype: Dtype) -> Result<Array> {
    let shape = mv.shape();
    if shape.len() != 2 || shape[0] != shape[1] || shape[0] % 2 != 0 {
        return Err(Error::new(format!("unexpected mv shape {shape:?}")));
    }
    let d = shape[0] / 2;
    mv.astype(work_dtype)?.reshape(&[2, d, 2, d])?.transpose_axes(&[2, 0, 1, 3])?.reshape(&[2, 2 * d, d])?.contiguous()
}

/// Loaded adapter bank for all LastKV consumer layers in a Qwen4 model.
pub struct LastKvAdapters {
    pub config: LastKvConfig,
    pub consumers: BTreeMap<i32, ConsumerAdapter>,
}

impl LastKvAdapters {
    /// Loads `lastkv_alphas.safetensors` from `alphas_file` and pre-packs all 9 consumer layers
    /// into MLX GPU bmm layout. `work_dtype` controls compute dtype (`Float32` for exact parity
    /// checks, `Bfloat16` for fast serving).
    pub fn load_file(alphas_file: &Path, config: &LastKvConfig, work_dtype: Dtype) -> Result<Self> {
        let (raw, _) = load_safetensors(alphas_file)?;
        let get = |key: &str| -> Result<&Array> {
            raw.get(key).ok_or_else(|| Error::new(format!("{}: missing tensor {key}", alphas_file.display())))
        };
        let ak_logits = get("blend_params.alpha_k_logits")?;
        let av_logits = get("blend_params.alpha_v_logits")?;
        let aidx_logits = raw.get("blend_params.alpha_idx_logits");
        let mk_nope_hi_all = get("blend_params.mk_nope_hi")?;
        let mk_rope_a_hi_all = get("blend_params.mk_rope_a_hi")?;
        let mk_rope_b_hi_all = get("blend_params.mk_rope_b_hi")?;
        let mv_hi_all = get("blend_params.mv_hi")?;

        let mk_nope_lo_all = raw.get("blend_params.mk_nope_lo");
        let mk_rope_a_lo_all = raw.get("blend_params.mk_rope_a_lo");
        let mk_rope_b_lo_all = raw.get("blend_params.mk_rope_b_lo");
        let mv_lo_all = raw.get("blend_params.mv_lo");

        let dynq_w1_all = raw.get("blend_params.dynq_w1");
        let dynq_w2_all = raw.get("blend_params.dynq_w2");
        let dynq_w3_all = raw.get("blend_params.dynq_w3");
        let dyno_w1_all = raw.get("blend_params.dyno_w1");
        let dyno_wq_all = raw.get("blend_params.dyno_wq");
        let dyno_w2_all = raw.get("blend_params.dyno_w2");

        let half_r = mk_rope_a_hi_all.shape()[3];
        let rope_d = half_r * 2;
        let head_dim = mv_hi_all.shape()[1] / 2;

        let consumer_ids = config.consumer_layers();
        let mut consumers = BTreeMap::new();
        let mut to_eval: Vec<Array> = Vec::new();

        for (idx, &layer_id) in consumer_ids.iter().enumerate() {
            let i = idx as i32;
            let donor_layer_id = config.consumer_to_donor[&layer_id];
            let ak_vec: Vec<f32> = ak_logits.at(0, i)?.astype(Dtype::Float32)?.to_vec()?;
            let av_vec: Vec<f32> = av_logits.at(0, i)?.astype(Dtype::Float32)?.to_vec()?;
            let alpha_idx = match aidx_logits {
                Some(t) => sigmoid_f32(t.at(0, i)?.astype(Dtype::Float32)?.to_vec::<f32>()?[0]),
                None => 0.0,
            };
            let mk_rope_a_hi = mk_rope_a_hi_all.at(0, i)?.astype(Dtype::Float32)?.contiguous()?;
            let mk_rope_b_hi = mk_rope_b_hi_all.at(0, i)?.astype(Dtype::Float32)?.contiguous()?;
            let mk_nope_hi_bmm = pack_mk_nope(&mk_nope_hi_all.at(0, i)?, work_dtype)?;
            let mv_hi_bmm = pack_mv(&mv_hi_all.at(0, i)?, work_dtype)?;

            let (mk_rope_a_lo, mk_rope_b_lo, mk_nope_lo_bmm, mv_lo_bmm) =
                match (mk_rope_a_lo_all, mk_rope_b_lo_all, mk_nope_lo_all, mv_lo_all) {
                    (Some(ra), Some(rb), Some(mn), Some(mv)) => (
                        Some(ra.at(0, i)?.astype(Dtype::Float32)?.contiguous()?),
                        Some(rb.at(0, i)?.astype(Dtype::Float32)?.contiguous()?),
                        Some(pack_mk_nope(&mn.at(0, i)?, work_dtype)?),
                        Some(pack_mv(&mv.at(0, i)?, work_dtype)?),
                    ),
                    _ => (None, None, None, None),
                };

            let (dynq_w13, dynq_w2) = match (config.use_dyn_adapter, dynq_w1_all, dynq_w3_all, dynq_w2_all) {
                (true, Some(w1), Some(w3), Some(w2)) => {
                    let w1_i = w1.at(0, i)?.astype(work_dtype)?;
                    let w3_i = w3.at(0, i)?.astype(work_dtype)?;
                    let w13 = concatenate(&[&w1_i, &w3_i], -1)?.contiguous()?;
                    let w2_i = w2.at(0, i)?.astype(work_dtype)?.contiguous()?;
                    (Some(w13), Some(w2_i))
                }
                _ => (None, None),
            };

            let (dyno_w1, dyno_wq, dyno_w2) = match (config.use_dyn_adapter, dyno_w1_all, dyno_wq_all, dyno_w2_all) {
                (true, Some(w1), Some(wq), Some(w2)) => (
                    Some(w1.at(0, i)?.astype(work_dtype)?.contiguous()?),
                    Some(wq.at(0, i)?.astype(work_dtype)?.contiguous()?),
                    Some(w2.at(0, i)?.astype(work_dtype)?.contiguous()?),
                ),
                _ => (None, None, None),
            };

            to_eval.push(mk_rope_a_hi.clone());
            to_eval.push(mk_rope_b_hi.clone());
            to_eval.push(mk_nope_hi_bmm.clone());
            to_eval.push(mv_hi_bmm.clone());
            if let Some(a) = &dynq_w13 {
                to_eval.push(a.clone());
            }
            if let Some(a) = &dynq_w2 {
                to_eval.push(a.clone());
            }
            if let Some(a) = &dyno_w1 {
                to_eval.push(a.clone());
            }
            if let Some(a) = &dyno_wq {
                to_eval.push(a.clone());
            }
            if let Some(a) = &dyno_w2 {
                to_eval.push(a.clone());
            }

            consumers.insert(
                layer_id,
                ConsumerAdapter {
                    layer_id,
                    donor_layer_id,
                    donor_after_consumer: donor_layer_id > layer_id,
                    alpha_k: [sigmoid_f32(ak_vec[0]), sigmoid_f32(ak_vec[1])],
                    alpha_v: [sigmoid_f32(av_vec[0]), sigmoid_f32(av_vec[1])],
                    alpha_idx,
                    mk_rope_a_hi,
                    mk_rope_b_hi,
                    mk_nope_hi_bmm,
                    mv_hi_bmm,
                    mk_rope_a_lo,
                    mk_rope_b_lo,
                    mk_nope_lo_bmm,
                    mv_lo_bmm,
                    dynq_w13,
                    dynq_w2,
                    dyno_w1,
                    dyno_wq,
                    dyno_w2,
                    rope_d,
                    head_dim,
                    work_dtype,
                },
            );
        }
        let refs: Vec<&Array> = to_eval.iter().collect();
        mlx_rt::eval_all(&refs)?;
        Ok(Self { config: config.clone(), consumers })
    }
}

fn silu(x: &Array) -> Result<Array> {
    x.mul(&x.sigmoid()?)
}

fn rms_normalize_last(x: &Array, work_dtype: Dtype) -> Result<Array> {
    let xf = x.astype(Dtype::Float32)?;
    let ms = xf.square()?.mean(Some(-1), true)?.add(&Array::scalar(1e-6f32)?)?;
    let inv = ms.rsqrt()?.astype(work_dtype)?;
    x.astype(work_dtype)?.mul(&inv)
}

/// Exact MLX GPU equivalent of `Zefan-Cai/LastKV`'s `_fast_qwen4_xh_dual_q` (`qsa_lastkv.py:1233`).
///
/// Input `q`: `[T, Hq=16, D=256]`.
/// Output `(q_hi0, q_hi1)`: each `[T, Hq=16, D=256]` in `q.dtype()`, targeting Donor KV head 0
/// and Donor KV head 1 respectively.
pub fn xh_dual_q(q: &Array, adapter: &ConsumerAdapter, use_lo: bool) -> Result<(Array, Array)> {
    let shape = q.shape();
    if shape.len() != 3 || shape[2] != adapter.head_dim {
        return Err(Error::new(format!("xh_dual_q expects [T, Hq, {}], got {shape:?}", adapter.head_dim)));
    }
    let (n_tok, h_q, d) = (shape[0], shape[1], shape[2]);
    let h_kv = 2i32;
    if h_q % h_kv != 0 {
        return Err(Error::new(format!("xh_dual_q expects Hq divisible by 2, got {h_q}")));
    }
    let g = h_q / h_kv;
    let rope_d = adapter.rope_d;
    let half_r = rope_d / 2;
    let nope_d = d - rope_d;
    let orig_dt = q.dtype().unwrap_or(Dtype::Bfloat16);
    let work_dt = adapter.work_dtype;

    let (ra, rb, mkn_bmm) = if use_lo {
        match (&adapter.mk_rope_a_lo, &adapter.mk_rope_b_lo, &adapter.mk_nope_lo_bmm) {
            (Some(a), Some(b), Some(m)) => (a, b, m),
            _ => return Err(Error::new("xh_dual_q(use_lo=true) called without lo adapter weights")),
        }
    } else {
        (&adapter.mk_rope_a_hi, &adapter.mk_rope_b_hi, &adapter.mk_nope_hi_bmm)
    };

    let q4 = q.reshape(&[n_tok, h_kv, g, d])?;
    let q0 = q4.slice_axis(-1, 0, half_r, 1)?.astype(Dtype::Float32)?;
    let q1 = q4.slice_axis(-1, half_r, rope_d, 1)?.astype(Dtype::Float32)?;

    // Direct 2-head RoPE-equivariant complex rotation: [1, h_out=2, 1, half_r]
    let a0 = ra.at(0, 0)?.reshape(&[1, h_kv, 1, half_r])?;
    let b0 = rb.at(0, 0)?.reshape(&[1, h_kv, 1, half_r])?;
    let a1 = ra.at(0, 1)?.reshape(&[1, h_kv, 1, half_r])?;
    let b1 = rb.at(0, 1)?.reshape(&[1, h_kv, 1, half_r])?;

    let qp0_i0 = a0.mul(&q0)?.add(&b0.mul(&q1)?)?;
    let qp1_i0 = a0.mul(&q1)?.sub(&b0.mul(&q0)?)?;
    let qp0_i1 = a1.mul(&q0)?.add(&b1.mul(&q1)?)?;
    let qp1_i1 = a1.mul(&q1)?.sub(&b1.mul(&q0)?)?;

    // Batched matmul for mk_nope: [2, T*G, 192] @ [2, 192, 384] -> [2, T*G, 384]
    let qn_b = q4.slice_axis(-1, rope_d, d, 1)?.astype(work_dt)?.transpose_axes(&[1, 0, 2, 3])?.reshape(&[
        h_kv,
        n_tok * g,
        nope_d,
    ])?;
    let mut qn_flat = qn_b
        .matmul(mkn_bmm)?
        .reshape(&[h_kv, n_tok, g, h_kv * nope_d])?
        .transpose_axes(&[1, 0, 2, 3])?
        .reshape(&[n_tok, h_q, h_kv * nope_d])?
        .astype(Dtype::Float32)?;

    // Bounded SwiGLU DynQ residual (hi path only, matching qsa_lastkv.py:1279)
    if !use_lo {
        if let (Some(w13), Some(w2)) = (&adapter.dynq_w13, &adapter.dynq_w2) {
            let qn_raw = q.slice_axis(-1, rope_d, d, 1)?;
            let qn_u = rms_normalize_last(&qn_raw, work_dt)?.transpose_axes(&[1, 0, 2])?; // [Hq, T, 192]
            let h13 = qn_u.matmul(w13)?; // [Hq, T, 2R]
            let parts = h13.split(2, -1)?;
            let gated = silu(&parts[0])?.mul(&parts[1])?;
            let dq = gated.matmul(w2)?.transpose_axes(&[1, 0, 2])?.astype(Dtype::Float32)?; // [T, Hq, 384]
            let qn_rms = qn_flat.square()?.mean(Some(-1), true)?.add(&Array::scalar(1e-6f32)?)?.sqrt()?;
            qn_flat = qn_flat.add(&dq.tanh()?.mul(&qn_rms)?)?;
        }
    }

    let qn_0 = qn_flat.slice_axis(-1, 0, nope_d, 1)?.reshape(&[n_tok, h_kv, g, nope_d])?;
    let qn_1 = qn_flat.slice_axis(-1, nope_d, h_kv * nope_d, 1)?.reshape(&[n_tok, h_kv, g, nope_d])?;
    let q_hi0 = concatenate(&[&qp0_i0, &qp1_i0, &qn_0], -1)?.reshape(&[n_tok, h_q, d])?.astype(orig_dt)?;
    let q_hi1 = concatenate(&[&qp0_i1, &qp1_i1, &qn_1], -1)?.reshape(&[n_tok, h_q, d])?.astype(orig_dt)?;
    Ok((q_hi0, q_hi1))
}

/// Exact MLX GPU equivalent of `Zefan-Cai/LastKV`'s `_fast_qwen4_xh_combine` (`qsa_lastkv.py:1301`).
///
/// Inputs `out_own`, `out_hi0`, `out_hi1`, `q_raw`, `output_gate`: each `[T, Hq=16, D=256]`.
/// Output: `[T, Hq=16, D=256]` in `out_own.dtype()`.
pub fn xh_combine(
    out_own: &Array,
    out_hi0: &Array,
    out_hi1: &Array,
    q_raw: &Array,
    output_gate: &Array,
    adapter: &ConsumerAdapter,
    lo_outs: Option<(&Array, &Array)>,
) -> Result<Array> {
    let shape = out_own.shape();
    let (n_tok, h_q, d) = (shape[0], shape[1], shape[2]);
    let h_kv = 2i32;
    let g = h_q / h_kv;
    let orig_dt = out_own.dtype().unwrap_or(Dtype::Bfloat16);
    let work_dt = adapter.work_dtype;

    let oh = concatenate(&[out_hi0, out_hi1], -1)?; // [T, Hq, 2D]
    let oh_b = oh
        .reshape(&[n_tok, h_kv, g, 2 * d])?
        .transpose_axes(&[1, 0, 2, 3])?
        .reshape(&[h_kv, n_tok * g, 2 * d])?
        .astype(work_dt)?;
    let o_lin = oh_b
        .matmul(&adapter.mv_hi_bmm)?
        .reshape(&[h_kv, n_tok, g, d])?
        .transpose_axes(&[1, 0, 2, 3])?
        .reshape(&[n_tok, h_q, d])?
        .astype(Dtype::Float32)?;
    let mut comb = out_own.astype(Dtype::Float32)?.add(&o_lin)?;

    if let (Some(w1), Some(wq), Some(w2)) = (&adapter.dyno_w1, &adapter.dyno_wq, &adapter.dyno_w2) {
        let oh_u = rms_normalize_last(&oh, work_dt)?.transpose_axes(&[1, 0, 2])?; // [Hq, T, 512]
        let qn_raw = q_raw.slice_axis(-1, adapter.rope_d, d, 1)?;
        let qn_u = rms_normalize_last(&qn_raw, work_dt)?.transpose_axes(&[1, 0, 2])?; // [Hq, T, 192]
        let g1 = silu(&oh_u.matmul(w1)?)?;
        let gq = qn_u.matmul(wq)?;
        let do_val = g1.mul(&gq)?.matmul(w2)?.transpose_axes(&[1, 0, 2])?.astype(Dtype::Float32)?;
        let ol_rms = o_lin.square()?.mean(Some(-1), true)?.add(&Array::scalar(1e-6f32)?)?.sqrt()?;
        comb = comb.add(&do_val.tanh()?.mul(&ol_rms)?)?;
    }

    if let (Some((out_lo0, out_lo1)), Some(mv_lo)) = (lo_outs, &adapter.mv_lo_bmm) {
        let ol = concatenate(&[out_lo0, out_lo1], -1)?;
        let ol_b = ol
            .reshape(&[n_tok, h_kv, g, 2 * d])?
            .transpose_axes(&[1, 0, 2, 3])?
            .reshape(&[h_kv, n_tok * g, 2 * d])?
            .astype(work_dt)?;
        let o_lo = ol_b
            .matmul(mv_lo)?
            .reshape(&[h_kv, n_tok, g, d])?
            .transpose_axes(&[1, 0, 2, 3])?
            .reshape(&[n_tok, h_q, d])?
            .astype(Dtype::Float32)?;
        comb = comb.add(&o_lo)?;
    }

    let gate = output_gate.reshape(&[n_tok, h_q, d])?.astype(Dtype::Float32)?.sigmoid()?;
    comb.mul(&gate)?.astype(orig_dt)
}

/// Exact Online-Softmax 2-way LSE merge (matches `lastkv/ops/lse_merge.py`).
///
/// Given two disjoint attention branches `(o1, lse1)` and `(o2, lse2)` where `o*` is `[..., D]`
/// and `lse*` is `[..., 1]` (natural log-sum-exp, `-inf` for empty branch), returns `(o_merged, lse_merged)`.
pub fn merge_lse_2way(o1: &Array, lse1: &Array, o2: &Array, lse2: &Array) -> Result<(Array, Array)> {
    let l1 = lse1.astype(Dtype::Float32)?;
    let l2 = lse2.astype(Dtype::Float32)?;
    let m = l1.maximum(&l2)?;
    let neg_inf = Array::scalar(f32::NEG_INFINITY)?;
    let finite_m = where_(&m.gt(&Array::scalar(-1.0e30f32)?)?, &m, &Array::scalar(0.0f32)?)?;
    let e1 = where_(&l1.gt(&Array::scalar(-1.0e30f32)?)?, &l1.sub(&finite_m)?.exp()?, &Array::scalar(0.0f32)?)?;
    let e2 = where_(&l2.gt(&Array::scalar(-1.0e30f32)?)?, &l2.sub(&finite_m)?.exp()?, &Array::scalar(0.0f32)?)?;
    let denom = e1.add(&e2)?;
    let safe_denom = denom.maximum(&Array::scalar(1e-30f32)?)?;
    let w1 = e1.div(&safe_denom)?;
    let w2 = e2.div(&safe_denom)?;
    let out = o1.astype(Dtype::Float32)?.mul(&w1)?.add(&o2.astype(Dtype::Float32)?.mul(&w2)?)?;
    let lse = where_(&denom.gt(&Array::scalar(0.0f32)?)?, &finite_m.add(&safe_denom.log()?)?, &neg_inf)?;
    Ok((out, lse))
}

/// Exact multi-zone consumer attention for a single sequence span over its Own KV and Donor `L27` KV,
/// implementing all 3 `LastKV` modes (`Blend`, `Sliding1c`, `Sliding1cBlend1c`) with `sink_tokens`
/// and `DONOR_AFTER_CONSUMER` causality guard.
///
/// - `q`, `q_hi0`, `q_hi1`: `[T, Hq=16, D=256]`
/// - `k_own`, `v_own`: `[2, N_own, D]` (covering logical positions `own_positions` `[N_own]`, or `0..N_own` if `None`)
/// - `k_donor`, `v_donor`: `[2, N_don, D]` (covering logical positions `0..N_don`)
/// - `q_positions`: `[T]` logical positions of queries in this step
/// - `batch_start_pos`: first logical position of the current prefill/decode batch (`req_seq_len - T`)
///
/// Returns `(out_own, out_hi0, out_hi1)` each `[T, Hq=16, D]` in `Float32`.
#[allow(clippy::too_many_arguments)]
pub fn lastkv_consumer_attend(
    q: &Array,
    q_hi0: &Array,
    q_hi1: &Array,
    k_own: &Array,
    v_own: &Array,
    k_donor: &Array,
    v_donor: &Array,
    q_positions: &[i32],
    own_positions: &[i32],
    donor_positions: &[i32],
    batch_start_pos: i32,
    mode: PrevChunkMode,
    chunk_size: i32,
    sink_tokens: i32,
    donor_after_consumer: bool,
    alpha_k: [f32; 2],
    alpha_v: [f32; 2],
    scale: f32,
) -> Result<(Array, Array, Array)> {
    let t = q.shape()[0];
    let h_q = q.shape()[1];
    let d = q.shape()[2];
    let h_kv = 2i32;
    let g = h_q / h_kv;
    let n_own = own_positions.len() as i32;
    let n_don = donor_positions.len() as i32;

    // Build map from donor logical position -> index in k_donor/v_donor
    // For exact zone classification across every unique visible logical position j <= max(q_pos):
    // Collect union of logical positions sorted ascending.
    let mut pos_map: BTreeMap<i32, (Option<i32>, Option<i32>)> = BTreeMap::new();
    for (idx, &p) in own_positions.iter().enumerate() {
        pos_map.entry(p).or_default().0 = Some(idx as i32);
    }
    for (idx, &p) in donor_positions.iter().enumerate() {
        pos_map.entry(p).or_default().1 = Some(idx as i32);
    }
    let all_pos: Vec<i32> = pos_map.keys().copied().collect();
    let n_all = all_pos.len() as i32;
    if n_all == 0 {
        let z = Array::zeros(&[t, h_q, d], Dtype::Float32)?;
        return Ok((z.clone(), z.clone(), z));
    }

    let own_gather_idx: Vec<i32> = all_pos.iter().map(|p| pos_map[p].0.unwrap_or(0)).collect();
    let don_gather_idx: Vec<i32> = all_pos.iter().map(|p| pos_map[p].1.unwrap_or(0)).collect();

    // Build per-(query, key) exact zone flags matching qsa_lastkv.py:865-890
    let mut w_k_own = vec![0.0f32; (h_kv as usize) * (t as usize) * (n_all as usize)];
    let mut w_k_don = vec![0.0f32; (h_kv as usize) * (t as usize) * (n_all as usize)];
    let mut w_v_own = vec![0.0f32; (h_kv as usize) * (t as usize) * (n_all as usize)];
    let mut w_v_don = vec![0.0f32; (h_kv as usize) * (t as usize) * (n_all as usize)];
    let mut valid_mask = vec![0.0f32; (t as usize) * (n_all as usize)];

    for (ti, &qp) in q_positions.iter().enumerate() {
        let cur_chunk_start = (qp / chunk_size) * chunk_size;
        let prev_chunk_start = (cur_chunk_start - chunk_size).max(0);
        let win1_start = (qp - chunk_size + 1).max(0);
        let win2_start = (qp - 2 * chunk_size + 1).max(0);

        for (ji, &kp) in all_pos.iter().enumerate() {
            if kp > qp {
                continue;
            }
            let (has_own, has_don) = pos_map[&kp];
            let mut is_cur = match mode {
                PrevChunkMode::Blend => kp >= cur_chunk_start,
                PrevChunkMode::Sliding1c | PrevChunkMode::Sliding1cBlend1c => kp >= win1_start,
            };
            if donor_after_consumer && kp >= batch_start_pos {
                is_cur = true;
            }
            if sink_tokens > 0 && kp < sink_tokens {
                is_cur = true;
            }
            let is_prev = match mode {
                PrevChunkMode::Blend => !is_cur && kp >= prev_chunk_start,
                PrevChunkMode::Sliding1c => false,
                PrevChunkMode::Sliding1cBlend1c => !is_cur && kp >= win2_start,
            };

            let ok = if is_cur {
                has_own.is_some()
            } else if is_prev {
                has_own.is_some() && has_don.is_some()
            } else {
                has_don.is_some()
            };
            if !ok {
                continue;
            }
            valid_mask[ti * (n_all as usize) + ji] = 1.0;
            for kh in 0..2usize {
                let off = (kh * (t as usize) + ti) * (n_all as usize) + ji;
                if is_cur {
                    w_k_own[off] = 1.0;
                    w_v_own[off] = 1.0;
                } else if is_prev {
                    w_k_own[off] = 1.0 - alpha_k[kh];
                    w_k_don[off] = alpha_k[kh];
                    w_v_own[off] = 1.0 - alpha_v[kh];
                    w_v_don[off] = alpha_v[kh];
                } else {
                    w_k_don[off] = 1.0;
                    w_v_don[off] = 1.0;
                }
            }
        }
    }

    // Align own and donor KV onto the unified visible index grid [2, n_all, D]
    let k_own_aligned = if n_own > 0 {
        let idx = Array::from_i32(&own_gather_idx, &[n_all])?;
        k_own.take(&idx, 1)?.astype(Dtype::Float32)?
    } else {
        Array::zeros(&[h_kv, n_all, d], Dtype::Float32)?
    };
    let v_own_aligned = if n_own > 0 {
        let idx = Array::from_i32(&own_gather_idx, &[n_all])?;
        v_own.take(&idx, 1)?.astype(Dtype::Float32)?
    } else {
        Array::zeros(&[h_kv, n_all, d], Dtype::Float32)?
    };
    let k_don_aligned = if n_don > 0 {
        let idx = Array::from_i32(&don_gather_idx, &[n_all])?;
        k_donor.take(&idx, 1)?.astype(Dtype::Float32)?
    } else {
        Array::zeros(&[h_kv, n_all, d], Dtype::Float32)?
    };
    let v_don_aligned = if n_don > 0 {
        let idx = Array::from_i32(&don_gather_idx, &[n_all])?;
        v_donor.take(&idx, 1)?.astype(Dtype::Float32)?
    } else {
        Array::zeros(&[h_kv, n_all, d], Dtype::Float32)?
    };

    // Reshape queries to [h_kv=2, g=8, T, D]
    let q_f = q.astype(Dtype::Float32)?.reshape(&[t, h_kv, g, d])?.transpose_axes(&[1, 2, 0, 3])?;
    let qh0_f = q_hi0.astype(Dtype::Float32)?.reshape(&[t, h_kv, g, d])?.transpose_axes(&[1, 2, 0, 3])?;
    let qh1_f = q_hi1.astype(Dtype::Float32)?.reshape(&[t, h_kv, g, d])?.transpose_axes(&[1, 2, 0, 3])?;

    // Own scores: [2, 8, T, D] @ [2, 1, D, n_all] -> [2, 8, T, n_all]
    let k_own_t = k_own_aligned.transpose_axes(&[0, 2, 1])?.expand_dims(1)?;
    let scores_own = q_f.matmul(&k_own_t)?;

    // Donor scores: dot(qh0, kh0) + dot(qh1, kh1) broadcast across both kv_head groups [2, 8, T, n_all]
    let kh0_t = k_don_aligned.at(0, 0)?.transpose()?.reshape(&[1, 1, d, n_all])?;
    let kh1_t = k_don_aligned.at(0, 1)?.transpose()?.reshape(&[1, 1, d, n_all])?;
    let scores_don = qh0_f.matmul(&kh0_t)?.add(&qh1_f.matmul(&kh1_t)?)?;

    let wk_own = Array::from_slice(&w_k_own, &[h_kv, 1, t, n_all])?;
    let wk_don = Array::from_slice(&w_k_don, &[h_kv, 1, t, n_all])?;
    let wv_own = Array::from_slice(&w_v_own, &[h_kv, 1, t, n_all])?;
    let wv_don = Array::from_slice(&w_v_don, &[h_kv, 1, t, n_all])?;
    let valid = Array::from_slice(&valid_mask, &[1, 1, t, n_all])?;

    let raw_scores = scores_own.mul(&wk_own)?.add(&scores_don.mul(&wk_don)?)?.mul(&Array::scalar(scale)?)?;
    let masked_scores = where_(&valid.gt(&Array::scalar(0.5f32)?)?, &raw_scores, &Array::scalar(-1.0e20f32)?)?;
    let probs = where_(&valid.gt(&Array::scalar(0.5f32)?)?, &masked_scores.softmax(-1)?, &Array::scalar(0.0f32)?)?;

    // Value accumulation split by zone: own, donor_h0, donor_h1
    let p_own = probs.mul(&wv_own)?; // [2, 8, T, n_all]
    let p_don = probs.mul(&wv_don)?; // [2, 8, T, n_all]

    let v_own_exp = v_own_aligned.expand_dims(1)?; // [2, 1, n_all, D]
    let vh0_exp = v_don_aligned.at(0, 0)?.reshape(&[1, 1, n_all, d])?;
    let vh1_exp = v_don_aligned.at(0, 1)?.reshape(&[1, 1, n_all, d])?;

    let out_own = p_own.matmul(&v_own_exp)?.transpose_axes(&[2, 0, 1, 3])?.reshape(&[t, h_q, d])?;
    let out_hi0 = p_don.matmul(&vh0_exp)?.transpose_axes(&[2, 0, 1, 3])?.reshape(&[t, h_q, d])?;
    let out_hi1 = p_don.matmul(&vh1_exp)?.transpose_axes(&[2, 0, 1, 3])?.reshape(&[t, h_q, d])?;

    Ok((out_own, out_hi0, out_hi1))
}

/// O(1)-bounded Sink + Sliding Window KV cache for a LastKV consumer layer.
///
/// Keeps exact positions `[0..sink_tokens)` permanently pinned plus the most recent `window_tokens`
/// positions, discarding older consumer KV tokens once Donor `L27` owns them globally.
pub struct BoundedSinkWindowKv {
    pub sink_tokens: i32,
    pub window_tokens: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub dtype: Dtype,
    sink_k: Option<Array>,
    sink_v: Option<Array>,
    sink_len: i32,
    win_k: Option<Array>,
    win_v: Option<Array>,
    win_positions: Vec<i32>,
}

impl BoundedSinkWindowKv {
    pub fn new(sink_tokens: i32, window_tokens: i32, kv_heads: i32, head_dim: i32, dtype: Dtype) -> Self {
        Self {
            sink_tokens,
            window_tokens,
            kv_heads,
            head_dim,
            dtype,
            sink_k: None,
            sink_v: None,
            sink_len: 0,
            win_k: None,
            win_v: None,
            win_positions: Vec::new(),
        }
    }

    /// Appends new tokens `[T, kv_heads, head_dim]` starting at logical `start_pos`, automatically
    /// pinning sink tokens and evicting positions older than `window_tokens` outside the sink.
    pub fn append(&mut self, keys: &Array, values: &Array, start_pos: i32) -> Result<()> {
        let t = keys.shape()[0];
        if t == 0 {
            return Ok(());
        }
        let k_h = keys.transpose_axes(&[1, 0, 2])?.astype(self.dtype)?; // [kv_heads, T, D]
        let v_h = values.transpose_axes(&[1, 0, 2])?.astype(self.dtype)?;

        // 1. Fill sink prefix [0..sink_tokens) if this step overlaps it
        if self.sink_tokens > 0 && start_pos < self.sink_tokens {
            let take_end = (self.sink_tokens - start_pos).min(t);
            if start_pos >= self.sink_len {
                let sk = k_h.slice_axis(1, 0, take_end, 1)?;
                let sv = v_h.slice_axis(1, 0, take_end, 1)?;
                self.sink_k = Some(match &self.sink_k {
                    Some(prev) => concatenate(&[prev, &sk], 1)?,
                    None => sk,
                });
                self.sink_v = Some(match &self.sink_v {
                    Some(prev) => concatenate(&[prev, &sv], 1)?,
                    None => sv,
                });
                self.sink_len += take_end;
            }
        }

        // 2. Append tokens at positions >= sink_tokens to rolling window, evicting oldest beyond window_tokens
        let win_offset = (self.sink_tokens - start_pos).max(0);
        if win_offset < t {
            let wk_new = k_h.slice_axis(1, win_offset, t, 1)?;
            let wv_new = v_h.slice_axis(1, win_offset, t, 1)?;
            let new_pos: Vec<i32> = (start_pos + win_offset..start_pos + t).collect();
            self.win_k = Some(match &self.win_k {
                Some(prev) => concatenate(&[prev, &wk_new], 1)?,
                None => wk_new,
            });
            self.win_v = Some(match &self.win_v {
                Some(prev) => concatenate(&[prev, &wv_new], 1)?,
                None => wv_new,
            });
            self.win_positions.extend(new_pos);

            let excess = (self.win_positions.len() as i32) - self.window_tokens;
            if excess > 0 {
                let keep_from = excess;
                let total = self.win_positions.len() as i32;
                self.win_k = Some(self.win_k.as_ref().unwrap().slice_axis(1, keep_from, total, 1)?.contiguous()?);
                self.win_v = Some(self.win_v.as_ref().unwrap().slice_axis(1, keep_from, total, 1)?.contiguous()?);
                self.win_positions.drain(..excess as usize);
            }
        }
        Ok(())
    }

    /// Returns `(k_own, v_own, logical_positions)` of all currently retained sink + window entries.
    pub fn view(&self) -> Result<(Array, Array, Vec<i32>)> {
        let mut positions = Vec::with_capacity(self.sink_len as usize + self.win_positions.len());
        positions.extend(0..self.sink_len);
        positions.extend_from_slice(&self.win_positions);
        match (&self.sink_k, &self.sink_v, &self.win_k, &self.win_v) {
            (Some(sk), Some(sv), Some(wk), Some(wv)) => {
                Ok((concatenate(&[sk, wk], 1)?, concatenate(&[sv, wv], 1)?, positions))
            }
            (Some(sk), Some(sv), None, None) => Ok((sk.clone(), sv.clone(), positions)),
            (None, None, Some(wk), Some(wv)) => Ok((wk.clone(), wv.clone(), positions)),
            _ => {
                let z = Array::zeros(&[self.kv_heads, 0, self.head_dim], self.dtype)?;
                Ok((z.clone(), z, positions))
            }
        }
    }

    /// Current number of cached tokens (strictly bounded by `sink_tokens + window_tokens`).
    pub fn len(&self) -> usize {
        self.sink_len as usize + self.win_positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Exact bytes currently held by this bounded consumer KV cache (K + V).
    pub fn nbytes(&self) -> usize {
        2 * self.len() * self.kv_heads as usize * self.head_dim as usize * self.dtype.size()
    }
}
