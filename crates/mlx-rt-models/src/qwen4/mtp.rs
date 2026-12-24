//! The multi-token-prediction head of a Qwen4 checkpoint (`mtp.*`): one more layer that, from
//! the hyper state of the model's last layer at a position and the token that follows, guesses
//! the token after that one. The batcher proposes the guess to the sequence's next step, which
//! checks it ([`mlx_rt::serve::ModelProposer`]): a step whose proposal holds gives two tokens.
//! For a request that asks for more, the head goes on from its own output
//! ([`Mtp::forward_further`]): its hyper state at a position in place of the model's at the next,
//! and the token it guessed, give the token after, as the reference's `draft_block` chains them.
//!
//! After `Qwen4ExpMTPDraftModel` of the reference implementation (mlx-vlm,
//! `mlx_vlm/speculative/drafters/qwen4_exp_mtp/qwen4_exp_mtp.py` and
//! `mlx_vlm/speculative/drafters/mtp_base.py`; MIT license, Copyright Prince Canuma and
//! contributors, https://github.com/Blaizzy/mlx-vlm).
//!
//! # What the head computes
//!
//! Its input at position `p` is made of `H[p]`, the hyper state as the model's last layer leaves
//! it there, and of the token at `p + 1`: the token's embedding through a norm and a projection,
//! added to every stream of `H[p]` after one norm over all the streams and a projection per
//! stream. One layer like the model's attention layers follows (attention over selected blocks,
//! then the experts), with a cache of its own, and a last hyper-connection that mixes the
//! streams for the model's output head: the scores of the token at `p + 2`.
//!
//! # Where its cache is
//!
//! The head's attention has three more entries in the batch's cache, like a layer of the model:
//! keys and values, block keys, and the scorer's last keys. Its entry at position `p` is made in
//! the step that reads position `p`, from that step's own `H[p]` and from the token after: the
//! next token of the prompt, or the token the step picks at that row. So the head has seen every
//! position of the sequence, the prompt's included, as the reference's has after
//! `prefill_from_target_hidden`, at the reference's positions (its entry `p` is at position
//! `p`), and nothing is written but the head's own entries.
//!
//! The entry at a position depends on one token after it. Positions a step read behind a
//! proposal that did not hold are beyond the sequence's length and written again, like the
//! model's own; an entry at the last position of a block shared with another prompt was made
//! with the token that followed in the prompt that wrote it. A proposal made from such an entry
//! may be a worse guess; it is checked like any other.
//!
//! # What a step costs with it
//!
//! Over a prompt, the head's keys and values (a norm, a mix and three small projections per
//! position; no attention, no experts, no output head). At a row that samples, the whole layer
//! and the output head for that row: the head's scores depend on the token picked at the row, so
//! the output head runs once for the model and once for the head, in one evaluation.
use mlx_rt::serve::{Batch, CacheView, LayerCache};
use mlx_rt::{where_, Array, Dtype, Error, Linear, Parameters, Params, Result};

use super::config::Config;
use super::hyper::{Fused, Hyper, Norm};
use super::load::Layout;
use super::moe::Experts;
use super::qsa::{Qsa, QsaCache};

pub struct Mtp {
    embedding_norm: Norm,
    hidden_norm: Norm,
    embedding_proj: Linear,
    hidden_proj: Linear,
    attention: Qsa,
    experts: Experts,
    before_attention: Hyper,
    before_experts: Hyper,
    mixer: Hyper,
    /// Where the head's attention is in the batch's cache
    pub cache: QsaCache,
    streams: i32,
    hidden: i32,
}

impl Mtp {
    /// Where the layouts of a checkpoint have the head.
    pub(crate) const PATHS: [&'static str; 3] = ["mtp", "language_model.mtp", "model.mtp"];

    /// The path of the head in a checkpoint that has the arrays `has` says it has, if it has a
    /// head.
    pub(crate) fn path(has: impl Fn(&str) -> bool) -> Option<&'static str> {
        let found = |path: &&str| ["weight", "scales"].iter().any(|name| has(&format!("{path}.fc_hidden.{name}")));
        Mtp::PATHS.iter().copied().find(found)
    }

    /// The part of a checkpoint the head is under, if it has one.
    pub(crate) fn find(params: &Params) -> Option<Params> {
        Mtp::path(|name| params.contains(name)).map(|path| params.sub(path))
    }

    /// The head at `params`; `entry` adds an entry to the batch's cache and returns its index.
    pub(crate) fn load(
        params: &Params,
        config: &Config,
        dtype: Dtype,
        layout: Layout,
        fused: &Fused,
        entry: &mut dyn FnMut(LayerCache) -> usize,
    ) -> Result<Mtp> {
        let layer = params.sub("layers").sub(0);
        let attention = Qsa::load(&layer.sub("self_attn"), config, dtype, layout, fused)?;
        let cache = QsaCache {
            attention: entry(LayerCache::Attention {
                kv_heads: config.kv_heads,
                head_dim: config.head_dim,
                dtype,
                window: None,
            }),
            blocks: entry(LayerCache::Rows { shape: attention.block_shape(), dtype, every: config.scorer_ratio }),
            tail: entry(LayerCache::State { shapes: vec![attention.tail_shape()], dtype }),
        };
        let norm = |name: &str, dims: i32| Norm::load(&params.sub(name), dims, None, config.norm_eps, layout, fused);
        Ok(Mtp {
            embedding_norm: norm("pre_fc_norm_embedding", config.hidden_size)?,
            // one norm over all the streams, not one per stream
            hidden_norm: norm("pre_fc_norm_hidden", config.wide())?,
            embedding_proj: Linear::load(&params.sub("fc_embedding"))?,
            hidden_proj: Linear::load(&params.sub("fc_hidden"))?,
            attention,
            experts: Experts::load(&layer.sub("mlp"), config, dtype, fused, None)?,
            before_attention: Hyper::load(&layer.sub("attn_hyper_connection"), config, true, layout, fused)?,
            before_experts: Hyper::load(&layer.sub("mlp_hyper_connection"), config, true, layout, fused)?,
            mixer: Hyper::load(&params.sub("hyper_connection_mixer"), config, false, layout, fused)?,
            cache,
            streams: config.streams,
            hidden: config.hidden_size,
        })
    }

    /// The head's input: `h` is the hyper state of the model's last layer, `[tokens, streams *
    /// hidden]`, `embedded` the embedding of the token after each, `[tokens, hidden]`.
    pub fn fuse(&self, h: &Array, embedded: &Array) -> Result<Array> {
        let token = self.embedding_proj.forward(&self.embedding_norm.forward(embedded)?)?;
        let streams = self.hidden_norm.forward(h)?.unflatten(-1, &[self.streams, self.hidden])?;
        self.hidden_proj.forward(&streams)?.add(&token.expand_dims(-2)?)?.flatten(-2, -1)
    }

    /// For each token of the batch, the token after it, int32 `[tokens]`: the next of its span,
    /// after a span's last the next of its prompt ([`Batch::next`]), and at a row that samples
    /// the token the step picks there (`picked`, a row per sampling row of the batch, not
    /// computed yet).
    pub fn following(batch: &Batch, picked: &Array) -> Result<Array> {
        let ids = batch.token_ids();
        let mut known: Vec<i32> = Vec::with_capacity(ids.len());
        // per token, its row in `picked`, or -1
        let mut row: Vec<i32> = Vec::with_capacity(ids.len());
        let mut rows = 0;
        for (i, span) in batch.spans().iter().enumerate() {
            for at in 0..span.len {
                let last = at + 1 == span.len;
                // the rows of a span are those of its last tokens
                let sampled = at + batch.span_rows(i) >= span.len;
                // after a span's last token with nothing known to follow: the token itself, of a
                // row whose entry is written again before anything reads it
                let next = match last {
                    false => ids[span.start + at + 1],
                    true => batch.next(i).unwrap_or(ids[span.start + at]),
                };
                known.push(next as i32);
                row.push(if sampled { rows } else { -1 });
                rows += sampled as i32;
            }
        }
        let count = ids.len() as i32;
        let known = Array::from_i32(&known, &[count])?;
        if rows == 0 {
            return Ok(known);
        }
        if picked.shape().first() != Some(&rows) {
            return Err(Error::new(format!("{:?} picked tokens for a batch of {rows} sampling rows", picked.shape())));
        }
        let at: Vec<i32> = row.iter().map(|&r| r.max(0)).collect();
        let sampled = Array::from_i32(&row, &[count])?.ge(&Array::scalar(0i32)?)?;
        let picked = picked.astype(Dtype::Int32)?.take(&Array::from_i32(&at, &[count])?, 0)?;
        where_(&sampled, &picked, &known)
    }

    /// Writes the head's cache for the positions of the batch and, for the sampling rows
    /// `wanted` (indices into the batch's sampling rows, ascending), returns the stream the
    /// model's output head reads, `[wanted.len(), hidden]`: the scores made of it are those of
    /// the token after the one that follows each row. `h` is the hyper state of the model's last
    /// layer for every token of the batch, `embedded` the embedding of the token after each
    /// ([`Mtp::following`]). Nothing is returned when `wanted` is empty: then only the keys and
    /// values are built.
    pub fn forward_batch(
        &self,
        h: &Array,
        embedded: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        wanted: &[usize],
    ) -> Result<Option<Array>> {
        Ok(self.forward_rows(h, embedded, batch, cache, wanted)?.map(|(stream, _)| stream))
    }

    /// [`Mtp::forward_batch`] that also returns the head's own hyper state at the wanted rows,
    /// `[wanted.len(), streams * hidden]`, as its layer leaves it: what [`Mtp::forward_further`]
    /// reads in place of the model's.
    pub fn forward_rows(
        &self,
        h: &Array,
        embedded: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        wanted: &[usize],
    ) -> Result<Option<(Array, Array)>> {
        let input = self.fuse(h, embedded)?;
        let (x, back) = self.before_attention.mix(&input)?;
        let back = back.ok_or_else(|| Error::new("the head's hyper-connection adds its branch back"))?;
        let mixed = self.attention.forward_batch(&x, batch.positions()?, batch, cache, &self.cache)?;
        if wanted.is_empty() {
            return Ok(None);
        }
        // the rest for the wanted rows alone: of a prompt's piece that is its last position
        let wanted: Vec<i32> = wanted.iter().map(|&row| row as i32).collect();
        let rows = batch.sample_rows()?.take(&Array::from_i32(&wanted, &[wanted.len() as i32])?, 0)?;
        let whole = wanted.len() as i32 == input.shape()[0];
        let row = |array: &Array| match whole {
            true => Ok(array.clone()),
            false => array.take(&rows, 0),
        };
        Ok(Some(self.after_attention(&row(&input)?, &row(&mixed)?, &row(&back)?)?))
    }

    /// The layer from its attention's output on: the experts, and the mix of the streams the
    /// model's output head reads. Returns that stream and the hyper state the layer leaves.
    fn after_attention(&self, input: &Array, mixed: &Array, back: &Array) -> Result<(Array, Array)> {
        let (h, normed) = self.before_attention.add(input, mixed, back, Some(&self.before_experts))?;
        let normed = normed.ok_or_else(|| Error::new("a hyper-connection's add gave no norm"))?;
        let (x, back) = self.before_experts.mix_normed(&normed)?;
        let back = back.ok_or_else(|| Error::new("the head's hyper-connection adds its branch back"))?;
        let branch = self.experts.forward(&x)?;
        let (state, normed) = self.before_experts.add(&h, &branch, &back, Some(&self.mixer))?;
        let normed = normed.ok_or_else(|| Error::new("a hyper-connection's add gave no norm"))?;
        Ok((self.mixer.mix_normed(&normed)?.0, state))
    }

    /// The head from its own output, one position further for every sequence of `batch`, which
    /// has one token each: `state` is the head's hyper state at the position before, `[sequences,
    /// streams * hidden]` ([`Mtp::forward_rows`], or this function's own), in place of the
    /// model's there, and `embedded` the embedding of the token the head proposed from it. The
    /// positions are `depth` beyond those the model has read. Returns the stream the model's
    /// output head reads, whose scores are those of the token after, and the hyper state for the
    /// next position.
    ///
    /// The head's keys and values are written at the batch's positions, for the positions after
    /// them to read; the model's own pass over those positions writes them again, from its own
    /// hyper state. The block keys and the scorer's state are left as they are.
    pub fn forward_further(
        &self,
        state: &Array,
        embedded: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        depth: usize,
    ) -> Result<(Array, Array)> {
        let input = self.fuse(state, embedded)?;
        let (x, back) = self.before_attention.mix(&input)?;
        let back = back.ok_or_else(|| Error::new("the head's hyper-connection adds its branch back"))?;
        let mixed = self.attention.forward_further(&x, batch, cache, &self.cache, depth as i32)?;
        self.after_attention(&input, &mixed, &back)
    }

    /// The entries of the batch's cache the head writes.
    pub fn entries(&self) -> [usize; 3] {
        [self.cache.attention, self.cache.blocks, self.cache.tail]
    }
}

impl Parameters for Mtp {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.embedding_norm.parameters_under("pre_fc_norm_embedding", visit);
        self.hidden_norm.parameters_under("pre_fc_norm_hidden", visit);
        self.embedding_proj.parameters_under("fc_embedding", visit);
        self.hidden_proj.parameters_under("fc_hidden", visit);
        self.attention.parameters_under("layers.0.self_attn", visit);
        self.experts.parameters_under("layers.0.mlp", visit);
        self.before_attention.parameters_under("layers.0.attn_hyper_connection", visit);
        self.before_experts.parameters_under("layers.0.mlp_hyper_connection", visit);
        self.mixer.parameters_under("hyper_connection_mixer", visit);
    }
}
