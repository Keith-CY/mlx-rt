//! Attention over selected blocks: causal attention with grouped keys and values and a gated
//! output, as Qwen3.5's, and a scorer that picks, for a query with more than a budget of positions
//! before it, the blocks of positions it reads.
//!
//! After `Qwen4ExpAttention` and `Qwen4ExpQSAIndexer` of the reference implementation (mlx-vlm,
//! `mlx_vlm/models/qwen4_exp/language.py`; MIT license, Copyright Prince Canuma and
//! contributors, https://github.com/Blaizzy/mlx-vlm).
//!
//! # What the scorer keeps
//!
//! Every position has a scorer key. The keys of every `ratio` consecutive positions, counted from
//! the start of the sequence, make a block: their mean in float32, normalized, and turned by the
//! position of the block's first token. A block's key depends on nothing after the block's last
//! position, so it is written once, when a step reads that position, as a row beside the
//! attention's keys and values ([`LayerCache::Rows`](mlx_rt::serve::LayerCache::Rows)): it goes
//! where its cache block goes, shared with a prefix or written to disk. The scorer keys of the
//! positions after the last complete block, fewer than `ratio`, are the layer's state.
//!
//! # What a query reads
//!
//! A query at position `p` has `(p + 1) / ratio` complete blocks before it or ending with it. It
//! reads the positions of its `budget / ratio` best-scoring blocks, and the positions after its
//! last complete block up to its own. With no more complete blocks than it may read, that is
//! every position up to its own; so a step whose sequences all end within `budget + ratio - 1`
//! positions is plain causal attention, and scores nothing.
use crate::profile::mark;
use mlx_rt::serve::{Attend, Batch, CacheView, GroupRead, SelectedGroups};
use mlx_rt::{concatenate, where_, Array, Compiled, Dtype, Error, Linear, Parameters, Params, Result};

use super::config::Config;
use super::hyper::{fused, Fused, Norm};
use super::lastkv::{lastkv_consumer_attend, xh_combine, xh_dual_q, ConsumerAdapter, LastKvConfig};
use super::load::Layout;
use super::places::Rotary;

/// Where a layer's parts are in the batch's cache.
#[derive(Clone, Copy, Debug)]
pub struct QsaCache {
    /// The keys and values
    pub attention: usize,
    /// The block keys, a row for every `ratio` positions
    pub blocks: usize,
    /// The scorer keys after the last complete block
    pub tail: usize,
}

/// Runtime LastKV binding attached to a consumer QSA layer (`L3, L7, ..., L39`) pointing to its
/// shared donor layer (`L27`) inside the batch's cache.
pub struct QsaLastKv {
    pub config: LastKvConfig,
    pub adapter: ConsumerAdapter,
    pub donor_attention: usize,
}

pub struct Qsa {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: Norm,
    k_norm: Norm,
    /// `hidden -> (scorer_heads + 1) * scorer_dim`: the scorer's queries, then its key
    index_proj: Linear,
    index_q_norm: Norm,
    index_k_norm: Norm,
    heads: i32,
    kv_heads: i32,
    rotary: Rotary,
    scale: f32,
    scorer_heads: i32,
    scorer_dim: i32,
    /// The positions of a block
    ratio: i32,
    /// The most blocks a query reads
    top: i32,
    dtype: Dtype,
    /// How the selected keys and values are read
    pub read: GroupRead,
    /// `x * sigmoid(gate)`
    gated: Compiled,
    /// Present only on LastKV consumer layers (`10L -> 1L` shared global KV)
    pub lastkv: Option<QsaLastKv>,
}

/// What the tokens of a pass selected, for checks against another implementation
/// ([`Qsa::forward_probed`]).
#[derive(Default)]
pub struct Selection {
    /// The score of a token's last selected block less that of the best one left out, float32
    /// `[tokens]`: infinite for a token that leaves no block out
    pub gap: Option<Array>,
    /// The blocks each token selected, int32 `[tokens, top]` in no order, -1 where it has fewer;
    /// nothing but -1 for the tokens of a span that reads every position up to its own
    pub blocks: Option<Array>,
}

impl Qsa {
    pub(crate) fn load(params: &Params, config: &Config, dtype: Dtype, layout: Layout, fused: &Fused) -> Result<Qsa> {
        let scorer = params.sub("indexer");
        let norm = |params: Params, dims: i32| Norm::load(&params, dims, None, config.norm_eps, layout, fused);
        Ok(Qsa {
            q_proj: Linear::load(&params.sub("q_proj"))?,
            k_proj: Linear::load(&params.sub("k_proj"))?,
            v_proj: Linear::load(&params.sub("v_proj"))?,
            o_proj: Linear::load(&params.sub("o_proj"))?,
            q_norm: norm(params.sub("q_norm"), config.head_dim)?,
            k_norm: norm(params.sub("k_norm"), config.head_dim)?,
            index_proj: Linear::load(&scorer.sub("index_qk_proj"))?,
            index_q_norm: norm(scorer.sub("q_layernorm"), config.scorer_dim)?,
            index_k_norm: norm(scorer.sub("k_layernorm"), config.scorer_dim)?,
            heads: config.heads,
            kv_heads: config.kv_heads,
            rotary: Rotary::new(config.rope_dims(), config.rope_base, config.rope_sections)?,
            scale: (config.head_dim as f32).powf(-0.5),
            scorer_heads: config.scorer_heads,
            scorer_dim: config.scorer_dim,
            ratio: config.scorer_ratio,
            top: config.top_blocks(),
            dtype,
            read: GroupRead::Auto,
            gated: Compiled::shapeless(|inputs| Ok(vec![inputs[0].mul(&inputs[1].sigmoid()?)?]))?,
            lastkv: None,
        })
    }

    /// Binds this QSA layer as a LastKV consumer reading global history from `donor_attention`.
    pub(crate) fn set_lastkv(&mut self, config: LastKvConfig, adapter: ConsumerAdapter, donor_attention: usize) {
        self.lastkv = Some(QsaLastKv { config, adapter, donor_attention });
    }

    /// The shape of the layer's state for one sequence: the scorer keys after the last complete
    /// block, of which there are fewer than a block has positions.
    pub(crate) fn tail_shape(&self) -> Vec<i32> {
        vec![(self.ratio - 1).max(1), self.scorer_dim]
    }

    /// The shape of a block's key.
    pub(crate) fn block_shape(&self) -> Vec<i32> {
        vec![self.scorer_dim]
    }

    /// The most positions a query reads: those of its blocks and those after its last complete
    /// block, itself included.
    fn width(&self) -> i32 {
        self.top * self.ratio + self.ratio - 1
    }

    /// The keys of the `complete` blocks from the `first` of span `span`'s sequence, `[complete, 1,
    /// dim]`, turned: a block is at the place of its first token.
    fn turn_blocks(&self, keys: &Array, batch: &Batch, span: usize, first: i32, complete: i32) -> Result<Array> {
        if !batch.placed() {
            let places = Array::arange(first as f64, (first + complete) as f64, 1.0, Dtype::Int32)?;
            return self.rotary.turn(keys, &places, None, self.ratio as f32);
        }
        let at: Vec<[i32; 3]> = (first..first + complete).map(|block| batch.place(span, block * self.ratio)).collect();
        let places = Array::from_i32(&at.iter().map(|at| at[0]).collect::<Vec<_>>(), &[complete])?;
        let axes = match at.iter().any(|at| at[0] != at[1] || at[0] != at[2]) {
            true => Some(Array::from_i32(&at.concat(), &[complete, 3])?),
            false => None,
        };
        self.rotary.turn(keys, &places, axes.as_ref(), 1.0)
    }

    /// `rows`, `[n, dim]` with `n` at most the state's rows, as the state of one sequence.
    fn as_tail(&self, rows: Option<&Array>) -> Result<Array> {
        let shape = self.tail_shape();
        let have = rows.map_or(0, |rows| rows.shape()[0]);
        let rest = || Array::zeros(&[shape[0] - have, shape[1]], self.dtype);
        match rows {
            None => rest()?.expand_dims(0),
            Some(rows) if have == shape[0] => rows.expand_dims(0),
            Some(rows) => concatenate(&[rows, &rest()?], 0)?.expand_dims(0),
        }
    }

    /// Writes the keys of the blocks the step completes and the state after it, and the states
    /// inside the spans where the batcher keeps them. `fresh` has the scorer key of every token
    /// of the step, `[tokens, dim]`.
    fn keep_scorer_keys(&self, fresh: &Array, batch: &Batch, cache: &mut CacheView<'_>, at: &QsaCache) -> Result<()> {
        let [tails]: [Array; 1] =
            cache.state(at.tail)?.try_into().map_err(|_| Error::new("a scorer keeps one array of state"))?;
        let spans = batch.spans();
        let mut after = Vec::with_capacity(spans.len());
        for (i, span) in spans.iter().enumerate() {
            let (start, len) = (span.start as i32, span.len as i32);
            // the keys since the last complete block: those kept, then this step's
            let kept = span.position % self.ratio;
            let own = match spans.len() {
                1 => fresh.clone(),
                _ => fresh.range(0, start..start + len)?,
            };
            let keys = match kept {
                0 => own,
                _ => concatenate(&[&tails.at(0, i as i32)?.range(0, ..kept)?, &own], 0)?,
            };
            let complete = (kept + len) / self.ratio;
            if complete > 0 {
                let first = span.position / self.ratio;
                let blocks =
                    keys.range(0, ..complete * self.ratio)?.reshape(&[complete, self.ratio, self.scorer_dim])?;
                // the mean in float32, rounded to the keys' type as the reference rounds it
                let mean = blocks.astype(Dtype::Float32)?.mean(Some(1), false)?.astype(self.dtype)?;
                let normed = self.index_k_norm.forward(&mean)?.reshape(&[complete, 1, self.scorer_dim])?;
                let rows =
                    self.turn_blocks(&normed, batch, i, first, complete)?.reshape(&[complete, self.scorer_dim])?;
                cache.set_rows_of(at.blocks, i, first, &rows)?;
            }
            let rest = kept + len - complete * self.ratio;
            after.push(match rest {
                0 => self.as_tail(None)?,
                // a copy, so the state does not keep the step's projection alive
                _ => self.as_tail(Some(&keys.range(0, complete * self.ratio..)?.contiguous()?))?,
            });
            for &tokens in &span.keep {
                // the state after `tokens` of the span's tokens: the keys since the block before
                let end = kept + tokens as i32;
                let rest = end % self.ratio;
                let state = match rest {
                    0 => self.as_tail(None)?,
                    _ => self.as_tail(Some(&keys.range(0, end - rest..end)?.contiguous()?))?,
                };
                cache.keep_state(at.tail, i, tokens, vec![state])?;
            }
        }
        let state = match after.len() {
            1 => after.remove(0),
            _ => concatenate(&after.iter().collect::<Vec<_>>(), 0)?,
        };
        cache.set_state(at.tail, vec![state])
    }

    /// The blocks each token of span `span` reads besides the positions after its last complete
    /// block, int32 `[tokens, top]` with -1 where a token has fewer: its best-scoring blocks among
    /// those complete by its own position. `None` for a span that ends within the positions every
    /// query reads whole: its tokens read every position up to their own. `queries` has the
    /// scorer queries of the span's tokens, `[tokens, scorer_heads, dim]`, `positions` their
    /// positions, `[tokens]`, and `places` where the rotary encoding has them (`[tokens]`, and
    /// `[tokens, 3]` for a step with tokens placed on several axes).
    #[allow(clippy::too_many_arguments)]
    fn select(
        &self,
        queries: &Array,
        positions: &Array,
        places: (&Array, Option<&Array>),
        batch: &Batch,
        span: usize,
        cache: &CacheView<'_>,
        at: &QsaCache,
        gap: Option<&mut Vec<Array>>,
    ) -> Result<Option<Array>> {
        let s = &batch.spans()[span];
        let end = s.position + s.len as i32;
        self.select_among(queries, positions, places, batch, span, cache, at, end, gap)
    }

    /// [`Qsa::select`] among the blocks complete within the sequence's first `end` positions,
    /// whose keys the cache has: every block the span's tokens may read, but for tokens at
    /// positions whose blocks are not written ([`Qsa::forward_further`]).
    #[allow(clippy::too_many_arguments)]
    fn select_among(
        &self,
        queries: &Array,
        positions: &Array,
        places: (&Array, Option<&Array>),
        batch: &Batch,
        span: usize,
        cache: &CacheView<'_>,
        at: &QsaCache,
        end: i32,
        gap: Option<&mut Vec<Array>>,
    ) -> Result<Option<Array>> {
        let len = batch.spans()[span].len as i32;
        let own = positions.reshape(&[len, 1])?;
        let none = Array::scalar(-1i32)?;
        if end <= self.width() {
            if let Some(gap) = gap {
                gap.push(Array::full(&[len], f32::INFINITY)?);
            }
            return Ok(None);
        }
        let blocks = end / self.ratio;
        let keys = cache.rows(at.blocks, span, 0..blocks)?;
        // scored in float32: which blocks are picked is a discrete choice, which rounding flips
        let queries = self.rotary.turn(&self.index_q_norm.forward(queries)?, places.0, places.1, 1.0)?;
        let queries = queries.astype(Dtype::Float32)?.transpose_axes(&[1, 0, 2])?; // [heads, tokens, dim]
        let scores = queries.matmul(&keys.astype(Dtype::Float32)?.transpose()?)?; // [heads, tokens, blocks]
        let zero = Array::scalar(0.0f32)?;
        let root = Array::scalar((self.scorer_dim as f64).sqrt() as f32)?;
        let scores = scores.maximum(&zero)?.sum(Some(0), false)?.div(&root)?;
        // a query picks among the blocks complete by its own position
        let ratio = Array::scalar(self.ratio)?;
        let complete = own.add(&Array::scalar(1i32)?)?.floor_divide(&ratio)?; // [tokens, 1]
        let ids = Array::arange(0.0, blocks as f64, 1.0, Dtype::Int32)?.reshape(&[1, blocks])?;
        let scores = where_(&ids.lt(&complete)?, &scores, &Array::scalar(f32::NEG_INFINITY)?)?;
        if let Some(gap) = gap {
            // the score of the last block picked less that of the best left out: infinite for a
            // query with no block left out
            let sorted = scores.sort(-1)?;
            let last = sorted.slice_axis(-1, blocks - self.top, blocks - self.top + 1, 1)?;
            let next = match blocks > self.top {
                true => sorted.slice_axis(-1, blocks - self.top - 1, blocks - self.top, 1)?,
                false => Array::full(&[len, 1], f32::NEG_INFINITY)?,
            };
            gap.push(last.sub(&next)?.reshape(&[-1])?);
        }
        let picked = scores.argpartition(blocks - self.top, -1)?.slice_axis(-1, blocks - self.top, blocks, 1)?;
        let picked = picked.astype(Dtype::Int32)?;
        Ok(Some(where_(&picked.lt(&complete)?, &picked, &none)?))
    }

    /// The layer for the flat tokens of a batch: `x` is `[tokens, hidden]`, `positions`
    /// `[tokens]`; the keys and values, the block keys and the scorer's state go to the batch's
    /// cache at `at`.
    pub fn forward_batch(
        &self,
        x: &Array,
        positions: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        at: &QsaCache,
    ) -> Result<Array> {
        self.forward_probed(x, positions, batch, cache, at, None)
    }

    /// [`Qsa::forward_batch`] that also tells what each token selected ([`Selection`]). Nothing
    /// is told (`told` stays empty) when every span of the batch reads all its positions.
    pub fn forward_probed(
        &self,
        x: &Array,
        positions: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        at: &QsaCache,
        mut told: Option<&mut Selection>,
    ) -> Result<Array> {
        let tokens = x.shape()[0];
        let halves = self.q_proj.forward(x)?.reshape(&[tokens, self.heads, -1])?.split(2, -1)?;
        let [queries, gate]: [Array; 2] =
            halves.try_into().map_err(|_| Error::new("the query projection did not split in two"))?;
        let gate = gate.reshape(&[tokens, -1])?;
        let queries = self.q_norm.forward(&queries)?;
        let keys = self.k_norm.forward(&self.k_proj.forward(x)?.reshape(&[tokens, self.kv_heads, -1])?)?;
        let values = self.v_proj.forward(x)?.reshape(&[tokens, self.kv_heads, -1])?;
        // where the rotary encoding has the tokens: their positions, but for a sequence with an
        // image before or in the step
        let (places, axes) = (batch.places()?, batch.place_axes()?);
        let queries = self.rotary.turn(&queries, places, axes, 1.0)?;
        let keys = self.rotary.turn(&keys, places, axes, 1.0)?;
        for built in [&queries, &keys, &values, &gate] {
            mark("attention: projections", built)?;
        }

        let scorer = self.index_proj.forward(x)?.reshape(&[tokens, self.scorer_heads + 1, self.scorer_dim])?;
        let parts = scorer.split_at(&[self.scorer_heads], 1)?;
        let [scorer_queries, scorer_keys]: [Array; 2] =
            parts.try_into().map_err(|_| Error::new("the scorer's projection did not split in two"))?;
        self.keep_scorer_keys(&scorer_keys.reshape(&[tokens, self.scorer_dim])?, batch, cache, at)?;

        let spans = batch.spans();
        if let Some(lkv) = &self.lastkv {
            // Write this step's own K/V into the consumer's local cache via attend so the paged
            // pool holds the latest positions for own-window reads without breaking batcher invariants.
            let _ = cache.attend(at.attention, &queries, &keys, &values, &Attend::new(self.scale))?;
            let mut span_outs = Vec::with_capacity(spans.len());
            for (i, span) in spans.iter().enumerate() {
                let start = span.start as i32;
                let len = span.len as i32;
                let q_s = queries.slice_axis(0, start, start + len, 1)?;
                let g_s = gate.slice_axis(0, start, start + len, 1)?;
                let end_pos = span.position + len;
                let q_positions: Vec<i32> = (span.position..end_pos).collect();
                let donor_end = if lkv.adapter.donor_after_consumer { span.position } else { end_pos };
                let (k_own, v_own) = cache.read_kv_span(at.attention, i, 0..end_pos)?;
                let own_positions: Vec<i32> = (0..end_pos).collect();
                let (k_don, v_don) = cache.read_kv_span(lkv.donor_attention, i, 0..donor_end)?;
                let donor_positions: Vec<i32> = (0..donor_end).collect();
                let (q_hi0, q_hi1) = xh_dual_q(&q_s, &lkv.adapter, false)?;
                let (out_own, out_hi0, out_hi1) = lastkv_consumer_attend(
                    &q_s,
                    &q_hi0,
                    &q_hi1,
                    &k_own,
                    &v_own,
                    &k_don,
                    &v_don,
                    &q_positions,
                    &own_positions,
                    &donor_positions,
                    span.position,
                    lkv.config.prev_chunk_mode,
                    lkv.config.chunk_size,
                    lkv.config.sink_tokens,
                    lkv.adapter.donor_after_consumer,
                    lkv.adapter.alpha_k,
                    lkv.adapter.alpha_v,
                    self.scale,
                )?;
                let combined = xh_combine(&out_own, &out_hi0, &out_hi1, &q_s, &g_s, &lkv.adapter, None)?;
                span_outs.push(combined.reshape(&[len, -1])?.astype(self.dtype)?);
            }
            let mixed = match span_outs.len() {
                1 => span_outs.remove(0),
                _ => concatenate(&span_outs.iter().collect::<Vec<_>>(), 0)?,
            };
            mark("attention: read", &mixed)?;
            return self.o_proj.forward(&mixed);
        }
        let options = Attend::new(self.scale);
        let selecting = spans.iter().any(|span| span.position + span.len as i32 > self.width());
        let mixed = match selecting {
            false => cache.attend(at.attention, &queries, &keys, &values, &options)?,
            true => {
                let mut rows = Vec::with_capacity(spans.len());
                let mut every = Vec::with_capacity(spans.len());
                let mut gaps = told.as_ref().map(|_| Vec::new());
                for (i, span) in spans.iter().enumerate() {
                    let range = span.start as i32..(span.start + span.len) as i32;
                    let (q, p, place, axis) = match spans.len() {
                        1 => (scorer_queries.clone(), positions.clone(), places.clone(), axes.cloned()),
                        _ => (
                            scorer_queries.range(0, range.clone())?,
                            positions.range(0, range.clone())?,
                            places.range(0, range.clone())?,
                            axes.map(|axes| axes.range(0, range)).transpose()?,
                        ),
                    };
                    let picked = self.select(&q, &p, (&place, axis.as_ref()), batch, i, cache, at, gaps.as_mut())?;
                    every.push(picked.is_none());
                    rows.push(match picked {
                        Some(picked) => picked,
                        None => Array::full(&[span.len as i32, self.top], -1i32)?,
                    });
                }
                let listed = match rows.len() {
                    1 => rows.remove(0),
                    _ => concatenate(&rows.iter().collect::<Vec<_>>(), 0)?,
                };
                if let (Some(told), Some(gaps)) = (told.as_mut(), gaps) {
                    told.gap = Some(concatenate(&gaps.iter().collect::<Vec<_>>(), 0)?);
                    told.blocks = Some(listed.clone());
                }
                mark("attention: selection", &listed)?;
                let selected = SelectedGroups { groups: &listed, size: self.ratio, every: &every, read: self.read };
                cache.attend_groups(at.attention, &queries, &keys, &values, &options, &selected)?
            }
        };
        mark("attention: read", &mixed)?;
        self.o_proj.forward(&fused(&self.gated, &[&mixed.reshape(&[tokens, -1])?, &gate])?)
    }

    /// The layer for sequences read `depth` positions beyond what their steps have read, one
    /// token each, as a head does that goes on from its own output: `x` is `[sequences,
    /// hidden]`. The keys and values go to the batch's cache at `at`, at the batch's positions,
    /// where the calls for the positions after them read them; the block keys and the scorer's
    /// state are not written, so that the step that reads these positions finds them as the
    /// step before left them.
    ///
    /// A query picks its blocks among those the cache has keys for, the blocks complete before
    /// the first of the positions beyond, and reads every block completed since as well: at most
    /// `depth / ratio + 1` of them, none of which a step has scored.
    pub fn forward_further(
        &self,
        x: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        at: &QsaCache,
        depth: i32,
    ) -> Result<Array> {
        let tokens = x.shape()[0];
        let spans = batch.spans();
        if spans.len() as i32 != tokens || spans.iter().any(|span| span.len != 1 || span.position < depth) {
            return Err(Error::new("a head goes on one token at a time, from a position its sequence has read"));
        }
        let halves = self.q_proj.forward(x)?.reshape(&[tokens, self.heads, -1])?.split(2, -1)?;
        let [queries, gate]: [Array; 2] =
            halves.try_into().map_err(|_| Error::new("the query projection did not split in two"))?;
        let gate = gate.reshape(&[tokens, -1])?;
        let queries = self.q_norm.forward(&queries)?;
        let keys = self.k_norm.forward(&self.k_proj.forward(x)?.reshape(&[tokens, self.kv_heads, -1])?)?;
        let values = self.v_proj.forward(x)?.reshape(&[tokens, self.kv_heads, -1])?;
        let (places, axes) = (batch.places()?, batch.place_axes()?);
        let queries = self.rotary.turn(&queries, places, axes, 1.0)?;
        let keys = self.rotary.turn(&keys, places, axes, 1.0)?;
        let options = Attend::new(self.scale);
        let selecting = spans.iter().any(|span| span.position + 1 > self.width());
        let mixed = match selecting {
            false => cache.attend(at.attention, &queries, &keys, &values, &options)?,
            true => {
                let scorer = self.index_proj.forward(x)?.reshape(&[tokens, self.scorer_heads + 1, self.scorer_dim])?;
                let scorer_queries = scorer.range(1, ..self.scorer_heads)?;
                let positions = batch.positions()?;
                // the blocks completed since the last the cache has a key for, by span
                let since: Vec<Vec<i32>> = spans
                    .iter()
                    .map(|span| ((span.position - depth) / self.ratio..(span.position + 1) / self.ratio).collect())
                    .collect();
                let most = since.iter().map(Vec::len).max().unwrap_or(0);
                let mut rows = Vec::with_capacity(spans.len());
                let mut every = Vec::with_capacity(spans.len());
                for (i, span) in spans.iter().enumerate() {
                    let range = i as i32..i as i32 + 1;
                    let (q, p, place) = (
                        scorer_queries.range(0, range.clone())?,
                        positions.range(0, range.clone())?,
                        places.range(0, range.clone())?,
                    );
                    let axis = axes.map(|axes| axes.range(0, range)).transpose()?;
                    let known = span.position - depth;
                    let picked =
                        self.select_among(&q, &p, (&place, axis.as_ref()), batch, i, cache, at, known, None)?;
                    every.push(picked.is_none());
                    let picked = match picked {
                        Some(picked) => picked,
                        None => Array::full(&[1, self.top], -1i32)?,
                    };
                    rows.push(match most {
                        0 => picked,
                        _ => {
                            let mut more = since[i].clone();
                            more.resize(most, -1);
                            concatenate(&[&picked, &Array::from_i32(&more, &[1, most as i32])?], 1)?
                        }
                    });
                }
                let listed = match rows.len() {
                    1 => rows.remove(0),
                    _ => concatenate(&rows.iter().collect::<Vec<_>>(), 0)?,
                };
                let selected = SelectedGroups { groups: &listed, size: self.ratio, every: &every, read: self.read };
                cache.attend_groups(at.attention, &queries, &keys, &values, &options, &selected)?
            }
        };
        self.o_proj.forward(&fused(&self.gated, &[&mixed.reshape(&[tokens, -1])?, &gate])?)
    }
}

impl Parameters for Qsa {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.q_proj.parameters_under("q_proj", visit);
        self.k_proj.parameters_under("k_proj", visit);
        self.v_proj.parameters_under("v_proj", visit);
        self.o_proj.parameters_under("o_proj", visit);
        self.q_norm.parameters_under("q_norm", visit);
        self.k_norm.parameters_under("k_norm", visit);
        self.index_proj.parameters_under("indexer.index_qk_proj", visit);
        self.index_q_norm.parameters_under("indexer.q_layernorm", visit);
        self.index_k_norm.parameters_under("indexer.k_layernorm", visit);
    }
}
