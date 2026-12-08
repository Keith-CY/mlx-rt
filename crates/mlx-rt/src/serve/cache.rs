//! The KV cache in blocks, the batch of one step, and attention over both.
use std::cell::OnceCell;
use std::ops::Range;
use std::rc::Rc;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::fast::{scaled_dot_product_attention, scaled_dot_product_attention_with_sinks, Mask};
use crate::ops::where_;
use crate::quant::{dequantize, quantize, Quantization};
use crate::shape::concatenate;

use super::blocks::Blocks;
use super::name::BlockName;
use super::paged::{self, PagedKv, PagedOptions};

/// What one layer of a model keeps between steps, as the model declares it
/// ([`BatchModel::layers`](super::BatchModel::layers)).
#[derive(Clone, Debug, PartialEq)]
pub enum LayerCache {
    /// Keys and values of every position, in blocks. With a window, positions older than that
    /// are not attended to.
    Attention { kv_heads: i32, head_dim: i32, dtype: Dtype, window: Option<i32> },
    /// A state of fixed size per sequence, such as a recurrent layer's memory or a convolution's
    /// last inputs: one array per entry of `shapes`, each of that shape for one sequence.
    State { shapes: Vec<Vec<i32>>, dtype: Dtype },
    /// Nothing.
    None,
}

/// The options of one attention layer, for [`CacheView::attend`].
#[derive(Clone, Copy, Debug)]
pub struct Attend<'a> {
    /// What the scores are multiplied by, usually `1 / sqrt(head_dim)`
    pub scale: f32,
    /// One learned score per query head, `[heads]`, that takes part in every softmax as a key
    /// without a value ([`scaled_dot_product_attention_with_sinks`])
    pub sinks: Option<&'a Array>,
    /// Scores are capped to `cap * tanh(score / cap)` before the softmax
    pub soft_cap: Option<f32>,
    /// Whether the positions of one media span of a sequence ([`BatchSequence::bidirectional`])
    /// see each other in both directions, as image tokens do in some vision-language models
    pub bidirectional: bool,
}

impl Attend<'_> {
    /// Plain causal attention with this scale.
    pub fn new(scale: f32) -> Attend<'static> {
        Attend { scale, sinks: None, soft_cap: None, bidirectional: false }
    }
}

/// One sequence's part of a [`Batch`], as given to [`Batch::push`].
#[derive(Clone, Debug)]
pub struct BatchSequence<'a> {
    /// The tokens this step reads, at least one
    pub tokens: &'a [u32],
    /// The position of the first of them: how many positions of the sequence are in the cache
    pub position: i32,
    /// The sequence's blocks, the `i`th holding positions `i * block_size` to
    /// `(i + 1) * block_size - 1`, enough for the tokens of this step. A block that a window has
    /// dropped can be anything; it is not read.
    pub table: &'a [u32],
    /// The sequence's row in the state pools of layers with a [`LayerCache::State`]
    pub slot: u32,
    /// Whether the state of `slot` is to start from zeros at this step: the sequence's first
    pub fresh: bool,
    /// Whether the model makes logits for the last token: the sequence picks its next token
    pub sample: bool,
    /// Ranges of positions that attend to each other in both directions (with
    /// [`Attend::bidirectional`]). A range must not be split across two steps.
    pub bidirectional: &'a [Range<i32>],
}

/// A sequence's place in the flat list of a step's tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    /// The first of its tokens in [`Batch::tokens`]
    pub start: usize,
    pub len: usize,
    /// The position of its first token in the sequence
    pub position: i32,
    /// Its row in the state pools
    pub slot: u32,
    /// Whether it has a row in [`Batch::sample_rows`]
    pub sample: bool,
    /// Where the state of its sequence is kept inside the span, for a snapshot: after this many of
    /// its tokens, in order, each between 1 and `len - 1` ([`Batch::keep_state`]). The model
    /// hands the state there to [`CacheView::keep_state`].
    pub keep: Vec<usize>,
}

/// The tokens of one step, of several sequences, flattened into one list.
///
/// Spans of one token are read through the paged attention kernel when they come before every
/// longer span (a decoding sequence); every other span is read by gathering its blocks into a
/// contiguous array first. The [`Batcher`](super::Batcher) puts the decoding sequences first.
#[derive(Debug)]
pub struct Batch {
    block_size: i32,
    tokens: Vec<u32>,
    positions: Vec<i32>,
    spans: Vec<Span>,
    tables: Vec<Vec<u32>>,
    fresh: Vec<bool>,
    bidirectional: Vec<Vec<Range<i32>>>,
    embeddings: Vec<(usize, Array)>,
    /// The token ids as an array not yet evaluated, in place of `tokens`
    token_array: Option<Array>,
    arrays: OnceCell<BatchArrays>,
}

#[derive(Debug)]
struct BatchArrays {
    tokens: Array,
    positions: Array,
    sample_rows: Array,
}

impl Batch {
    /// An empty batch for a cache of blocks of `block_size` positions.
    pub fn new(block_size: i32) -> Batch {
        Batch {
            block_size,
            tokens: Vec::new(),
            positions: Vec::new(),
            spans: Vec::new(),
            tables: Vec::new(),
            fresh: Vec::new(),
            bidirectional: Vec::new(),
            embeddings: Vec::new(),
            token_array: None,
            arrays: OnceCell::new(),
        }
    }

    /// Adds a sequence's tokens. An error for no tokens, a table too short for them, or a batch
    /// whose arrays were made already.
    pub fn push(&mut self, sequence: BatchSequence<'_>) -> Result<()> {
        let BatchSequence { tokens, position, table, slot, fresh, sample, bidirectional } = sequence;
        let end = position + tokens.len() as i32;
        if tokens.is_empty() || position < 0 {
            return Err(Error::new("a batch sequence of no tokens, or at a negative position"));
        }
        if (table.len() as i64) * (self.block_size as i64) < end as i64 {
            return Err(Error::new(format!(
                "a block table of {} blocks of {} for positions up to {end}",
                table.len(),
                self.block_size
            )));
        }
        if self.arrays.get().is_some() {
            return Err(Error::new("a sequence added to a batch whose arrays were made already"));
        }
        self.spans.push(Span { start: self.tokens.len(), len: tokens.len(), position, slot, sample, keep: Vec::new() });
        self.tokens.extend_from_slice(tokens);
        self.positions.extend(position..end);
        let needed = ((end + self.block_size - 1) / self.block_size) as usize;
        self.tables.push(table[..needed].to_vec());
        self.fresh.push(fresh);
        self.bidirectional.push(bidirectional.to_vec());
        Ok(())
    }

    /// Asks the model for the state of span `span`'s sequence after `after` of the span's tokens,
    /// each between 1 and the span's length less one, in order: snapshots inside a prompt's chunk,
    /// read in the same pass as the rest of it ([`Span::keep`]).
    pub fn keep_state(&mut self, span: usize, after: &[usize]) -> Result<()> {
        let Some(s) = self.spans.get_mut(span) else {
            return Err(Error::new(format!("span {span} of a batch of {}", self.spans.len())));
        };
        if after.windows(2).any(|pair| pair[0] >= pair[1]) || after.iter().any(|&n| n == 0 || n >= s.len) {
            return Err(Error::new(format!("states kept after {after:?} of a span of {} tokens", s.len)));
        }
        s.keep = after.to_vec();
        Ok(())
    }

    /// Gives the tokens of span `span` from its `at`th on the input embeddings `rows`,
    /// `[count, hidden]`, in place of their token's embedding: what an encoder made for the
    /// placeholder tokens of an image or a sound.
    pub fn add_embeddings(&mut self, span: usize, at: usize, rows: Array) -> Result<()> {
        let Some(s) = self.spans.get(span) else {
            return Err(Error::new(format!("span {span} of a batch of {}", self.spans.len())));
        };
        let count = rows.shape().first().copied().unwrap_or(0) as usize;
        if rows.ndim() != 2 || at + count > s.len {
            return Err(Error::new(format!("embeddings of shape {:?} at {at} of a span of {}", rows.shape(), s.len)));
        }
        self.embeddings.push((s.start + at, rows));
        Ok(())
    }

    /// The input embeddings given with [`Batch::add_embeddings`], by the index of their first token
    /// in [`Batch::tokens`].
    pub fn embeddings(&self) -> &[(usize, Array)] {
        &self.embeddings
    }

    /// `embedded`, the token embeddings `[tokens, hidden]`, with the rows that have input
    /// embeddings replaced by them.
    pub fn with_embeddings(&self, embedded: &Array) -> Result<Array> {
        let mut out = embedded.clone();
        for (at, rows) in &self.embeddings {
            let dtype = out.dtype().ok_or_else(|| Error::new("embeddings without an element type"))?;
            let end = (*at + rows.shape()[0] as usize) as i32;
            out = out.with_range(0, *at as i32..end, &rows.astype(dtype)?)?;
        }
        Ok(out)
    }

    /// Takes the token ids from `tokens`, int32 `[tokens]`, instead of the values pushed: the
    /// tokens of a step whose results are not read yet.
    pub(crate) fn set_token_array(&mut self, tokens: Array) {
        self.token_array = Some(tokens);
        self.arrays = OnceCell::new();
    }

    /// The number of tokens.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    /// Whether some sequence reads more than one token: a step with a prompt in it, where yield
    /// points between layers are worth their cost.
    pub fn has_prompt(&self) -> bool {
        self.spans.iter().any(|span| span.len > 1)
    }

    /// The token ids as they are on the host.
    pub fn token_ids(&self) -> &[u32] {
        &self.tokens
    }

    /// The token ids, int32 `[tokens]`.
    pub fn tokens(&self) -> Result<&Array> {
        Ok(&self.arrays()?.tokens)
    }

    /// The position of every token in its sequence, int32 `[tokens]`: what rotary encodings take.
    pub fn positions(&self) -> Result<&Array> {
        Ok(&self.arrays()?.positions)
    }

    /// The index in [`Batch::tokens`] of the last token of every span that samples, int32
    /// `[sampling spans]`: the rows of the hidden states to make logits of.
    pub fn sample_rows(&self) -> Result<&Array> {
        Ok(&self.arrays()?.sample_rows)
    }

    /// How many spans sample.
    pub fn samples(&self) -> usize {
        self.spans.iter().filter(|span| span.sample).count()
    }

    fn arrays(&self) -> Result<&BatchArrays> {
        if let Some(arrays) = self.arrays.get() {
            return Ok(arrays);
        }
        let ids: Vec<i32> = self.tokens.iter().map(|&t| t as i32).collect();
        let rows: Vec<i32> =
            self.spans.iter().filter(|span| span.sample).map(|span| (span.start + span.len - 1) as i32).collect();
        let tokens = match &self.token_array {
            Some(tokens) => tokens.clone(),
            None => Array::from_i32(&ids, &[ids.len() as i32])?,
        };
        let arrays = BatchArrays {
            tokens,
            positions: Array::from_i32(&self.positions, &[self.positions.len() as i32])?,
            sample_rows: Array::from_i32(&rows, &[rows.len() as i32])?,
        };
        Ok(self.arrays.get_or_init(|| arrays))
    }

    /// The number of leading spans of one token.
    fn decoding(&self) -> usize {
        self.spans.iter().take_while(|span| span.len == 1).count()
    }
}

/// One layer's arrays in the cache.
enum Pool {
    Attention { keys: Kv, values: Kv },
    State(States),
    None,
}

/// The keys or the values of one attention layer, `[blocks, kv_heads, block_size, head_dim]`:
/// in the layer's element type, or packed in 8 bits ([`PagedCache::with_quantization`]).
enum Kv {
    Plain(Array),
    /// `packed` `[blocks, kv_heads, block_size, head_dim / 4]` uint32; `scales` and `biases`
    /// `[blocks, kv_heads, block_size, head_dim / group_size]` in the layer's element type
    Packed {
        packed: Array,
        scales: Array,
        biases: Array,
        group_size: i32,
    },
}

impl Kv {
    fn zeros(
        blocks: i32,
        kv_heads: i32,
        block_size: i32,
        head_dim: i32,
        dtype: Dtype,
        quantization: Option<Quantization>,
    ) -> Result<Kv> {
        // contiguous: a real buffer, which the first write can reuse, not one zero broadcast
        let zeros = |last: i32, dtype: Dtype| -> Result<Array> {
            Array::zeros(&[blocks, kv_heads, block_size, last], dtype)?.contiguous()
        };
        Ok(match quantization {
            None => Kv::Plain(zeros(head_dim, dtype)?),
            Some(q) => Kv::Packed {
                packed: zeros(head_dim * q.bits() / 32, Dtype::Uint32)?,
                scales: zeros(head_dim / q.group_size(), dtype)?,
                biases: zeros(head_dim / q.group_size(), dtype)?,
                group_size: q.group_size(),
            },
        })
    }

    fn arrays(&self) -> Vec<&Array> {
        match self {
            Kv::Plain(pool) => vec![pool],
            Kv::Packed { packed, scales, biases, .. } => vec![packed, scales, biases],
        }
    }

    fn arrays_mut(&mut self) -> Vec<&mut Array> {
        match self {
            Kv::Plain(pool) => vec![pool],
            Kv::Packed { packed, scales, biases, .. } => vec![packed, scales, biases],
        }
    }

    fn paged(&self) -> PagedKv<'_> {
        match self {
            Kv::Plain(pool) => PagedKv::Plain(pool),
            Kv::Packed { packed, scales, biases, group_size } => {
                PagedKv::Packed { packed, scales, biases, group_size: *group_size }
            }
        }
    }

    /// Writes `new`, `[tokens, kv_heads, head_dim]`, at the blocks and offsets of the tokens.
    fn write(&mut self, new: &Array, blocks: &Array, offsets: &Array, dtype: Dtype) -> Result<()> {
        let (tokens, kv_heads) = (new.shape()[0], new.shape()[1]);
        let new = new.astype(dtype)?;
        let parts = match self {
            Kv::Plain(_) => vec![new],
            Kv::Packed { group_size, .. } => {
                let (packed, scales, biases) =
                    quantize(&new, Quantization::Affine { group_size: *group_size, bits: 8 })?;
                let biases = biases.ok_or_else(|| Error::new("affine quantization without biases"))?;
                vec![packed, scales, biases]
            }
        };
        for (pool, part) in self.arrays_mut().into_iter().zip(parts) {
            let last = part.shape()[2];
            *pool = pool.scatter(&[blocks, offsets], &part.reshape(&[tokens, 1, kv_heads, 1, last])?, &[0, 2])?;
        }
        Ok(())
    }

    /// The blocks of `table`, `[blocks, kv_heads, block_size, head_dim]`, unpacked.
    fn gather(&self, table: &Array) -> Result<Array> {
        match self {
            Kv::Plain(pool) => pool.take(table, 0),
            Kv::Packed { packed, scales, biases, group_size } => dequantize(
                &packed.take(table, 0)?,
                &scales.take(table, 0)?,
                Some(&biases.take(table, 0)?),
                Quantization::Affine { group_size: *group_size, bits: 8 },
            ),
        }
    }
}

/// The state of one state layer, per slot: the row of the arrays that last wrote it.
///
/// There is no pool of every slot to write into. A step's new state is an array of a row per
/// span, which the model makes anyway ([`CacheView::set_state`]), and each slot keeps its row of
/// it. The next step of the same spans in the same order reads that array as it is; any other
/// step gathers the rows it needs. Writing the rows into a pool instead would copy the whole pool
/// at every step: MLX writes in place only into an array that nothing else in the step reads, and
/// a step reads the state before it writes it.
struct States {
    shapes: Vec<Vec<i32>>,
    dtype: Dtype,
    slots: Vec<Option<Row>>,
}

/// One slot's state: row `row` of `arrays`, one array per entry of the layer's shapes.
#[derive(Clone)]
struct Row {
    arrays: Rc<Vec<Array>>,
    row: i32,
}

impl States {
    fn new(shapes: &[Vec<i32>], dtype: Dtype, slots: u32) -> States {
        States { shapes: shapes.to_vec(), dtype, slots: vec![None; slots as usize] }
    }

    /// Every array held, once.
    fn arrays(&self) -> Vec<&Array> {
        let mut seen: Vec<*const Vec<Array>> = Vec::new();
        let mut arrays = Vec::new();
        for held in self.slots.iter().flatten() {
            if !seen.contains(&Rc::as_ptr(&held.arrays)) {
                seen.push(Rc::as_ptr(&held.arrays));
                arrays.extend(held.arrays.iter());
            }
        }
        arrays
    }

    fn zeros(&self, entry: usize) -> Result<Array> {
        let mut shape = vec![1];
        shape.extend(&self.shapes[entry]);
        Array::zeros(&shape, self.dtype)
    }

    /// Entry `entry` of the state of `slot`, `[1, ...shape]`: a view of its row, or zeros for a
    /// slot that holds none.
    fn row(&self, slot: u32, entry: usize) -> Result<Array> {
        match self.slots.get(slot as usize).and_then(Option::as_ref) {
            None => self.zeros(entry),
            Some(held) => {
                let array = &held.arrays[entry];
                match array.shape().first() == Some(&1) {
                    true => Ok(array.clone()),
                    false => array.range(0, held.row..held.row + 1),
                }
            }
        }
    }

    /// Copies out the rows of arrays whose other rows no slot holds any more, so that a step's
    /// array is not kept whole for the one or two sequences that have not been in a step since.
    fn compact(&mut self) -> Result<()> {
        for held in self.slots.iter_mut().flatten() {
            let rows = held.arrays.first().map_or(0, |array| array.shape()[0]);
            if rows > 1 && (Rc::strong_count(&held.arrays) as i32) < rows {
                let index = Array::from_i32(&[held.row], &[1])?;
                // a gather: a buffer of its own, where a slice would be a view of the whole
                let arrays = held.arrays.iter().map(|array| array.take(&index, 0)).collect::<Result<Vec<_>>>()?;
                *held = Row { arrays: Rc::new(arrays), row: 0 };
            }
        }
        Ok(())
    }
}

/// A KV cache in blocks, for many sequences at once, with the state of layers that keep one per
/// sequence.
///
/// Per attention layer, one pool of keys and one of values, `[blocks, kv_heads, block_size,
/// head_dim]` in the layer's element type; a block number names the same block in every layer.
/// Per state layer, the state of every slot, kept as described at [`States`]. Which blocks are free,
/// held or cached is kept here as well, with the names of full blocks for prefix sharing.
///
/// Writing a step's keys replaces each pool by the result of a scatter into it; when nothing else
/// holds the pool, MLX writes into its buffer instead of copying it, so a step costs what it
/// writes. Holding a pool's array elsewhere between steps (`arrays()` returns references, not
/// clones) would make every step copy it, and so would handing it to an evaluation that is still
/// running when the next step is built ([`PagedCache::state_arrays`]).
pub struct PagedCache {
    block_size: i32,
    layers: Vec<LayerCache>,
    pools: Vec<Pool>,
    blocks: Blocks,
    slots: u32,
    quantization: Option<Quantization>,
    /// States the model kept inside spans ([`CacheView::keep_state`]), until
    /// [`PagedCache::take_kept`]
    kept: Vec<Kept>,
}

/// The state of one state layer for one sequence, kept inside a span.
struct Kept {
    slot: u32,
    /// The position after the tokens it has seen
    at: usize,
    layer: usize,
    /// One array per entry of the layer's shapes, `[1, ...shape]`
    arrays: Vec<Array>,
}

impl PagedCache {
    /// A cache of `blocks` blocks of `block_size` positions for the layers `layers`, and state
    /// for `slots` sequences. The pools are made at once, zeroed.
    pub fn new(layers: Vec<LayerCache>, block_size: i32, blocks: u32, slots: u32) -> Result<PagedCache> {
        if block_size <= 0 || blocks == 0 {
            return Err(Error::new("a paged cache of no blocks, or of blocks of no positions"));
        }
        let pools: Result<Vec<Pool>> =
            layers.iter().map(|layer| make_pool(layer, block_size, blocks as i32, slots as i32, None)).collect();
        Ok(PagedCache {
            block_size,
            layers,
            pools: pools?,
            blocks: Blocks::new(blocks),
            slots,
            quantization: None,
            kept: Vec::new(),
        })
    }

    /// The cache with the keys and values of its attention layers packed in 8 bits, as MLX's
    /// affine quantization packs them along the head's features with a scale and a bias per
    /// group of `group_size` (`Quantization::Affine { group_size, bits: 8 }`, what mlx-lm's
    /// `QuantizedKVCache` keeps with `kv_bits=8`). A block takes `(8 + 2 * 16 / group_size) / 16`
    /// of the bytes of bfloat16: 0.53 with groups of 64. What is written is rounded to 256 levels
    /// per group, so attention reads keys and values close to those written but not equal: the
    /// model's outputs change. Decoding sequences read the packed blocks in the paged kernel when
    /// [`paged::supports_packed`] allows; prompt chunks unpack the blocks they gather. Made empty,
    /// as [`PagedCache::new`] makes it.
    pub fn with_quantization(self, quantization: Option<Quantization>) -> Result<PagedCache> {
        let Some(q) = quantization else { return Ok(self) };
        if !matches!(q, Quantization::Affine { bits: 8, group_size } if [32, 64, 128].contains(&group_size)) {
            return Err(Error::new(format!(
                "keys and values are packed in 8 bits with groups of 32, 64 or 128, not as {q:?}"
            )));
        }
        for layer in &self.layers {
            if let LayerCache::Attention { head_dim, .. } = layer {
                if head_dim % q.group_size() != 0 {
                    return Err(Error::new(format!("heads of {head_dim} features in groups of {}", q.group_size())));
                }
            }
        }
        let capacity = self.capacity() as i32;
        let pools: Result<Vec<Pool>> = self
            .layers
            .iter()
            .map(|layer| make_pool(layer, self.block_size, capacity, self.slots as i32, Some(q)))
            .collect();
        Ok(PagedCache { pools: pools?, quantization: Some(q), ..self })
    }

    /// How the keys and values are packed, if they are.
    pub fn quantization(&self) -> Option<Quantization> {
        self.quantization
    }

    pub fn block_size(&self) -> i32 {
        self.block_size
    }

    pub fn layers(&self) -> &[LayerCache] {
        &self.layers
    }

    /// The number of blocks in the pools.
    pub fn capacity(&self) -> u32 {
        self.blocks.capacity()
    }

    /// The number of state slots.
    pub fn slots(&self) -> u32 {
        self.slots
    }

    /// Bytes one block takes over all attention layers, keys and values.
    pub fn bytes_per_block(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| match layer {
                LayerCache::Attention { kv_heads, head_dim, dtype, .. } => {
                    let position = match self.quantization {
                        None => *head_dim as usize * dtype.size(),
                        Some(q) => {
                            let groups = (*head_dim / q.group_size()) as usize;
                            *head_dim as usize * q.bits() as usize / 8 + 2 * groups * dtype.size()
                        }
                    };
                    2 * (*kv_heads as usize) * (self.block_size as usize) * position
                }
                _ => 0,
            })
            .sum()
    }

    /// Bytes one slot takes over all state layers.
    pub fn bytes_per_slot(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| match layer {
                LayerCache::State { shapes, dtype } => {
                    shapes.iter().map(|shape| shape.iter().product::<i32>() as usize * dtype.size()).sum()
                }
                _ => 0,
            })
            .sum()
    }

    /// Bytes the pools take: the blocks, and the state of the slots that hold one (a slot holds
    /// none until a step writes it, nor after [`PagedCache::clear_state`]).
    pub fn bytes(&self) -> usize {
        self.bytes_per_block() * self.capacity() as usize + self.bytes_per_slot() * self.slots_in_use()
    }

    /// The slots that hold a state.
    pub fn slots_in_use(&self) -> usize {
        self.pools
            .iter()
            .find_map(|pool| match pool {
                Pool::State(states) => Some(states.slots.iter().filter(|slot| slot.is_some()).count()),
                _ => None,
            })
            .unwrap_or(0)
    }

    /// Blocks an allocation can take: free ones and cached ones.
    pub fn available(&self) -> usize {
        self.blocks.available()
    }

    /// Blocks held by some sequence.
    pub fn held(&self) -> usize {
        self.blocks.held()
    }

    /// Named blocks no sequence holds, kept for a later request that starts the same way.
    pub fn cached(&self) -> usize {
        self.blocks.cached()
    }

    /// A block for one sequence: a free one, else the least recently used cached one. `None` when
    /// every block is held.
    pub fn allocate(&mut self) -> Option<u32> {
        self.blocks.allocate()
    }

    /// One more sequence holds `block`, as when it shares a prefix.
    pub fn retain(&mut self, block: u32) {
        self.blocks.retain(block)
    }

    /// One sequence less holds `block`. Held by none, a named block is cached, any other is free.
    pub fn release(&mut self, block: u32) {
        self.blocks.release(block)
    }

    /// Names a full block, so that [`PagedCache::lookup`] finds it. False if another block has
    /// the name.
    pub fn set_name(&mut self, block: u32, name: BlockName) -> bool {
        self.blocks.set_name(block, name)
    }

    pub fn name(&self, block: u32) -> Option<BlockName> {
        self.blocks.name(block)
    }

    /// The block of that name, now held once more.
    pub fn lookup(&mut self, name: &BlockName) -> Option<u32> {
        self.blocks.lookup(name)
    }

    pub fn contains(&self, name: &BlockName) -> bool {
        self.blocks.contains(name)
    }

    /// Frees up to `count` cached blocks, least recently used first; returns them with their names.
    pub fn evict(&mut self, count: usize) -> Vec<(u32, BlockName)> {
        self.blocks.evict(count)
    }

    /// How many times a block has lost its name so far (taken by an allocation, or evicted).
    pub fn forgotten(&self) -> u64 {
        self.blocks.forgotten()
    }

    /// The cached blocks that would be evicted first.
    pub fn oldest_cached(&self, count: usize) -> Vec<(u32, BlockName)> {
        self.blocks.oldest_cached(count)
    }

    /// Makes the pools `blocks` blocks long, copying what they hold: done between steps, as it
    /// puts a second copy of the pools in memory while it runs.
    pub fn grow(&mut self, blocks: u32) -> Result<()> {
        let before = self.capacity();
        if blocks <= before {
            return Ok(());
        }
        let extra = (blocks - before) as i32;
        for pool in self.pools.iter_mut() {
            if let Pool::Attention { keys, values } = pool {
                for array in keys.arrays_mut().into_iter().chain(values.arrays_mut()) {
                    let mut shape = array.shape();
                    shape[0] = extra;
                    let dtype = array.dtype().ok_or_else(|| Error::new("a pool without an element type"))?;
                    *array = concatenate(&[array, &Array::zeros(&shape, dtype)?], 0)?;
                }
            }
        }
        self.blocks.grow(blocks);
        Ok(())
    }

    /// Makes the pools `blocks` blocks long, moving the blocks in use (held or cached) numbered
    /// `blocks` or more to free numbers below it, and copying what is left into new pools so that
    /// the old ones' memory goes. Returns the moves, `(from, to)`, for the block tables of the
    /// sequences that hold them. An error, and nothing changes, when more than `blocks` blocks are
    /// in use. Done between steps: it puts a copy of what stays next to the pools while it runs.
    pub fn shrink(&mut self, blocks: u32) -> Result<Vec<(u32, u32)>> {
        if blocks == 0 || blocks >= self.capacity() {
            return Ok(Vec::new());
        }
        let moves = self
            .blocks
            .shrink(blocks)
            .ok_or_else(|| Error::new(format!("{} blocks in use do not fit in {blocks}", self.blocks.used())))?;
        let from: Vec<i32> = moves.iter().map(|&(f, _)| f as i32).collect();
        let to: Vec<i32> = moves.iter().map(|&(_, t)| t as i32).collect();
        let (from, to) = (Array::from_i32(&from, &[from.len() as i32])?, Array::from_i32(&to, &[to.len() as i32])?);
        let keep = Array::arange(0.0, blocks as f64, 1.0, Dtype::Int32)?;
        for pool in &mut self.pools {
            if let Pool::Attention { keys, values } = pool {
                for array in keys.arrays_mut().into_iter().chain(values.arrays_mut()) {
                    if !moves.is_empty() {
                        let mut shape = array.shape();
                        shape[0] = moves.len() as i32;
                        shape.insert(1, 1);
                        let moved = array.take(&from, 0)?.reshape(&shape)?;
                        *array = array.scatter(&[&to], &moved, &[0])?;
                    }
                    // a gather: a new buffer of what stays, not a view of the old one
                    *array = array.take(&keep, 0)?;
                }
            }
        }
        Ok(moves)
    }

    /// Blocks held by a sequence or cached.
    pub fn used(&self) -> usize {
        self.blocks.used()
    }

    /// Makes room for the state of `slots` sequences.
    pub fn grow_slots(&mut self, slots: u32) -> Result<()> {
        if slots <= self.slots {
            return Ok(());
        }
        for pool in &mut self.pools {
            if let Pool::State(states) = pool {
                states.slots.resize(slots as usize, None);
            }
        }
        self.slots = slots;
        Ok(())
    }

    /// Forgets the state of `slot`, whose sequence has ended, so that its memory can go. The slot
    /// reads as zeros until it is written again.
    pub fn clear_state(&mut self, slot: u32) {
        for pool in &mut self.pools {
            if let Pool::State(states) = pool {
                if let Some(held) = states.slots.get_mut(slot as usize) {
                    *held = None;
                }
            }
        }
    }

    /// Every array of the pools, to evaluate at the end of a step.
    pub fn arrays(&self) -> Vec<&Array> {
        let mut arrays = Vec::new();
        for pool in &self.pools {
            match pool {
                Pool::Attention { keys, values } => arrays.extend(keys.arrays().into_iter().chain(values.arrays())),
                Pool::State(states) => arrays.extend(states.arrays()),
                Pool::None => {}
            }
        }
        arrays
    }

    /// The arrays of the state layers only, without the attention pools: what to evaluate with
    /// the tokens of a step that is sent to the GPU while the step before it still runs.
    ///
    /// An evaluation holds what it was given until all of it is done. A pool held so when the
    /// next step is built is not written in place by that step but copied whole, every step
    /// (with 256 blocks, 0.8 ms of a decoding step of Qwen3.5 9B). A step's pools are computed
    /// with its tokens anyway: every attention layer reads the pool it has just written.
    pub fn state_arrays(&self) -> Vec<&Array> {
        let mut arrays = Vec::new();
        for pool in &self.pools {
            if let Pool::State(states) = pool {
                arrays.extend(states.arrays());
            }
        }
        arrays
    }

    /// The arrays of one layer, to evaluate at a yield point after it.
    pub fn layer_arrays(&self, layer: usize) -> Vec<&Array> {
        match self.pools.get(layer) {
            Some(Pool::Attention { keys, values }) => keys.arrays().into_iter().chain(values.arrays()).collect(),
            Some(Pool::State(states)) => states.arrays(),
            _ => Vec::new(),
        }
    }

    /// The keys and values of one block in every attention layer, `[kv_heads, block_size,
    /// head_dim]` each, keys then values layer by layer: what the disk tier writes. Packed
    /// ([`PagedCache::with_quantization`]), keys and values are three arrays each: the packed
    /// elements, the scales and the biases.
    pub fn read_block(&self, block: u32) -> Result<Vec<Array>> {
        self.check_block(block)?;
        let mut arrays = Vec::new();
        for pool in &self.pools {
            if let Pool::Attention { keys, values } = pool {
                for array in keys.arrays().into_iter().chain(values.arrays()) {
                    arrays.push(array.at(0, block as i32)?);
                }
            }
        }
        Ok(arrays)
    }

    /// Writes into one block what [`PagedCache::read_block`] gave.
    pub fn write_block(&mut self, block: u32, arrays: &[Array]) -> Result<()> {
        self.check_block(block)?;
        let mut given = arrays.iter();
        let index = Array::from_i32(&[block as i32], &[1])?;
        for pool in &mut self.pools {
            if let Pool::Attention { keys, values } = pool {
                for target in keys.arrays_mut().into_iter().chain(values.arrays_mut()) {
                    let array = given.next().ok_or_else(|| Error::new("fewer arrays than the block's layers"))?;
                    let mut shape = vec![1, 1];
                    shape.extend(array.shape());
                    let dtype = target.dtype().ok_or_else(|| Error::new("a pool without an element type"))?;
                    *target = target.scatter(&[&index], &array.astype(dtype)?.reshape(&shape)?, &[0])?;
                }
            }
        }
        match given.next() {
            Some(_) => Err(Error::new("more arrays than the block's layers")),
            None => Ok(()),
        }
    }

    /// The keys and values of several blocks at once, gathered out of the pools into buffers of
    /// their own: what [`PagedCache::read_block`] gives for each, stacked along a first axis in
    /// the order of `blocks`. The batcher lends these to the disk tier, so that it holds no view
    /// of the pools while they are written.
    pub fn read_blocks(&self, blocks: &[u32]) -> Result<Vec<Array>> {
        if blocks.is_empty() {
            return Ok(Vec::new());
        }
        for &block in blocks {
            self.check_block(block)?;
        }
        let numbers: Vec<i32> = blocks.iter().map(|&b| b as i32).collect();
        let index = Array::from_i32(&numbers, &[numbers.len() as i32])?;
        let mut arrays = Vec::new();
        for pool in &self.pools {
            if let Pool::Attention { keys, values } = pool {
                for array in keys.arrays().into_iter().chain(values.arrays()) {
                    arrays.push(array.take(&index, 0)?);
                }
            }
        }
        Ok(arrays)
    }

    /// Writes several blocks at once: `arrays[i]` is what [`PagedCache::read_block`] gave for
    /// the block now numbered `blocks[i]`. One write per pool instead of one per block and pool.
    /// An error, and nothing changes, when an array is missing or has another shape than the
    /// pool's blocks.
    pub fn write_blocks(&mut self, blocks: &[u32], arrays: &[Vec<Array>]) -> Result<()> {
        if blocks.len() != arrays.len() {
            return Err(Error::new("as many blocks as sets of arrays are written"));
        }
        if blocks.is_empty() {
            return Ok(());
        }
        for &block in blocks {
            self.check_block(block)?;
        }
        let shapes: Vec<Vec<i32>> = self
            .pools
            .iter()
            .filter_map(|pool| match pool {
                Pool::Attention { keys, values } => Some(keys.arrays().into_iter().chain(values.arrays())),
                _ => None,
            })
            .flatten()
            .map(|array| array.shape()[1..].to_vec())
            .collect();
        for given in arrays {
            if given.len() != shapes.len() || given.iter().zip(&shapes).any(|(array, shape)| &array.shape() != shape) {
                return Err(Error::new("a block's arrays are not those of the pools' layers"));
            }
        }
        let numbers: Vec<i32> = blocks.iter().map(|&b| b as i32).collect();
        let index = Array::from_i32(&numbers, &[numbers.len() as i32])?;
        let mut at = 0;
        for pool in &mut self.pools {
            if let Pool::Attention { keys, values } = pool {
                for target in keys.arrays_mut().into_iter().chain(values.arrays_mut()) {
                    let dtype = target.dtype().ok_or_else(|| Error::new("a pool without an element type"))?;
                    let mut shape = vec![1, 1];
                    shape.extend(&shapes[at]);
                    let pieces = arrays
                        .iter()
                        .map(|given| given[at].astype(dtype)?.reshape(&shape))
                        .collect::<Result<Vec<Array>>>()?;
                    let updates = match pieces.len() {
                        1 => pieces[0].clone(),
                        _ => concatenate(&pieces.iter().collect::<Vec<_>>(), 0)?,
                    };
                    *target = target.scatter(&[&index], &updates, &[0])?;
                    at += 1;
                }
            }
        }
        Ok(())
    }

    /// A copy of one slot's state in every state layer, an array per entry: a snapshot to resume
    /// a prefix from.
    pub fn read_state(&self, slot: u32) -> Result<Vec<Array>> {
        let first = Array::from_i32(&[0], &[1])?;
        let mut arrays = Vec::new();
        for pool in &self.pools {
            if let Pool::State(states) = pool {
                for (entry, shape) in states.shapes.iter().enumerate() {
                    // a gather: a buffer of its own, not a view that keeps the step's array
                    arrays.push(states.row(slot, entry)?.take(&first, 0)?.reshape(shape)?);
                }
            }
        }
        Ok(arrays)
    }

    /// The states the model kept inside the spans of the steps since the last call, as
    /// [`PagedCache::read_state`] gives a slot's: per slot and position, ordered by them. An error
    /// when the model kept the state of some of the state layers only.
    pub fn take_kept(&mut self) -> Result<Vec<(u32, usize, Vec<Array>)>> {
        let mut kept = std::mem::take(&mut self.kept);
        kept.sort_by_key(|k| (k.slot, k.at, k.layer));
        let first = Array::from_i32(&[0], &[1])?;
        let mut states = Vec::new();
        for group in kept.chunk_by(|a, b| (a.slot, a.at) == (b.slot, b.at)) {
            let mut arrays = Vec::new();
            let mut held = group.iter();
            for (layer, pool) in self.pools.iter().enumerate() {
                let Pool::State(pool) = pool else { continue };
                let Some(k) = held.next().filter(|k| k.layer == layer) else {
                    return Err(Error::new(format!("a state kept without the one of layer {layer}")));
                };
                for (array, shape) in k.arrays.iter().zip(&pool.shapes) {
                    // a gather: a buffer of its own, not a view that keeps the step's array
                    arrays.push(array.take(&first, 0)?.reshape(shape)?);
                }
            }
            states.push((group[0].slot, group[0].at, arrays));
        }
        Ok(states)
    }

    /// Writes into one slot what [`PagedCache::read_state`] gave.
    pub fn write_state(&mut self, slot: u32, arrays: &[Array]) -> Result<()> {
        if slot >= self.slots {
            return Err(Error::new(format!("slot {slot} of a cache of {} slots", self.slots)));
        }
        let mut given = arrays.iter();
        for pool in &mut self.pools {
            if let Pool::State(states) = pool {
                let mut row = Vec::with_capacity(states.shapes.len());
                for _ in 0..states.shapes.len() {
                    let array = given.next().ok_or_else(|| Error::new("fewer arrays than the slot's layers"))?;
                    let mut shape = vec![1];
                    shape.extend(array.shape());
                    row.push(array.reshape(&shape)?.astype(states.dtype)?);
                }
                states.slots[slot as usize] = Some(Row { arrays: Rc::new(row), row: 0 });
            }
        }
        Ok(())
    }

    fn check_block(&self, block: u32) -> Result<()> {
        match block < self.capacity() {
            true => Ok(()),
            false => Err(Error::new(format!("block {block} of a cache of {}", self.capacity()))),
        }
    }

    /// The cache as one step of `batch` sees it, for the model's forward pass.
    pub fn view<'a>(&'a mut self, batch: &'a Batch) -> Result<CacheView<'a>> {
        if batch.block_size != self.block_size {
            return Err(Error::new(format!(
                "a batch for blocks of {} on a cache of blocks of {}",
                batch.block_size, self.block_size
            )));
        }
        let capacity = self.capacity();
        if let Some(block) = batch.tables.iter().flatten().find(|&&block| block >= capacity) {
            return Err(Error::new(format!("block {block} in a table, of a cache of {capacity}")));
        }
        if let Some(span) = batch.spans.iter().find(|span| span.slot >= self.slots) {
            return Err(Error::new(format!("slot {} of a cache of {} slots", span.slot, self.slots)));
        }
        Ok(CacheView { cache: self, batch, step: OnceCell::new() })
    }
}

fn make_pool(
    layer: &LayerCache,
    block_size: i32,
    blocks: i32,
    slots: i32,
    quantization: Option<Quantization>,
) -> Result<Pool> {
    Ok(match layer {
        LayerCache::Attention { kv_heads, head_dim, dtype, .. } => Pool::Attention {
            keys: Kv::zeros(blocks, *kv_heads, block_size, *head_dim, *dtype, quantization)?,
            values: Kv::zeros(blocks, *kv_heads, block_size, *head_dim, *dtype, quantization)?,
        },
        LayerCache::State { shapes, dtype } => Pool::State(States::new(shapes, *dtype, slots as u32)),
        LayerCache::None => Pool::None,
    })
}

/// The arrays a step's attention layers share, made at the first of them.
struct StepArrays {
    /// The block and the offset in it of every token's position
    write_blocks: Array,
    write_offsets: Array,
    /// How many leading spans are read by the paged kernel
    decoding: usize,
    /// Their block tables `[decoding, width]` and the positions each sees
    decode_tables: Option<Array>,
    decode_lengths: Option<Array>,
    longest: i32,
    /// The block table of every other span, `[blocks]`
    tables: Vec<Option<Array>>,
}

/// The cache as one step sees it: what a model's forward pass calls to attend over the cache and
/// to read and write its per-sequence state.
pub struct CacheView<'a> {
    cache: &'a mut PagedCache,
    batch: &'a Batch,
    step: OnceCell<StepArrays>,
}

impl CacheView<'_> {
    pub fn batch(&self) -> &Batch {
        self.batch
    }

    /// The arrays of one layer's pools, to evaluate at a yield point after it.
    pub fn layer_arrays(&self, layer: usize) -> Vec<&Array> {
        self.cache.layer_arrays(layer)
    }

    fn step(&self) -> Result<&StepArrays> {
        if let Some(step) = self.step.get() {
            return Ok(step);
        }
        let batch = self.batch;
        let size = batch.block_size;
        let mut blocks = Vec::with_capacity(batch.len());
        let mut offsets = Vec::with_capacity(batch.len());
        for (span, table) in batch.spans.iter().zip(&batch.tables) {
            for position in span.position..span.position + span.len as i32 {
                blocks.push(table[(position / size) as usize] as i32);
                offsets.push(position % size);
            }
        }
        let decoding = batch.decoding();
        let (mut decode_tables, mut decode_lengths, mut longest) = (None, None, 0);
        if decoding > 0 {
            let width = batch.tables[..decoding].iter().map(Vec::len).max().unwrap_or(0).max(1);
            let mut table = vec![0i32; decoding * width];
            let mut lengths = Vec::with_capacity(decoding);
            for (row, (span, blocks)) in batch.spans[..decoding].iter().zip(&batch.tables).enumerate() {
                for (i, &block) in blocks.iter().enumerate() {
                    table[row * width + i] = block as i32;
                }
                lengths.push(span.position + 1);
            }
            longest = lengths.iter().copied().max().unwrap_or(0);
            decode_tables = Some(Array::from_i32(&table, &[decoding as i32, width as i32])?);
            decode_lengths = Some(Array::from_i32(&lengths, &[decoding as i32])?);
        }
        let tables = batch
            .tables
            .iter()
            .enumerate()
            .map(|(i, table)| match i < decoding {
                true => Ok(None),
                false => {
                    let ids: Vec<i32> = table.iter().map(|&b| b as i32).collect();
                    Array::from_i32(&ids, &[ids.len() as i32]).map(Some)
                }
            })
            .collect::<Result<_>>()?;
        let step = StepArrays {
            write_blocks: Array::from_i32(&blocks, &[blocks.len() as i32])?,
            write_offsets: Array::from_i32(&offsets, &[offsets.len() as i32])?,
            decoding,
            decode_tables,
            decode_lengths,
            longest,
            tables,
        };
        Ok(self.step.get_or_init(|| step))
    }

    /// Writes the keys and values of the step's tokens into the sequences' blocks of attention
    /// layer `layer`, and returns the attention output of every token over its own sequence,
    /// causal within it.
    ///
    /// `queries` is `[tokens, heads, head_dim]`, `keys` and `values` `[tokens, kv_heads,
    /// head_dim]`, with the model's positional encoding already applied; the output is
    /// `[tokens, heads, head_dim]` in the element type of the cache. Leading spans of one token are
    /// read by the paged kernel, straight from the blocks; the others gather their blocks into one
    /// array and use [`scaled_dot_product_attention`].
    pub fn attend(
        &mut self,
        layer: usize,
        queries: &Array,
        keys: &Array,
        values: &Array,
        o: &Attend<'_>,
    ) -> Result<Array> {
        let (kv_heads, head_dim, dtype, window) = match self.cache.layers.get(layer) {
            Some(LayerCache::Attention { kv_heads, head_dim, dtype, window }) => {
                (*kv_heads, *head_dim, *dtype, *window)
            }
            _ => return Err(Error::new(format!("layer {layer} has no attention cache"))),
        };
        let tokens = self.batch.len() as i32;
        let (q, k, v) = (queries.shape(), keys.shape(), values.shape());
        if q.len() != 3 || q[0] != tokens || q[2] != head_dim || k != [tokens, kv_heads, head_dim] || v != k {
            return Err(Error::new(format!(
                "attend on layer {layer}: queries {q:?}, keys {k:?}, values {v:?} for {tokens} tokens of \
                 {kv_heads} heads of {head_dim}"
            )));
        }
        if q[1] % kv_heads != 0 {
            return Err(Error::new(format!("{} query heads for {kv_heads} key heads", q[1])));
        }
        self.step()?;
        let step = self.step.get().ok_or_else(|| Error::new("the step's arrays are missing"))?;
        let Some(Pool::Attention { keys: key_pool, values: value_pool }) = self.cache.pools.get_mut(layer) else {
            return Err(Error::new(format!("layer {layer} has no attention pool")));
        };
        key_pool.write(keys, &step.write_blocks, &step.write_offsets, dtype)?;
        value_pool.write(values, &step.write_blocks, &step.write_offsets, dtype)?;
        let (key_pool, value_pool) = (&*key_pool, &*value_pool);

        let mut pieces = Vec::new();
        let decoding = step.decoding;
        if decoding > 0 {
            let decode_queries = match decoding as i32 == tokens {
                true => queries.clone(),
                false => queries.range(0, ..decoding as i32)?,
            };
            let kernel = match key_pool {
                Kv::Plain(_) => paged::supports(head_dim),
                Kv::Packed { group_size, .. } => paged::supports_packed(head_dim, *group_size),
            };
            match kernel {
                true => {
                    let (Some(tables), Some(lengths)) = (&step.decode_tables, &step.decode_lengths) else {
                        return Err(Error::new("the decode tables are missing"));
                    };
                    let options = PagedOptions {
                        scale: o.scale,
                        window,
                        soft_cap: o.soft_cap,
                        sinks: o.sinks,
                        partitions: None,
                        query_group: None,
                    };
                    pieces.push(paged::paged_attention_kv(
                        &decode_queries,
                        key_pool.paged(),
                        value_pool.paged(),
                        tables,
                        lengths,
                        step.longest,
                        &options,
                    )?);
                }
                false => {
                    for (i, span) in self.batch.spans[..decoding].iter().enumerate() {
                        let table = &self.batch.tables[i];
                        let ids: Vec<i32> = table.iter().map(|&b| b as i32).collect();
                        let table = Array::from_i32(&ids, &[ids.len() as i32])?;
                        let query = decode_queries.range(0, i as i32..i as i32 + 1)?;
                        let ranges = &self.batch.bidirectional[i];
                        pieces.push(gathered(key_pool, value_pool, &table, span, &query, o, window, ranges, dtype)?);
                    }
                }
            }
        }
        for (i, span) in self.batch.spans.iter().enumerate().skip(decoding) {
            let table = step.tables[i].as_ref().ok_or_else(|| Error::new("a span's table is missing"))?;
            let query = match self.batch.spans.len() == 1 {
                true => queries.clone(),
                false => queries.range(0, span.start as i32..(span.start + span.len) as i32)?,
            };
            let ranges = &self.batch.bidirectional[i];
            pieces.push(gathered(key_pool, value_pool, table, span, &query, o, window, ranges, dtype)?);
        }
        match pieces.len() {
            1 => pieces.pop().ok_or_else(|| Error::new("no attention output")),
            _ => concatenate(&pieces.iter().collect::<Vec<_>>(), 0),
        }
    }

    /// The state of layer `layer` for the step's spans, in their order: one array per entry of
    /// the layer's shapes, `[spans, ...shape]`. A span that is `fresh` gets zeros. When the spans
    /// are those of the step that wrote the state, in the same order, these are the arrays that
    /// step wrote; otherwise the spans' rows gathered.
    pub fn state(&self, layer: usize) -> Result<Vec<Array>> {
        let Some(Pool::State(states)) = self.cache.pools.get(layer) else {
            return Err(Error::new(format!("layer {layer} has no state")));
        };
        let (spans, fresh) = (&self.batch.spans, &self.batch.fresh);
        let held: Vec<Option<&Row>> =
            spans.iter().map(|span| states.slots.get(span.slot as usize).and_then(Option::as_ref)).collect();
        if let Some(Some(first)) = held.first() {
            let rows = first.arrays.first().map_or(0, |array| array.shape()[0]);
            let same = rows == spans.len() as i32
                && held.iter().zip(fresh).enumerate().all(|(i, (held, &fresh))| {
                    !fresh && held.is_some_and(|h| Rc::ptr_eq(&h.arrays, &first.arrays) && h.row == i as i32)
                });
            if same {
                return Ok(first.arrays.to_vec());
            }
        }
        (0..states.shapes.len())
            .map(|entry| {
                let mut rows = spans
                    .iter()
                    .zip(fresh)
                    .map(|(span, &fresh)| match fresh {
                        true => states.zeros(entry),
                        false => states.row(span.slot, entry),
                    })
                    .collect::<Result<Vec<_>>>()?;
                match rows.len() {
                    1 => rows.pop().ok_or_else(|| Error::new("no state")),
                    _ => concatenate(&rows.iter().collect::<Vec<_>>(), 0),
                }
            })
            .collect()
    }

    /// Keeps the state of layer `layer` for span `span` after `after` of its tokens, one of the
    /// span's [`Span::keep`]: one array per entry of the layer's shapes, `[1, ...shape]`, as a row
    /// of what [`CacheView::set_state`] takes. The batcher takes it as a snapshot of the sequence
    /// there ([`PagedCache::take_kept`]).
    pub fn keep_state(&mut self, layer: usize, span: usize, after: usize, states: Vec<Array>) -> Result<()> {
        let Some(Pool::State(pool)) = self.cache.pools.get(layer) else {
            return Err(Error::new(format!("layer {layer} has no state")));
        };
        let Some(s) = self.batch.spans.get(span).filter(|s| s.keep.contains(&after)) else {
            return Err(Error::new(format!("a state kept after {after} tokens of span {span}, not asked for")));
        };
        if states.len() != pool.shapes.len() {
            return Err(Error::new(format!("{} state arrays for a layer of {}", states.len(), pool.shapes.len())));
        }
        let mut arrays = Vec::with_capacity(states.len());
        for (state, shape) in states.iter().zip(&pool.shapes) {
            if state.shape().first() != Some(&1) || state.shape()[1..] != shape[..] {
                return Err(Error::new(format!("a kept state of shape {:?} for a layer of {shape:?}", state.shape())));
            }
            arrays.push(state.astype(pool.dtype)?);
        }
        let at = s.position as usize + after;
        self.cache.kept.push(Kept { slot: s.slot, at, layer, arrays });
        Ok(())
    }

    /// Writes the state of layer `layer` for the step's spans, in the form [`CacheView::state`]
    /// gave it. The arrays are kept as they are, each span's slot holding its row of them.
    pub fn set_state(&mut self, layer: usize, states: Vec<Array>) -> Result<()> {
        let spans = self.batch.spans.len() as i32;
        let Some(Pool::State(pool)) = self.cache.pools.get_mut(layer) else {
            return Err(Error::new(format!("layer {layer} has no state")));
        };
        if states.len() != pool.shapes.len() {
            return Err(Error::new(format!("{} state arrays for a layer of {}", states.len(), pool.shapes.len())));
        }
        let mut arrays = Vec::with_capacity(states.len());
        for state in states {
            if state.shape().first() != Some(&spans) {
                return Err(Error::new(format!("a state of shape {:?} for {spans} spans", state.shape())));
            }
            arrays.push(state.astype(pool.dtype)?);
        }
        let arrays = Rc::new(arrays);
        for (i, span) in self.batch.spans.iter().enumerate() {
            pool.slots[span.slot as usize] = Some(Row { arrays: arrays.clone(), row: i as i32 });
        }
        pool.compact()
    }
}

/// Attention of one span's queries over its blocks gathered into one array.
#[allow(clippy::too_many_arguments)]
fn gathered(
    key_pool: &Kv,
    value_pool: &Kv,
    table: &Array,
    span: &Span,
    queries: &Array,
    o: &Attend<'_>,
    window: Option<i32>,
    bidirectional: &[Range<i32>],
    dtype: Dtype,
) -> Result<Array> {
    let pool = key_pool.paged().shape();
    let (kv_heads, block_size, head_dim) = (pool[1], pool[2], pool[3]);
    let length = span.len as i32;
    let heads = queries.shape()[1];
    let context = span.position + length;
    // the first key any query of the span can see
    let first = match window {
        Some(window) if !(o.bidirectional && !bidirectional.is_empty()) => (span.position - window + 1).max(0),
        _ => 0,
    };
    let first = first / block_size * block_size;
    let blocks = table.shape()[0];
    let skip = first / block_size;
    let gather = |pool: &Kv| -> Result<Array> {
        let table = match skip {
            0 => table.clone(),
            _ => table.range(0, skip..)?,
        };
        pool.gather(&table)?
            .transpose_axes(&[1, 0, 2, 3])?
            .reshape(&[1, kv_heads, (blocks - skip) * block_size, head_dim])?
            .range(2, ..context - first)
    };
    let (keys, values) = (gather(key_pool)?, gather(value_pool)?);
    let queries = queries.astype(dtype)?.reshape(&[1, length, heads, head_dim])?.transpose_axes(&[0, 2, 1, 3])?;

    let plain_causal = window.is_none() && o.soft_cap.is_none() && !(o.bidirectional && !bidirectional.is_empty());
    let mixed = if plain_causal {
        let mask = if length > 1 { Mask::Causal } else { Mask::None };
        match o.sinks {
            Some(sinks) => scaled_dot_product_attention_with_sinks(&queries, &keys, &values, o.scale, mask, sinks)?,
            None => scaled_dot_product_attention(&queries, &keys, &values, o.scale, mask)?,
        }
    } else {
        // which key each query may see: [length, keys]
        let query_at = Array::arange(span.position as f64, context as f64, 1.0, Dtype::Int32)?.reshape(&[length, 1])?;
        let key_at = Array::arange(first as f64, context as f64, 1.0, Dtype::Int32)?.reshape(&[1, context - first])?;
        let mut allowed = key_at.le(&query_at)?;
        if let Some(window) = window {
            allowed = allowed.logical_and(&key_at.gt(&query_at.add(&Array::scalar(-window)?)?)?)?;
        }
        if o.bidirectional {
            for range in bidirectional {
                let (start, end) = (Array::scalar(range.start)?, Array::scalar(range.end)?);
                let within = |at: &Array| -> Result<Array> { at.ge(&start)?.logical_and(&at.lt(&end)?) };
                allowed = allowed.logical_or(&within(&query_at)?.logical_and(&within(&key_at)?)?)?;
            }
        }
        match o.soft_cap {
            None => match o.sinks {
                Some(sinks) => scaled_dot_product_attention_with_sinks(
                    &queries,
                    &keys,
                    &values,
                    o.scale,
                    Mask::Array(&allowed),
                    sinks,
                )?,
                None => scaled_dot_product_attention(&queries, &keys, &values, o.scale, Mask::Array(&allowed))?,
            },
            Some(cap) => capped(&queries, &keys, &values, &allowed, o.scale, cap, o.sinks)?,
        }
    };
    mixed.transpose_axes(&[0, 2, 1, 3])?.reshape(&[length, heads, head_dim])?.astype(dtype)
}

/// Attention with soft-capped scores, which MLX's fused attention does not have: written out, in
/// float32. `queries` `[1, heads, length, dim]`, `keys` and `values` `[1, kv_heads, keys, dim]`.
fn capped(
    queries: &Array,
    keys: &Array,
    values: &Array,
    allowed: &Array,
    scale: f32,
    cap: f32,
    sinks: Option<&Array>,
) -> Result<Array> {
    let (q, k) = (queries.shape(), keys.shape());
    let (heads, length, dim, kv_heads, count) = (q[1], q[2], q[3], k[1], k[2]);
    let groups = heads / kv_heads;
    let queries = queries.astype(Dtype::Float32)?.reshape(&[kv_heads, groups, length, dim])?;
    let keys = keys.astype(Dtype::Float32)?.reshape(&[kv_heads, 1, count, dim])?;
    let values = values.astype(Dtype::Float32)?.reshape(&[kv_heads, 1, count, dim])?;
    let scores = queries.mul_scalar(scale)?.matmul(&keys.transpose_axes(&[0, 1, 3, 2])?)?;
    let scores = scores.mul_scalar(1.0 / cap)?.tanh()?.mul_scalar(cap)?;
    let scores = where_(allowed, &scores, &Array::scalar(f32::NEG_INFINITY)?)?;
    let weights = match sinks {
        None => scores.softmax_precise(-1)?,
        Some(sinks) => {
            let sinks = sinks.astype(Dtype::Float32)?.reshape(&[kv_heads, groups, 1, 1])?;
            let sinks = sinks.broadcast_to(&[kv_heads, groups, length, 1])?;
            let all = concatenate(&[&scores, &sinks], 3)?.softmax_precise(-1)?;
            all.range(3, ..count)?
        }
    };
    weights.matmul(&values)?.reshape(&[1, heads, length, dim])
}
