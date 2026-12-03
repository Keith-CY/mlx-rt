//! The KV cache in blocks, the batch of one step, and attention over both.
use std::cell::OnceCell;
use std::ops::Range;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::fast::{scaled_dot_product_attention, scaled_dot_product_attention_with_sinks, Mask};
use crate::ops::where_;
use crate::shape::concatenate;

use super::blocks::Blocks;
use super::name::BlockName;
use super::paged::{self, PagedOptions};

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
        self.spans.push(Span { start: self.tokens.len(), len: tokens.len(), position, slot, sample });
        self.tokens.extend_from_slice(tokens);
        self.positions.extend(position..end);
        let needed = ((end + self.block_size - 1) / self.block_size) as usize;
        self.tables.push(table[..needed].to_vec());
        self.fresh.push(fresh);
        self.bidirectional.push(bidirectional.to_vec());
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
    Attention { keys: Array, values: Array },
    State(Vec<Array>),
    None,
}

/// A KV cache in blocks, for many sequences at once, with the state of layers that keep one per
/// sequence.
///
/// Per attention layer, one pool of keys and one of values, `[blocks, kv_heads, block_size,
/// head_dim]` in the layer's element type; a block number names the same block in every layer.
/// Per state layer, one pool per array of its state, `[slots, ...]`. Which blocks are free, held or
/// cached is kept here as well, with the names of full blocks for prefix sharing.
///
/// Writing a step's keys replaces each pool by the result of a scatter into it; when nothing else
/// holds the pool, MLX writes into its buffer instead of copying it, so a step costs what it
/// writes. Holding a pool's array elsewhere between steps (`arrays()` returns references, not
/// clones) would make every step copy it.
pub struct PagedCache {
    block_size: i32,
    layers: Vec<LayerCache>,
    pools: Vec<Pool>,
    blocks: Blocks,
    slots: u32,
}

impl PagedCache {
    /// A cache of `blocks` blocks of `block_size` positions for the layers `layers`, and state
    /// for `slots` sequences. The pools are made at once, zeroed.
    pub fn new(layers: Vec<LayerCache>, block_size: i32, blocks: u32, slots: u32) -> Result<PagedCache> {
        if block_size <= 0 || blocks == 0 {
            return Err(Error::new("a paged cache of no blocks, or of blocks of no positions"));
        }
        let pools: Result<Vec<Pool>> =
            layers.iter().map(|layer| make_pool(layer, block_size, blocks as i32, slots as i32)).collect();
        Ok(PagedCache { block_size, layers, pools: pools?, blocks: Blocks::new(blocks), slots })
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
                    2 * (*kv_heads as usize) * (self.block_size as usize) * (*head_dim as usize) * dtype.size()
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

    /// Bytes the pools take.
    pub fn bytes(&self) -> usize {
        self.bytes_per_block() * self.capacity() as usize + self.bytes_per_slot() * self.slots as usize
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
        for (layer, pool) in self.layers.iter().zip(self.pools.iter_mut()) {
            if let (LayerCache::Attention { kv_heads, head_dim, dtype, .. }, Pool::Attention { keys, values }) =
                (layer, &mut *pool)
            {
                let zeros = Array::zeros(&[extra, *kv_heads, self.block_size, *head_dim], *dtype)?;
                *keys = concatenate(&[keys, &zeros], 0)?;
                *values = concatenate(&[values, &zeros], 0)?;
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
                for array in [keys, values] {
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

    /// Makes the state pools `slots` rows long.
    pub fn grow_slots(&mut self, slots: u32) -> Result<()> {
        if slots <= self.slots {
            return Ok(());
        }
        let extra = (slots - self.slots) as i32;
        for (layer, pool) in self.layers.iter().zip(self.pools.iter_mut()) {
            if let (LayerCache::State { shapes, dtype }, Pool::State(arrays)) = (layer, &mut *pool) {
                for (array, shape) in arrays.iter_mut().zip(shapes) {
                    let mut full = vec![extra];
                    full.extend(shape);
                    *array = concatenate(&[array, &Array::zeros(&full, *dtype)?], 0)?;
                }
            }
        }
        self.slots = slots;
        Ok(())
    }

    /// Every array of the pools, to evaluate at the end of a step.
    pub fn arrays(&self) -> Vec<&Array> {
        let mut arrays = Vec::new();
        for pool in &self.pools {
            match pool {
                Pool::Attention { keys, values } => arrays.extend([keys, values]),
                Pool::State(states) => arrays.extend(states),
                Pool::None => {}
            }
        }
        arrays
    }

    /// The arrays of one layer, to evaluate at a yield point after it.
    pub fn layer_arrays(&self, layer: usize) -> Vec<&Array> {
        match self.pools.get(layer) {
            Some(Pool::Attention { keys, values }) => vec![keys, values],
            Some(Pool::State(states)) => states.iter().collect(),
            _ => Vec::new(),
        }
    }

    /// The keys and values of one block in every attention layer, `[kv_heads, block_size,
    /// head_dim]` each, keys then values layer by layer: what the disk tier writes.
    pub fn read_block(&self, block: u32) -> Result<Vec<Array>> {
        self.check_block(block)?;
        let mut arrays = Vec::new();
        for pool in &self.pools {
            if let Pool::Attention { keys, values } = pool {
                arrays.push(keys.at(0, block as i32)?);
                arrays.push(values.at(0, block as i32)?);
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
                for target in [keys, values] {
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

    /// A copy of one slot's state in every state layer, an array per entry: a snapshot to resume
    /// a prefix from.
    pub fn read_state(&self, slot: u32) -> Result<Vec<Array>> {
        let mut arrays = Vec::new();
        for pool in &self.pools {
            if let Pool::State(states) = pool {
                for state in states {
                    arrays.push(state.at(0, slot as i32)?.contiguous()?);
                }
            }
        }
        Ok(arrays)
    }

    /// Writes into one slot what [`PagedCache::read_state`] gave.
    pub fn write_state(&mut self, slot: u32, arrays: &[Array]) -> Result<()> {
        let index = Array::from_i32(&[slot as i32], &[1])?;
        let mut given = arrays.iter();
        for pool in &mut self.pools {
            if let Pool::State(states) = pool {
                for state in states.iter_mut() {
                    let array = given.next().ok_or_else(|| Error::new("fewer arrays than the slot's layers"))?;
                    let mut shape = vec![1, 1];
                    shape.extend(array.shape());
                    *state = state.scatter(&[&index], &array.reshape(&shape)?, &[0])?;
                }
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

fn make_pool(layer: &LayerCache, block_size: i32, blocks: i32, slots: i32) -> Result<Pool> {
    Ok(match layer {
        LayerCache::Attention { kv_heads, head_dim, dtype, .. } => {
            let shape = [blocks, *kv_heads, block_size, *head_dim];
            // contiguous: a real buffer, which the first write can reuse, not one zero broadcast
            Pool::Attention {
                keys: Array::zeros(&shape, *dtype)?.contiguous()?,
                values: Array::zeros(&shape, *dtype)?.contiguous()?,
            }
        }
        LayerCache::State { shapes, dtype } => Pool::State(
            shapes
                .iter()
                .map(|shape| {
                    let mut full = vec![slots];
                    full.extend(shape);
                    Array::zeros(&full, *dtype)?.contiguous()
                })
                .collect::<Result<_>>()?,
        ),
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
    /// Every span's slot, `[spans]`, and whether it starts from zeros
    slots: Array,
    fresh: Option<Array>,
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

    fn slot_run(&self) -> Option<std::ops::Range<i32>> {
        slot_run(&self.batch.spans)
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
        let slots: Vec<i32> = batch.spans.iter().map(|span| span.slot as i32).collect();
        let fresh = match batch.fresh.iter().any(|&f| f) {
            true => {
                let flags: Vec<i32> = batch.fresh.iter().map(|&f| f as i32).collect();
                Some(Array::from_i32(&flags, &[flags.len() as i32])?.astype(Dtype::Bool)?)
            }
            false => None,
        };
        let step = StepArrays {
            write_blocks: Array::from_i32(&blocks, &[blocks.len() as i32])?,
            write_offsets: Array::from_i32(&offsets, &[offsets.len() as i32])?,
            decoding,
            decode_tables,
            decode_lengths,
            longest,
            tables,
            slots: Array::from_i32(&slots, &[slots.len() as i32])?,
            fresh,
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
        let update = |pool: &Array, new: &Array| -> Result<Array> {
            let new = new.astype(dtype)?.reshape(&[tokens, 1, kv_heads, 1, head_dim])?;
            pool.scatter(&[&step.write_blocks, &step.write_offsets], &new, &[0, 2])
        };
        *key_pool = update(key_pool, keys)?;
        *value_pool = update(value_pool, values)?;
        let (key_pool, value_pool) = (&*key_pool, &*value_pool);

        let mut pieces = Vec::new();
        let decoding = step.decoding;
        if decoding > 0 {
            let decode_queries = match decoding as i32 == tokens {
                true => queries.clone(),
                false => queries.range(0, ..decoding as i32)?,
            };
            match paged::supports(head_dim) {
                true => {
                    let (Some(tables), Some(lengths)) = (&step.decode_tables, &step.decode_lengths) else {
                        return Err(Error::new("the decode tables are missing"));
                    };
                    let options =
                        PagedOptions { scale: o.scale, window, soft_cap: o.soft_cap, sinks: o.sinks, partitions: None };
                    pieces.push(paged::paged_attention(
                        &decode_queries,
                        key_pool,
                        value_pool,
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
    /// the layer's shapes, `[spans, ...shape]`. A span that is `fresh` gets zeros.
    pub fn state(&self, layer: usize) -> Result<Vec<Array>> {
        let step = self.step()?;
        let run = self.slot_run();
        let Some(Pool::State(pools)) = self.cache.pools.get(layer) else {
            return Err(Error::new(format!("layer {layer} has no state")));
        };
        pools
            .iter()
            .map(|pool| {
                // consecutive slots: a view of the pool, not a copy
                let rows = match &run {
                    Some(run) => pool.range(0, run.clone())?,
                    None => pool.take(&step.slots, 0)?,
                };
                match &step.fresh {
                    None => Ok(rows),
                    Some(fresh) => {
                        let mut shape = vec![fresh.shape()[0]];
                        shape.extend(std::iter::repeat_n(1, rows.ndim() - 1));
                        let zeros = Array::zeros(&[1], rows.dtype().unwrap_or(Dtype::Float32))?;
                        where_(&fresh.reshape(&shape)?, &zeros, &rows)
                    }
                }
            })
            .collect()
    }

    /// Writes the state of layer `layer` for the step's spans, in the form [`CacheView::state`]
    /// gave it.
    pub fn set_state(&mut self, layer: usize, states: Vec<Array>) -> Result<()> {
        let spans = self.batch.spans.len() as i32;
        self.step()?;
        let step = self.step.get().ok_or_else(|| Error::new("the step's arrays are missing"))?;
        let run = slot_run(&self.batch.spans);
        let Some(Pool::State(pools)) = self.cache.pools.get_mut(layer) else {
            return Err(Error::new(format!("layer {layer} has no state")));
        };
        if states.len() != pools.len() {
            return Err(Error::new(format!("{} state arrays for a layer of {}", states.len(), pools.len())));
        }
        for (pool, state) in pools.iter_mut().zip(states) {
            let mut shape = state.shape();
            if shape.first() != Some(&spans) {
                return Err(Error::new(format!("a state of shape {shape:?} for {spans} spans")));
            }
            let dtype = pool.dtype().ok_or_else(|| Error::new("a state pool without an element type"))?;
            let state = state.astype(dtype)?;
            *pool = match &run {
                // consecutive slots: written over in place
                Some(run) => pool.with_range(0, run.clone(), &state)?,
                None => {
                    shape.insert(1, 1);
                    pool.scatter(&[&step.slots], &state.reshape(&shape)?, &[0])?
                }
            };
        }
        Ok(())
    }
}

/// The slots of `spans` as a range, when they are consecutive and ascending.
fn slot_run(spans: &[Span]) -> Option<std::ops::Range<i32>> {
    let first = spans.first()?.slot as i32;
    spans.iter().enumerate().all(|(i, s)| s.slot as i32 == first + i as i32).then(|| first..first + spans.len() as i32)
}

/// Attention of one span's queries over its blocks gathered into one array.
#[allow(clippy::too_many_arguments)]
fn gathered(
    key_pool: &Array,
    value_pool: &Array,
    table: &Array,
    span: &Span,
    queries: &Array,
    o: &Attend<'_>,
    window: Option<i32>,
    bidirectional: &[Range<i32>],
    dtype: Dtype,
) -> Result<Array> {
    let pool = key_pool.shape();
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
    let gather = |pool: &Array| -> Result<Array> {
        let table = match skip {
            0 => table.clone(),
            _ => table.range(0, skip..)?,
        };
        pool.take(&table, 0)?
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
