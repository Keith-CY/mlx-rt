//! The KV cache in blocks, the batch of one step, and attention over both.
use std::cell::OnceCell;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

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
use super::selected::{self, GroupLayout, GroupOptions};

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
    /// One row of `shape` for every `every` positions, kept in the blocks beside the keys and
    /// values: what a layer keeps per position, or per group of positions, besides them (the
    /// compressed keys a scorer picks positions by, say). Row `r` of a sequence belongs to
    /// positions `r * every` to `(r + 1) * every - 1`; `every` divides the block size. The rows
    /// go where their block goes: shared with a prefix, written to the disk tier and read back.
    /// A row must depend on nothing but the tokens up to the end of its group, and be written in
    /// the step that reads the group's last position ([`CacheView::set_rows`]).
    Rows { shape: Vec<i32>, dtype: Dtype, every: i32 },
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

/// Which positions each token of a step attends to, for [`CacheView::attend_selected`].
#[derive(Clone, Copy, Debug)]
pub struct Selected<'a> {
    /// int32 `[tokens, width]`: for each token of the step, positions in its own sequence. A
    /// negative entry is no position, so that rows of different counts share a width. A row lists
    /// each position at most once, none of them after the token's own, and at least one. None of
    /// this is checked: the array is not evaluated when the step is built.
    pub positions: &'a Array,
    pub read: SelectedRead,
}

impl Selected<'_> {
    /// These positions, read as [`SelectedRead::Auto`] reads them.
    pub fn new(positions: &Array) -> Selected<'_> {
        Selected { positions, read: SelectedRead::Auto }
    }
}

/// How [`CacheView::attend_selected`] reads the selected keys and values of a span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectedRead {
    /// Whichever of the two is expected to be faster for the span, from its number of tokens,
    /// the width of the selection and the length of the sequence: gathering once the sequence is
    /// a few times longer than the selection for a decoding sequence, and some tens of times
    /// longer for a prompt chunk.
    Auto,
    /// The selected rows are gathered out of the pools for every token: `tokens * width` rows of
    /// keys and of values, whatever the length of the sequence.
    Gather,
    /// The span's blocks are gathered into contiguous keys and values, as [`CacheView::attend`]
    /// does, and the selection is a mask over them: the cost of attention over every position.
    Mask,
}

/// The most elements of keys gathered for the tokens of one call of MLX's attention.
const GATHER_PIECE_ELEMENTS: i64 = 1 << 24;

impl SelectedRead {
    /// Gather or mask for a span of `tokens` tokens that ends at `context` positions.
    ///
    /// Measured on an Apple M6 with 2 key heads of 256 in bfloat16 (docs/design.md, 9a), in
    /// tenths of a nanosecond per query: a gathered row costs about 170 ns, a position under the
    /// mask about 100 ns for a span of one token, 13 ns in a chunk of a few dozen and 5.5 ns in
    /// one of hundreds. Both grow with the size of a row, so the comparison holds for other heads.
    fn gathers(self, tokens: i32, width: i32, context: i32) -> bool {
        match self {
            SelectedRead::Gather => true,
            SelectedRead::Mask => false,
            SelectedRead::Auto => {
                let per_position = match tokens {
                    1 => 1000,
                    2..=63 => 130,
                    _ => 55,
                };
                width as i64 * 1700 < context as i64 * per_position
            }
        }
    }
}

/// Which groups of positions each token of a step attends to, for [`CacheView::attend_groups`].
#[derive(Clone, Copy, Debug)]
pub struct SelectedGroups<'a> {
    /// int32 `[tokens, n]`: for each token of the step, groups of its own sequence. Group `g` is
    /// positions `g * size` to `(g + 1) * size - 1`; a negative entry is no group, so that rows of
    /// different counts share a width. A row lists a group at most once, and only groups that
    /// are complete at the token's position `p`: `(g + 1) * size <= p + 1`. None of this is
    /// checked: the array is not evaluated when the step is built.
    pub groups: &'a Array,
    /// Positions in a group; it divides the block size of the cache
    pub size: i32,
    /// By span of the batch, whether its tokens read every position up to their own instead,
    /// whatever `groups` lists for them: the spans of sequences still short enough that nothing
    /// is selected. Empty for none. They are read as [`CacheView::attend`] reads them.
    pub every: &'a [bool],
    pub read: GroupRead,
}

impl SelectedGroups<'_> {
    /// These groups of `size` positions for every span, read as [`GroupRead::Auto`] reads them.
    pub fn new(groups: &Array, size: i32) -> SelectedGroups<'_> {
        SelectedGroups { groups, size, every: &[], read: GroupRead::Auto }
    }
}

/// How [`CacheView::attend_groups`] reads the selected keys and values of a span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupRead {
    /// In place where the cache can and it is expected to be the fastest for the span, from its
    /// number of tokens, the width of the selection and the length of the sequence: always for a
    /// span of a few tokens, and for a prompt chunk once the sequence is some times longer than
    /// the selection. Otherwise as [`SelectedRead::Auto`] reads the groups' positions.
    Auto,
    /// By [`selected_group_attention`](super::selected_group_attention): the listed keys and
    /// values are read where they are in the pools, at a cost that does not depend on the length
    /// of the sequence. `None` leaves the layout to it. An error for keys or values kept packed,
    /// and for a head or a group size it does not take.
    InPlace(Option<GroupLayout>),
    /// The groups' positions under a mask over every position ([`SelectedRead::Mask`]).
    Mask,
    /// The groups' positions gathered for every token ([`SelectedRead::Gather`]).
    Gather,
}

impl GroupRead {
    /// Whether a span of `tokens` tokens that starts after `before` positions, each token listing
    /// `width` positions, is read in place, when the cache can.
    ///
    /// Measured on an Apple M6 with 16 query heads over 2 key heads of 256 in bfloat16 and a
    /// selection of 2,051 positions (docs/bench/qwen4-kernels). A span of a few tokens is read
    /// in place at any length (one token: 0.16 ms against 0.33 ms gathered). A chunk costs the
    /// same in place at any length of the sequence, and under a mask what attention over every
    /// position costs: the two meet where the positions before the chunk are about twice the
    /// selection (2,048 tokens: 20 ms in place, 19 ms under the mask after 4,096 positions and
    /// 32 ms after 8,192; 256 tokens: 2.7 ms in place, 2.3 ms under the mask after 3,072
    /// positions and 2.9 ms after 4,096).
    fn in_place(tokens: i32, width: i32, before: i32) -> bool {
        tokens <= IN_PLACE_ALWAYS || before as i64 * 10 > width as i64 * IN_PLACE_FROM
    }
}

/// Spans of at most this many tokens are read in place whatever the length of the sequence.
const IN_PLACE_ALWAYS: i32 = 16;
/// The positions before a chunk, in tenths of the selection's width, from which the chunk is
/// read in place.
const IN_PLACE_FROM: i64 = 20;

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

/// Where a run of a sequence's tokens stands for a rotary encoding that counts on more than one
/// axis: an image's tokens, which such a model places by row and column as well as by where the
/// image is in the prompt.
///
/// A token's place is three numbers, one per axis. A token outside every run has the same number
/// on all three: its position, moved by what the runs before it say. The run's first token would
/// be at `base` (its position, moved likewise); token `i` of the run is at `base + offsets[i]` on
/// each axis, and the token after the run at `base + advance`, where it would have been at
/// `base + offsets.len()`. See [`Batch::set_placements`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The position of the run's first token in its sequence
    pub start: i32,
    /// For each token of the run, what it adds to the run's base on each axis
    pub offsets: Arc<[[i32; 3]]>,
    /// How many places the run takes: where the tokens after it go on from
    pub advance: i32,
}

impl Placement {
    fn end(&self) -> i32 {
        self.start + self.offsets.len() as i32
    }
}

/// The place of the token at `position` of a sequence with the runs `placements`, in order.
fn place(placements: &[Placement], position: i32) -> [i32; 3] {
    let mut moved = 0;
    for run in placements {
        if position < run.start {
            break;
        }
        let base = run.start + moved;
        if position < run.end() {
            return run.offsets[(position - run.start) as usize].map(|offset| base + offset);
        }
        moved += run.advance - run.offsets.len() as i32;
    }
    [position + moved; 3]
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
    /// Whether it has a row in [`Batch::sample_rows`], or several ([`Batch::span_rows`])
    pub sample: bool,
    /// Where the state of its sequence is kept inside the span, for a snapshot: after this many of
    /// its tokens, in order, each between 1 and `len - 1` ([`Batch::keep_state`]). The model
    /// hands the state there to [`CacheView::keep_state`].
    pub keep: Vec<usize>,
    /// Whether every token of the span has a row in [`Batch::sample_rows`], not its last alone:
    /// a decoding sequence's last token followed by tokens proposed for it, each to be checked
    /// against what the model picks at the token before it ([`Batch::sample_every`]). A model
    /// that makes its logits from the hidden states at `sample_rows` needs to know nothing of it.
    pub every: bool,
    /// The adapter its sequence runs with ([`AdapterRef::id`](crate::lora::AdapterRef::id)), if
    /// it has one ([`Batch::set_adapter`])
    pub adapter: Option<u32>,
}

/// The tokens of one step, of several sequences, flattened into one list.
///
/// Spans of one token are read through the paged attention kernel when they come before every
/// longer span (a decoding sequence), and so are the spans among them that sample at every token
/// ([`Batch::sample_every`]), a row of the kernel per token; every other span is read by
/// gathering its blocks into a contiguous array first. The [`Batcher`](super::Batcher) puts the
/// decoding sequences first.
#[derive(Debug)]
pub struct Batch {
    block_size: i32,
    tokens: Vec<u32>,
    positions: Vec<i32>,
    spans: Vec<Span>,
    tables: Vec<Vec<u32>>,
    fresh: Vec<bool>,
    bidirectional: Vec<Vec<Range<i32>>>,
    /// The runs of each span's sequence that a rotary encoding of several axes places
    placements: Vec<Vec<Placement>>,
    embeddings: Vec<(usize, Array)>,
    /// The tokens before each span's first, for the models that ask for them
    history: Vec<Vec<u32>>,
    /// The token after each span's last, where it is known
    next: Vec<Option<u32>>,
    /// How many of each span's last tokens have a row in the logits ([`Batch::span_rows`])
    rows: Vec<usize>,
    /// The token ids as an array not yet evaluated, in place of `tokens`
    token_array: Option<Array>,
    arrays: OnceCell<BatchArrays>,
}

#[derive(Debug)]
struct BatchArrays {
    tokens: Array,
    positions: Array,
    places: Array,
    place_axes: Option<Array>,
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
            placements: Vec::new(),
            embeddings: Vec::new(),
            history: Vec::new(),
            next: Vec::new(),
            rows: Vec::new(),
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
        self.spans.push(Span {
            start: self.tokens.len(),
            len: tokens.len(),
            position,
            slot,
            sample,
            keep: Vec::new(),
            every: false,
            adapter: None,
        });
        self.tokens.extend_from_slice(tokens);
        self.positions.extend(position..end);
        let needed = ((end + self.block_size - 1) / self.block_size) as usize;
        self.tables.push(table[..needed].to_vec());
        self.fresh.push(fresh);
        self.bidirectional.push(bidirectional.to_vec());
        self.placements.push(Vec::new());
        self.history.push(Vec::new());
        self.next.push(None);
        self.rows.push(sample as usize);
        Ok(())
    }

    /// Gives span `span` the tokens of its sequence just before its first: the last of them is
    /// the token at the position before the span's. The batcher gives as many as the model asks
    /// for ([`BatchModel::history`](super::BatchModel::history)), fewer where the sequence has
    /// fewer before the span.
    pub fn set_history(&mut self, span: usize, tokens: &[u32]) -> Result<()> {
        let count = self.spans.len();
        let Some(history) = self.history.get_mut(span) else {
            return Err(Error::new(format!("span {span} of a batch of {count}")));
        };
        if tokens.len() > self.spans[span].position as usize {
            return Err(Error::new(format!(
                "{} tokens before a span that starts at position {}",
                tokens.len(),
                self.spans[span].position
            )));
        }
        *history = tokens.to_vec();
        Ok(())
    }

    /// The tokens just before span `span`'s first, oldest first, as [`Batch::set_history`] gave
    /// them: empty for a span at the start of its sequence, for a model that asks for none, and
    /// for a span that is not in the batch.
    pub fn history(&self, span: usize) -> &[u32] {
        self.history.get(span).map_or(&[], Vec::as_slice)
    }

    /// Gives span `span` the token of its sequence after its last, where that token is known
    /// already: the next token of a prompt that the span reads a piece of. The batcher gives it
    /// to a model that proposes tokens itself ([`BatchModel::proposes`](super::BatchModel::proposes)).
    pub fn set_next(&mut self, span: usize, token: u32) -> Result<()> {
        let count = self.spans.len();
        match self.next.get_mut(span) {
            Some(next) => *next = Some(token),
            None => return Err(Error::new(format!("span {span} of a batch of {count}"))),
        }
        Ok(())
    }

    /// The token after span `span`'s last, as [`Batch::set_next`] gave it: none for a span whose
    /// sequence ends with it (the next token is the one the step picks), and for a span that is
    /// not in the batch.
    pub fn next(&self, span: usize) -> Option<u32> {
        self.next.get(span).copied().flatten()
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

    /// Makes span `span` sample at every one of its tokens ([`Span::every`]): the span of a
    /// decoding sequence that reads its last token and tokens proposed after it. An error for a
    /// span that does not sample, or a batch whose arrays were made already.
    pub fn sample_every(&mut self, span: usize) -> Result<()> {
        if self.arrays.get().is_some() {
            return Err(Error::new("a span changed in a batch whose arrays were made already"));
        }
        match self.spans.get_mut(span) {
            Some(s) if s.sample => {
                s.every = true;
                self.rows[span] = s.len;
                Ok(())
            }
            _ => Err(Error::new(format!("span {span} of a batch of {} does not sample", self.spans.len()))),
        }
    }

    /// Gives each of the last `count` tokens of span `span` a row in [`Batch::sample_rows`], in
    /// place of the one row of a span that samples and of none of one that does not: a piece of
    /// a text whose tokens from some place on are scored against the tokens that follow them
    /// ([`BatchHandle::score`](super::BatchHandle::score)). The span is read as a piece of a
    /// prompt is, not as a span that samples at every token ([`Batch::sample_every`]): nothing of
    /// it is taken back. With a `count` of zero the span has no row. An error for more tokens
    /// than the span has, a span that samples at every token, or a batch whose arrays were made
    /// already.
    pub fn sample_last(&mut self, span: usize, count: usize) -> Result<()> {
        if self.arrays.get().is_some() {
            return Err(Error::new("a span changed in a batch whose arrays were made already"));
        }
        match self.spans.get_mut(span) {
            Some(s) if !s.every && count <= s.len => {
                s.sample = count > 0;
                self.rows[span] = count;
                Ok(())
            }
            _ => Err(Error::new(format!("rows for the last {count} tokens of span {span}"))),
        }
    }

    /// How many rows span `span` has in [`Batch::sample_rows`], those of its last tokens: one
    /// for a span that samples, one per token for a span that samples at each
    /// ([`Batch::sample_every`]), what [`Batch::sample_last`] gave it, and none for a span that
    /// does not sample or is not in the batch.
    pub fn span_rows(&self, span: usize) -> usize {
        self.rows.get(span).copied().unwrap_or(0)
    }

    /// Says which adapter span `span`'s sequence runs with: [`AdapterRef::id`] of an adapter of
    /// the model's [`AdapterSet`](crate::lora::AdapterSet), or `None` (what a span has until
    /// this is called). The batcher calls it with [`Request::adapter`](super::Request::adapter).
    ///
    /// [`AdapterRef::id`]: crate::lora::AdapterRef::id
    pub fn set_adapter(&mut self, span: usize, adapter: Option<u32>) -> Result<()> {
        let count = self.spans.len();
        let Some(s) = self.spans.get_mut(span) else {
            return Err(Error::new(format!("span {span} of a batch of {count}")));
        };
        s.adapter = adapter;
        Ok(())
    }

    /// Whether some span has an adapter.
    pub fn has_adapters(&self) -> bool {
        self.spans.iter().any(|span| span.adapter.is_some())
    }

    /// The adapter of every token, in the order of [`Batch::tokens`]: what
    /// [`AdapterSet::rows`](crate::lora::AdapterSet::rows) takes for layers that see the flat
    /// tokens. The adapters of the spans, for layers that see one row per sequence, are in
    /// [`Batch::spans`].
    pub fn token_adapters(&self) -> Vec<Option<u32>> {
        self.spans.iter().flat_map(|span| std::iter::repeat_n(span.adapter, span.len)).collect()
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

    /// Whether some sequence reads a piece of its prompt (more than one token, and not the
    /// proposed tokens of a decoding sequence, [`Span::every`]): a step with a prompt in it,
    /// where yield points between layers are worth their cost.
    pub fn has_prompt(&self) -> bool {
        self.spans.iter().any(|span| span.len > 1 && !span.every)
    }

    /// The token ids as they are on the host. In a decoding step built on the tokens of a step
    /// that is still computing these are the ids that step read, not this one's, which only
    /// [`Batch::tokens`] has; a model that needs them here says so
    /// ([`BatchModel::reads_token_ids`](super::BatchModel::reads_token_ids)) and is given no such
    /// step.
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

    /// Gives span `span` the runs of its sequence that a rotary encoding of several axes places
    /// ([`Placement`]): all of them up to the span's last token, in order, whichever step read
    /// them; a step may begin or end inside a run. An error for runs out of order or one over another,
    /// or a batch whose arrays were made already.
    pub fn set_placements(&mut self, span: usize, placements: &[Placement]) -> Result<()> {
        if self.arrays.get().is_some() {
            return Err(Error::new("placements given to a batch whose arrays were made already"));
        }
        if span >= self.spans.len() {
            return Err(Error::new(format!("no span {span} in the batch")));
        }
        let mut before = 0;
        for run in placements {
            if run.start < before || run.offsets.is_empty() || run.advance < 0 {
                return Err(Error::new("placements out of order, one over another, or of no tokens"));
            }
            before = run.end();
        }
        self.placements[span] = placements.to_vec();
        Ok(())
    }

    /// Whether some span has placed runs: the places of the batch's tokens are then not their
    /// positions.
    pub fn placed(&self) -> bool {
        self.placements.iter().any(|runs| !runs.is_empty())
    }

    /// The place of the token at `position` of span `span`'s sequence, on each axis
    /// ([`Placement`]): of any position up to the span's last, not only those of this step.
    pub fn place(&self, span: usize, position: i32) -> [i32; 3] {
        place(&self.placements[span], position)
    }

    /// The place of every token on the first axis, int32 `[tokens]`: what a rotary encoding takes
    /// for every token whose place is the same on all axes. [`Batch::positions`] itself in a batch
    /// without placed runs.
    pub fn places(&self) -> Result<&Array> {
        Ok(&self.arrays()?.places)
    }

    /// The place of every token on each axis, int32 `[tokens, 3]`, when some token of the step is
    /// in a placed run; `None` when every token of the step has one place on all axes
    /// ([`Batch::places`]).
    pub fn place_axes(&self) -> Result<Option<&Array>> {
        Ok(self.arrays()?.place_axes.as_ref())
    }

    /// The index in [`Batch::tokens`] of the last token of every span that samples, of every
    /// token of a span that samples at each ([`Span::every`]), and of the last tokens of a span
    /// given a row for several of them ([`Batch::sample_last`]), int32 `[rows]` in the order of
    /// the tokens: the rows of the hidden states to make logits of.
    pub fn sample_rows(&self) -> Result<&Array> {
        Ok(&self.arrays()?.sample_rows)
    }

    /// How many rows [`Batch::sample_rows`] has: one per span that samples, one per token of a
    /// span that samples at each, and those [`Batch::sample_last`] gave.
    pub fn samples(&self) -> usize {
        self.rows.iter().sum()
    }

    fn arrays(&self) -> Result<&BatchArrays> {
        if let Some(arrays) = self.arrays.get() {
            return Ok(arrays);
        }
        let ids: Vec<i32> = self.tokens.iter().map(|&t| t as i32).collect();
        let rows: Vec<i32> = self
            .spans
            .iter()
            .zip(&self.rows)
            .flat_map(|(span, &rows)| {
                let end = span.start + span.len;
                (end - rows..end).map(|row| row as i32)
            })
            .collect();
        let tokens = match &self.token_array {
            Some(tokens) => tokens.clone(),
            None => Array::from_i32(&ids, &[ids.len() as i32])?,
        };
        let positions = Array::from_i32(&self.positions, &[self.positions.len() as i32])?;
        let (places, place_axes) = match self.placed() {
            false => (positions.clone(), None),
            true => {
                let mut axes = Vec::with_capacity(self.positions.len() * 3);
                for (span, runs) in self.spans.iter().zip(&self.placements) {
                    for position in span.position..span.position + span.len as i32 {
                        axes.extend(place(runs, position));
                    }
                }
                let first: Vec<i32> = axes.iter().step_by(3).copied().collect();
                let apart = axes.chunks_exact(3).any(|at| at[0] != at[1] || at[0] != at[2]);
                let tokens = self.positions.len() as i32;
                (Array::from_i32(&first, &[tokens])?, apart.then(|| Array::from_i32(&axes, &[tokens, 3])).transpose()?)
            }
        };
        let arrays = BatchArrays {
            tokens,
            positions,
            places,
            place_axes,
            sample_rows: Array::from_i32(&rows, &[rows.len() as i32])?,
        };
        Ok(self.arrays.get_or_init(|| arrays))
    }

    /// The number of leading spans read by the paged kernel: those of one token, and those that
    /// sample at every token.
    fn decoding(&self) -> usize {
        self.spans.iter().take_while(|span| span.len == 1 || span.every).count()
    }
}

/// One layer's arrays in the cache.
enum Pool {
    Attention { keys: Kv, values: Kv },
    State(States),
    Rows(RowPool),
    None,
}

/// The rows of a [`LayerCache::Rows`] layer, `[blocks, block_size / every, ...shape]`.
struct RowPool {
    pool: Array,
    shape: Vec<i32>,
    dtype: Dtype,
    every: i32,
    /// Rows in a block
    per_block: i32,
}

impl Pool {
    /// The arrays whose first axis is the blocks: what moves with a block.
    fn block_arrays(&self) -> Vec<&Array> {
        match self {
            Pool::Attention { keys, values } => keys.arrays().into_iter().chain(values.arrays()).collect(),
            Pool::Rows(rows) => vec![&rows.pool],
            Pool::State(_) | Pool::None => Vec::new(),
        }
    }

    fn block_arrays_mut(&mut self) -> Vec<&mut Array> {
        match self {
            Pool::Attention { keys, values } => keys.arrays_mut().into_iter().chain(values.arrays_mut()).collect(),
            Pool::Rows(rows) => vec![&mut rows.pool],
            Pool::State(_) | Pool::None => Vec::new(),
        }
    }
}

/// The keys or the values of one attention layer, `[blocks, kv_heads, block_size, head_dim]`:
/// in the layer's element type, or packed in 8 or 4 bits ([`PagedCache::with_quantization`]).
enum Kv {
    Plain(Array),
    /// `packed` `[blocks, kv_heads, block_size, head_dim * bits / 32]` uint32; `scales` and
    /// `biases` `[blocks, kv_heads, block_size, head_dim / group_size]` in the layer's element type
    Packed {
        packed: Array,
        scales: Array,
        biases: Array,
        group_size: i32,
        bits: i32,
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
                bits: q.bits(),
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
            Kv::Packed { packed, scales, biases, group_size, bits } => {
                PagedKv::Packed { packed, scales, biases, group_size: *group_size, bits: *bits }
            }
        }
    }

    /// Writes `new`, `[tokens, kv_heads, head_dim]`, at the blocks and offsets of the tokens.
    fn write(&mut self, new: &Array, blocks: &Array, offsets: &Array, dtype: Dtype) -> Result<()> {
        let (tokens, kv_heads) = (new.shape()[0], new.shape()[1]);
        let new = new.astype(dtype)?;
        let parts = match self {
            Kv::Plain(_) => vec![new],
            Kv::Packed { group_size, bits, .. } => {
                let (packed, scales, biases) =
                    quantize(&new, Quantization::Affine { group_size: *group_size, bits: *bits })?;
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

    /// The keys or values at `offsets` of `blocks`, two index arrays of one shape `I`:
    /// `[...I, kv_heads, head_dim]`, unpacked.
    fn gather_rows(&self, blocks: &Array, offsets: &Array) -> Result<Array> {
        let rows = |pool: &Array| -> Result<Array> {
            let shape = pool.shape();
            let mut out = blocks.shape();
            out.extend([shape[1], shape[3]]);
            pool.gather(&[blocks, offsets], &[0, 2], &[1, shape[1], 1, shape[3]])?.reshape(&out)
        };
        match self {
            Kv::Plain(pool) => rows(pool),
            Kv::Packed { packed, scales, biases, group_size, bits } => dequantize(
                &rows(packed)?,
                &rows(scales)?,
                Some(&rows(biases)?),
                Quantization::Affine { group_size: *group_size, bits: *bits },
            ),
        }
    }

    /// The blocks of `table`, `[blocks, kv_heads, block_size, head_dim]`, unpacked.
    fn gather(&self, table: &Array) -> Result<Array> {
        match self {
            Kv::Plain(pool) => pool.take(table, 0),
            Kv::Packed { packed, scales, biases, group_size, bits } => dequantize(
                &packed.take(table, 0)?,
                &scales.take(table, 0)?,
                Some(&biases.take(table, 0)?),
                Quantization::Affine { group_size: *group_size, bits: *bits },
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
    /// How the values are packed, and the keys
    quantization: Option<Quantization>,
    key_quantization: Option<Quantization>,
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
        for layer in &layers {
            if let LayerCache::Rows { shape, every, .. } = layer {
                if *every < 1 || block_size % every != 0 || shape.iter().any(|&n| n < 1) {
                    return Err(Error::new(format!(
                        "rows of shape {shape:?} for every {every} positions, in blocks of {block_size}"
                    )));
                }
            }
        }
        let pools: Result<Vec<Pool>> =
            layers.iter().map(|layer| make_pool(layer, block_size, blocks as i32, slots as i32, None, None)).collect();
        Ok(PagedCache {
            block_size,
            layers,
            pools: pools?,
            blocks: Blocks::new(blocks),
            slots,
            quantization: None,
            key_quantization: None,
            kept: Vec::new(),
        })
    }

    /// The cache with the keys and values of its attention layers packed in 8 or 4 bits, as MLX's
    /// affine quantization packs them along the head's features with a scale and a bias per
    /// group of `group_size` (`Quantization::Affine { group_size, bits }`, what mlx-lm's
    /// `QuantizedKVCache` keeps with `kv_bits=8` or `kv_bits=4`). A block takes
    /// `(bits + 2 * 16 / group_size) / 16` of the bytes of bfloat16: 0.53 in 8 bits and 0.28 in 4
    /// with groups of 64, 0.31 in 4 bits with groups of 32. What is written is rounded to 256
    /// or 16 levels per group, a 255th or a 15th of the group's range apart: an element is read
    /// within half a level of what was written, or within one level at the end of the range
    /// nearer zero, where MLX's levels can stop short of it (one of them is zero). Attention
    /// reads keys and values close to those written but not equal: the model's outputs change,
    /// in 4 bits far more than in 8. A
    /// position's packed form depends on that position's keys and values alone, not on its
    /// neighbours or on the step that wrote it. Decoding sequences read the packed blocks in the
    /// paged kernel when [`paged::supports_packed_bits`] allows; prompt chunks unpack the blocks
    /// they gather. Made empty, as [`PagedCache::new`] makes it.
    pub fn with_quantization(self, quantization: Option<Quantization>) -> Result<PagedCache> {
        self.with_quantizations(quantization, quantization)
    }

    /// [`PagedCache::with_quantization`] with the keys packed in other bits than the values (keys
    /// in 8 bits and values in 4, say): both packed, with one group size, or neither.
    pub fn with_quantizations(self, keys: Option<Quantization>, values: Option<Quantization>) -> Result<PagedCache> {
        let (k, v) = match (keys, values) {
            (None, None) => return Ok(self),
            (Some(k), Some(v)) => (k, v),
            _ => return Err(Error::new("keys and values are both packed or both plain")),
        };
        for q in [k, v] {
            if !matches!(q, Quantization::Affine { bits: 4 | 8, group_size } if [32, 64, 128].contains(&group_size)) {
                return Err(Error::new(format!(
                    "keys and values are packed in 8 or 4 bits with groups of 32, 64 or 128, not as {q:?}"
                )));
            }
        }
        if k.group_size() != v.group_size() {
            return Err(Error::new(format!(
                "keys in groups of {} and values in groups of {}",
                k.group_size(),
                v.group_size()
            )));
        }
        for layer in &self.layers {
            if let LayerCache::Attention { head_dim, .. } = layer {
                if head_dim % v.group_size() != 0 {
                    return Err(Error::new(format!("heads of {head_dim} features in groups of {}", v.group_size())));
                }
            }
        }
        let capacity = self.capacity() as i32;
        let pools: Result<Vec<Pool>> = self
            .layers
            .iter()
            .map(|layer| make_pool(layer, self.block_size, capacity, self.slots as i32, Some(k), Some(v)))
            .collect();
        Ok(PagedCache { pools: pools?, quantization: Some(v), key_quantization: Some(k), ..self })
    }

    /// How the values are packed, if they are; the keys too unless
    /// [`PagedCache::key_quantization`] says otherwise.
    pub fn quantization(&self) -> Option<Quantization> {
        self.quantization
    }

    /// How the keys are packed, if they are.
    pub fn key_quantization(&self) -> Option<Quantization> {
        self.key_quantization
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

    /// Bytes one block takes over all attention layers, keys and values, and all layers of rows.
    pub fn bytes_per_block(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| match layer {
                LayerCache::Attention { kv_heads, head_dim, dtype, .. } => {
                    let position = |quantization: Option<Quantization>| match quantization {
                        None => *head_dim as usize * dtype.size(),
                        Some(q) => {
                            let groups = (*head_dim / q.group_size()) as usize;
                            *head_dim as usize * q.bits() as usize / 8 + 2 * groups * dtype.size()
                        }
                    };
                    (*kv_heads as usize)
                        * (self.block_size as usize)
                        * (position(self.key_quantization) + position(self.quantization))
                }
                LayerCache::Rows { shape, dtype, every } => {
                    (self.block_size / every) as usize * shape.iter().product::<i32>() as usize * dtype.size()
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

    /// Takes back a block [`PagedCache::evict`] freed, its keys and values as they were, under its
    /// name and held until [`PagedCache::put_back`]. False when it was taken since.
    pub fn hold_back(&mut self, block: u32, name: BlockName) -> bool {
        self.blocks.hold_back(block, name)
    }

    /// Lets go of a block [`PagedCache::hold_back`] held, cached in the place it had.
    pub fn put_back(&mut self, name: &BlockName) {
        self.blocks.put_back(name)
    }

    /// The cached blocks that would be evicted first.
    pub fn oldest_cached(&self, count: usize) -> Vec<(u32, BlockName)> {
        self.blocks.oldest_cached(count)
    }

    /// Makes the pools `blocks` blocks long, copying what they hold, one array at a time: each
    /// copy is made at once, and the array it copies goes, so that no more than one array is
    /// there twice, where copies left to the next step would all be made in it beside the arrays
    /// they copy.
    pub fn grow(&mut self, blocks: u32) -> Result<()> {
        let before = self.capacity();
        if blocks <= before {
            return Ok(());
        }
        let extra = (blocks - before) as i32;
        for pool in self.pools.iter_mut() {
            for array in pool.block_arrays_mut() {
                let mut shape = array.shape();
                shape[0] = extra;
                let dtype = array.dtype().ok_or_else(|| Error::new("a pool without an element type"))?;
                *array = concatenate(&[array, &Array::zeros(&shape, dtype)?], 0)?;
                array.eval()?;
            }
        }
        self.blocks.grow(blocks);
        Ok(())
    }

    /// Makes the pools `blocks` blocks long, moving the blocks in use (held or cached) numbered
    /// `blocks` or more to free numbers below it, and copying what is left into new pools so that
    /// the old ones' memory goes. Returns the moves, `(from, to)`, for the block tables of the
    /// sequences that hold them. An error, and nothing changes, when more than `blocks` blocks are
    /// in use. Done between steps, one array at a time as [`Self::grow`]: a copy of what stays of
    /// an array is next to it while it runs.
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
            for array in pool.block_arrays_mut() {
                if !moves.is_empty() {
                    let mut shape = array.shape();
                    shape[0] = moves.len() as i32;
                    shape.insert(1, 1);
                    let moved = array.take(&from, 0)?.reshape(&shape)?;
                    *array = array.scatter(&[&to], &moved, &[0])?;
                }
                // a gather: a new buffer of what stays, not a view of the old one
                *array = array.take(&keep, 0)?;
                array.eval()?;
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
                Pool::State(states) => arrays.extend(states.arrays()),
                blocks => arrays.extend(blocks.block_arrays()),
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
            Some(Pool::State(states)) => states.arrays(),
            Some(blocks) => blocks.block_arrays(),
            None => Vec::new(),
        }
    }

    /// The keys and values of one block in every attention layer, `[kv_heads, block_size,
    /// head_dim]` each, keys then values layer by layer: what the disk tier writes. Packed
    /// ([`PagedCache::with_quantization`]), keys and values are three arrays each: the packed
    /// elements, the scales and the biases. A layer of rows ([`LayerCache::Rows`]) gives one
    /// array, `[block_size / every, ...shape]`, at its place among the layers.
    pub fn read_block(&self, block: u32) -> Result<Vec<Array>> {
        self.check_block(block)?;
        let mut arrays = Vec::new();
        for pool in &self.pools {
            for array in pool.block_arrays() {
                arrays.push(array.at(0, block as i32)?);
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
            for target in pool.block_arrays_mut() {
                let array = given.next().ok_or_else(|| Error::new("fewer arrays than the block's layers"))?;
                let mut shape = vec![1, 1];
                shape.extend(array.shape());
                let dtype = target.dtype().ok_or_else(|| Error::new("a pool without an element type"))?;
                *target = target.scatter(&[&index], &array.astype(dtype)?.reshape(&shape)?, &[0])?;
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
            for array in pool.block_arrays() {
                arrays.push(array.take(&index, 0)?);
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
        let shapes: Vec<Vec<i32>> =
            self.pools.iter().flat_map(Pool::block_arrays).map(|array| array.shape()[1..].to_vec()).collect();
        for given in arrays {
            if given.len() != shapes.len() || given.iter().zip(&shapes).any(|(array, shape)| &array.shape() != shape) {
                return Err(Error::new("a block's arrays are not those of the pools' layers"));
            }
        }
        let numbers: Vec<i32> = blocks.iter().map(|&b| b as i32).collect();
        let index = Array::from_i32(&numbers, &[numbers.len() as i32])?;
        let mut at = 0;
        for pool in &mut self.pools {
            for target in pool.block_arrays_mut() {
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
                    arrays.push(array.reshape(shape)?);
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
        Ok(CacheView { cache: self, batch, step: OnceCell::new(), aside: Vec::new() })
    }
}

fn make_pool(
    layer: &LayerCache,
    block_size: i32,
    blocks: i32,
    slots: i32,
    key_quantization: Option<Quantization>,
    quantization: Option<Quantization>,
) -> Result<Pool> {
    Ok(match layer {
        LayerCache::Attention { kv_heads, head_dim, dtype, .. } => Pool::Attention {
            keys: Kv::zeros(blocks, *kv_heads, block_size, *head_dim, *dtype, key_quantization)?,
            values: Kv::zeros(blocks, *kv_heads, block_size, *head_dim, *dtype, quantization)?,
        },
        LayerCache::State { shapes, dtype } => Pool::State(States::new(shapes, *dtype, slots as u32)),
        LayerCache::Rows { shape, dtype, every } => {
            let per_block = block_size / every;
            let mut pool = vec![blocks, per_block];
            pool.extend(shape);
            Pool::Rows(RowPool {
                pool: Array::zeros(&pool, *dtype)?.contiguous()?,
                shape: shape.clone(),
                dtype: *dtype,
                every: *every,
                per_block,
            })
        }
        LayerCache::None => Pool::None,
    })
}

/// The arrays a step's attention layers share, made at the first of them.
struct StepArrays {
    /// The block and the offset in it of every token's position
    write_blocks: Array,
    write_offsets: Array,
    /// How many leading spans are read by the paged kernel, and how many tokens they have: a
    /// row of the kernel each
    decoding: usize,
    decoding_rows: usize,
    /// Their block tables `[rows, width]` and the positions each sees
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
    /// What a model put aside during the step, by layer ([`CacheView::put_aside`])
    aside: Vec<(usize, Vec<Array>)>,
}

impl CacheView<'_> {
    pub fn batch(&self) -> &Batch {
        self.batch
    }

    /// Keeps arrays of layer `layer` until the end of the step, for the model's own use later in
    /// it: what [`BatchModel::settle_state`](super::BatchModel::settle_state) reads again once
    /// the step's tokens are known. Replaces what was put aside for the layer before.
    pub fn put_aside(&mut self, layer: usize, arrays: Vec<Array>) {
        self.aside.retain(|(l, _)| *l != layer);
        self.aside.push((layer, arrays));
    }

    /// What [`CacheView::put_aside`] kept for layer `layer` in this step.
    pub fn aside(&self, layer: usize) -> Option<&[Array]> {
        self.aside.iter().find(|(l, _)| *l == layer).map(|(_, arrays)| &arrays[..])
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
        let decoding_rows: usize = batch.spans[..decoding].iter().map(|span| span.len).sum();
        let (mut decode_tables, mut decode_lengths, mut longest) = (None, None, 0);
        if decoding > 0 {
            let width = batch.tables[..decoding].iter().map(Vec::len).max().unwrap_or(0).max(1);
            let mut table = vec![0i32; decoding_rows * width];
            let mut lengths = Vec::with_capacity(decoding_rows);
            for (span, blocks) in batch.spans[..decoding].iter().zip(&batch.tables) {
                // a row per token: each sees its sequence up to itself, the tokens of the span
                // before it included, whose keys the step writes before it reads
                for at in 0..span.len {
                    let row = lengths.len();
                    for (i, &block) in blocks.iter().enumerate() {
                        table[row * width + i] = block as i32;
                    }
                    lengths.push(span.position + at as i32 + 1);
                }
            }
            longest = lengths.iter().copied().max().unwrap_or(0);
            decode_tables = Some(Array::from_i32(&table, &[decoding_rows as i32, width as i32])?);
            decode_lengths = Some(Array::from_i32(&lengths, &[decoding_rows as i32])?);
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
            decoding_rows,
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
            let rows = step.decoding_rows as i32;
            let decode_queries = match rows == tokens {
                true => queries.clone(),
                false => queries.range(0, ..rows)?,
            };
            let reads = |pool: &Kv| match pool {
                Kv::Plain(_) => paged::supports(head_dim),
                Kv::Packed { group_size, bits, .. } => paged::supports_packed_bits(head_dim, *group_size, *bits),
            };
            let kernel = reads(key_pool) && reads(value_pool);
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
                        let query = decode_queries.range(0, span.start as i32..(span.start + span.len) as i32)?;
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

    /// [`CacheView::attend`] where every token reads only the positions `selected` lists for it:
    /// the keys and values of the step's tokens are written as `attend` writes them, and the
    /// output of each token is its attention over the listed positions of its own sequence, those
    /// written in this step included.
    ///
    /// What a model uses whose layers pick, per query, the positions worth reading (the best
    /// blocks by a score of its own, and the query's unfinished block). The result is what
    /// `attend` gives under a mask that allows the listed positions and no others; with every
    /// position up to the token's own listed, it is what `attend` gives.
    ///
    /// How the selected rows are read is [`SelectedRead`]'s: gathered, a decoding step costs
    /// `width` keys per sequence however long the sequence is. The paged kernel is not used. An
    /// error for a layer with a window and for options with sinks, a soft cap or bidirectional
    /// spans.
    pub fn attend_selected(
        &mut self,
        layer: usize,
        queries: &Array,
        keys: &Array,
        values: &Array,
        o: &Attend<'_>,
        selected: &Selected<'_>,
    ) -> Result<Array> {
        let (kv_heads, head_dim, dtype, window) = match self.cache.layers.get(layer) {
            Some(LayerCache::Attention { kv_heads, head_dim, dtype, window }) => {
                (*kv_heads, *head_dim, *dtype, *window)
            }
            _ => return Err(Error::new(format!("layer {layer} has no attention cache"))),
        };
        if window.is_some() || o.sinks.is_some() || o.soft_cap.is_some() || o.bidirectional {
            return Err(Error::new(
                "attention over selected positions with a window, sinks, a soft cap or bidirectional spans",
            ));
        }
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
        let positions = selected.positions;
        let p = positions.shape();
        if p.len() != 2 || p[0] != tokens || p[1] < 1 || positions.dtype() != Some(Dtype::Int32) {
            return Err(Error::new(format!(
                "selected positions of shape {p:?} and type {:?} for {tokens} tokens; int32 [tokens, width]",
                positions.dtype()
            )));
        }
        let width = p[1];
        self.step()?;
        let step = self.step.get().ok_or_else(|| Error::new("the step's arrays are missing"))?;
        let Some(Pool::Attention { keys: key_pool, values: value_pool }) = self.cache.pools.get_mut(layer) else {
            return Err(Error::new(format!("layer {layer} has no attention pool")));
        };
        key_pool.write(keys, &step.write_blocks, &step.write_offsets, dtype)?;
        value_pool.write(values, &step.write_blocks, &step.write_offsets, dtype)?;
        let (key_pool, value_pool) = (&*key_pool, &*value_pool);
        let part = |array: &Array, range: Range<i32>| -> Result<Array> {
            match range.start == 0 && range.end == tokens {
                true => Ok(array.clone()),
                false => array.range(0, range),
            }
        };

        let mut pieces = Vec::new();
        // the leading spans of one token that gather: one call for all of them
        let mut together = 0;
        if let Some(tables) = &step.decode_tables {
            if selected.read.gathers(1, width, step.longest) {
                together = step.decoding;
                let range = 0..step.decoding_rows as i32;
                let (query, at) = (part(queries, range.clone())?, part(positions, range)?);
                pieces.push(gathered_rows(key_pool, value_pool, tables, &at, &query, o.scale, dtype)?);
            }
        }
        for (i, span) in self.batch.spans.iter().enumerate().skip(together) {
            let ids: Vec<i32> = self.batch.tables[i].iter().map(|&b| b as i32).collect();
            let range = span.start as i32..(span.start + span.len) as i32;
            let (query, at) = (part(queries, range.clone())?, part(positions, range)?);
            let context = span.position + span.len as i32;
            pieces.push(match selected.read.gathers(span.len as i32, width, context) {
                true => {
                    let table = Array::from_i32(&ids, &[1, ids.len() as i32])?;
                    gathered_rows(key_pool, value_pool, &table, &at, &query, o.scale, dtype)?
                }
                false => {
                    let table = Array::from_i32(&ids, &[ids.len() as i32])?;
                    masked(key_pool, value_pool, &table, context, &at, &query, o.scale, dtype)?
                }
            });
        }
        match pieces.len() {
            1 => pieces.pop().ok_or_else(|| Error::new("no attention output")),
            _ => concatenate(&pieces.iter().collect::<Vec<_>>(), 0),
        }
    }

    /// [`CacheView::attend`] where every token reads the groups of positions `selected` lists
    /// for it and the unfinished group it is in: the keys and values of the step's tokens are
    /// written as `attend` writes them, and the output of the token at position `p` is its
    /// attention over the positions of its listed groups and the positions from
    /// `(p + 1) / size * size` to `p`, those written in this step included.
    ///
    /// What a model uses whose layers pick, per query, the best groups of positions by a score
    /// of its own. The result is what `attend` gives under a mask that allows those positions
    /// and no others, to rounding: read in place ([`GroupRead`]), a softmax is kept in float32
    /// over keys taken in another order than MLX's attention takes them. Spans marked in
    /// [`SelectedGroups::every`] read every position, as `attend` reads them, so that one call
    /// serves a step of sequences beyond the selection's width and sequences still under it.
    ///
    /// An error for a layer with a window and for options with sinks, a soft cap or
    /// bidirectional spans.
    pub fn attend_groups(
        &mut self,
        layer: usize,
        queries: &Array,
        keys: &Array,
        values: &Array,
        o: &Attend<'_>,
        selected: &SelectedGroups<'_>,
    ) -> Result<Array> {
        let (kv_heads, head_dim, dtype, window) = match self.cache.layers.get(layer) {
            Some(LayerCache::Attention { kv_heads, head_dim, dtype, window }) => {
                (*kv_heads, *head_dim, *dtype, *window)
            }
            _ => return Err(Error::new(format!("layer {layer} has no attention cache"))),
        };
        if window.is_some() || o.sinks.is_some() || o.soft_cap.is_some() || o.bidirectional {
            return Err(Error::new(
                "attention over selected groups with a window, sinks, a soft cap or bidirectional spans",
            ));
        }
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
        let (groups, size) = (selected.groups, selected.size);
        let g = groups.shape();
        let block_size = self.batch.block_size;
        if g.len() != 2 || g[0] != tokens || g[1] < 1 || groups.dtype() != Some(Dtype::Int32) {
            return Err(Error::new(format!(
                "selected groups of shape {g:?} and type {:?} for {tokens} tokens; int32 [tokens, n]",
                groups.dtype()
            )));
        }
        if size < 1 || block_size % size != 0 {
            return Err(Error::new(format!("groups of {size} positions in blocks of {block_size}")));
        }
        let spans = self.batch.spans.len();
        if !selected.every.is_empty() && selected.every.len() != spans {
            return Err(Error::new(format!("{} marks for the {spans} spans of a batch", selected.every.len())));
        }
        let listed = g[1];
        let width = listed * size + size - 1;
        self.step()?;
        let step = self.step.get().ok_or_else(|| Error::new("the step's arrays are missing"))?;
        let Some(Pool::Attention { keys: key_pool, values: value_pool }) = self.cache.pools.get_mut(layer) else {
            return Err(Error::new(format!("layer {layer} has no attention pool")));
        };
        key_pool.write(keys, &step.write_blocks, &step.write_offsets, dtype)?;
        value_pool.write(values, &step.write_blocks, &step.write_offsets, dtype)?;
        let (key_pool, value_pool) = (&*key_pool, &*value_pool);

        // what reads each span
        let plain = match (key_pool, value_pool) {
            (Kv::Plain(keys), Kv::Plain(values)) => Some((keys, values)),
            _ => None,
        };
        let able = plain.is_some()
            && selected::supports(head_dim, block_size, size)
            && matches!(dtype, Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32);
        if let (GroupRead::InPlace(_), false) = (selected.read, able) {
            return Err(Error::new(format!(
                "selected groups read in place: keys or values kept packed, or heads of {head_dim} of {dtype:?} in \
                 blocks of {block_size} with groups of {size}; GroupRead::Mask and GroupRead::Gather read them"
            )));
        }
        let ways: Vec<Way> = self
            .batch
            .spans
            .iter()
            .enumerate()
            .map(|(i, span)| {
                if selected.every.get(i).copied().unwrap_or(false) {
                    return Way::Every;
                }
                let (length, context) = (span.len as i32, span.position + span.len as i32);
                match selected.read {
                    GroupRead::InPlace(_) => Way::InPlace,
                    GroupRead::Mask => Way::Mask,
                    GroupRead::Gather => Way::Gather,
                    GroupRead::Auto => match able && GroupRead::in_place(length, width, span.position) {
                        true => Way::InPlace,
                        false => match SelectedRead::Auto.gathers(length, width, context) {
                            true => Way::Gather,
                            false => Way::Mask,
                        },
                    },
                }
            })
            .collect();
        let part = |array: &Array, range: Range<i32>| -> Result<Array> {
            match range.start == 0 && range.end == tokens {
                true => Ok(array.clone()),
                false => array.range(0, range),
            }
        };
        let token_range = |first: usize, end: usize| -> Range<i32> {
            let start = self.batch.spans[first].start as i32;
            let last = &self.batch.spans[end - 1];
            start..(last.start + last.len) as i32
        };

        let mut pieces = Vec::new();
        let mut i = 0;
        while i < spans {
            let way = ways[i];
            // the spans after this one that are read the same way, in one call where one call
            // reads several
            let mut end = i + 1;
            let joins = |at: usize| match way {
                Way::InPlace => true,
                Way::Every => at < step.decoding && i < step.decoding,
                Way::Mask | Way::Gather => false,
            };
            while end < spans && ways[end] == way && joins(end) {
                end += 1;
            }
            let range = token_range(i, end);
            let query = part(queries, range.clone())?;
            match way {
                Way::InPlace => {
                    let (keys, values) = plain.ok_or_else(|| Error::new("keys or values kept packed"))?;
                    let widest = self.batch.tables[i..end].iter().map(Vec::len).max().unwrap_or(0).max(1);
                    let mut tables = vec![0i32; (end - i) * widest];
                    let mut rows = Vec::with_capacity(2 * range.len());
                    for (at, (span, table)) in
                        self.batch.spans[i..end].iter().zip(&self.batch.tables[i..end]).enumerate()
                    {
                        for (j, &block) in table.iter().enumerate() {
                            tables[at * widest + j] = block as i32;
                        }
                        for position in span.position..span.position + span.len as i32 {
                            rows.extend([at as i32, position]);
                        }
                    }
                    let tables = Array::from_i32(&tables, &[(end - i) as i32, widest as i32])?;
                    let rows = Array::from_i32(&rows, &[range.len() as i32, 2])?;
                    let layout = match selected.read {
                        GroupRead::InPlace(layout) => layout,
                        _ => None,
                    };
                    let options = GroupOptions { scale: o.scale, layout };
                    pieces.push(selected::selected_group_attention(
                        &query,
                        keys,
                        values,
                        &tables,
                        &rows,
                        &part(groups, range)?,
                        size,
                        &options,
                    )?);
                }
                Way::Every => {
                    let reads = |pool: &Kv| match pool {
                        Kv::Plain(_) => paged::supports(head_dim),
                        Kv::Packed { group_size, bits, .. } => {
                            paged::supports_packed_bits(head_dim, *group_size, *bits)
                        }
                    };
                    let kernel = i < step.decoding && reads(key_pool) && reads(value_pool);
                    match (kernel, &step.decode_tables, &step.decode_lengths) {
                        (true, Some(tables), Some(lengths)) => {
                            let whole = range.start == 0 && range.end == step.decoding_rows as i32;
                            let cut = |array: &Array| match whole {
                                true => Ok(array.clone()),
                                false => array.range(0, range.clone()),
                            };
                            let options = PagedOptions {
                                scale: o.scale,
                                window: None,
                                soft_cap: None,
                                sinks: None,
                                partitions: None,
                                query_group: None,
                            };
                            pieces.push(paged::paged_attention_kv(
                                &query,
                                key_pool.paged(),
                                value_pool.paged(),
                                &cut(tables)?,
                                &cut(lengths)?,
                                step.longest,
                                &options,
                            )?);
                        }
                        _ => {
                            for at in i..end {
                                let span = &self.batch.spans[at];
                                let ids: Vec<i32> = self.batch.tables[at].iter().map(|&b| b as i32).collect();
                                let table = Array::from_i32(&ids, &[ids.len() as i32])?;
                                let query = part(queries, token_range(at, at + 1))?;
                                pieces.push(gathered(key_pool, value_pool, &table, span, &query, o, None, &[], dtype)?);
                            }
                        }
                    }
                }
                Way::Mask | Way::Gather => {
                    let span = &self.batch.spans[i];
                    let ids: Vec<i32> = self.batch.tables[i].iter().map(|&b| b as i32).collect();
                    let context = span.position + span.len as i32;
                    let at = group_positions(&part(groups, range)?, size, span)?;
                    pieces.push(match way {
                        Way::Gather => {
                            let table = Array::from_i32(&ids, &[1, ids.len() as i32])?;
                            gathered_rows(key_pool, value_pool, &table, &at, &query, o.scale, dtype)?
                        }
                        _ => {
                            let table = Array::from_i32(&ids, &[ids.len() as i32])?;
                            masked(key_pool, value_pool, &table, context, &at, &query, o.scale, dtype)?
                        }
                    });
                }
            }
            i = end;
        }
        match pieces.len() {
            1 => pieces.pop().ok_or_else(|| Error::new("no attention output")),
            _ => concatenate(&pieces.iter().collect::<Vec<_>>(), 0),
        }
    }

    fn row_pool(&self, layer: usize) -> Result<&RowPool> {
        match self.cache.pools.get(layer) {
            Some(Pool::Rows(rows)) => Ok(rows),
            _ => Err(Error::new(format!("layer {layer} keeps no rows"))),
        }
    }

    /// Writes the rows of the step's tokens in a layer of one row per position
    /// ([`LayerCache::Rows`] with `every` 1): `rows` is `[tokens, ...shape]`.
    ///
    /// As with the keys, a step writes before it reads: a pool that a read of the same step
    /// holds is copied whole by the write.
    pub fn set_rows(&mut self, layer: usize, rows: &Array) -> Result<()> {
        let tokens = self.batch.len() as i32;
        let pool = self.row_pool(layer)?;
        let given = rows.shape();
        if pool.every != 1 || given.first() != Some(&tokens) || given[1..] != pool.shape[..] {
            return Err(Error::new(format!(
                "rows of shape {given:?} for {tokens} tokens in a layer of rows of {:?} for every {} positions",
                pool.shape, pool.every
            )));
        }
        self.step()?;
        let step = self.step.get().ok_or_else(|| Error::new("the step's arrays are missing"))?;
        let Some(Pool::Rows(pool)) = self.cache.pools.get_mut(layer) else {
            return Err(Error::new(format!("layer {layer} keeps no rows")));
        };
        pool.write(rows, &step.write_blocks, &step.write_offsets)
    }

    /// Writes rows `first` to `first + n - 1` of the sequence of span `span` in a layer of rows:
    /// `rows` is `[n, ...shape]`. The rows' groups must have begun by the end of the span: row
    /// `r` is of positions `r * every` and after, and the block of a position the step does not
    /// reach may not be the sequence's yet.
    pub fn set_rows_of(&mut self, layer: usize, span: usize, first: i32, rows: &Array) -> Result<()> {
        let pool = self.row_pool(layer)?;
        let given = rows.shape();
        let count = given.first().copied().unwrap_or(0);
        if count < 1 || given[1..] != pool.shape[..] {
            return Err(Error::new(format!("rows of shape {given:?} in a layer of rows of {:?}", pool.shape)));
        }
        let (blocks, offsets) = self.row_places(pool, span, first..first + count)?;
        let (blocks, offsets) = (Array::from_i32(&blocks, &[count])?, Array::from_i32(&offsets, &[count])?);
        let Some(Pool::Rows(pool)) = self.cache.pools.get_mut(layer) else {
            return Err(Error::new(format!("layer {layer} keeps no rows")));
        };
        pool.write(rows, &blocks, &offsets)
    }

    /// Rows `range` of the sequence of span `span` in a layer of rows, `[n, ...shape]`: those of
    /// earlier steps and those written in this one. The rows' groups must have begun by the end
    /// of the span.
    pub fn rows(&self, layer: usize, span: usize, range: Range<i32>) -> Result<Array> {
        let pool = self.row_pool(layer)?;
        if range.start == range.end {
            let mut shape = vec![0];
            shape.extend(&pool.shape);
            return Array::zeros(&shape, pool.dtype);
        }
        let (blocks, _) = self.row_places(pool, span, range.clone())?;
        // the blocks the rows are in, once each, in order
        let mut table = blocks;
        table.dedup();
        let first = range.start / pool.per_block * pool.per_block;
        let mut shape = vec![table.len() as i32 * pool.per_block];
        shape.extend(&pool.shape);
        let table = Array::from_i32(&table, &[table.len() as i32])?;
        pool.pool.take(&table, 0)?.reshape(&shape)?.range(0, range.start - first..range.end - first)
    }

    /// Reads the cached keys and values `[kv_heads, range.len(), head_dim]` of `span` across
    /// logical positions `range` from attention layer `layer`. Used by cross-layer KV sharing
    /// architectures such as LastKV (where consumer layers attend to a shared donor layer's KV).
    pub fn read_kv_span(&self, layer: usize, span: usize, range: Range<i32>) -> Result<(Array, Array)> {
        let (kv_heads, head_dim, dtype) = match self.cache.layers.get(layer) {
            Some(LayerCache::Attention { kv_heads, head_dim, dtype, .. }) => (*kv_heads, *head_dim, *dtype),
            _ => return Err(Error::new(format!("layer {layer} has no attention cache"))),
        };
        if range.start >= range.end {
            let empty = Array::zeros(&[kv_heads, 0, head_dim], dtype)?;
            return Ok((empty.clone(), empty));
        }
        let Some(s) = self.batch.spans.get(span) else {
            return Err(Error::new(format!("span {span} of a batch of {}", self.batch.spans.len())));
        };
        let end = s.position + s.len as i32;
        if range.start < 0 || range.end > end {
            return Err(Error::new(format!("read_kv_span {range:?} out of bounds for sequence of {end} positions")));
        }
        let Some(Pool::Attention { keys: key_pool, values: value_pool }) = self.cache.pools.get(layer) else {
            return Err(Error::new(format!("layer {layer} has no attention pool")));
        };
        let bs = self.batch.block_size;
        let first_blk = (range.start / bs) as usize;
        let last_blk = ((range.end - 1) / bs) as usize;
        let table_slice = &self.batch.tables[span][first_blk..=last_blk];
        let block_ids: Vec<i32> = table_slice.iter().map(|&b| b as i32).collect();
        let n_blk = block_ids.len() as i32;
        let idx = Array::from_i32(&block_ids, &[n_blk])?;
        let k_blocks = key_pool.gather(&idx)?; // [n_blk, kv_heads, bs, head_dim]
        let v_blocks = value_pool.gather(&idx)?;
        let total_len = n_blk * bs;
        let offset = range.start - (first_blk as i32 * bs);
        let len = range.end - range.start;
        let k_flat = k_blocks.transpose_axes(&[1, 0, 2, 3])?.reshape(&[kv_heads, total_len, head_dim])?.slice_axis(
            1,
            offset,
            offset + len,
            1,
        )?;
        let v_flat = v_blocks.transpose_axes(&[1, 0, 2, 3])?.reshape(&[kv_heads, total_len, head_dim])?.slice_axis(
            1,
            offset,
            offset + len,
            1,
        )?;
        Ok((k_flat, v_flat))
    }

    /// The block and the row in it of each of the rows `range` of a span's sequence.
    fn row_places(&self, pool: &RowPool, span: usize, range: Range<i32>) -> Result<(Vec<i32>, Vec<i32>)> {
        let Some(s) = self.batch.spans.get(span) else {
            return Err(Error::new(format!("span {span} of a batch of {}", self.batch.spans.len())));
        };
        let end = s.position + s.len as i32;
        if range.start < 0 || range.end <= range.start || (range.end - 1) as i64 * pool.every as i64 >= end as i64 {
            return Err(Error::new(format!(
                "rows {range:?} for every {} positions of a sequence of {end} positions",
                pool.every
            )));
        }
        let table = &self.batch.tables[span];
        let blocks = range.clone().map(|row| table[(row / pool.per_block) as usize] as i32).collect();
        let offsets = range.map(|row| row % pool.per_block).collect();
        Ok((blocks, offsets))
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
    /// there ([`PagedCache::take_kept`]) as it is given: a view of one row of a larger array would
    /// hold all of it. A model gives each in buffers of its own, made as the part of the step that
    /// ends there does and best read by the rest of the step, so that they are not left to the
    /// step's end with the larger array held until then.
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

impl RowPool {
    /// Writes `rows`, `[n, ...shape]`, at the rows `offsets` of `blocks`, `[n]` each.
    fn write(&mut self, rows: &Array, blocks: &Array, offsets: &Array) -> Result<()> {
        let mut shape = vec![rows.shape()[0], 1, 1];
        shape.extend(&self.shape);
        self.pool = self.pool.scatter(&[blocks, offsets], &rows.astype(self.dtype)?.reshape(&shape)?, &[0, 1])?;
        Ok(())
    }
}

/// How one span of [`CacheView::attend_groups`] is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    Every,
    InPlace,
    Mask,
    Gather,
}

/// The positions the tokens of `span` read, `[length, n * size + size - 1]` with -1 for none:
/// those of the groups `groups` lists, `[length, n]`, then those of each token's unfinished
/// group.
fn group_positions(groups: &Array, size: i32, span: &Span) -> Result<Array> {
    let (length, listed) = (span.len as i32, groups.shape()[1]);
    let within = Array::arange(0.0, size as f64, 1.0, Dtype::Int32)?.reshape(&[1, 1, size])?;
    let groups = groups.reshape(&[length, listed, 1])?;
    let positions = groups.mul(&Array::scalar(size)?)?.add(&within)?;
    let positions = where_(&groups.ge(&Array::scalar(0i32)?)?, &positions, &Array::scalar(-1i32)?)?;
    let positions = positions.reshape(&[length, listed * size])?;
    if size == 1 {
        return Ok(positions);
    }
    let mut tail = Vec::with_capacity(span.len * (size as usize - 1));
    for position in span.position..span.position + length {
        let first = (position + 1) / size * size;
        tail.extend((0..size - 1).map(|j| if first + j <= position { first + j } else { -1 }));
    }
    let tail = Array::from_i32(&tail, &[length, size - 1])?;
    concatenate(&[&positions, &tail], 1)
}

/// Attention of each query over the rows of keys and values that `positions` lists for it,
/// gathered out of the pools: `queries` `[n, heads, head_dim]`, `positions` `[n, width]` with
/// negative entries for none, `tables` `[n, blocks]`, or `[1, blocks]` when the queries are of
/// one sequence.
fn gathered_rows(
    key_pool: &Kv,
    value_pool: &Kv,
    tables: &Array,
    positions: &Array,
    queries: &Array,
    scale: f32,
    dtype: Dtype,
) -> Result<Array> {
    let pool = key_pool.paged().shape();
    let (kv_heads, block_size, head_dim) = (pool[1], pool[2], pool[3]);
    let (count, heads, width) = (queries.shape()[0], queries.shape()[1], positions.shape()[1]);
    let one_sequence = tables.shape()[0] == 1 && count > 1;
    let flat_table = tables.reshape(&[-1])?;
    let queries = queries.astype(dtype)?;
    // so many queries at a time that their gathered keys stay a few hundred MiB
    let rows = width as i64 * kv_heads as i64 * head_dim as i64;
    let most = (GATHER_PIECE_ELEMENTS / rows.max(1)).clamp(1, count as i64) as i32;
    let (zero, size) = (Array::scalar(0i32)?, Array::scalar(block_size)?);
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < count {
        let end = (start + most).min(count);
        let whole = start == 0 && end == count;
        let cut = |array: &Array| match whole {
            true => Ok(array.clone()),
            false => array.range(0, start..end),
        };
        let at = cut(positions)?;
        let valid = at.ge(&zero)?;
        // a padding entry reads position 0, and the mask leaves it out
        let at = at.maximum(&zero)?;
        let (index, offsets) = (at.floor_divide(&size)?, at.remainder(&size)?);
        let blocks = match one_sequence || count == 1 {
            true => flat_table.take(&index, 0)?,
            false => cut(tables)?.take_along_axis(&index, 1)?,
        };
        let n = end - start;
        let rows = |pool: &Kv| -> Result<Array> { pool.gather_rows(&blocks, &offsets)?.transpose_axes(&[0, 2, 1, 3]) };
        let (keys, values) = (rows(key_pool)?, rows(value_pool)?);
        let query = cut(&queries)?.reshape(&[n, heads, 1, head_dim])?;
        let mask = valid.reshape(&[n, 1, 1, width])?;
        let mixed = scaled_dot_product_attention(&query, &keys, &values, scale, Mask::Array(&mask))?;
        pieces.push(mixed.reshape(&[n, heads, head_dim])?);
        start = end;
    }
    let mixed = match pieces.len() {
        1 => pieces.pop().ok_or_else(|| Error::new("no attention output"))?,
        _ => concatenate(&pieces.iter().collect::<Vec<_>>(), 0)?,
    };
    mixed.astype(dtype)
}

/// Attention of one span's queries over its blocks gathered into one array, under a mask made of
/// the positions listed for each query: `positions` `[length, width]`, `context` the positions of
/// the sequence at the end of the span.
#[allow(clippy::too_many_arguments)]
fn masked(
    key_pool: &Kv,
    value_pool: &Kv,
    table: &Array,
    context: i32,
    positions: &Array,
    queries: &Array,
    scale: f32,
    dtype: Dtype,
) -> Result<Array> {
    let pool = key_pool.paged().shape();
    let (kv_heads, block_size, head_dim) = (pool[1], pool[2], pool[3]);
    let (length, heads) = (queries.shape()[0], queries.shape()[1]);
    let blocks = table.shape()[0];
    let gather = |pool: &Kv| -> Result<Array> {
        pool.gather(table)?
            .transpose_axes(&[1, 0, 2, 3])?
            .reshape(&[1, kv_heads, blocks * block_size, head_dim])?
            .range(2, ..context)
    };
    let (keys, values) = (gather(key_pool)?, gather(value_pool)?);
    let queries = queries.astype(dtype)?.reshape(&[1, length, heads, head_dim])?.transpose_axes(&[0, 2, 1, 3])?;
    // which key each query may see, [length, context]: a column more takes the padding entries
    let valid = positions.ge(&Array::scalar(0i32)?)?;
    let at = where_(&valid, positions, &Array::scalar(context)?)?;
    let allowed = Array::zeros(&[length, context + 1], Dtype::Bool)?
        .put_along_axis(&at, &Array::scalar(true)?, 1)?
        .range(1, ..context)?;
    let mixed = scaled_dot_product_attention(&queries, &keys, &values, scale, Mask::Array(&allowed))?;
    mixed.transpose_axes(&[0, 2, 1, 3])?.reshape(&[length, heads, head_dim])?.astype(dtype)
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
