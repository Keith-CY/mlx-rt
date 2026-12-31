//! Continuous batching: one task on a model's worker that runs a step of every running sequence
//! at each of its steps.
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::eval::{async_eval, eval_all, synchronize};
use crate::lora::AdapterRef;
use crate::memory;
use crate::metal::{self, CommandBufferLimits};
use crate::ops::where_;
use crate::prefill::{ChunkSize, Chunker};
use crate::quant::Quantization;
use crate::shape::concatenate;
use crate::wait::{Wait, Waker};
use crate::worker::{Cx, Owned, Priority, Step, Task, TaskControl, Worker};

use super::adapt::{choose, Candidate, Costs, Record};
use super::budget::{bounded, Account, Grant, Level, MemoryBudget, Reclaim};
use super::cache::{Batch, BatchSequence, CacheView, LayerCache, PagedCache, Placement};
use super::disk::{tensor_bytes, Bytes, DiskTier, Lease, Lent, LentWatch, Part, Reply, Restored, Tensor};
use super::idle::{Idle, IdleState};
use super::name::{build_fingerprint, siphash128, BlockName, NameKeys};
use super::sample::{one, sample, Row, Sampling};
use super::speculate::{Ask, Speculation};

/// What a model implements to be run by a [`Batcher`].
///
/// The model computes its queries, keys and values as it likes (projections, norms, its rotary
/// encoding with [`Batch::positions`]) and calls [`CacheView::attend`] for attention over the
/// cache; layers with a state per sequence read and write it with [`CacheView::state`] and
/// [`CacheView::set_state`]. The batch's tokens are flat, `[tokens]`, decoding sequences first.
pub trait BatchModel: 'static {
    /// What each layer keeps between steps, in the order of the layers' indices in
    /// [`CacheView::attend`].
    fn layers(&self) -> Vec<LayerCache>;

    /// Names the weights and the layout of the cache: blocks of one model are never taken for
    /// blocks of another. Hashed into the name of every block, with the version of this library
    /// and the commits of MLX and mlx-c it is built from: blocks that another build wrote to the
    /// disk tier are not found, and their prefixes are read anew.
    fn fingerprint(&self) -> [u8; 16];

    /// Logits for [`Batch::sample_rows`], `[rows, vocabulary]`: one row per sequence that picks a
    /// token at this step. A step with a prompt in it ([`Batch::has_prompt`]) can call
    /// [`Cx::yield_point`] between layers, with what the pass has built and
    /// [`CacheView::layer_arrays`].
    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array>;

    /// Bytes the model's weights take, counted once in the batcher's [`MemoryBudget`] when it has
    /// one ([`memory::held`] gives them). 0 by default.
    fn weight_bytes(&self) -> usize {
        0
    }

    /// Whether [`BatchModel::forward`] hands every state layer's state at each of a span's
    /// [`Span::keep`](super::Span::keep) to [`CacheView::keep_state`]. Then a prompt is read past
    /// the points where a snapshot of its state is kept, in one piece; otherwise a piece ends at
    /// each, and the rest of the prompt takes a forward pass of its own. False by default.
    fn keeps_state_inside(&self) -> bool {
        false
    }

    /// Whether the model implements [`BatchModel::settle_state`]. False by default.
    fn settles_state(&self) -> bool {
        false
    }

    /// Speculative decoding ([`Speculation`]): after [`BatchModel::forward`] of a step with spans
    /// that sample at every token ([`Span::every`](super::Span::every)), on the same view and
    /// before anything of the step is evaluated, sets the state of every state layer for those
    /// spans to what it was after their first `stay[i]` tokens (span `i` of the batch), and
    /// leaves the state of the other spans as `forward` set it. `stay` is int32 `[spans]` and not
    /// computed yet: it follows from the tokens the step picks. It is between 1 and the span's
    /// length, and the length for a span that does not sample at every token.
    ///
    /// What `forward` needs for it again it keeps with [`CacheView::put_aside`]. A model that
    /// settles its state is not asked for the state after each token of such a span
    /// ([`Span::keep`](super::Span::keep)). An error by default.
    fn settle_state(&self, _cx: &mut Cx<'_>, _batch: &Batch, _cache: &mut CacheView<'_>, _stay: &Array) -> Result<()> {
        Err(Error::new("the model does not settle its state"))
    }

    /// Whether [`BatchModel::forward`] reads the step's token ids on the host
    /// ([`Batch::token_ids`], [`Batch::history`]) rather than from [`Batch::tokens`] alone: a
    /// model that computes something from the ids before the graph runs (the rows of a table
    /// read from the disk, say). Its decoding steps are not built on the tokens of a step that
    /// is still computing, whose ids are not on the host yet: each waits for the step before it.
    /// False by default.
    fn reads_token_ids(&self) -> bool {
        false
    }

    /// How many tokens before each span's first the model wants in [`Batch::history`]: what a
    /// layer that looks back over a fixed number of tokens (an n-gram hash) needs at the start of
    /// a span, without keeping them as state of its own. 0 by default.
    fn history(&self) -> usize {
        0
    }

    /// Called once a request has a place among the running sequences, before the step that first
    /// reads its prompt: `tokens` is the prompt and `cached` how many of its first tokens the
    /// cache has already, which no step reads again. For a model that readies something for the
    /// tokens to come (rows of a table read ahead from the disk). It runs inside the batcher's
    /// step and must not wait for anything. Nothing by default.
    fn admitted(&self, _tokens: &[u32], _cached: usize) {}

    /// Whether the model proposes tokens itself ([`BatchModel::propose`]): a model with a head
    /// that guesses the token after the next (multi-token prediction). Asked once, when the
    /// batcher starts; used only by a batcher whose speculation takes the model's proposals
    /// ([`ModelProposer`](super::ModelProposer)). False by default.
    fn proposes(&self) -> bool {
        false
    }

    /// For a model that [`proposes`](BatchModel::proposes): called after [`BatchModel::forward`]
    /// of every step, on the same view and before anything of the step is evaluated. `picked`
    /// has the tokens the step picks at [`Batch::sample_rows`], `[rows]`, not computed yet: the
    /// token after each of those rows. The token after any other row is the next of its span,
    /// and after a span's last [`Batch::next`].
    ///
    /// Returns scores, `[wanted.len(), vocabulary]`, of the token that follows the one picked at
    /// each of the sampling rows `wanted` (indices into `picked`, ascending): the batcher picks
    /// a token from each with the request's sampling and proposes it to the sequence's next
    /// step, where it is checked like any proposed token ([`Speculation`]). `None` where the
    /// model has nothing to propose, and when `wanted` is empty. The call is made with `wanted`
    /// empty too, so that the model can keep what its head needs of every position (a cache of
    /// its own, among the layers it declares), a prompt's included. What `forward` built that it
    /// needs again, `forward` keeps with [`CacheView::put_aside`]. Nothing by default.
    fn propose(
        &self,
        _cx: &mut Cx<'_>,
        _batch: &Batch,
        _cache: &mut CacheView<'_>,
        _picked: &Array,
        _wanted: &[usize],
    ) -> Result<Option<Array>> {
        Ok(None)
    }

    /// Whether a model that [`proposes`](BatchModel::proposes) can go on from the token it
    /// proposed to the tokens after it ([`BatchModel::propose_further`]): a head that reads its
    /// own output again. Asked once, when the batcher starts. False by default.
    fn proposes_further(&self) -> bool {
        false
    }

    /// For a model that [goes on from its proposals](BatchModel::proposes_further): called
    /// after a [`BatchModel::propose`] that gave scores, on the same view. What the head goes on
    /// from after each of the rows that call was asked for, `[wanted.len(), ...]`, not computed
    /// yet: the batcher has it computed with the step and gives the row of the token a sequence
    /// got last to [`BatchModel::propose_further`]. Nothing by default.
    fn proposal_state(&self, _cache: &CacheView<'_>) -> Option<Array> {
        None
    }

    /// For a model that [goes on from its proposals](BatchModel::proposes_further): called
    /// before a step is planned, once the step before has been read, for the sequences whose
    /// requests ask for more than one proposed token. `batch` has one span of one token per
    /// sequence: the token proposed last, at the position it would be read at, which is beyond
    /// the positions its sequence has read (`depth` positions beyond: 0 in the first call for
    /// a step, 1 in the next). The token is in [`Batch::tokens`] alone, not computed yet;
    /// [`Batch::token_ids`] does not have it. `state` has a row per span: of what
    /// [`BatchModel::proposal_state`] gave in the first call, of what the call before returned
    /// in the others.
    ///
    /// Returns the scores of the token after, `[spans, vocabulary]`, from which the batcher
    /// picks with the request's sampling as it does from [`BatchModel::propose`]'s, and the
    /// state for the next call, a row per span. The model may write, at the batch's positions,
    /// the entries of the cache that only its head reads: a step that reads those positions
    /// writes them again. It writes no state and nothing that the model's layers read. `None`
    /// ends the proposals where they are. Nothing by default.
    fn propose_further(
        &self,
        _cx: &mut Cx<'_>,
        _batch: &Batch,
        _cache: &mut CacheView<'_>,
        _state: &Array,
        _depth: usize,
    ) -> Result<Option<(Array, Array)>> {
        Ok(None)
    }

    /// Whether the model guesses several tokens of a sequence at once itself
    /// ([`BatchModel::draft`]): a model with a draft model of its own that reads what the model
    /// computed (its hidden states), which no [`Proposer`](super::Proposer) outside it could.
    /// Asked once, when the batcher starts; used only by a batcher whose speculation takes the
    /// model's proposals ([`ModelProposer`](super::ModelProposer)). False by default.
    fn drafts(&self) -> bool {
        false
    }

    /// Whether work done while the batcher has no request brings the next request's first token
    /// sooner ([`BatcherOptions::idle`]): whether what makes the first token after an idle time
    /// late is what a small pass at a regular pace prevents, the GPU slowing down. A model whose
    /// first token after an idle time is late for a reason such a pass does not change (weights
    /// read from files as a pass picks them) says no, and the batcher does not do the default
    /// idle work for it ([`Idle::only_where_it_helps`]); work the caller chose is done anyway.
    /// Asked once, when the batcher starts. True by default.
    fn idle_work_helps(&self) -> bool {
        true
    }

    /// For a model that [`drafts`](BatchModel::drafts): called before a step is planned, once
    /// the step before has been read, where a [`Proposer`](super::Proposer) is asked. For each
    /// of `asks`, in order, the tokens expected to follow its sequence, up to [`Ask::most`], none
    /// where the model has nothing to give; `rows[i]` says where the sequence of `asks[i]` is in
    /// the state pools, by which the model knows what its passes over the sequence left it, and
    /// the token the model proposed for it in the step before, which a draft may begin with.
    /// What it gives is checked in the sequence's next step like any proposed tokens
    /// ([`Speculation`]): the state of the model's layers after the last token that holds is the
    /// batcher's to put back, not the model's.
    ///
    /// `pick(i, after, scores)` is the token the request of `asks[i]` would pick from `scores`,
    /// `[vocabulary]`, as the token `after` places behind the next one (0 for the token that
    /// follows the sequence's last): with the request's sampling and the draw of that place, a
    /// uint32 scalar not computed yet. A draft that takes its tokens through it guesses, for a
    /// request that samples, what the request's own draw makes of the draft's scores, which
    /// holds far more often than the draft's best token.
    ///
    /// The batcher takes a draft where the proposer gave fewer tokens than it prefers
    /// ([`Proposer::prefers_own`](super::Proposer::prefers_own)) and the draft has more; a draft
    /// of fewer than that many tokens gives way to the token the model proposed in the step
    /// before ([`BatchModel::propose`]), where it proposed one. The time the call takes counts
    /// as the proposer's. An error ends speculation for this step only. Nothing by default.
    fn draft(&self, _cx: &mut Cx<'_>, asks: &[Ask<'_>], _rows: &[DraftRow], _pick: Pick<'_>) -> Result<Vec<Vec<u32>>> {
        Ok(vec![Vec::new(); asks.len()])
    }
}

/// A sequence [`BatchModel::draft`] is asked about, beside its [`Ask`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftRow {
    /// The sequence's row of the state pools ([`Span::slot`](super::Span::slot))
    pub slot: u32,
    /// The token the model proposed in the step before as the one after the sequence's last
    /// ([`BatchModel::propose`]), where it proposed one
    pub proposed: Option<u32>,
}

/// What [`BatchModel::draft`] picks a token with: `pick(ask, after, scores)`.
pub type Pick<'a> = &'a mut dyn FnMut(usize, usize, &Array) -> Result<Array>;

/// Embeddings that an encoder made (of an image, a sound) for a run of placeholder tokens of a
/// request's prompt.
pub struct Media {
    /// A hash of the content, which names the blocks that hold its tokens: two requests with the
    /// same placeholders and different images do not share blocks. It covers [`Media::places`]
    /// too, which the tokens after the media are computed with
    pub hash: [u8; 16],
    /// The index of the first placeholder token in the prompt
    pub start: u32,
    /// The number of placeholder tokens: the rows of `embeddings`
    pub len: u32,
    /// `[len, hidden]`, kept on the batcher's worker
    pub embeddings: Owned<Array>,
    /// Whether the tokens attend to each other in both directions (with
    /// [`Attend::bidirectional`](super::Attend::bidirectional))
    pub bidirectional: bool,
    /// Where the tokens stand for a model whose rotary encoding counts on more than one axis
    /// ([`Placement`](super::Placement)); `None` for tokens placed one after another like text
    pub places: Option<MediaPlaces>,
}

/// The places of a [`Media`]'s tokens: [`Placement::offsets`](super::Placement::offsets), one per
/// token, and [`Placement::advance`](super::Placement::advance).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaPlaces {
    pub offsets: Arc<[[i32; 3]]>,
    pub advance: u32,
}

/// What [`BatchHandle::submit`] takes.
pub struct Request {
    pub tokens: Vec<u32>,
    /// The most tokens to generate
    pub max_tokens: u32,
    /// Sequences of tokens that end the generation when it produces one of them (included)
    pub stop: Vec<Vec<u32>>,
    pub sampling: Sampling,
    pub priority: Priority,
    /// Hashed into the names of the request's blocks: requests with different salts share no
    /// cached prefix
    pub cache_salt: Option<[u8; 16]>,
    pub media: Vec<Media>,
    /// The adapter the request runs with, as [`AdapterSet::insert`](crate::lora::AdapterSet::insert)
    /// of the model's set returned it; `None` for the model as it is. The batcher gives it to
    /// the model with the request's span of every step ([`Span::adapter`](super::Span::adapter)),
    /// hashes its key into the names of the request's blocks, so that a prefix is found again
    /// only by requests with the same adapter, and holds it until the request ends, which keeps
    /// the adapter loaded that long. An adapter of another model's set is not this model's: the
    /// set refuses its number, and the first step with the request fails with `adapter ... is not
    /// loaded`, as a step whose model fails does, for every request running in it. It is the
    /// engine that hands out references: it gives a batcher those of its model's set.
    pub adapter: Option<AdapterRef>,
    /// The most tokens proposed for the request that one step checks, in a batcher with
    /// [`BatcherOptions::speculation`]: 0 (the default) for none. The request's tokens are the
    /// same either way ([`Speculation`]); with an adapter, the proposed tokens are read with it
    /// like the request's other tokens.
    pub speculate: u32,
    /// For models with per-sequence state: positions of the prompt at which a snapshot of the
    /// state is kept as well as where the batcher keeps them
    /// ([`BatcherOptions::snapshot_every`], the end of the prompt), each rounded down to a block.
    /// A later request whose prompt is the same up to such a position resumes there: the end of
    /// a system prompt that many requests share, for one. Positions past the prompt's last full
    /// block and those of models without state are left out. Empty by default.
    pub snapshots: Vec<u32>,
}

impl Request {
    /// Greedy, at [`Priority::Normal`], no stop sequence, no salt, no media, no adapter, no
    /// speculation, no snapshots of its own.
    pub fn new(tokens: Vec<u32>, max_tokens: u32) -> Request {
        Request {
            tokens,
            max_tokens,
            stop: Vec::new(),
            sampling: Sampling::greedy(),
            priority: Priority::Normal,
            cache_salt: None,
            media: Vec::new(),
            adapter: None,
            speculate: 0,
            snapshots: Vec::new(),
        }
    }
}

/// What [`BatchHandle::score`] takes: a prompt and texts that may follow it, each to be given the
/// log probability of every one of its tokens. Made with [`ScoreRequest::new`] and its fields
/// set after: fields may be added.
#[non_exhaustive]
pub struct ScoreRequest {
    /// The prompt, at least one token
    pub prompt: Vec<u32>,
    /// The texts scored after the prompt, each of at least one token
    pub continuations: Vec<Vec<u32>>,
    pub priority: Priority,
    /// As [`Request::cache_salt`]
    pub cache_salt: Option<[u8; 16]>,
    /// As [`Request::media`]: media of the prompt
    pub media: Vec<Media>,
    /// As [`Request::adapter`]
    pub adapter: Option<AdapterRef>,
    /// As [`Request::snapshots`]: positions of the prompt
    pub snapshots: Vec<u32>,
}

impl ScoreRequest {
    /// At [`Priority::Normal`], no salt, no media, no adapter, no snapshots of its own.
    pub fn new(prompt: Vec<u32>, continuations: Vec<Vec<u32>>) -> ScoreRequest {
        ScoreRequest {
            prompt,
            continuations,
            priority: Priority::Normal,
            cache_salt: None,
            media: Vec::new(),
            adapter: None,
            snapshots: Vec::new(),
        }
    }
}

/// One row of the logits handed to a [`LogitsHook`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HookRow {
    /// [`Generation::id`] of the request
    pub request: u64,
    /// How many tokens it has generated before this one
    pub generated: usize,
}

/// Sees and may change the logits of every step before the tokens are picked: to mask tokens for
/// grammar-constrained output, to record scores. Runs on the worker.
///
/// While a request the hook [wants](LogitsHook::wants) is running, the batcher picks every token
/// before it builds the next step: no step is sent ahead of its tokens. A hook that wants none of
/// the running requests is not called, and the batcher works as without one.
///
/// Proposed tokens ([`Speculation`]) are checked for the requests the hook does not want as
/// without a hook, and for those it wants only where it [says so](LogitsHook::checks_proposed):
/// the rows of a request's proposed tokens are then given to the hook with the proposed tokens
/// among those the row comes after, the hook [refuses](LogitsHook::admits) the proposed tokens
/// its request cannot have, and a token the model itself proposes
/// ([`ModelProposer`](super::ModelProposer)) is picked from scores the hook has seen, with the
/// token it follows. The request gets the tokens it would get were none proposed, wherever the
/// model's scores are the same: a step with proposed tokens has more rows, which a model may
/// round otherwise, and where two tokens are that close under the hook the other can be picked
/// ([`Speculation`]).
///
/// The rows of a request the hook does not want are handed to it too, those of its proposed
/// tokens included. Not those of a request that scores given tokens ([`BatchHandle::score`]),
/// which picks none: the hook is asked nothing about such a request and is not told of its end.
pub trait LogitsHook: Send + 'static {
    /// `logits` is `[rows, vocabulary]`, a row per entry of `rows`; the result has that shape.
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> Result<Array>;

    /// [`LogitsHook::logits`] with the tokens each row comes after: `seen[i]` is the sequence of
    /// row `i` so far, its prompt and what it has generated. By default they are not looked at.
    fn logits_after(&mut self, rows: &[HookRow], seen: &[&[u32]], logits: Array) -> Result<Array> {
        let _ = seen;
        self.logits(rows, logits)
    }

    /// Whether the hook has anything to do for a request ([`Generation::id`]): every request by
    /// default. Asked at every step.
    fn wants(&self, request: u64) -> bool {
        let _ = request;
        true
    }

    /// Whether tokens proposed for a request the hook wants may be checked: what the hook does
    /// to a row must then depend on the row's request and on the tokens it comes after
    /// ([`LogitsHook::logits_after`]) and on nothing else, since it is asked about tokens that
    /// may not stay, and about a place more than once. Asked at every step. Not by default: the
    /// hook then sees each of the request's tokens once, in order.
    fn checks_proposed(&self, request: u64) -> bool {
        let _ = request;
        false
    }

    /// For a request whose proposed tokens are [checked](LogitsHook::checks_proposed): how many
    /// of `proposed`, tokens proposed to follow `seen` (the request's prompt and what it has
    /// generated), the request can have under the hook, from the first. The others are not read.
    /// Asked at every step in which the request reads one token or more of its answer, with
    /// nothing proposed too: `seen` has no proposed token. All of them by default.
    fn admits(&mut self, request: u64, seen: &[u32], proposed: &[u32]) -> usize {
        let _ = (request, seen);
        proposed.len()
    }

    /// For a request whose proposed tokens are [checked](LogitsHook::checks_proposed): up to
    /// `most` tokens the hook expects after `seen` (the request's prompt, what it has generated
    /// and the proposed tokens the hook [admitted](LogitsHook::admits)): where what it does to
    /// the logits leaves one token, or few. They are read after the others in the same step and
    /// checked like any proposed token, whether or not the request or the batcher asks for
    /// speculation; a step reads no more than 16 tokens beyond a request's last one for them.
    /// None by default.
    fn expects(&mut self, request: u64, seen: &[u32], most: usize) -> Vec<u32> {
        let _ = (request, seen, most);
        Vec::new()
    }

    /// A request is gone from the batcher, and the hook is asked nothing more about it: its
    /// answer ended or failed, it was refused, or it was cancelled (a [`Generation`] dropped
    /// before its end, which the batcher sees at its next step). Told once for every request
    /// submitted, wanted by the hook or not, before the request's last event reaches its
    /// [`Generation`]: an answer read to its end has been told here. Not told of the requests
    /// a batcher still has when it stops; the hook is dropped then. A hook that keeps
    /// something by request lets go of it here. Nothing by default.
    fn ended(&mut self, request: u64) {
        let _ = request;
    }
}

/// The most tokens a step reads for a request beyond its last one when a hook
/// [expects](LogitsHook::expects) some: the proposer's and the hook's together.
const EXPECTED_TOKENS: usize = 16;
/// The most tokens the hook expects that a step reads over all requests.
const EXPECTED_STEP_TOKENS: usize = 32;

/// How a [`Batcher`] works.
pub struct BatcherOptions {
    /// Positions per block: 32 by default
    pub block_size: i32,
    /// The most sequences running at once: 16 by default
    pub max_sequences: usize,
    /// How many tokens a step reads: [`ChunkSize::default`], a target of 300 ms. A target is
    /// held to the time the step's model pass and what it keeps took; the trims that let go of
    /// cached blocks and snapshots for the limits ([`BatcherOptions::cache_limit`],
    /// [`BatcherOptions::snapshot_limit`]) before and after it are left out, as they take about
    /// as long whatever the step's tokens, and counted in they made the pieces smaller under a
    /// full prefix cache and the prompts take more steps
    pub step: ChunkSize,
    /// How many tokens a step reads while one request is all the batcher has, and it is reading
    /// its prompt: nobody decodes beside it, so the length of a step is only what a request that
    /// comes during it waits before its own prompt is looked at. `None` (the default) for `step`
    /// there too. Where longer pieces are read faster it buys the prompt's rate with that wait:
    /// see docs/bench.md. A request's first piece is of `step`'s size always: of requests that
    /// arrive together the first is alone for a moment, and with a long first piece it would be
    /// too far ahead of the others to be read at their pace ([`BatcherOptions::together`]).
    pub alone: Option<ChunkSize>,
    /// Blocks made at the start; when they are all held the pools grow by a quarter (at least
    /// what the step needs), up to `max_blocks`, and shrink back when the batcher is idle.
    /// With a [`BatcherOptions::cache_limit`] they also grow when the only blocks left are
    /// cached ones that the limit has room to keep, by an eighth.
    pub blocks: u32,
    pub max_blocks: u32,
    /// For models with per-sequence state (hybrid models): a snapshot of the state is kept every
    /// this many blocks of a prompt, as well as at the end of every prompt, so that a later
    /// request that shares only the start of a prompt can resume there: a prefix of such a model
    /// is found only up to a snapshot. 16 by default (every 512 positions with blocks of 32).
    /// A piece of a prompt ends at every snapshot, unless the model keeps its state inside a piece
    /// ([`BatchModel::keeps_state_inside`]).
    ///
    /// Memory: a snapshot is the whole state of one sequence, every recurrent layer's (for
    /// Qwen3.5-9B, 50 MiB), kept with the named block it ends, counted in the [`MemoryBudget`]
    /// and given back with the cached blocks. A prompt of 8192 positions keeps 16 of them (about
    /// 800 MiB) while its blocks are cached. Set `None` to keep snapshots at the end of prompts
    /// only. Models without state keep none.
    ///
    /// The snapshots on the way through a prompt (not at its end, and not at a point the request
    /// named with [`Request::snapshots`]) are kept for as long as there is room: once a later
    /// snapshot of the prompt is kept, which the requests that send it again resume from, they
    /// are the first to go when memory is asked for ([`BatcherOptions::cache_limit`],
    /// [`BatcherOptions::snapshot_limit`], the budget), before any cached block and before the
    /// snapshot at the end of any prompt; with a disk tier ([`BatcherOptions::disk`]) they go to
    /// its files as everything that leaves memory does. One that a request has resumed from is
    /// kept as those at the ends of prompts are.
    pub snapshot_every: Option<i32>,
    /// For models with per-sequence state: a request that resumes from a snapshot reads the rest
    /// of its prompt in the pieces it would have read it in from the start, so that it computes
    /// the same numbers and gives the same tokens. Reading a prompt in other pieces rounds
    /// otherwise, and a model whose quantization leaves two tokens close can answer differently
    /// with a prefix in the cache than without.
    ///
    /// What changes: a piece of a prompt runs to the next of the prompt's snapshot points (every
    /// `snapshot_every` blocks, those the request asked for with [`Request::snapshots`], the end
    /// of its last full block) and ends there, even for a model that keeps its state inside a
    /// piece, and whatever the step has left of its tokens (a step reads one prompt's piece at
    /// the least, and at most a whole step's tokens of one prompt). A request resumes only at
    /// one of its own points, not at any snapshot an earlier request left. And only what was
    /// read as a prompt is found again: the blocks and the state a sequence computed as it
    /// generated are not kept for later requests, so the next turn of a conversation reads the
    /// answer before it as a prompt.
    ///
    /// A later request finds what an earlier one read as far as their points agree where their
    /// prompts do: an engine names the same points for the same start of a prompt (the end of
    /// the system prompt, the ends of the earlier turns). And it holds with a step
    /// ([`BatcherOptions::step`]) of at least the tokens between two points, or a fixed one:
    /// where a step sized by time cuts a piece, the piece is found again only by a request read
    /// in steps of that size. Not promised: that a prompt read in a step with others gives the
    /// bits it gives alone.
    ///
    /// Under a budget with the steps' memory counted ([`BatcherOptions::step_reserve`]), a piece
    /// is never cut to the room there is: where a piece starts and ends depends on the prompt,
    /// its points and the step, never on the memory. A cut made for the memory left at one
    /// moment would be a piece that the same prompt is not read in at another, and the tokens
    /// could differ between the two. So a step reads fewer prompts' pieces when not all of them
    /// fit, a piece waits for the memory that others can give back, and a request with a piece
    /// that could not fit whoever gave memory back ends with an error
    /// ([`Error::is_no_room`]) in place of being read over the limit or in other pieces. What
    /// is promised under a limit is therefore the tokens of a request that is answered, not
    /// that it is answered: the same request can be answered under one limit and refused
    /// under a lower one. To read long prompts under a low limit, give the batcher a smaller
    /// fixed step: every prompt is then read in the smaller pieces, whatever the memory.
    ///
    /// The names of a prompt's blocks tell the pieces they were read in as well as their
    /// tokens, so a block is found again only by a request that would read the same tokens in
    /// the same pieces from its start: where two requests' points differ, the later one finds
    /// the blocks up to the last piece they have in common and reads the rest again, and never
    /// resumes after blocks that were read in other pieces than its own.
    ///
    /// The cost is the passes, one per point ([`BatcherOptions::point_spacing`] leaves points
    /// out), and the answers read again. Off by default.
    pub exact_resume: bool,
    /// With [`BatcherOptions::exact_resume`]: a snapshot point less than this many blocks after
    /// the end of the piece before it is passed over, unless it is one of the regular ones
    /// ([`BatcherOptions::snapshot_every`]): no piece ends there and no snapshot is kept, in
    /// any request that has the point after the same pieces. So where points lie close together
    /// (the end of a short turn after the end of the one before, the last full block of a
    /// prompt just after a point the request named), one pass reads what two read, and a
    /// request that would have resumed at a point passed over resumes at the end of the piece
    /// before it and reads at most that many blocks again. It pays as far as a pass costs more
    /// than reading those blocks again does. 0 (the default): a piece ends at every point.
    pub point_spacing: i32,
    /// One sequence a step, in turn, instead of all of them in one batch: each forward pass has
    /// the one row it has when the sequence runs alone, so a sequence gets the bits it gets alone
    /// whoever runs with it (rows computed together round differently in the last bits, and a
    /// model whose quantization leaves two tokens close answers differently in a batch). The turn
    /// goes round those of the most urgent priority, in the order they came. The sequences still
    /// share the cache and are admitted together; the throughput is that of one.
    /// [`BatcherOptions::alone`] is not used. Off by default.
    pub in_turn: bool,
    /// Whether decoding sequences and prompt chunks go through one forward pass (the default) or
    /// two
    pub mixed: bool,
    /// How a step's prompt tokens are shared among the prompts waiting at one priority:
    /// [`PromptShare::Even`] by default
    pub prompt_share: PromptShare,
    /// With [`PromptShare::Even`], prompts submitted within this long of each other (and at most
    /// two steps' tokens apart) are read at one pace, the same part of each one's rest in every
    /// step, so that they finish together: the first of them, whose first piece was read before
    /// the others came, does not decode in the steps that finish theirs. 20 ms by default; zero
    /// for none.
    pub together: Duration,
    /// A request whose prompt starts as the prompt that a running request is still reading waits
    /// for that request to read what the two have in common, and then finds it in the cache, in
    /// place of reading it a second time beside it. Requests that arrive together with one long
    /// start (a system prompt, a document, the turns of a conversation) then cost one reading of
    /// it and their own ends, where each read all of it.
    ///
    /// A request waits only for what it would resume after: for a model with per-sequence state,
    /// a point where the reading request keeps a snapshot ([`BatcherOptions::snapshot_every`],
    /// [`Request::snapshots`]) and where it may resume itself
    /// ([`BatcherOptions::exact_resume`]); and only when that is at least eight blocks more than
    /// the cache and the disk tier give it now, and never for a request less urgent than itself.
    /// It takes no place among the running requests
    /// while it waits, and requests behind it in the waiting line are admitted past it. It is
    /// admitted as soon as the reading request has passed the last such point, has ended, was
    /// cancelled or was put back in the waiting line. Its tokens are those of a request that
    /// comes after the other has finished.
    ///
    /// The same holds for what the disk tier has ([`BatcherOptions::disk`]): while the files of
    /// a prefix are read for one request, the requests whose prompts start with blocks among
    /// them wait for that read and find the blocks in memory, where each read the files for
    /// itself. On by default; [`BatchStats::followed`] counts the
    /// requests that waited.
    pub follow: bool,
    /// Work the batcher does while it has no request, such as a token read by the model every
    /// second so that the next request does not find the GPU slowed down ([`Idle`]). By default
    /// [`Idle::default`]: one token a second for a minute after the batcher last had work, for a
    /// model that says it helps ([`BatchModel::idle_work_helps`]). `None`: an idle batcher
    /// computes nothing.
    pub idle: Option<Idle>,
    pub hook: Option<Box<dyn LogitsHook>>,
    /// The budget the pools, the cached prefixes and the weights are counted in. With one, the
    /// pools grow only as far as it grants, the batcher gives cached blocks back (and preempts, when
    /// asked to) when other holders or the system's memory pressure need the memory, and the pools
    /// shrink when blocks are given back.
    ///
    /// When the pools cannot grow under it, the batcher lets go of its own snapshots of state
    /// before it asks the other holders, the least recently used first, those of the running
    /// sequences included; a sequence waits only for memory that another holder said it can give
    /// back, and one for which nobody could make the room ends with an error
    /// ([`Error::is_no_room`]).
    pub budget: Option<MemoryBudget>,
    /// With a budget: the order in which the batcher is asked to give memory back among the
    /// budget's holders that can give some back at one level, the lowest first
    /// ([`Account::with_order`]): its cached blocks and snapshots before or after another
    /// holder's cached memory, a [`MediaCache`](super::MediaCache)'s for one. 0 by default.
    pub reclaim_order: u8,
    /// The most bytes kept for later requests: cached blocks (of finished or preempted requests'
    /// prompts and outputs) and the snapshots of state. Beyond it the least recently used go,
    /// with their snapshots, after every step.
    ///
    /// For a model with state, one thing goes before a cached block that ends at a snapshot: the
    /// snapshots that one stands in for, their blocks staying. A request that agrees with a
    /// prompt as far as a later snapshot resumes there and has no use for an earlier one, so the
    /// earlier snapshots of the same prompt (every block between them still in memory) are stood
    /// in for, but for those where prompts are known to part: a snapshot that a request resumed
    /// from while a later one of a prompt through it was kept. That request left the prompt
    /// after it, or could not resume at the later one ([`BatcherOptions::exact_resume`]), and
    /// the next such request needs the snapshot again: it is kept until it goes with its block.
    /// So a conversation that grows turn by turn keeps resuming at its newest turn and gives up
    /// the snapshots of its earlier turns, the least recently used first, while the snapshot at
    /// the end of a system prompt that several conversations resume from stays.
    ///
    /// The stood-in snapshots go only when they are enough to keep the block; when they are
    /// not, the block and its snapshot go as before, and the same is asked at the next block
    /// that ends at a snapshot, so that a prompt larger than the limit is shortened to the last
    /// snapshot that fits. What this costs: the first request that leaves a prompt at a snapshot
    /// given up this way, nothing having resumed there before, resumes at an earlier snapshot or
    /// reads the prompt from its start.
    ///
    /// Before any of that, the snapshots kept on the way through prompts
    /// ([`BatcherOptions::snapshot_every`]) that a later snapshot stands in for go, of whichever
    /// prompt, the least recently made first, when they are enough: under a small limit what
    /// stays is the snapshots at the ends of prompts, which the next turns resume from.
    ///
    /// Up to the limit the cached blocks are kept: when a request needs blocks and none is free,
    /// the pools grow (as far as [`BatcherOptions::max_blocks`] and the budget allow without
    /// anyone giving memory back) in place of the request taking the least recently used cached
    /// blocks, so what is kept does not depend on the size the pools happen to have.
    ///
    /// `None` (the default): kept until the blocks are
    /// needed or the budget asks for them back. With a budget, what is kept is also given back
    /// whenever the budget's total is over its limit (snapshots are made without asking it).
    pub cache_limit: Option<usize>,
    /// Where named blocks and their snapshots go when they leave memory (taken by an allocation,
    /// given back for [`BatcherOptions::cache_limit`], [`BatcherOptions::snapshot_limit`] or the
    /// budget, or still cached when the batcher ends), to be read back for a request that starts
    /// the same way, even after a restart, with the same model. Off by default: prompts become
    /// files.
    ///
    /// Written: on the worker the blocks are gathered out of the pools on the GPU, in the step
    /// that lets go of them, and the tier's thread reads their bytes where MLX keeps them,
    /// checksums them and writes the files; the snapshots are lent as they are. Until the files
    /// are written that memory stays held: see [`BatcherOptions::spill_limit`].
    ///
    /// Read back: before a request starts, the blocks its prompt's prefix lacks in memory, as far
    /// as the last one that has a snapshot (in memory or in a file) for a model with state, and
    /// that one snapshot. The pools grow for them as they do for a running request, and no more
    /// is read than there is room for. The snapshots before it stay in their files: a later
    /// request that shares less of the prompt reads the one it resumes from then. Blocks and
    /// snapshots still on their way to the files count as in them: the read waits for their writes.
    /// While its prefix is read a request has one of the [`BatcherOptions::max_sequences`]
    /// places, and it runs as soon as the read is in, before the other waiting requests: no
    /// more prefixes are read at once than there are places, and none for a request that then
    /// waits for a sequence to end while what was read for it leaves memory again.
    pub disk: Option<DiskTier>,
    /// With a disk tier: the most bytes on their way to it at once, the gathered blocks and the
    /// snapshots whose files are not written yet; a step never waits for the disk. Of what leaves
    /// memory beyond that, the blocks at the heads of prefixes are written first; the rest of what
    /// is given back for [`BatcherOptions::cache_limit`] stays in memory, over the limit, and is
    /// sent while the batcher is idle, as the writes on their way are done (it is woken for them),
    /// so that the end of a long prompt is not lost when it leaves memory all at once. What an
    /// allocation or the budget takes beyond the room, of that too, is dropped without being
    /// written, as without a tier. 1 GiB by default; counted in the budget. The blocks still
    /// cached when the batcher ends are all written, a part at a time.
    pub spill_limit: usize,
    /// Keys and values packed in 8 or 4 bits (`Quantization::Affine { group_size, bits }`, group
    /// sizes 32, 64 or 128), about a half or a quarter of the bytes of bfloat16: see
    /// [`PagedCache::with_quantization`]. The model's outputs change, in 4 bits far more than in
    /// 8: nothing is promised of them but that they are those of attention over the keys and
    /// values as rounded. `None` (the default): kept in the element type the model gives.
    pub kv_quantization: Option<Quantization>,
    /// With `kv_quantization`: the keys packed in other bits than the values, with the same group
    /// size (keys in 8 bits and values in 4: [`PagedCache::with_quantizations`]). `None` (the
    /// default): as the values.
    pub key_quantization: Option<Quantization>,
    /// For models with per-sequence state: the most bytes of snapshots kept, those of blocks that
    /// running sequences hold included; beyond it the least recently used snapshots go (their
    /// blocks stay). A step takes no more snapshots than the limit holds, and under one
    /// snapshot's bytes none are taken. `None` (the default): only
    /// [`BatcherOptions::cache_limit`] bounds them.
    pub snapshot_limit: Option<usize>,
    /// MLX's cache of free buffers bounded by what the batcher's steps need: before each step
    /// the batcher sets MLX's cache limit ([`memory::set_cache_limit`]) to the most memory a step
    /// of its kind, or of a smaller kind, has taken ([`BatchStats::decode_step_bytes`] and
    /// [`BatchStats::checked_step_bytes`] for a step that only decodes, with or without proposed
    /// tokens ([`BatcherOptions::speculation`]); [`BatchStats::decode_step_bytes`] and
    /// [`BatchStats::prompt_step_bytes`] for one that reads prompts, with
    /// [`BatchStats::lone_step_bytes`] too for a prompt read alone). A decoding step reuses the
    /// buffers of the step before it of the same shape, and a step with proposed tokens those of
    /// the last such step: the plain steps between them keep room for them; a step that reads
    /// prompts, evaluated layer by layer, reuses those of the layer before, and gives MLX's cache
    /// back when it ends ([`memory::clear_cache`]). So the buffers kept between the steps that
    /// read prompts are no more than a decoding step takes, however large a lone prompt step was.
    /// What the cache holds beyond that is buffers of shapes no longer run, such as the state of
    /// a batch before a sequence finished. A step that keeps snapshots of the state has the limit
    /// higher by their bytes until the next step, so that the buffers of the snapshots it lets go
    /// of for them (the one each replaces at the end of a block of generated tokens, those over a
    /// limit) are the ones they take, not given back to the system and made again: with the
    /// limit of a decoding step alone, that made each decoding step at 8 clients 1 % longer
    /// (docs/bench.md). Off by default: the cache limit is the program's.
    pub fit_mlx_cache: bool,
    /// MLX's cache of free buffers bounded at this many bytes while a step reads prompts, to
    /// save memory: the limit ([`memory::set_cache_limit`]) is set to it before a step that reads
    /// prompt tokens, unless it is lower already, and put back when the step has run. A prompt
    /// read layer by layer frees buffers of many shapes, which MLX otherwise keeps beside the
    /// ones in use until the step's end: on Qwen4-35B-A3B, a prompt of 20,000 tokens read in
    /// pieces of 1,024 peaks 0.7 GB lower with 64 MiB, read within 1 % as fast (docs/bench.md);
    /// a lower bound has more of a layer's buffers made anew. The steps that only decode run
    /// under the limit they had, and are as fast as without. The values computed are the same.
    /// `Some(0)` keeps nothing during those steps. `None` (the default): the limit of the other
    /// steps.
    pub prompt_mlx_cache: Option<usize>,
    /// MLX's command buffers filled to this many MiB of inputs in a step that only decodes, and
    /// to the program's limit in one that reads prompts ([`metal::set_command_buffer_limits`]).
    /// MLX ends a buffer once its inputs pass a limit (50 MiB on a Max or an Ultra, 40 on the
    /// other chips of a Mac), counting the arrays that live on, the weights and the pools of keys
    /// and values, and each buffer's end costs the GPU time. With Qwen3.5-9B at 8 clients on an
    /// M3 Ultra, the prefix cache's pools cut each decoding step into 8 more buffers than without
    /// them, and the step took 1 % longer; with `Some(4096)`, where a decoding step's buffers end
    /// at MLX's count of operations, decoding steps are 1.6 % shorter, for MLX's peak 0.09 GiB
    /// higher, as a buffer holds more of a step's arrays until it has run. But a step that reads
    /// a prompt right after decoding, as a conversation's next turn does, then takes longer: the
    /// first token of the fourth turn of a conversation 3 % later on that machine, and 7 % on an
    /// M6, where decoding gains nothing measured from it (docs/bench.md). The steps that read
    /// prompts, whose arrays are larger, gain nothing measured from it and keep the program's
    /// limit. `None` (the default), or `MLX_MAX_MB_PER_BUFFER` in the environment: the program's
    /// limit for every step.
    pub decode_buffer_megabytes: Option<u32>,
    /// With a budget: a step that reads prompts reads no more tokens than the memory left under
    /// the budget's limit holds, at the bytes per token of the largest prompt step measured so
    /// far ([`BatchStats::prompt_token_bytes`]); at least 16. On by default; while the budget has
    /// room for the largest step it changes nothing. With [`BatcherOptions::step_reserve`] the
    /// step's need is that option's, and the tokens are cut only when the other holders' cached
    /// memory would not make the room either. A prompt read in whole pieces
    /// ([`BatcherOptions::exact_resume`]) is not cut: without `step_reserve` its pieces are read
    /// whatever the budget has left, and with it a piece that does not fit is not read.
    pub fit_steps: bool,
    /// With a budget: the memory a step needs while it runs is counted to the budget, where
    /// without this only what the batcher keeps between steps is (the pools, the snapshots), and
    /// MLX's active memory passes the limit by what a step takes. `Some(bytes)` counts it, and
    /// `bytes` is what a step that reads prompts is taken to need before any has been measured
    /// (0 when nothing is known of the model: the first such step is then counted as nothing).
    ///
    /// What a step is taken to need is what steps like it were measured to take
    /// ([`BatchStats::step_bytes`]), by the prompt tokens they read and by the length of the
    /// longest sequence in them, since attention over a longer context takes more. The steps
    /// are kept by the power of two their context lies under; of those of one size there, the
    /// one that took the most and the one that took the fewest bytes with their contexts, and
    /// a step between the two contexts is taken evenly between them (beyond them, as the
    /// nearer one). At a context the need is taken to change evenly with the tokens between the
    /// measured steps of the fewest and of the most tokens. Beyond them it follows the line
    /// through the two, a part that does not grow with the tokens and a part for each token,
    /// when the one has at least twice the tokens of the other, and is never further from the
    /// nearer of them than in proportion to the tokens; with one size measured, or two close
    /// together, it is in proportion to the tokens, and for a step of more tokens no more than
    /// twice what the largest measured took, since one size does not tell what grows with the
    /// tokens from what does not. At a context where no step has been measured, or none of as
    /// many tokens, the steps of the nearest shorter context where one of as many was measured
    /// stand in (failing that, those of the context where a step read the most), as they were
    /// measured: nothing is added for the longer context. So a step is counted short by what
    /// it takes beyond the steps before it that this does not foresee: the first steps of a
    /// longer context, by what the need grew since the longest one measured; the first step of
    /// many more tokens than any before, which is
    /// counted as twice the largest; and the first with fewer tokens than any before.
    /// [`BatchStats::step_reserve_short`] is the most a step has taken beyond its count. A step
    /// is counted for the prompt tokens it can read: no more than its prompts have left.
    ///
    /// Before a step that reads prompts the batcher lets go of its own cached blocks and
    /// snapshots as far as the budget is short of the step's need (with the blocks the step's
    /// prompts take and the snapshots it keeps), and then of the free blocks its pools have
    /// beyond the step's, then asks the other holders
    /// for their cached memory, and the prompts wait while one gives it back. When that cannot
    /// make the room, the step reads fewer prompt tokens ([`BatcherOptions::fit_steps`]; no fewer
    /// than 16). When not even that fits, a decoding sequence that came after the prompts or is
    /// less urgent is preempted; prompts wait for the other decoding sequences to end; and with
    /// none, the least urgent prompt that came last ends with an error
    /// ([`Error::is_no_room`]). A request whose blocks and smallest step could never fit,
    /// whoever gave memory back, ends with that error before any of it is read. Steps that only
    /// decode are counted and never held back: the batcher lets go of its own cached blocks and
    /// snapshots for them, and asks nobody. What is counted stays while the batcher has steps to
    /// run, follows the step being run, and is given back when it has none.
    ///
    /// A prompt read in whole pieces ([`BatcherOptions::exact_resume`], for a model with state)
    /// is not cut to fewer tokens: a step that has no room for all its prompts' pieces reads
    /// fewer of them, no fewer than the smallest, and a piece that does not fit is not read
    /// over the limit. The check before a request is read counts, in place of the smallest
    /// step at the prompt's end, each piece of its prompt with the blocks as far as that piece,
    /// at the context it is read at: a request one of whose pieces could never fit ends with
    /// the error before any of it is read. That check refuses by what is known only: for a
    /// piece at a context where steps of as many tokens were measured, what they say of it; for
    /// one at a context not read yet, the least that such steps took at any shorter context,
    /// since a step's need can fall as well as rise with the context. So the first long prompt
    /// a batcher reads under a limit it cannot be read under is refused when its reading has
    /// come to the piece that does not fit, which can be late, and the step before that piece
    /// may have passed the limit by what its need grew. The room there was for the piece is
    /// kept (when the prompt was the only sequence), and a later request with a piece of as
    /// many tokens at that context or beyond it, under the same power of two, is refused
    /// before it is read, until a step like it is measured there.
    ///
    /// The cost, beside the measuring that `fit_steps` has too (after each step that is not
    /// built ahead of the one before, the batcher waits for the device to report it done):
    /// cached prefixes and snapshots are let go of earlier, since the room they took is now the
    /// steps'; when cached blocks are let go of for a step the pools are made smaller, which
    /// copies what stays in them; and requests end with an error that ran over the limit before.
    /// `None` (the default): steps are not counted.
    pub step_reserve: Option<usize>,
    /// Speculative decoding: a proposer of next tokens for the decoding sequences of requests
    /// that ask for it ([`Request::speculate`]), each proposal checked by the model in the step
    /// that reads it. `None` (the default): every sequence reads one token a step. See
    /// [`Speculation`] for what is promised and what a request's speculation costs the others.
    pub speculation: Option<Speculation>,
    /// The clock by which adaptive speculation ([`Speculation::adaptive`]) times the steps and
    /// the proposer: the time since any fixed moment. `None` (the default): the system's
    /// monotonic clock. For tests: a clock that the model moves on by a known time at each step
    /// makes what the adaptive rule weighs the same on every machine and in every run. Nothing
    /// else the batcher times reads it.
    #[doc(hidden)]
    pub speculation_clock: Option<Arc<dyn Fn() -> Duration + Send + Sync>>,
}

impl Default for BatcherOptions {
    fn default() -> BatcherOptions {
        BatcherOptions {
            block_size: 32,
            max_sequences: 16,
            step: ChunkSize::default(),
            alone: None,
            blocks: 256,
            max_blocks: 16384,
            snapshot_every: Some(16),
            mixed: true,
            prompt_share: PromptShare::default(),
            together: Duration::from_millis(20),
            follow: true,
            idle: Some(Idle::default()),
            hook: None,
            exact_resume: false,
            point_spacing: 0,
            in_turn: false,
            budget: None,
            reclaim_order: 0,
            cache_limit: None,
            disk: None,
            spill_limit: 1 << 30,
            kv_quantization: None,
            key_quantization: None,
            snapshot_limit: None,
            fit_mlx_cache: false,
            prompt_mlx_cache: None,
            decode_buffer_megabytes: None,
            fit_steps: true,
            step_reserve: None,
            speculation: None,
            speculation_clock: None,
        }
    }
}

/// How the prompt tokens of a step ([`BatcherOptions::step`]) are shared among the prompts that
/// wait at one priority. Prompts of a more urgent priority are served first either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptShare {
    /// Evenly: each gets an equal share, and what a short prompt does not need goes to the
    /// others. A prompt whose rest is at most twice its share is read to its end at once, so a
    /// short request is not held behind long ones. Prompts that arrive together are read
    /// together, finish together and decode together: none of them decodes for long in steps
    /// that read the others' prompts, which is what makes its time per output token long.
    #[default]
    Even,
    /// The shortest rest first, with all the tokens it can take: the first prompts finish
    /// sooner, and then decode in steps that also read the prompts behind them.
    ShortestFirst,
}

/// How a generation ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finish {
    /// It produced a stop sequence
    Stop,
    /// It produced `max_tokens`
    Length,
    /// It was cancelled before it ended ([`Canceller::cancel`])
    Cancelled,
}

enum Event {
    Admitted {
        cached: usize,
    },
    Token(u32),
    End(Finish),
    Failed(Error),
    /// Log probabilities of the tokens of continuation `continuation` from its `first`th on
    Scored {
        continuation: usize,
        first: usize,
        values: Vec<f32>,
    },
}

/// The tokens of one request as they come. An iterator of token ids; dropping it cancels the
/// request.
///
/// The iterator waits for each token, however long the prompt takes to read. A caller that has
/// something else to look at meanwhile (whether whoever asked is still there) waits a bounded time
/// with [`Generation::next_within`], or hands a [`Generation::canceller`] to the thread that
/// looks.
pub struct Generation {
    id: u64,
    events: Receiver<Event>,
    cancel: Arc<AtomicBool>,
    inbox: Arc<Inbox>,
    cached: Option<usize>,
    finish: Option<Finish>,
    done: bool,
}

/// What [`Generation::next_within`] gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    Token(u32),
    /// The generation has ended, as when the iterator gives `None`: [`Generation::finish`] says
    /// how
    Ended,
    /// Nothing came within the time: the request still waits, or its prompt is being read, or
    /// its next token computed
    Pending,
}

/// Cancels a request from any thread ([`Generation::canceller`]). `Clone`, `Send` and `Sync`.
#[derive(Clone)]
pub struct Canceller {
    cancel: Arc<AtomicBool>,
    inbox: Weak<Inbox>,
}

impl Canceller {
    /// Cancels the request: the batcher lets go of its sequence at its next step (a step that
    /// is running ends first, and a long prompt is read a step at a time), wherever the request
    /// is, waiting, reading its prompt or generating. The generation then ends, after the tokens
    /// handed out before: its iterator with `None`, and [`Generation::finish`] says
    /// [`Finish::Cancelled`]. Does nothing to a request that has ended.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        if let Some(inbox) = self.inbox.upgrade() {
            inbox.wake();
        }
    }

    /// Whether the request was asked to end early: by [`Canceller::cancel`] of any clone, or by
    /// the drop of its generation before its end.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }
}

impl Generation {
    /// A number for the request, unique in its batcher.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// How many tokens of the prompt were found in the cache, once the request has been admitted.
    pub fn cached(&self) -> Option<usize> {
        self.cached
    }

    /// How it ended, once it has.
    pub fn finish(&self) -> Option<&Finish> {
        self.finish.as_ref()
    }

    /// What cancels the request from another thread than the one that reads its tokens.
    pub fn canceller(&self) -> Canceller {
        Canceller { cancel: self.cancel.clone(), inbox: Arc::downgrade(&self.inbox) }
    }

    /// The next token, waiting for it no longer than `within`: [`Next::Pending`] when none came
    /// in that time, and the generation goes on. An error is the request's, as the iterator
    /// gives it; after it, and after the end, [`Next::Ended`].
    pub fn next_within(&mut self, within: Duration) -> Result<Next> {
        let start = Instant::now();
        while !self.done {
            let event = match self.events.recv_timeout(within.saturating_sub(start.elapsed())) {
                Ok(event) => Some(event),
                Err(RecvTimeoutError::Timeout) => return Ok(Next::Pending),
                Err(RecvTimeoutError::Disconnected) => None,
            };
            match self.take(event) {
                Some(Some(Ok(token))) => return Ok(Next::Token(token)),
                Some(Some(Err(error))) => return Err(error),
                Some(None) | None => {}
            }
        }
        Ok(Next::Ended)
    }

    /// Takes in what the batcher sent, or with `None` that it sends nothing more; returns what
    /// the iterator gives for it, when it gives something.
    fn take(&mut self, event: Option<Event>) -> Option<Option<Result<u32>>> {
        match event {
            Some(Event::Admitted { cached }) => {
                self.cached = Some(cached);
                None
            }
            Some(Event::Token(token)) => Some(Some(Ok(token))),
            // of scoring requests only
            Some(Event::Scored { .. }) => None,
            Some(Event::End(finish)) => {
                self.finish = Some(finish);
                self.done = true;
                Some(None)
            }
            Some(Event::Failed(error)) => {
                self.done = true;
                Some(Some(Err(error)))
            }
            None => {
                self.done = true;
                if self.cancel.load(Ordering::SeqCst) {
                    // let go of because it was cancelled
                    self.finish = Some(Finish::Cancelled);
                    return Some(None);
                }
                // the batcher's task has ended, and what it ended with follows at once
                let error = self.inbox.stopped(Duration::from_secs(1));
                Some(Some(Err(error.unwrap_or_else(|| Error::new("the batcher ended before the request did")))))
            }
        }
    }
}

impl Iterator for Generation {
    type Item = Result<u32>;

    /// The next token, waiting for it. `None` once the generation has ended.
    fn next(&mut self) -> Option<Result<u32>> {
        while !self.done {
            let event = self.events.recv().ok();
            if let Some(item) = self.take(event) {
                return item;
            }
        }
        None
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        if !self.done {
            self.cancel.store(true, Ordering::SeqCst);
            self.inbox.wake();
        }
    }
}

/// The log probabilities of the tokens of a scoring request's continuations, once they are
/// computed ([`BatchHandle::score`]). Dropping it cancels the request.
pub struct Scores {
    id: u64,
    events: Receiver<Event>,
    cancel: Arc<AtomicBool>,
    inbox: Arc<Inbox>,
    cached: Option<usize>,
    /// A value per token of each continuation, whether it has come, and how many are still to
    values: Vec<Vec<f32>>,
    known: Vec<Vec<bool>>,
    missing: usize,
    done: bool,
}

impl Scores {
    /// A number for the request, unique in its batcher among those of [`Generation::id`] too.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// How many tokens of the prompt were found in the cache, once the request has been admitted.
    pub fn cached(&self) -> Option<usize> {
        self.cached
    }

    /// What cancels the request from another thread than the one that waits for it: the wait
    /// then ends with an error.
    pub fn canceller(&self) -> Canceller {
        Canceller { cancel: self.cancel.clone(), inbox: Arc::downgrade(&self.inbox) }
    }

    /// Waits for the request: for each continuation, in the order they were given, the log
    /// probability of each of its tokens. An error is the request's: a step that failed, no room
    /// for it, a cancellation, a batcher that stopped.
    pub fn wait(mut self) -> Result<Vec<Vec<f32>>> {
        loop {
            if let Some(values) = self.wait_within(Duration::from_secs(3600))? {
                return Ok(values);
            }
        }
    }

    /// [`Scores::wait`] for no longer than `within`: `None` when the request is not done in that
    /// time, and it goes on. Once it has given the values or an error, an error.
    pub fn wait_within(&mut self, within: Duration) -> Result<Option<Vec<Vec<f32>>>> {
        if self.done {
            return Err(Error::new("the scores were given already"));
        }
        let start = Instant::now();
        while self.missing > 0 {
            let error = match self.events.recv_timeout(within.saturating_sub(start.elapsed())) {
                Ok(Event::Admitted { cached }) => {
                    self.cached = Some(cached);
                    continue;
                }
                Ok(Event::Scored { continuation, first, values }) => {
                    let range = first..first + values.len();
                    let places = self.values.get_mut(continuation).and_then(|all| all.get_mut(range.clone()));
                    let known = self.known.get_mut(continuation).and_then(|all| all.get_mut(range));
                    match (places, known) {
                        (Some(places), Some(known)) => {
                            // a sequence put back in the waiting line reads its tokens again
                            places.copy_from_slice(&values);
                            self.missing -= known.iter().filter(|known| !**known).count();
                            known.fill(true);
                            continue;
                        }
                        _ => Error::new("scores for tokens the request does not have"),
                    }
                }
                Ok(Event::Failed(error)) => error,
                Ok(Event::Token(_) | Event::End(_)) => continue,
                Err(RecvTimeoutError::Timeout) => return Ok(None),
                Err(RecvTimeoutError::Disconnected) if self.cancel.load(Ordering::SeqCst) => {
                    Error::cancelled("the scoring request was cancelled")
                }
                // the batcher's task has ended, and what it ended with follows at once
                Err(RecvTimeoutError::Disconnected) => {
                    let error = self.inbox.stopped(Duration::from_secs(1));
                    error.unwrap_or_else(|| Error::new("the batcher ended before the request did"))
                }
            };
            // what is still running of the request is let go of
            self.done = true;
            self.cancel.store(true, Ordering::SeqCst);
            self.inbox.wake();
            return Err(error);
        }
        self.done = true;
        Ok(Some(std::mem::take(&mut self.values)))
    }
}

impl Drop for Scores {
    fn drop(&mut self) {
        if !self.done {
            self.cancel.store(true, Ordering::SeqCst);
            self.inbox.wake();
        }
    }
}

/// What the handles and the batcher's task share.
struct Inbox {
    state: Mutex<InboxState>,
    next_id: AtomicU64,
    control: Mutex<Option<TaskControl>>,
    stats: Mutex<BatchStats>,
    proposals: Mutex<ProposalStats>,
    /// [`BatchStats::mlx_peak`] to start again at the next step
    reset_peak: AtomicBool,
    end: Mutex<End>,
}

struct InboxState {
    incoming: Vec<Incoming>,
    waker: Option<Waker>,
    handles: usize,
    /// The batcher's task is gone: nothing takes a request in any more
    closed: bool,
}

/// How the batcher's task ended, once it has.
struct End {
    /// The task, until what it ended with was read
    task: Option<Task<()>>,
    /// The error its requests end with, if it ended with one
    error: Option<Error>,
}

/// Held by the batcher's task: closes the inbox when the task is gone, however it went. The
/// requests not taken in yet are dropped, and their generations read what the task ended with.
struct Closes(Arc<Inbox>);

impl Drop for Closes {
    fn drop(&mut self) {
        let incoming = {
            let mut state = self.0.lock();
            state.closed = true;
            std::mem::take(&mut state.incoming)
        };
        drop(incoming);
    }
}

struct Incoming {
    id: u64,
    submitted: Instant,
    work: Work,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
}

/// What a request asks for.
enum Work {
    Generate(Request),
    Score(ScoreRequest),
}

impl Inbox {
    fn lock(&self) -> MutexGuard<'_, InboxState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wake(&self) {
        let waker = self.lock().waker.take();
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    /// The error the batcher's task ended with, if it has ended with one, waiting up to `within`
    /// for the task to say: an error of a step that no request was given, a panic, a
    /// cancellation, or the worker's end. `None` while the task runs and after it ended with
    /// none.
    fn stopped(&self, within: Duration) -> Option<Error> {
        let mut end = self.end.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(result) = end.task.as_ref().and_then(|task| task.ended_within(within)) {
            end.task = None;
            end.error = result.err().map(|error| Error::new(format!("the batcher stopped: {error}")));
        }
        end.error.clone()
    }
}

/// Counters of a batcher, as of its last step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchStats {
    pub steps: u64,
    pub running: usize,
    pub waiting: usize,
    /// Blocks in the pools, held by a sequence, and cached
    pub blocks: u32,
    pub held: usize,
    pub cached: usize,
    /// Prompt tokens found in the cache, over all requests
    pub cached_tokens: u64,
    /// Sequences put back in the waiting line to make room
    pub preempted: u64,
    /// Requests that waited for a running request to read the start of a prompt they share with
    /// it ([`BatcherOptions::follow`])
    pub followed: u64,
    /// With a budget: cached blocks let go of for it, the snapshots of state let go of for it
    /// (those of the blocks, and those that went alone, their blocks staying), and the bytes of
    /// both: when another holder or the system's memory pressure asked,
    /// when the budget's total was over its limit, and when the budget was short of what the
    /// batcher's own pools or steps needed. Not what went for [`BatcherOptions::cache_limit`] or
    /// [`BatcherOptions::snapshot_limit`], or was taken by a sequence that needed a block.
    pub reclaimed_blocks: u64,
    pub reclaimed_snapshots: u64,
    pub reclaimed_bytes: u64,
    /// Decoding steps built on the tokens of the step before while it was still running
    pub ahead: u64,
    /// Bytes of the pools
    pub bytes: usize,
    /// Snapshots of the state kept with named blocks, and their bytes
    pub snapshots: usize,
    pub snapshot_bytes: usize,
    /// Bytes kept for later requests as [`BatcherOptions::cache_limit`] counts them: the cached
    /// blocks and the snapshots (those of running requests' blocks too)
    pub kept_bytes: usize,
    /// When the batcher measures its steps ([`BatcherOptions::fit_mlx_cache`], or
    /// [`BatcherOptions::fit_steps`] or [`BatcherOptions::step_reserve`] with a budget), by MLX's
    /// peak, which it starts again at every
    /// step ([`memory::reset_peak`]): the most memory a step took beyond what was active when it
    /// started or when it ended, whichever was more (so that a pool grown by the step, or the
    /// snapshots it keeps, do not count); that per prompt token of the step that read the most prompt
    /// tokens (the largest of those, among steps of as many), whose share of what does not grow
    /// with the tokens is the smallest;
    /// and the most MLX had active at once, since the start or [`BatchHandle::reset_peak`] (what
    /// [`memory::peak`] would have said). 0 when it does not measure.
    pub step_bytes: usize,
    pub prompt_token_bytes: usize,
    pub mlx_peak: usize,
    /// [`BatchStats::step_bytes`] by the kind of step: those that only decode, one token each,
    /// those that decode with proposed tokens ([`BatcherOptions::speculation`]), those that read
    /// prompts (a prompt read alone apart), and those that read a prompt alone
    /// ([`BatcherOptions::alone`]). MLX's cache limit follows the kind of the step being run
    /// ([`BatcherOptions::fit_mlx_cache`]).
    pub decode_step_bytes: usize,
    pub checked_step_bytes: usize,
    pub prompt_step_bytes: usize,
    pub lone_step_bytes: usize,
    /// MLX's cache limit as the batcher last set it ([`BatcherOptions::fit_mlx_cache`]); 0 when it
    /// has not set one
    pub mlx_cache_limit: usize,
    /// Steps whose prompt tokens were cut to what the budget had left ([`BatcherOptions::fit_steps`])
    pub fitted: u64,
    /// With [`BatcherOptions::step_reserve`]: the bytes counted to the budget for the step being
    /// run, or run last; and the most a step has taken beyond what was counted for it
    pub step_reserved: usize,
    pub step_reserve_short: usize,
    /// With a disk tier ([`BatcherOptions::disk`]): blocks and snapshots sent to it; those let go
    /// of unwritten because [`BatcherOptions::spill_limit`] was reached or the tier's write
    /// budget was spent ([`DiskTier::set_write_budget`]); blocks read back from it into the
    /// pools; and the bytes on their way to it now. The tier itself counts the bytes it has
    /// written and read ([`DiskTier::bytes_written`], [`DiskTier::bytes_read`])
    pub spilled_blocks: u64,
    pub spilled_snapshots: u64,
    pub unspilled: u64,
    pub restored_blocks: u64,
    /// The steps that read a piece of a prompt (one forward pass each), the prompt tokens they
    /// read, and the time they took, in microseconds: with [`BatchStats::cached_tokens`], what
    /// reading the requests' prompts cost and how much of them was found in the cache
    pub prompt_steps: u64,
    pub prompt_tokens: u64,
    pub prompt_micros: u64,
    /// The tokens of the next step that reads a prompt alone ([`BatcherOptions::alone`]): with
    /// [`ChunkSize::Fastest`], the size it reads fastest as measured so far, or the next it tries;
    /// 0 without `alone`
    pub lone_piece: usize,
    pub spilling_bytes: usize,
    /// With a disk tier: the time the batcher's worker has spent sending blocks and snapshots to
    /// it (gathering the blocks out of the pools; the files are written on the tier's thread), in
    /// microseconds, in all and the most at once
    pub spill_micros: u64,
    pub spill_micros_max: u64,
    /// With [`BatcherOptions::speculation`]: how many times a sequence read proposed tokens in a
    /// step, how many tokens were proposed in all, and how many of them were accepted. A
    /// sequence gets `(accepted + verified) / verified` tokens per step in which it reads
    /// proposed tokens.
    pub verified: u64,
    pub proposed: u64,
    pub accepted: u64,
    /// With [`BatcherOptions::idle`]: how many times the idle work ran, and the time it took in
    /// all, in microseconds
    pub idle_runs: u64,
    pub idle_micros: u64,
    /// Bytes the idle work's own cache holds ([`IdleWork::Tokens`](super::IdleWork::Tokens)):
    /// one block and one row of state, from the work's first run until its window is over
    /// ([`Idle::window`]), the requests that come meanwhile included; 0 otherwise
    pub idle_bytes: usize,
}

/// More counters of a batcher's proposed tokens than [`BatchStats`] has, as of its last step
/// ([`BatchHandle::proposal_stats`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProposalStats {
    /// Of the steps in which a sequence read proposed tokens ([`BatchStats::verified`]), how many
    /// took exactly `i` of them, at index `i`; the last entry counts those that took 16 or more
    pub accepted_by: [u64; 17],
    /// The time spent asking for proposed tokens (the proposer, and a model that drafts), in
    /// microseconds
    pub proposing_micros: u64,
}

/// Sends requests to a [`Batcher`] from any thread. `Clone` and `Send`. The batcher ends once
/// every handle has been dropped and its requests have ended.
pub struct BatchHandle {
    inbox: Arc<Inbox>,
}

impl Clone for BatchHandle {
    fn clone(&self) -> BatchHandle {
        self.inbox.lock().handles += 1;
        BatchHandle { inbox: self.inbox.clone() }
    }
}

impl Drop for BatchHandle {
    fn drop(&mut self) {
        self.inbox.lock().handles -= 1;
        self.inbox.wake();
    }
}

impl BatchHandle {
    /// Queues a request. An error for a prompt of no tokens or a `max_tokens` of zero, and once
    /// the batcher has stopped: a step failed with an error that was not one request's, or
    /// panicked, or its worker ended. The error says which, and the requests the batcher had
    /// then ended with the same error.
    pub fn submit(&self, request: Request) -> Result<Generation> {
        if request.tokens.is_empty() || request.max_tokens == 0 {
            return Err(Error::new("a request of no tokens, or for no tokens"));
        }
        let (id, received, cancel) = self.queue(Work::Generate(request))?;
        Ok(Generation {
            id,
            events: received,
            cancel,
            inbox: self.inbox.clone(),
            cached: None,
            finish: None,
            done: false,
        })
    }

    /// Queues a request that generates nothing: the model reads the prompt and each of the
    /// continuations after it, and the request gets the log probability of every token of every
    /// continuation, given the prompt and the continuation's tokens before it: the logarithm of
    /// the softmax over the vocabulary of the model's scores at the position before the token,
    /// computed in float32 (`score[token] - logsumexp(scores)`).
    ///
    /// The prompt is read once, as a request's prompt is, in pieces of the batcher's size, with
    /// what the prefix cache has of it found and its blocks kept by name for later requests,
    /// scoring or generating (and the snapshots of [`ScoreRequest::snapshots`]). Its last
    /// token's scores serve every continuation's first token. A continuation of several tokens is
    /// read after it, all but its last token, in one pass with a row of scores per token where
    /// the step has room for it: one continuation in the pass that reads the end of the prompt,
    /// each of the others as a sequence of its own that starts from a copy of the state at the
    /// end of the prompt and of the prompt's last block, without the prompt being read again.
    /// Those sequences count among the batcher's running ones ([`BatcherOptions::max_sequences`])
    /// and wait for a place like requests do. What a continuation writes to the cache is not
    /// kept for later requests.
    ///
    /// Promised: the values are those of the model's scores for the tokens as given, up to what
    /// the batcher promises of a sequence's scores (see [`Batcher`]): the same whatever runs
    /// beside the request, up to the rounding of the pieces the text is read in. They are not
    /// the bits a request that generates the same tokens one at a time would see: a token read
    /// in a piece with those before it is rounded as a prompt's is, not as a decoding step's.
    /// The logits hook is not asked ([`LogitsHook`]). [`Scores::cached`] says how many of the
    /// prompt's tokens were found in the cache.
    ///
    /// An error for a prompt of no tokens, no continuation, or a continuation of no tokens, and
    /// once the batcher has stopped, as [`BatchHandle::submit`].
    pub fn score(&self, request: ScoreRequest) -> Result<Scores> {
        if request.prompt.is_empty() || request.continuations.is_empty() {
            return Err(Error::new("a scoring request of no prompt tokens, or with nothing to score"));
        }
        if request.continuations.iter().any(Vec::is_empty) {
            return Err(Error::new("a continuation of no tokens"));
        }
        let values: Vec<Vec<f32>> = request.continuations.iter().map(|c| vec![0.0; c.len()]).collect();
        let known: Vec<Vec<bool>> = values.iter().map(|v| vec![false; v.len()]).collect();
        let missing = values.iter().map(Vec::len).sum();
        let (id, received, cancel) = self.queue(Work::Score(request))?;
        Ok(Scores {
            id,
            events: received,
            cancel,
            inbox: self.inbox.clone(),
            cached: None,
            values,
            known,
            missing,
            done: false,
        })
    }

    /// Hands a request to the batcher's task: its number, where its events come, and its
    /// cancel flag.
    fn queue(&self, work: Work) -> Result<(u64, Receiver<Event>, Arc<AtomicBool>)> {
        let id = self.inbox.next_id.fetch_add(1, Ordering::Relaxed);
        let (events, received) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut state = self.inbox.lock();
            if state.closed {
                drop(state);
                let error = self.inbox.stopped(Duration::from_secs(1));
                return Err(error.unwrap_or_else(|| Error::new("the batcher has ended")));
            }
            state.incoming.push(Incoming { id, submitted: Instant::now(), work, events, cancel: cancel.clone() });
        }
        self.inbox.wake();
        Ok((id, received, cancel))
    }

    /// The batcher's counters as of its last step.
    pub fn stats(&self) -> BatchStats {
        self.inbox.stats.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// The batcher's further counters of proposed tokens, as of its last step.
    pub fn proposal_stats(&self) -> ProposalStats {
        self.inbox.proposals.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Starts [`BatchStats::mlx_peak`] again from what is active at the batcher's next step.
    pub fn reset_peak(&self) {
        self.inbox.reset_peak.store(true, Ordering::SeqCst);
    }
}

/// Continuous batching of one model on one worker.
///
/// A batcher is a task on the model's worker. Each of its steps admits waiting requests, builds a
/// [`Batch`] of one token of every decoding sequence followed by chunks of prompts, most urgent
/// request first, until the step's token budget ([`BatcherOptions::step`]); runs the model's
/// forward pass once over it, picks every sampling sequence's next token, and hands the tokens out.
/// Sequences join and leave at every step. The task's priority is that of its most urgent running
/// or waiting request, so that between models, and across a [`Gate`](crate::Gate), the order of
/// [`Worker`] holds.
///
/// The KV cache is a [`PagedCache`]: blocks shared between sequences with a common prefix, and
/// kept, named, after a request ends, for the next one that starts the same way. For models with
/// per-sequence state, a prefix is resumed only where a snapshot of the state was kept: at the end
/// of every prompt (rounded down to a block) and every [`BatcherOptions::snapshot_every`] blocks.
/// When the pools are full and cannot grow, the running sequence of the lowest priority that came
/// last is preempted: its blocks are let go of and its request goes back to the waiting line, to be
/// read again (or found in the cache) later.
///
/// Promised: a sequence's tokens are those it would get alone with the same sampling and seed, up
/// to the rounding of products whose kernel depends on the number of rows (MLX's quantized matrix
/// product does: see [`Prefill`](crate::Prefill)); joins, leaves, preemption and prefix hits do not
/// change that beyond it. A request's prompt chunks are scheduled in the order of its priority.
/// Not promised: a bound in time; fairness between requests of one priority beyond taking turns at
/// admission; that a preempted request keeps its place.
///
/// Drop every [`BatchHandle`] before the worker: the worker's drop waits for its tasks, and the
/// batcher waits for requests while a handle is alive.
pub struct Batcher;

impl Batcher {
    /// Starts a batcher for `model` on `worker`. The model is borrowed to read it at every step.
    pub fn spawn<M: BatchModel>(worker: &Worker, model: Owned<M>, options: BatcherOptions) -> Result<BatchHandle> {
        if options.block_size <= 0 || options.max_sequences == 0 || options.blocks == 0 {
            return Err(Error::new("a batcher with blocks of no positions, no sequences or no blocks"));
        }
        if options.key_quantization.is_some() && options.kv_quantization.is_none() {
            return Err(Error::new("a batcher with key_quantization and no kv_quantization"));
        }
        let mut chunker = Some((Chunker::new(options.step)?, options.alone.map(Chunker::new).transpose()?));
        // the size of the first lone step, before the batcher's first step says it
        let lone_piece = chunker.as_ref().and_then(|(_, alone)| alone.as_ref()).map_or(0, Chunker::size);
        let inbox = Arc::new(Inbox {
            state: Mutex::new(InboxState { incoming: Vec::new(), waker: None, handles: 1, closed: false }),
            next_id: AtomicU64::new(0),
            control: Mutex::new(None),
            stats: Mutex::new(BatchStats { lone_piece, ..BatchStats::default() }),
            proposals: Mutex::new(ProposalStats::default()),
            reset_peak: AtomicBool::new(false),
            end: Mutex::new(End { task: None, error: None }),
        });
        let shared = inbox.clone();
        let closes = Closes(inbox.clone());
        let mut options = Some(options);
        let mut engine: Option<Owned<Engine>> = None;
        let task = worker.spawn_task(Priority::Background, move |cx: &mut Cx<'_>| {
            // borrowed before anything changes: a step let in at a yield point and refused a value
            // is called again later
            let _closes = &closes;
            let read = cx.borrow(&model)?;
            if engine.is_none() {
                let (options, chunker) = match (options.take(), chunker.take()) {
                    (Some(options), Some(chunker)) => (options, chunker),
                    _ => return Err(Error::new("the batcher's options are gone")),
                };
                engine = Some(cx.own(Engine::new(&*read, options, chunker, Arc::downgrade(&shared))?));
            }
            let Some(handle) = engine.as_ref() else { return Err(Error::new("the batcher's state is gone")) };
            let mut state = cx.borrow_mut(handle)?;
            state.step(&*read, cx, &shared)
        });
        *inbox.control.lock().unwrap_or_else(PoisonError::into_inner) = Some(task.control());
        inbox.end.lock().unwrap_or_else(PoisonError::into_inner).task = Some(task);
        Ok(BatchHandle { inbox })
    }
}

/// A request on the worker, waiting or running.
struct Sequence {
    id: u64,
    priority: Priority,
    /// The prompt, then what has been generated
    tokens: Vec<u32>,
    generated: usize,
    max_tokens: u32,
    stop: Vec<Vec<u32>>,
    sampling: Sampling,
    salt: Option<[u8; 16]>,
    media: Arc<Vec<Media>>,
    /// The media with places ([`Media::places`]), in the order of the prompt
    placements: Vec<Placement>,
    adapter: Option<AdapterRef>,
    /// What it scores, for a sequence of a scoring request ([`BatchHandle::score`]): it picks
    /// no token
    score: Option<Score>,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
    /// Its blocks, position `p` in block `table[p / block_size]`
    table: Vec<u32>,
    /// The names of its first blocks, as far as they are full
    names: Vec<BlockName>,
    /// Where the pieces its prompt was read in end, in order, as far as it is read (the pieces
    /// of the blocks it found in the cache, then its own): what its blocks' names tell beside
    /// their tokens ([`Engine::pieced`])
    cuts: Vec<usize>,
    /// Positions in the cache
    cached: usize,
    slot: Option<u32>,
    /// Whether its state starts from zeros at its next step
    fresh: bool,
    admitted: bool,
    /// Where the current chunk ends, if a snapshot of the state is to be kept there
    snapshot_at: Option<usize>,
    /// Positions inside the current chunk where a snapshot of the state is to be kept
    keep_at: Vec<usize>,
    /// A piece of its prompt was read since it was submitted
    read: bool,
    /// Steps in a row in which a prompt of the same priority that came later was read first
    passed_over: u32,
    /// Its prefix was looked for on the disk once already
    tried_disk: bool,
    /// It has waited for a running request to read the start of its prompt
    /// ([`BatcherOptions::follow`]), and does so now
    followed: bool,
    following: bool,
    /// Back from [`Engine::loading`] and not running yet: what was read for it is in memory, and
    /// the place kept for it while it was read is still its own
    loaded: bool,
    /// When its request was submitted
    submitted: Instant,
    /// The block its last snapshot of generated tokens ends, replaced by the next
    generated_snapshot: Option<BlockName>,
    /// [`Request::speculate`]
    speculate: u32,
    /// [`Request::snapshots`]
    snapshots: Vec<u32>,
    /// What its proposed tokens have been worth lately ([`Speculation::adaptive`])
    record: Record,
    /// The tokens proposed to follow its last, for the step being planned
    proposal: Vec<u32>,
    /// How many of them, from the first, are the proposer's: the others are those the hook
    /// expects ([`LogitsHook::expects`])
    own: usize,
    /// Whether the hook wants the request, and whether its proposed tokens are checked then
    /// ([`Engine::ask_hook`])
    hooked: bool,
    checks: bool,
    /// The token the model proposed, in the last step, to follow the token that step gave it
    /// ([`BatchModel::propose`])
    held: Option<u32>,
    /// What the model's head goes on from after that token, as a row of an array
    /// ([`BatchModel::proposal_state`]), where the request asks for more than one token
    held_state: Option<(Array, i32)>,
    /// The chance the head gave that token, where a floor is set
    /// ([`Proposer::model_floor`](super::Proposer::model_floor)) or the head goes on only from a
    /// likely token ([`Proposer::model_further_from`](super::Proposer::model_further_from))
    held_chance: Option<f32>,
}

/// A prompt that a running request is reading, for the waiting requests that start as it does
/// ([`Engine::follows`]).
struct Reading {
    /// The positions read so far
    at: usize,
    /// The line of its priority
    line: usize,
    /// The names of the prompt's full blocks, from its first
    names: Vec<BlockName>,
    /// Where the pieces end that it is read in ([`Engine::planned_cuts`])
    cuts: Vec<usize>,
    /// The positions after `at` where a snapshot of its state is kept, those at the end of a block
    points: Vec<usize>,
}

/// The fewest blocks a waiting request must gain to wait for a running request's reading
/// ([`BatcherOptions::follow`]): for less, it reads beside it.
const FOLLOW_AT_LEAST: usize = 8;

/// What a sequence of a scoring request scores: its tokens are the request's prompt and all but
/// the last token of one of its continuations.
struct Score {
    /// The length of the prompt
    prompt: usize,
    /// The first position whose scores are read: every position from it on has a row of logits
    from: usize,
    /// For each of those positions, the tokens scored there: the continuation each is of, its
    /// index in it, and the token. The prompt's last position has the first token of every
    /// continuation; a later one the token that follows it in the sequence's own.
    targets: Vec<Vec<(usize, usize, u32)>>,
    /// The continuations of several tokens still to be read from the end of the prompt, each by
    /// a sequence of its own, once this one has read the prompt: their index, and their tokens
    branches: Vec<(usize, Vec<u32>)>,
    /// For a sequence that starts at the end of the prompt: what it starts from
    fork: Option<Rc<Fork>>,
}

/// The end of a scoring request's prompt, as the sequence that read it left it: what the
/// sequences of the request's other continuations start from.
struct Fork {
    /// The length of the prompt
    at: usize,
    /// The names of the prompt's full blocks
    names: Vec<BlockName>,
    /// The prompt's last block, when it is not full: what [`PagedCache::read_blocks`] gave
    partial: Option<Vec<Array>>,
    /// The state after the prompt's last token, for a model with state
    state: Vec<Array>,
}

impl Sequence {
    /// A sequence as it waits to be admitted for the first time.
    fn new(id: u64, tokens: Vec<u32>, events: Sender<Event>, cancel: Arc<AtomicBool>, submitted: Instant) -> Sequence {
        Sequence {
            id,
            priority: Priority::Normal,
            tokens,
            generated: 0,
            max_tokens: 0,
            stop: Vec::new(),
            sampling: Sampling::greedy(),
            salt: None,
            media: Arc::new(Vec::new()),
            placements: Vec::new(),
            adapter: None,
            score: None,
            events,
            cancel,
            table: Vec::new(),
            names: Vec::new(),
            cached: 0,
            slot: None,
            fresh: false,
            admitted: false,
            cuts: Vec::new(),
            snapshot_at: None,
            keep_at: Vec::new(),
            read: false,
            passed_over: 0,
            tried_disk: false,
            followed: false,
            following: false,
            loaded: false,
            submitted,
            generated_snapshot: None,
            speculate: 0,
            snapshots: Vec::new(),
            proposal: Vec::new(),
            own: 0,
            hooked: false,
            checks: false,
            held: None,
            held_state: None,
            held_chance: None,
            record: Record::default(),
        }
    }

    /// Whether it reads its last token to pick the next: never a sequence that scores, which
    /// reads every piece as a piece of a prompt.
    fn decoding(&self) -> bool {
        self.score.is_none() && self.tokens.len() - self.cached == 1
    }

    /// How many of its first tokens are a prompt whose blocks later requests may find by name
    /// and whose state is kept at its snapshot points: all it has, or of a sequence that scores
    /// the request's prompt.
    fn prompt_end(&self) -> usize {
        self.score.as_ref().map_or(self.tokens.len(), |score| score.prompt)
    }

    /// For a sequence that scores, where the piece it reads next must end at the latest: the
    /// end of the prompt, while other sequences are to start from the state there.
    fn fork_at(&self) -> Option<usize> {
        self.fork_after(self.cached)
    }

    /// [`Sequence::fork_at`] for a piece that starts at position `at`.
    fn fork_after(&self, at: usize) -> Option<usize> {
        let score = self.score.as_ref()?;
        (!score.branches.is_empty() && at < score.prompt).then_some(score.prompt)
    }

    /// How many of the last tokens of a piece of positions `range` have a row of logits to
    /// score, for a sequence that scores.
    fn scored_rows(&self, range: &std::ops::Range<usize>) -> Option<usize> {
        let score = self.score.as_ref()?;
        Some(range.end.saturating_sub(range.start.max(score.from)))
    }

    /// Whether the model's head may go on from the token it proposed for it
    /// ([`BatchModel::propose_further`]): there is such a token and what the head goes on from,
    /// and the request picks its tokens from the scores alone. Not under a hook or with
    /// penalties, which read the tokens before the one being picked: those are not computed
    /// yet when the head goes on.
    fn goes_further(&self) -> bool {
        let penalties = self.sampling.repetition_penalty.is_some() || self.sampling.presence_penalty.is_some();
        self.held.is_some() && self.held_state.is_some() && !self.hooked && !penalties && self.slot.is_some()
    }

    /// Whether tokens may be proposed for it: not for a request the logits hook wants, unless
    /// the hook checks proposed tokens.
    fn proposes(&self) -> bool {
        !self.hooked || self.checks
    }

    /// Whether the decoding step that reads its next token ends a block: models with state keep
    /// a snapshot there
    fn ends_block(&self, shift: usize, size: usize) -> bool {
        (self.cached + shift + 1) % size == 0
    }

    fn send(&self, event: Event) {
        // nobody listens if the generation was dropped; the next step sees the cancel flag
        let _ = self.events.send(event);
    }

    /// The hashes of the media whose tokens fall in positions `range`.
    fn media_in(&self, range: std::ops::Range<usize>) -> Vec<[u8; 16]> {
        self.media
            .iter()
            .filter(|m| {
                let len = m.len as usize;
                let start = m.start as usize;
                start < range.end && start + len > range.start
            })
            .map(|m| m.hash)
            .collect()
    }

    /// If `end` falls strictly inside a media span whose tokens attend both ways, the end of that
    /// span: such a span is read in one piece, and a block that ends inside it is not kept by
    /// name. The tokens of other media are read as text is.
    fn media_end(&self, end: usize) -> Option<usize> {
        self.media
            .iter()
            .filter(|m| m.bidirectional)
            .map(|m| (m.start as usize, m.start as usize + m.len as usize))
            .find(|&(s, e)| s < end && end < e)
            .map(|(_, e)| e)
    }
}

/// What the batcher keeps on the worker.
struct Engine {
    cache: PagedCache,
    block_size: i32,
    max_sequences: usize,
    max_blocks: u32,
    snapshot_every: Option<i32>,
    mixed: bool,
    prompt_share: PromptShare,
    together: Duration,
    follow: bool,
    idle: Option<IdleState>,
    hook: Option<Box<dyn LogitsHook>>,
    /// Whether the hook wants a request of the step's running set ([`Engine::ask_hook`])
    hooked: bool,
    fingerprint: [u8; 16],
    has_state: bool,
    /// The model keeps the state inside a piece ([`BatchModel::keeps_state_inside`])
    keeps_inside: bool,
    /// [`BatcherOptions::exact_resume`]
    exact_resume: bool,
    /// [`BatcherOptions::point_spacing`], in positions
    point_spacing: usize,
    /// [`BatcherOptions::in_turn`]
    in_turn: bool,
    /// With `in_turn`, the sequence the last step was for
    turn: u64,
    /// The model puts its state back to a place inside a span ([`BatchModel::settles_state`])
    settles: bool,
    /// The model reads the token ids on the host ([`BatchModel::reads_token_ids`])
    host_ids: bool,
    /// The tokens before a span the model is given ([`BatchModel::history`])
    history: usize,
    /// The sizes of the steps of a prompt read with nothing beside it, and whether the step
    /// planned last was one
    alone: Option<Chunker>,
    lone_step: bool,
    chunker: Chunker,
    running: Vec<Sequence>,
    waiting: Vec<Sequence>,
    free_slots: Vec<u32>,
    /// The state at the end of a named block, for models with per-sequence state
    snapshots: HashMap<BlockName, Vec<Array>>,
    /// When each snapshot was last made or used, in `ticks`
    snapshot_used: HashMap<BlockName, u64>,
    /// The snapshots kept on the way through a prompt ([`BatcherOptions::snapshot_every`]) that no
    /// request has resumed from: not at the end of a prompt and not at a point a request named.
    /// While a later snapshot of the prompt stands in for them they are the first to go when
    /// memory is asked for ([`Engine::stood_in_on_the_way`])
    on_the_way: HashSet<BlockName>,
    /// The blocks before the snapshots the step being built is about to keep, of the same
    /// sequences: a snapshot on the way at one of them is stood in for once the step has run
    standing: HashSet<BlockName>,
    /// The snapshots a request resumed from while a later snapshot of a prompt through them was
    /// kept: where prompts part, which no later snapshot stands in for ([`Engine::stood_in_for`])
    branched: HashSet<BlockName>,
    /// The block before each named block of a prompt but its first: what tells which snapshots
    /// are on one prompt
    parents: HashMap<BlockName, BlockName>,
    /// The cache's [`PagedCache::forgotten`] when `parents` was last matched to its names
    parents_checked: u64,
    ticks: u64,
    snapshot_limit: Option<usize>,
    /// The cache's [`PagedCache::forgotten`] when the snapshots were last matched to its names
    snapshots_checked: u64,
    cache_limit: Option<usize>,
    stats: BatchStats,
    proposals: ProposalStats,
    priority: Option<Priority>,
    /// The pools, the cached prefixes and the snapshots, in the budget
    account: Option<Account>,
    /// The weights, in the budget
    _weights: Option<Account>,
    asked: Arc<Asked>,
    /// Set when the budget refused to let the pools grow: woken when memory comes back
    memory_wait: Option<Wait>,
    initial_blocks: u32,
    disk: Option<DiskTier>,
    spill_limit: usize,
    /// What the disk tier's thread is writing: the arrays whose bytes it reads
    spilling: Vec<Spilling>,
    /// The blocks and the snapshots in `spilling`, which the tier's index does not have yet
    sent_blocks: HashSet<BlockName>,
    sent_states: HashSet<BlockName>,
    /// While a restore is started, the writes that make room for it, sent after its read
    held_writes: Option<Vec<HeldWrite>>,
    /// Blocks beyond [`BatcherOptions::cache_limit`] held back for the disk tier until it has room
    /// for them and the batcher is idle (see `Engine::keep_beyond_room`): the next writes done
    /// let the batcher send more
    held_back: Vec<BlockName>,
    /// The snapshots kept back so, apart from the others meanwhile, with their bytes
    kept_states: HashMap<BlockName, (usize, Vec<Array>)>,
    /// Wakes the batcher when the tier's thread is done with a batch
    inbox: Weak<Inbox>,
    /// Waiting requests whose prefix is being read from the disk
    loading: Vec<Loading>,
    /// A decoding step sent to the GPU whose tokens are not read yet
    ahead: Option<Ahead>,
    budget: Option<MemoryBudget>,
    fit_mlx_cache: bool,
    /// [`BatcherOptions::prompt_mlx_cache`]
    prompt_mlx_cache: Option<usize>,
    /// [`BatcherOptions::decode_buffer_megabytes`] and the program's limit, unless the
    /// environment sets it; the limit set last
    decode_buffer_megabytes: Option<(u32, u32)>,
    buffer_megabytes: u32,
    fit_steps: bool,
    /// [`BatcherOptions::step_reserve`], with a budget
    step_reserve: Option<usize>,
    /// Bytes counted to the budget for the step being run, or run last
    reserved: usize,
    /// What steps that read prompts, and steps that only decode, were measured to take
    prompt_needs: Needs,
    decode_needs: Needs,
    /// The tokens of the step being run (of its prompts, when it reads some) and the length of
    /// its longest sequence, for its measurement
    step_shape: (usize, usize),
    /// Prompt tokens of the step being run, for its measurement, and the most of a measured step
    prompt_tokens: usize,
    prompt_tokens_measured: usize,
    /// MLX's cache limit as last set
    mlx_cache_limit: usize,
    /// The kind of the step being run, for MLX's cache limit; none for a step that runs no model,
    /// which is not measured
    step_kind: Option<StepKind>,
    /// What the step being run spent letting go of what is kept for later requests (the trims
    /// for the cache's limits, before and after it), which the chunker leaves out of the time
    /// its prompt tokens took
    upkeep: Duration,
    speculation: Option<Speculation>,
    /// Requests that left the running set since the proposer was last told
    gone: Vec<u64>,
    /// What decoding steps have cost, by size ([`Speculation::adaptive`])
    costs: Costs,
    /// What `costs` are timed by
    clock: Clock,
    /// When the last step ended, by `clock`; none after the batcher waited
    done: Option<Duration>,
    /// Whether the step sent ahead was built while no other step ran
    built_alone: bool,
    /// Milliseconds spent in the proposer since the last step ended
    proposing: f64,
    /// The model proposes tokens itself and the proposer takes them ([`BatchModel::proposes`])
    model_proposes: bool,
    /// The model drafts tokens itself and the proposer takes them ([`BatchModel::drafts`])
    model_drafts: bool,
    /// The model goes on from its proposals ([`BatchModel::proposes_further`])
    model_chains: bool,
    /// The chance of all its tokens below which a model's proposal ends
    /// ([`Proposer::model_floor`](super::Proposer::model_floor)); 0 for none
    model_floor: f32,
    /// The chance of its own token from which a model's head goes on
    /// ([`Proposer::model_further_from`](super::Proposer::model_further_from)); 0 for any
    model_further_from: f32,
    /// The most requests held for a model's head to go on
    /// ([`Proposer::model_further_among`](super::Proposer::model_further_among))
    model_further_among: usize,
    /// The most tokens of the model's own proposal
    /// ([`Proposer::model_tokens`](super::Proposer::model_tokens))
    model_tokens: usize,
    /// The tokens the model proposed in the step being finished, one per sampling row
    proposed_next: Vec<Option<u32>>,
    /// What the model's head goes on from after each of them, and the chance it gave each
    proposed_state_next: Vec<Option<(Array, i32)>>,
    proposed_chance_next: Vec<Option<f32>>,
    /// The step being finished made proposals and checked none: longer than a plain step, and
    /// not timed as one
    proposed_only: bool,
}

/// The clock adaptive speculation times steps by ([`BatcherOptions::speculation_clock`]).
struct Clock {
    given: Option<Arc<dyn Fn() -> Duration + Send + Sync>>,
    /// The fixed moment of the system's clock
    start: Instant,
}

impl Clock {
    fn now(&self) -> Duration {
        match &self.given {
            Some(clock) => clock(),
            None => self.start.elapsed(),
        }
    }
}

/// The key of the hash that adds the pieces a block was read in to its name
/// ([`Engine::name_after`]): a constant, as the key of the names themselves is.
const PIECES_KEY: [u64; 2] = [0x6d6c_782d_7274_2d70, 0x6965_6365_732d_6f66];

/// The fewest prompt tokens a step is cut to for the budget ([`BatcherOptions::fit_steps`]).
const LEAST_STEP: usize = 16;

/// The pools grow for cached blocks ([`BatcherOptions::cache_limit`]) by their blocks over this
/// at the least, an eighth: the blocks that stay free under the limit are one such growth at most
const CACHED_GROWTH: u32 = 8;

/// What steps were measured to take ([`BatcherOptions::step_reserve`]), by the length of the
/// longest sequence in them: for each power of two that length lies under, the measured steps of
/// the fewest tokens and those of the most, each with the most and the fewest bytes that a step
/// of as many took and the contexts of the two.
#[derive(Default)]
struct Needs {
    by_context: Vec<Option<[Measured; 2]>>,
    /// Steps that were not run for want of room ([`Needs::not_run`]): one for each power of two
    /// of the context at the most.
    not_run: Vec<NotRun>,
}

/// The measured steps of one size: their tokens, the most bytes that one of them took and the
/// context it had (`at`), and the fewest with its context.
#[derive(Clone, Copy)]
struct Measured {
    tokens: usize,
    bytes: usize,
    at: usize,
    least: usize,
    least_at: usize,
}

impl Measured {
    /// What a step of this size is taken to need at `context`: between the context of the step
    /// that took the fewest bytes and that of the one that took the most, evenly between the
    /// two; beyond them, what the nearer one took; and the most when both had one context.
    fn at_context(self, context: usize) -> Measured {
        let (near, far) = match self.least_at <= self.at {
            true => ((self.least_at, self.least), (self.at, self.bytes)),
            false => ((self.at, self.bytes), (self.least_at, self.least)),
        };
        let bytes = if context >= far.0 || near.0 == far.0 {
            // also of steps at one context that took more and less: the most
            far.1.max(if near.0 == far.0 { near.1 } else { 0 })
        } else if context <= near.0 {
            near.1
        } else {
            let along = |span: usize| (span as u128 * (context - near.0) as u128 / (far.0 - near.0) as u128) as usize;
            match far.1 >= near.1 {
                true => near.1 + along(far.1 - near.1),
                false => near.1 - along(near.1 - far.1),
            }
        };
        Measured { bytes, ..self }
    }
}

/// A step that was not run for want of room: its tokens, the length of its sequence after it,
/// and one byte more than the room there was for it.
#[derive(Clone, Copy)]
struct NotRun {
    tokens: usize,
    context: usize,
    bytes: usize,
}

impl Needs {
    /// The power of two `context` lies under.
    fn place(context: usize) -> usize {
        (usize::BITS - context.leading_zeros()) as usize
    }

    fn measured(&mut self, tokens: usize, context: usize, bytes: usize) {
        if tokens == 0 {
            return;
        }
        let place = Needs::place(context);
        if self.by_context.len() <= place {
            self.by_context.resize(place + 1, None);
        }
        // a step that was not run there is forgotten once one like it was
        self.not_run
            .retain(|step| Needs::place(step.context) != place || step.context > context || step.tokens > tokens);
        let step = Measured { tokens, bytes, at: context, least: bytes, least_at: context };
        match &mut self.by_context[place] {
            Some(ends) => {
                for (end, beyond) in ends.iter_mut().zip([std::cmp::Ordering::Less, std::cmp::Ordering::Greater]) {
                    match tokens.cmp(&end.tokens) {
                        order if order == beyond => *end = step,
                        std::cmp::Ordering::Equal => {
                            if bytes > end.bytes {
                                (end.bytes, end.at) = (bytes, context);
                            }
                            if bytes < end.least {
                                (end.least, end.least_at) = (bytes, context);
                            }
                        }
                        _ => {}
                    }
                }
            }
            none => *none = Some([step; 2]),
        }
    }

    /// Notes that a step of `tokens` that would have made its sequence `context` long was not
    /// run with room for `room` bytes: the next request with such a step is then refused by it
    /// before it is read ([`Needs::at_least`]), not when its reading has come as far. A step of
    /// as many tokens measured at that context or beyond it, under the same power of two,
    /// takes it away: the steps measured before it said that it fits, and a step's need may
    /// grow between two of them.
    fn not_run(&mut self, tokens: usize, context: usize, room: usize) {
        let step = NotRun { tokens, context, bytes: room.saturating_add(1) };
        let place = Needs::place(context);
        match self.not_run.iter_mut().find(|step| Needs::place(step.context) == place) {
            Some(known) => *known = step,
            None => self.not_run.push(step),
        }
    }

    /// What a step of `tokens` whose longest sequence is `context` long is taken to need: by the
    /// steps measured at that context or, where none of them read as many tokens, at the
    /// nearest shorter one where one did (the short end of a prompt says little of a full step
    /// at its context); failing that, by those at the context no longer than this where a step
    /// read the most tokens, or with none at the nearest longer one. Of the steps of one size
    /// under one power of two of the context, the one that took the most and the one that took
    /// the fewest bytes are kept with their contexts, and a step between the two contexts is
    /// taken evenly between them ([`Measured::at_context`]): a prompt that ends early in a
    /// range is not counted by the far end of a longer one. Beyond them as they were measured:
    /// nothing is added for a longer context, since how a step's need grows with it is not
    /// known before it is measured (it may stay level over a wide range of contexts and grow
    /// beyond it). By the tokens: evenly between the step of the fewest tokens and that of the
    /// most. Beyond them, along the line
    /// through the two (a part that does not grow with the tokens and a part for each token)
    /// when the one has at least twice the tokens of the other and took less, and no further
    /// from the nearer of them than in proportion to the tokens; without such two, in
    /// proportion to the tokens, and for more tokens no more than twice what the step of the
    /// most took: one size does not tell what grows with the tokens from what does not. `None`
    /// when no step was measured.
    fn expect(&self, tokens: usize, context: usize) -> Option<usize> {
        let place = Needs::place(context).min(self.by_context.len().saturating_sub(1));
        let within = self.by_context.iter().take(place + 1).rev().flatten();
        let largest = || within.clone().reduce(|most, ends| if ends[1].tokens > most[1].tokens { ends } else { most });
        let shorter = within.clone().find(|ends| ends[1].tokens >= tokens).or_else(largest);
        let ends = shorter.or_else(|| self.by_context.iter().skip(place + 1).flatten().next())?;
        Some(Needs::by_tokens(&ends.map(|end| end.at_context(context)), tokens))
    }

    /// What a step of `tokens` at `context` needs at the least, by what is known: more than the
    /// room that a step of no more tokens was not run with at a context no longer, under the
    /// same power of two ([`Needs::not_run`]); what the steps at that context are taken to say
    /// of it when one of them read as many tokens; and otherwise the least that the steps at
    /// any context no longer say of it, those that read as many tokens before the others.
    /// Where [`Needs::expect`] takes the nearest context to stand in, which a step is counted by,
    /// this is what a request is refused by before it is read: a step's need may fall as well
    /// as rise with the context, and the nearest one says too much as often as too little.
    /// `None` when nothing is known.
    fn at_least(&self, tokens: usize, context: usize) -> Option<usize> {
        let place = Needs::place(context);
        let like =
            |step: &&NotRun| Needs::place(step.context) == place && step.context <= context && step.tokens <= tokens;
        let not_run = self.not_run.iter().find(like).map(|step| step.bytes);
        self.measured_at_least(tokens, context).max(not_run)
    }

    fn measured_at_least(&self, tokens: usize, context: usize) -> Option<usize> {
        let place = Needs::place(context);
        let within = || self.by_context.iter().take(place + 1).flatten();
        let there = self.by_context.get(place).and_then(Option::as_ref);
        let taken = |ends: &[Measured; 2]| Needs::by_tokens(&ends.map(|end| end.at_context(context)), tokens);
        if let Some(ends) = there.filter(|ends| ends[1].tokens >= tokens) {
            return Some(taken(ends));
        }
        let least = |as_many: bool| {
            let read = within().filter(|ends| !as_many || ends[1].tokens >= tokens);
            read.map(taken).min()
        };
        least(true).or_else(|| least(false)).or_else(|| self.expect(tokens, context))
    }

    /// What a step of `tokens` is taken to need by the measured steps of the fewest and of the
    /// most tokens at one context ([`Needs::expect`]).
    fn by_tokens(&[fewest, most]: &[Measured; 2], tokens: usize) -> usize {
        let (low, high) = (fewest.bytes, most.bytes);
        let whole = (most.tokens - fewest.tokens) as u128;
        let scaled = |bytes: usize, of: Measured| (bytes as u128 * tokens as u128 / of.tokens.max(1) as u128) as usize;
        // the part for each token, where two sizes far enough apart tell it from the rest
        let line = (most.tokens >= 2 * fewest.tokens && high > low).then(|| (high - low) as u128);
        if tokens >= most.tokens {
            let beyond = (tokens - most.tokens) as u128;
            match line {
                Some(rise) => high.saturating_add((rise * beyond / whole) as usize).min(scaled(high, most)),
                None => scaled(high, most).min(2 * high),
            }
        } else if tokens >= fewest.tokens {
            let along = (tokens - fewest.tokens) as u128;
            match high >= low {
                true => low + ((high - low) as u128 * along / whole) as usize,
                false => low - ((low - high) as u128 * along / whole) as usize,
            }
        } else {
            let short = (fewest.tokens - tokens) as u128;
            match line {
                Some(rise) => low.saturating_sub((rise * short / whole) as usize).max(scaled(low, fewest)),
                None => scaled(low, fewest),
            }
        }
    }
}

/// The kinds of step MLX's cache is sized for ([`BatcherOptions::fit_mlx_cache`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepKind {
    /// Every piece decodes one token
    Decode,
    /// Every piece decodes, some with proposed tokens after their token
    Checked,
    /// Pieces of prompts, with or without decoding pieces beside them
    Prompt,
    /// A piece of the one prompt there is, read alone ([`BatcherOptions::alone`])
    Lone,
}

impl StepKind {
    /// The kinds whose measured steps MLX's cache is sized by for a step of this kind: its own,
    /// and the smaller kinds whose buffers it can use. A decoding step keeps room for the steps
    /// with proposed tokens, which come between plain ones: without it each would make its
    /// buffers again, and a step that took longer for it would count against proposing (on
    /// Qwen3.5-9B, a text to repeat at 300 tok/s against 400; docs/bench.md). A step that reads
    /// prompts does not: it gives the cache back at its end, and a step with proposed tokens
    /// after it makes its buffers again either way.
    fn sized_by(self) -> &'static [StepKind] {
        match self {
            StepKind::Decode => &[StepKind::Decode, StepKind::Checked],
            StepKind::Checked => &[StepKind::Decode, StepKind::Checked],
            StepKind::Prompt => &[StepKind::Decode, StepKind::Prompt],
            StepKind::Lone => &[StepKind::Decode, StepKind::Prompt, StepKind::Lone],
        }
    }
}

/// A request whose prefix is being read from the disk tier.
struct Loading {
    sequence: Sequence,
    /// The names of the prefix it will resume after, and the block of each: those memory had,
    /// and new ones for those being read, all held until the read is in
    names: Vec<BlockName>,
    table: Vec<u32>,
    /// Which of them are being read, in order
    read: Vec<usize>,
    /// Whether the snapshot of the last one is being read too
    state: bool,
    reply: Reply,
    wait: Wait,
}

/// Blocks and snapshots lent to the disk tier's thread: the arrays are kept, untouched, until
/// every write that reads their bytes is over.
struct Spilling {
    arrays: Vec<Array>,
    bytes: usize,
    watch: LentWatch,
    blocks: Vec<BlockName>,
    states: Vec<BlockName>,
}

/// A write to the disk tier kept back while a restore is started (see `Engine::start_loading`).
struct HeldWrite {
    name: BlockName,
    part: Part,
    tensors: Vec<Tensor>,
    lease: Arc<Lease>,
}

/// One array of a file to write, its bytes lent: `count` files' worth one after the other at
/// `ptr`, `each` bytes a file.
struct LentArray {
    ptr: *const u8,
    each: usize,
    dtype: Dtype,
    shape: Vec<i32>,
}

/// Whether the pools could be made larger.
enum Growth {
    Grown,
    /// Not under the budget now: woken when memory comes back
    Refused(Wait),
    /// Not under the budget whoever gives memory back ([`Grant::Refused`])
    NoRoom,
    /// They are as large as they may be
    Full,
}

/// How many blocks the batcher's last step writes to the disk tier at a time.
const LAST_SPILL: usize = 64;

/// A decoding step whose tokens are still being computed: the sequences it is for, in the order
/// of its rows.
struct Ahead {
    ids: Vec<u64>,
    tokens: Array,
    /// Snapshots of the state of the sequences whose token ends a block: id, position, state
    snapshots: Vec<(u64, usize, Vec<Array>)>,
    /// Those not taken yet, of a step built on the tokens of the step before: id, position
    /// ([`Engine::take_deferred`])
    deferred: Vec<(u64, usize)>,
}

/// What the budget asked the batcher to give back, and what it could: read by the budget on any
/// thread, acted on at the batcher's next step.
struct Asked {
    request: Mutex<Option<(usize, Level)>>,
    cached: AtomicUsize,
    running: AtomicUsize,
    inbox: Weak<Inbox>,
}

impl Reclaim for Asked {
    fn reclaimable(&self, level: Level) -> usize {
        match level {
            Level::Cached => self.cached.load(Ordering::SeqCst),
            Level::Disk => 0,
            Level::Preempt => self.running.load(Ordering::SeqCst),
        }
    }

    fn reclaim(&self, bytes: usize, level: Level) {
        {
            let mut request = self.request.lock().unwrap_or_else(PoisonError::into_inner);
            let (before, worst) = request.unwrap_or((0, Level::Cached));
            *request = Some((before.max(bytes), worst.max(level)));
        }
        if let Some(inbox) = self.inbox.upgrade() {
            inbox.wake();
        }
    }
}

fn bytes_of(arrays: &[Array]) -> usize {
    arrays.iter().map(|a| a.shape().iter().product::<i32>() as usize * a.dtype().map_or(4, |d| d.size())).sum()
}

/// How many steps in a row a prompt lets prompts of its priority with less left to read, that came
/// after it, go first. Each such step still gives it what is left of the step's token budget, and
/// costs it at most one step (the chunker aims at 300 ms); 8 lets a request of up to 8 chunks
/// through ahead of a long prompt, and bounds the long prompt's wait to 8 steps before it goes
/// first for one step.
const MAX_YIELDS: u32 = 8;

/// The tokens a model's head proposed after its first for a sequence
/// ([`BatchModel::propose_further`]), and the chance it gave each where a floor is set.
#[derive(Clone, Debug, Default)]
struct Further {
    tokens: Vec<u32>,
    chances: Vec<f32>,
}

/// A state the model kept inside a span: the slot, the position after the tokens it has seen,
/// and the arrays ([`PagedCache::take_kept`]).
type Kept = (u32, usize, Vec<Array>);

/// The tokens of the rows `samples` of `logits` (the sequence of each, and how many proposed
/// tokens it comes after), each with its request's sampling, after the hook if there is one. A row
/// after proposed tokens is picked as if they were the sequence's: the same index for the draw,
/// and for the penalties the tokens seen with them.
fn pick(
    hook: Option<&mut Box<dyn LogitsHook>>,
    running: &[Sequence],
    mut logits: Array,
    samples: &[(usize, usize)],
) -> Result<Array> {
    if let Some(hook) = hook {
        let rows: Vec<HookRow> = samples
            .iter()
            .map(|&(i, after)| HookRow { request: running[i].id, generated: running[i].generated + after })
            .collect();
        let with_proposed: Vec<Option<Vec<u32>>> = samples
            .iter()
            .map(|&(i, after)| (after > 0).then(|| [&running[i].tokens[..], &running[i].proposal[..after]].concat()))
            .collect();
        let seen: Vec<&[u32]> = samples
            .iter()
            .zip(&with_proposed)
            .map(|(&(i, _), with)| with.as_deref().unwrap_or(&running[i].tokens))
            .collect();
        logits = hook.logits_after(&rows, &seen, logits)?;
    }
    let seen: Vec<Option<Vec<u32>>> = samples
        .iter()
        .map(|&(i, after)| {
            let s = &running[i];
            let penalties = s.sampling.repetition_penalty.is_some() || s.sampling.presence_penalty.is_some();
            (after > 0 && penalties).then(|| [&s.tokens[..], &s.proposal[..after]].concat())
        })
        .collect();
    let rows: Vec<Row<'_>> = samples
        .iter()
        .zip(&seen)
        .map(|(&(i, after), seen)| {
            let s = &running[i];
            Row {
                sampling: &s.sampling,
                index: (s.tokens.len() + after) as u64,
                seen: seen.as_deref().unwrap_or(&s.tokens),
            }
        })
        .collect();
    sample(&logits, &rows)
}

/// `scores` of the tokens that follow `picked`, a token per entry of `rows` (a sequence, and how
/// many proposed tokens the row that picked it comes after), after the hook: each row is the
/// sequence's with those proposed tokens and the token picked.
fn hooked_after(
    hook: &mut Box<dyn LogitsHook>,
    running: &[Sequence],
    scores: Array,
    rows: &[(usize, usize)],
    picked: &[u32],
) -> Result<Array> {
    let hook_rows: Vec<HookRow> = rows
        .iter()
        .map(|&(i, after)| HookRow { request: running[i].id, generated: running[i].generated + after + 1 })
        .collect();
    let seen: Vec<Vec<u32>> = rows
        .iter()
        .zip(picked)
        .map(|(&(i, after), &token)| {
            let s = &running[i];
            [&s.tokens[..], &s.proposal[..after.min(s.proposal.len())], &[token]].concat()
        })
        .collect();
    let seen: Vec<&[u32]> = seen.iter().map(Vec::as_slice).collect();
    hook.logits_after(&hook_rows, &seen, scores)
}

/// The tokens picked from `scores`, a row per entry of `rows` (a sequence, and how many proposed
/// tokens the row it follows comes after): each the token after the one its row picks, with its
/// request's sampling and the index that token will have, so that the draw is the one the check
/// makes.
fn pick_after(running: &[Sequence], scores: Array, rows: &[(usize, usize)]) -> Result<Array> {
    let seen: Vec<Option<Vec<u32>>> = rows
        .iter()
        .map(|&(i, after)| {
            let s = &running[i];
            let penalties = s.sampling.repetition_penalty.is_some() || s.sampling.presence_penalty.is_some();
            (after > 0 && penalties).then(|| [&s.tokens[..], &s.proposal[..after.min(s.proposal.len())]].concat())
        })
        .collect();
    let rows: Vec<Row<'_>> = rows
        .iter()
        .zip(&seen)
        .map(|(&(i, after), seen)| {
            let s = &running[i];
            Row {
                sampling: &s.sampling,
                index: (s.tokens.len() + after + 1) as u64,
                seen: seen.as_deref().unwrap_or(&s.tokens),
            }
        })
        .collect();
    sample(&scores, &rows)
}

/// The chance `scores`, `[rows, vocabulary]`, give each of `tokens`, `[rows]`: float32 `[rows]`,
/// of the scores as the model gave them, whatever the request's sampling makes of them.
fn chance_of(scores: &Array, tokens: &Array) -> Result<Array> {
    let rows = tokens.shape().first().copied().unwrap_or(0);
    let chances = scores.astype(Dtype::Float32)?.softmax_precise(-1)?;
    chances.take_along_axis(&tokens.astype(Dtype::Int32)?.reshape(&[rows, 1])?, -1)?.reshape(&[rows])
}

/// How many of the tokens of each span of `batch` stay, computed from `tokens`, the tokens picked
/// at its rows, before they are read: for a span that samples at every token, its first token
/// and the proposed ones `proposals[i]` up to the first that is not the token picked before it;
/// the whole span for every other. Int32 `[spans]`.
fn staying(batch: &Batch, tokens: &Array, proposals: &[&[u32]]) -> Result<Array> {
    let spans = batch.spans();
    // per row, the proposed token it is to equal (-1, never, after a span's last proposed token)
    let mut expected: Vec<i32> = Vec::new();
    // per row, the row its span starts at; per span, where its rows start and end
    let mut first: Vec<i32> = Vec::new();
    let (mut starts, mut ends, mut every, mut lengths) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, span) in spans.iter().enumerate() {
        let rows = batch.span_rows(i);
        let start = expected.len() as i32;
        let proposed = proposals.get(i).copied().unwrap_or(&[]);
        for row in 0..rows {
            let proposal = match span.every {
                true => proposed.get(row).map_or(-1, |&t| t as i32),
                false => -1,
            };
            expected.push(proposal);
            first.push(start);
        }
        starts.push(start);
        ends.push(expected.len() as i32);
        every.push(span.every);
        lengths.push(span.len as i32);
    }
    let rows = expected.len() as i32;
    let zero = Array::zeros(&[1], Dtype::Int32)?;
    let int = |a: Array| a.astype(Dtype::Int32);
    // misses up to each row, and before each span's first
    let misses = int(tokens.astype(Dtype::Int32)?.ne(&Array::from_i32(&expected, &[rows])?)?)?;
    let misses = concatenate(&[&zero, &misses.cumsum(0, false, true)?], 0)?;
    let before = misses.take(&Array::from_i32(&first, &[rows])?, 0)?;
    // a row whose proposed token and every one before it in its span are the tokens picked
    let through: Vec<i32> = (1..=rows).collect();
    let hits = int(misses.take(&Array::from_i32(&through, &[rows])?, 0)?.sub(&before)?.eq(&Array::scalar(0i32)?)?)?;
    let hits = concatenate(&[&zero, &hits.cumsum(0, false, true)?], 0)?;
    let count = spans.len() as i32;
    let accepted =
        hits.take(&Array::from_i32(&ends, &[count])?, 0)?.sub(&hits.take(&Array::from_i32(&starts, &[count])?, 0)?)?;
    let every: Vec<i32> = every.iter().map(|&e| e as i32).collect();
    let every = Array::from_i32(&every, &[count])?.ne(&Array::scalar(0i32)?)?;
    where_(&every, &accepted.add(&Array::scalar(1i32)?)?, &Array::from_i32(&lengths, &[count])?)
}

/// One token scored at a row of a step's logits: the running sequence it is of, the place of the
/// row among the scored rows and of the token among those scored at that row, the continuation
/// the token is of, and its index in it.
#[derive(Clone)]
struct Scored {
    sequence: usize,
    row: usize,
    place: usize,
    continuation: usize,
    index: usize,
}

/// The rows of a step's logits that scoring sequences score, apart from those tokens are picked
/// from.
struct Apart {
    /// The rows tokens are picked from, and those that are scored, among all the rows
    picking: Vec<i32>,
    scoring: Vec<i32>,
    /// The tokens scored, by scored row: as many places per row as the row of the most has,
    /// token 0 where a row has fewer
    given: Vec<i32>,
    places: usize,
    scored: Vec<Scored>,
    /// For each scored row, the token known to follow it in its sequence
    known: Vec<u32>,
}

impl Apart {
    /// For the batch of `group`, when a sequence of it scores at this step.
    fn of(group: &[Piece], running: &[Sequence], batch: &Batch) -> Option<Apart> {
        let mut apart = Apart {
            picking: Vec::new(),
            scoring: Vec::new(),
            given: Vec::new(),
            places: 0,
            scored: Vec::new(),
            known: Vec::new(),
        };
        let mut row = 0;
        let mut targets: Vec<&[(usize, usize, u32)]> = Vec::new();
        for (span, piece) in group.iter().enumerate() {
            let s = &running[piece.sequence];
            let rows = batch.span_rows(span);
            match &s.score {
                Some(score) => {
                    let end = s.cached + piece.tokens;
                    for position in end - rows..end {
                        let at = &score.targets[position - score.from];
                        for (place, &(continuation, index, _)) in at.iter().enumerate() {
                            let row = apart.scoring.len();
                            apart.scored.push(Scored { sequence: piece.sequence, row, place, continuation, index });
                        }
                        // the token after it in the sequence; after the last, the one it scores
                        apart.known.push(s.tokens.get(position + 1).copied().unwrap_or(at[0].2));
                        apart.scoring.push((row + position + rows - end) as i32);
                        apart.places = apart.places.max(at.len());
                        targets.push(at);
                    }
                }
                None => apart.picking.extend((row..row + rows).map(|row| row as i32)),
            }
            row += rows;
        }
        if apart.scoring.is_empty() {
            return None;
        }
        for at in targets {
            apart.given.extend((0..apart.places).map(|place| at.get(place).map_or(0, |target| target.2 as i32)));
        }
        Some(apart)
    }

    /// `logits`, a row per row of the batch, as the rows tokens are picked from, and the log
    /// probabilities of the tokens scored, float32 `[scored rows, places]`: the token's score
    /// less the logarithm of the summed exponentials of its row's, in float32.
    fn split(&self, logits: &Array) -> Result<(Array, Array)> {
        let index = |rows: &[i32]| Array::from_i32(rows, &[rows.len() as i32]);
        let scored = match self.picking.is_empty() {
            true => logits.clone(),
            false => logits.take(&index(&self.scoring)?, 0)?,
        };
        let scored = scored.astype(Dtype::Float32)?;
        let given = Array::from_i32(&self.given, &[self.scoring.len() as i32, self.places as i32])?;
        let values = scored.take_along_axis(&given, 1)?.sub(&scored.logsumexp(Some(-1), true)?)?;
        Ok((logits.take(&index(&self.picking)?, 0)?, values))
    }

    /// A token for every row of the batch: `picked` at the rows tokens are picked from, in
    /// their order, and at a scored row the token known to follow it. Uint32 `[rows]`.
    fn with_known(&self, picked: &Array) -> Result<Array> {
        let known: Vec<i32> = self.known.iter().map(|&token| token as i32).collect();
        let known = Array::from_i32(&known, &[known.len() as i32])?.astype(Dtype::Uint32)?;
        // where each row of the batch is in `picked` followed by `known`
        let mut from = vec![0; self.picking.len() + self.scoring.len()];
        for (at, &row) in self.picking.iter().chain(&self.scoring).enumerate() {
            from[row as usize] = at as i32;
        }
        let from = Array::from_i32(&from, &[from.len() as i32])?;
        concatenate(&[&picked.astype(Dtype::Uint32)?, &known], 0)?.take(&from, 0)
    }
}

/// One sequence's part of a step.
struct Piece {
    /// Index in `running`
    sequence: usize,
    /// How many tokens it reads: for a decoding sequence, its last token and the proposed ones
    tokens: usize,
}

impl Engine {
    fn new<M: BatchModel>(
        model: &M,
        options: BatcherOptions,
        (chunker, alone): (Chunker, Option<Chunker>),
        inbox: Weak<Inbox>,
    ) -> Result<Engine> {
        let asked = Arc::new(Asked {
            request: Mutex::new(None),
            cached: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
            inbox: inbox.clone(),
        });
        let (account, weights) = match &options.budget {
            Some(budget) => {
                let weights = budget.account("weights");
                weights.set(model.weight_bytes());
                let account = budget.account_with("kv cache", asked.clone()).with_order(options.reclaim_order);
                (Some(account), Some(weights))
            }
            None => (None, None),
        };
        let layers = model.layers();
        let has_state = layers.iter().any(|l| matches!(l, LayerCache::State { .. }));
        let slots = options.max_sequences as u32;
        // a limit the environment sets is kept for every step
        let decode_buffer_megabytes = match options.decode_buffer_megabytes {
            Some(decode) if std::env::var_os("MLX_MAX_MB_PER_BUFFER").is_none() => {
                Some((decode.max(1), metal::command_buffer_limits()?.megabytes))
            }
            _ => None,
        };
        let key_quantization = options.key_quantization.or(options.kv_quantization);
        let cache = PagedCache::new(layers, options.block_size, options.blocks, slots)?
            .with_quantizations(key_quantization, options.kv_quantization)?;
        // blocks another version of this library or of MLX computed are other blocks, and so are
        // blocks packed in another way
        let mut fingerprint = build_fingerprint(model.fingerprint());
        if let Some(Quantization::Affine { group_size, bits }) = options.kv_quantization {
            fingerprint[0] ^= bits as u8;
            fingerprint[1] ^= group_size as u8;
            fingerprint[2] ^= 0x5a;
            let key_bits = key_quantization.map_or(bits, Quantization::bits);
            if key_bits != bits {
                fingerprint[3] ^= key_bits as u8;
            }
        }
        let model_proposes = model.proposes() && options.speculation.as_ref().is_some_and(|s| s.proposer.with_model());
        let model_drafts = model.drafts() && options.speculation.as_ref().is_some_and(|s| s.proposer.with_model());
        let model_chains = model_proposes && model.proposes_further();
        let model_floor = options.speculation.as_ref().map_or(0.0, |s| s.proposer.model_floor());
        let model_further_from = options.speculation.as_ref().map_or(0.0, |s| s.proposer.model_further_from());
        let model_further_among = options.speculation.as_ref().map_or(usize::MAX, |s| s.proposer.model_further_among());
        let model_tokens = options.speculation.as_ref().map_or(usize::MAX, |s| s.proposer.model_tokens()).max(1);
        Ok(Engine {
            cache,
            block_size: options.block_size,
            max_sequences: options.max_sequences,
            max_blocks: options.max_blocks.max(options.blocks),
            snapshot_every: options.snapshot_every.filter(|&n| n > 0),
            mixed: options.mixed,
            prompt_share: options.prompt_share,
            together: options.together,
            follow: options.follow,
            // the default idle work, only for a model it helps
            idle: options.idle.filter(|idle| !idle.only_where_it_helps || model.idle_work_helps()).map(IdleState::new),
            hook: options.hook,
            hooked: false,
            fingerprint,
            has_state,
            keeps_inside: model.keeps_state_inside(),
            exact_resume: options.exact_resume,
            point_spacing: options.point_spacing.max(0) as usize * options.block_size.max(1) as usize,
            in_turn: options.in_turn,
            turn: 0,
            settles: model.settles_state(),
            host_ids: model.reads_token_ids(),
            history: model.history(),
            chunker,
            alone,
            lone_step: false,
            running: Vec::new(),
            waiting: Vec::new(),
            free_slots: (0..slots).rev().collect(),
            snapshots: HashMap::new(),
            snapshot_used: HashMap::new(),
            on_the_way: HashSet::new(),
            standing: HashSet::new(),
            branched: HashSet::new(),
            parents: HashMap::new(),
            parents_checked: 0,
            ticks: 0,
            snapshot_limit: options.snapshot_limit,
            snapshots_checked: 0,
            cache_limit: options.cache_limit,
            stats: BatchStats::default(),
            proposals: ProposalStats::default(),
            priority: None,
            account,
            _weights: weights,
            asked,
            memory_wait: None,
            initial_blocks: options.blocks,
            disk: options.disk,
            spill_limit: options.spill_limit,
            spilling: Vec::new(),
            sent_blocks: HashSet::new(),
            sent_states: HashSet::new(),
            held_writes: None,
            held_back: Vec::new(),
            kept_states: HashMap::new(),
            inbox,
            loading: Vec::new(),
            ahead: None,
            budget: options.budget.clone(),
            fit_mlx_cache: options.fit_mlx_cache,
            prompt_mlx_cache: options.prompt_mlx_cache,
            decode_buffer_megabytes,
            buffer_megabytes: decode_buffer_megabytes.map_or(0, |(_, program)| program),
            fit_steps: options.fit_steps,
            step_reserve: options.step_reserve.filter(|_| options.budget.is_some()),
            reserved: 0,
            prompt_needs: Needs::default(),
            decode_needs: Needs::default(),
            step_shape: (0, 0),
            prompt_tokens: 0,
            prompt_tokens_measured: 0,
            mlx_cache_limit: 0,
            step_kind: None,
            upkeep: Duration::ZERO,
            speculation: options.speculation.filter(|s| s.max_tokens > 0 && s.step_tokens > 0),
            gone: Vec::new(),
            costs: Costs::default(),
            clock: Clock { given: options.speculation_clock, start: Instant::now() },
            done: None,
            built_alone: true,
            proposing: 0.0,
            model_proposes,
            model_drafts,
            model_chains,
            model_floor,
            model_further_from,
            model_further_among,
            model_tokens,
            proposed_next: Vec::new(),
            proposed_state_next: Vec::new(),
            proposed_chance_next: Vec::new(),
            proposed_only: false,
        })
    }

    /// A step, measured when the batcher measures its steps: what it took beyond what was active
    /// when it started, by MLX's peak, which is started again for it.
    fn step<M: BatchModel>(&mut self, model: &M, cx: &mut Cx<'_>, inbox: &Inbox) -> Result<Step<()>> {
        let measure = self.fit_mlx_cache || ((self.fit_steps || self.step_reserve.is_some()) && self.budget.is_some());
        if !measure {
            return self.step_inner(model, cx, inbox);
        }
        if inbox.reset_peak.swap(false, Ordering::SeqCst) {
            self.stats.mlx_peak = 0;
        }
        // the peak so far, before it is started again for this step
        self.stats.mlx_peak = self.stats.mlx_peak.max(memory::peak()?);
        let before = memory::active()?;
        memory::reset_peak()?;
        self.prompt_tokens = 0;
        let out = self.step_inner(model, cx, inbox);
        if self.step_kind.is_some() && self.ahead.is_none() {
            // what the step's work used is let go of once Metal reports it complete, on a thread
            // of its own: until then it would count as kept. With no step in flight, waiting for
            // that costs nothing the step did not already wait for.
            synchronize()?;
        }
        let (peak, after) = (memory::peak()?, memory::active()?);
        self.stats.mlx_peak = self.stats.mlx_peak.max(peak);
        let need = peak.saturating_sub(before.max(after));
        let Some(kind) = self.step_kind else {
            // no model ran: what such a step takes is the copy of pools made smaller when idle,
            // which the cache is emptied of at once
            *inbox.stats.lock().unwrap_or_else(PoisonError::into_inner) = self.stats.clone();
            *inbox.proposals.lock().unwrap_or_else(PoisonError::into_inner) = self.proposals.clone();
            return out;
        };
        self.stats.step_bytes = self.stats.step_bytes.max(need);
        if self.step_reserve.is_some() {
            let (tokens, context) = self.step_shape;
            match kind {
                StepKind::Prompt | StepKind::Lone => self.prompt_needs.measured(tokens, context, need),
                StepKind::Decode | StepKind::Checked => self.decode_needs.measured(tokens, context, need),
            }
            self.stats.step_reserve_short = self.stats.step_reserve_short.max(need.saturating_sub(self.reserved));
        }
        let by_kind = match kind {
            StepKind::Decode => &mut self.stats.decode_step_bytes,
            StepKind::Checked => &mut self.stats.checked_step_bytes,
            StepKind::Prompt => &mut self.stats.prompt_step_bytes,
            StepKind::Lone => &mut self.stats.lone_step_bytes,
        };
        *by_kind = (*by_kind).max(need);
        match need.checked_div(self.prompt_tokens) {
            Some(per_token) if self.prompt_tokens > self.prompt_tokens_measured => {
                self.prompt_tokens_measured = self.prompt_tokens;
                self.stats.prompt_token_bytes = per_token;
            }
            Some(per_token) if self.prompt_tokens == self.prompt_tokens_measured => {
                self.stats.prompt_token_bytes = self.stats.prompt_token_bytes.max(per_token);
            }
            _ => {}
        }
        *inbox.stats.lock().unwrap_or_else(PoisonError::into_inner) = self.stats.clone();
        *inbox.proposals.lock().unwrap_or_else(PoisonError::into_inner) = self.proposals.clone();
        out
    }

    /// With [`BatcherOptions::fit_mlx_cache`], MLX's cache limit for a step of `kind`, before it
    /// runs: the most a step of that kind or of a smaller one has taken ([`StepKind::sized_by`]).
    /// A decoding step reuses the buffers of the one before it, and needs no room for a prompt
    /// step's: the cache holds no more than decoding takes between steps that read prompts, which
    /// give the cache back at their end. A kind not measured yet gets the most any step has
    /// taken, as one limit for all did; but a step with proposed tokens a decoding step's limit,
    /// as it had when it counted as one.
    fn fit_cache(&mut self, kind: StepKind) -> Result<()> {
        self.step_kind = Some(kind);
        self.fit_buffers(kind)?;
        if !self.fit_mlx_cache {
            return Ok(());
        }
        let stats = &self.stats;
        let measured = |kind: StepKind| match kind {
            StepKind::Decode => stats.decode_step_bytes,
            StepKind::Checked => stats.checked_step_bytes,
            StepKind::Prompt => stats.prompt_step_bytes,
            StepKind::Lone => stats.lone_step_bytes,
        };
        let sized = |kind: StepKind| match measured(kind) {
            0 => stats.step_bytes,
            _ => kind.sized_by().iter().map(|&k| measured(k)).max().unwrap_or(0),
        };
        let bytes = match (kind, measured(kind)) {
            (StepKind::Checked, 0) => sized(StepKind::Decode),
            _ => sized(kind),
        };
        // in steps of 16 MiB, so that it is set a few times only
        let limit = bytes.div_ceil(16 << 20) * (16 << 20);
        if limit > 0 && limit != self.mlx_cache_limit {
            memory::set_cache_limit(limit)?;
            self.mlx_cache_limit = limit;
            self.stats.mlx_cache_limit = limit;
        }
        Ok(())
    }

    /// With [`BatcherOptions::decode_buffer_megabytes`], before a step of `kind`: MLX's command
    /// buffers filled to the option's MiB of inputs for a step that only decodes, to the
    /// program's for one that reads prompts.
    fn fit_buffers(&mut self, kind: StepKind) -> Result<()> {
        let Some((decode, program)) = self.decode_buffer_megabytes else { return Ok(()) };
        let megabytes = match kind {
            StepKind::Decode | StepKind::Checked => decode,
            StepKind::Prompt | StepKind::Lone => program,
        };
        if megabytes != self.buffer_megabytes {
            metal::set_command_buffer_limits(CommandBufferLimits { ops: 0, megabytes })?;
            self.buffer_megabytes = megabytes;
        }
        Ok(())
    }

    /// With [`BatcherOptions::fit_mlx_cache`]: MLX's cache limit `bytes` higher until the next
    /// step sets it, so that buffers let go of meanwhile stay in the cache, up to that many bytes
    /// beyond what the limit keeps, for arrays of the same sizes that the step makes next. A
    /// decoding step keeps about as much in the cache as the limit of its kind: without this, the
    /// snapshot a sequence lets go of at a block's end went back to the system, and the one it
    /// kept there was made of new buffers. The next step's limit does not give back what the
    /// cache holds; its arrays take it.
    fn hold_in_mlx_cache(&mut self, bytes: usize) -> Result<()> {
        // nor over a bound the program set for steps that read prompts
        let bounded =
            self.prompt_mlx_cache.is_some() && matches!(self.step_kind, Some(StepKind::Prompt | StepKind::Lone));
        if !self.fit_mlx_cache || bytes == 0 || self.mlx_cache_limit == 0 || bounded {
            return Ok(());
        }
        self.mlx_cache_limit += bytes;
        memory::set_cache_limit(self.mlx_cache_limit)?;
        Ok(())
    }

    /// With [`BatcherOptions::prompt_mlx_cache`], before a step that reads prompts: MLX's cache
    /// limit set to the option's bytes, where it is not lower already. Gives the limit to put
    /// back after the step, if it changed.
    fn bound_prompt_cache(&mut self) -> Result<Option<usize>> {
        let reads = matches!(self.step_kind, Some(StepKind::Prompt | StepKind::Lone));
        let Some(bound) = self.prompt_mlx_cache.filter(|_| reads) else { return Ok(None) };
        let before = memory::set_cache_limit(bound)?;
        if before <= bound {
            memory::set_cache_limit(before)?;
            return Ok(None);
        }
        Ok(Some(before))
    }

    fn step_inner<M: BatchModel>(&mut self, model: &M, cx: &mut Cx<'_>, inbox: &Inbox) -> Result<Step<()>> {
        let handles = self.intake(inbox);
        self.drop_cancelled();
        self.settle_spills();
        self.step_kind = None;
        self.ask_hook();
        if let Some(mut ahead) = self.ahead.take() {
            self.take_deferred(&mut ahead)?;
            let rows = Some(ahead.ids.len());
            if self.step_reserve.is_some() {
                let longest = self.running.iter().filter(|s| ahead.ids.contains(&s.id)).map(|s| s.cached + 1).max();
                self.count_decode((ahead.ids.len(), longest.unwrap_or(0)), false)?;
            }
            // the next decoding step built on the tokens of the last, before they are read
            self.fit_cache(StepKind::Decode)?;
            if let Some(next) = self.step_ahead(model, cx, &ahead)? {
                self.settle(ahead)?;
                self.timed(true, rows);
                // built while `ahead` ran
                self.built_alone = false;
                self.ahead = Some(next);
                self.stats.steps += 1;
                self.publish(inbox);
                return Ok(Step::More);
            }
            self.settle(ahead)?;
            // a step built while the one before ran, when nothing is built while it runs: the
            // time since the last step ended is what was left of it, not a step's time
            self.timed(true, rows.filter(|_| self.built_alone));
        }
        self.install_loaded()?;
        self.give_back()?;
        if self.kept_back() && self.nothing_to_do() {
            // what is kept beyond the limit goes while nobody waits, as far as the writes on
            // their way left room; woken again as more of them are done
            self.put_back_held();
            self.trim()?;
        }
        self.admit(model);
        self.ask_hook();
        self.set_priority(inbox);
        self.propose(model, cx)?;
        self.ask_expected();
        let pieces = self.plan()?;
        if !(pieces.is_empty() && self.running.is_empty() && self.waiting.is_empty() && self.loading.is_empty()) {
            if let Some(idle) = &mut self.idle {
                idle.busy();
            }
        }
        if pieces.is_empty() {
            self.done = None;
            // a step that runs no model is not measured, even when it read the tokens of one sent
            // ahead
            self.step_kind = None;
            // and nothing is counted for it: what the last step was counted goes back
            self.reserved = 0;
            self.publish(inbox);
            if self.running.is_empty() && self.waiting.is_empty() && self.loading.is_empty() && handles == 0 {
                // the cached blocks leave memory with the batcher: to the disk, if there is one
                self.spill_at_end()?;
                return Ok(Step::Done(()));
            }
            if let Some(loading) = self.loading.first() {
                // the next step looks at new requests too
                return Ok(Step::Wait(bounded(&loading.wait, Duration::from_millis(50))));
            }
            if let Some(wait) = self.memory_wait.take() {
                // waiting for the budget, but not for ever: the next step asks again
                return Ok(Step::Wait(bounded(&wait, Duration::from_millis(500))));
            }
            if !self.running.is_empty() || !self.waiting.is_empty() {
                // sequences that could not get blocks this step: try again after the others
                return Ok(Step::More);
            }
            // idle with pools much larger than what is in them: give the rest back
            let floor = (self.cache.used() as u32).max(self.initial_blocks);
            if self.cache.capacity() > floor + floor / 4 + 16 {
                self.compact(floor)?;
                self.publish(inbox);
            }
            // the idle work, when it is due and nothing was submitted meanwhile: a request
            // submitted while it runs is looked at by the step after it
            let until_idle = self.idle.as_mut().and_then(IdleState::wait);
            if until_idle == Some(Duration::ZERO) && inbox.lock().incoming.is_empty() {
                let start = Instant::now();
                let ran = self.idle.as_mut().map(|idle| idle.run(model, cx, self.block_size));
                if let Some(Err(error)) = ran {
                    if error.is_cancelled() {
                        return Err(error);
                    }
                    self.idle = None;
                }
                self.stats.idle_runs += 1;
                self.stats.idle_micros += start.elapsed().as_micros() as u64;
                self.publish(inbox);
                return Ok(Step::More);
            }
            if self.stats.idle_bytes != self.idle.as_ref().map_or(0, IdleState::bytes) {
                // the window is over and the work's cache let go of
                self.publish(inbox);
            }
            let (wait, waker) = Wait::new();
            let mut state = inbox.lock();
            // looked at under the lock that whoever wakes the batcher takes: a batch written
            // between the top of this step and here is seen now, one written later finds the waker
            if !state.incoming.is_empty() || state.handles == 0 || self.spilling.iter().any(|s| s.watch.over()) {
                return Ok(Step::More);
            }
            state.waker = Some(waker);
            return Ok(Step::Wait(match until_idle {
                Some(until) => bounded(&wait, until),
                None => wait,
            }));
        }
        if self.can_go_ahead(&pieces) {
            if self.step_reserve.is_some() {
                self.count_decode(self.shape(&pieces), true)?;
            }
            self.fit_cache(StepKind::Decode)?;
            match self.decode_ahead(model, cx, &pieces, None) {
                Ok(ahead) => {
                    self.ahead = Some(ahead);
                    self.built_alone = true;
                    self.stats.steps += 1;
                    self.publish(inbox);
                    return Ok(Step::More);
                }
                Err(error) if error.is_cancelled() => return Err(error),
                Err(error) => {
                    self.fail_running(&error);
                    self.publish(inbox);
                    return Ok(Step::More);
                }
            }
        }
        let start = Instant::now();
        self.prompt_tokens = pieces.iter().filter(|p| !self.running[p.sequence].decoding()).map(|p| p.tokens).sum();
        // a piece of a prompt, not the proposed tokens of a decoding sequence
        let prompt = pieces.iter().any(|p| p.tokens > 1 && !self.running[p.sequence].decoding());
        // the rows of a step of decoding sequences only, timed
        let decoding = pieces.iter().all(|p| self.running[p.sequence].decoding());
        let rows = decoding.then(|| pieces.iter().map(|p| p.tokens).sum());
        // proposed tokens after a decoding sequence's token
        let checked = pieces.iter().any(|p| p.tokens > 1 && self.running[p.sequence].decoding());
        match (self.step_reserve, self.prompt_tokens) {
            (None, _) => {}
            (Some(_), 0) => self.count_decode(self.shape(&pieces), true)?,
            (Some(unmeasured), tokens) => self.count_prompt((tokens, self.shape(&pieces).1), unmeasured),
        }
        self.fit_cache(match (self.prompt_tokens, self.lone_step, checked) {
            (0, _, false) => StepKind::Decode,
            (0, _, true) => StepKind::Checked,
            (_, false, _) => StepKind::Prompt,
            (_, true, _) => StepKind::Lone,
        })?;
        let bounded = self.bound_prompt_cache()?;
        self.upkeep = Duration::ZERO;
        // where a lone step's piece starts in its prompt, for a size chosen by the pieces' rates
        let at = pieces.first().map_or(0, |p| self.running[p.sequence].cached);
        let outcome = self.run(model, cx, &pieces);
        if let Some(limit) = bounded {
            memory::set_cache_limit(limit)?;
        }
        match outcome {
            Ok((tokens, kept)) => self.finish_step(&pieces, &tokens, kept)?,
            Err(error) if error.is_cancelled() => return Err(error),
            Err(error) => self.fail_running(&error),
        }
        if self.prompt_tokens > 0 {
            self.stats.prompt_steps += 1;
            self.stats.prompt_tokens += self.prompt_tokens as u64;
            self.stats.prompt_micros += start.elapsed().as_micros() as u64;
        }
        // a step that made proposals and checked none is no plain step
        let rows = rows.filter(|_| !std::mem::take(&mut self.proposed_only));
        self.timed(false, rows);
        if prompt {
            let total = pieces.iter().map(|p| p.tokens).sum();
            // the time the tokens took: not what letting go of kept memory took beside them,
            // which does not grow with the tokens of a step
            let took = start.elapsed().saturating_sub(cx.yielded()).saturating_sub(self.upkeep);
            match (self.lone_step, self.alone.as_mut()) {
                (true, Some(alone)) => alone.took_at(at, total, took),
                _ => self.chunker.took(total, took),
            }
            memory::clear_cache()?;
        }
        self.stats.steps += 1;
        self.publish(inbox);
        Ok(Step::More)
    }

    /// The tokens of a step of `pieces` and the length its longest sequence has after it.
    fn shape(&self, pieces: &[Piece]) -> (usize, usize) {
        let longest = pieces.iter().map(|p| self.running[p.sequence].cached + p.tokens).max();
        (pieces.iter().map(|p| p.tokens).sum(), longest.unwrap_or(0))
    }

    /// With [`BatcherOptions::step_reserve`], counts to the budget what a step that only decodes
    /// is taken to need, of `shape` (its tokens, its longest sequence): nobody is asked for
    /// anything, and the step runs whatever the budget has left. With `make_room`, the batcher
    /// first lets go of its own cached blocks and snapshots as far as that puts the budget over
    /// its limit: not while a step is still being computed, whose blocks must stay where they
    /// are.
    fn count_decode(&mut self, shape: (usize, usize), make_room: bool) -> Result<()> {
        self.step_shape = shape;
        self.count(self.decode_needs.expect(shape.0, shape.1).unwrap_or(0));
        let over = self.account.as_ref().map_or(0, |a| a.excess());
        if make_room && over > 0 && self.kept_bytes() > 0 {
            self.give(over, Level::Cached)?;
        }
        Ok(())
    }

    /// With [`BatcherOptions::step_reserve`], counts to the budget what the step about to read
    /// prompts is taken to need, of `shape` (its prompt tokens, its longest sequence), when
    /// that is more than was granted for the step as it was planned ([`Engine::reserve_step`]).
    fn count_prompt(&mut self, shape: (usize, usize), unmeasured: usize) {
        self.step_shape = shape;
        let need = self.prompt_needs.expect(shape.0, shape.1).unwrap_or(unmeasured);
        self.count(need.max(self.reserved));
    }

    /// Sets what is counted to the budget for the step being run, and tells the budget.
    fn count(&mut self, bytes: usize) {
        if bytes != self.reserved {
            self.reserved = bytes;
            if let Some(account) = &self.account {
                account.set(self.held_bytes());
            }
        }
    }

    /// With [`BatcherOptions::step_reserve`], before a step that may read `tokens` prompt
    /// tokens: has the budget count what such a step is taken to need, in place of what was
    /// counted for the last step, with room left for the blocks the step's prompts take and the
    /// snapshots of state it keeps. Returns
    /// how many prompt tokens the step reads: fewer when only a smaller step fits, no fewer than
    /// `least` ([`BatcherOptions::fit_steps`]; with whole pieces, where the step then reads fewer
    /// of them, the smallest piece), none when the prompts wait for memory or nobody could
    /// make the room; and the index of a running sequence that was taken out to make room
    /// (preempted, or failed), if one was.
    fn reserve_step(&mut self, tokens: usize, least: usize) -> Result<(usize, Option<usize>)> {
        let (Some(unmeasured), true) = (self.step_reserve, self.account.is_some()) else {
            return Ok((tokens, None));
        };
        let readers = self.running.iter().filter(|s| !s.decoding()).count();
        // the longest a prompt can be after the step
        let reading = self.running.iter().filter(|s| !s.decoding());
        let context = reading.map(|s| s.cached + (s.tokens.len() - s.cached).min(tokens)).max().unwrap_or(0);
        let (size, per_block) = (self.block_size as usize, self.cache.bytes_per_block());
        let need = |engine: &Engine, tokens: usize| engine.prompt_needs.expect(tokens, context).unwrap_or(unmeasured);
        // the snapshots of state the step keeps, which are made without asking the budget: one at
        // the end of each prompt's piece, and those inside the pieces
        let per_snapshot = match self.has_state && self.most_snapshots() > 0 {
            true => self.cache.bytes_per_slot(),
            false => 0,
        };
        let every = self.snapshot_every.map(|every| every as usize * size);
        let snapshots = move |tokens: usize| every.map_or(0, |every| tokens / every) + readers;
        // with the blocks the pools grow by for it: a prompt's piece may end a block and start one
        let all = |engine: &Engine, tokens: usize| {
            let available = engine.cache.available() + engine.held_back.len();
            let blocks = (tokens.div_ceil(size) + readers).saturating_sub(available);
            need(engine, tokens) + blocks * per_block + snapshots(tokens) * per_snapshot
        };
        // what the budget has left, with what is counted for the last step given back
        let left = |engine: &Engine| {
            let account = engine.account.as_ref();
            account.map_or(0, |a| (a.left() + engine.reserved).saturating_sub(a.excess()))
        };
        // and what it would have with all the other holders can give back up to a level
        let room = |engine: &Engine, level: Level| {
            let account = engine.account.as_ref();
            account.map_or(0, |a| (a.room_up_to(level) + engine.reserved).saturating_sub(a.held()))
        };
        let mut tokens = tokens;
        // what only the batcher could give back goes first: its cached blocks and snapshots, as
        // far as the step is short of room. Pools made smaller for it lose their free blocks
        // too, which the step then counts again, and they are sized in blocks of 16: one pass
        // can leave the step short still, so it gives until the step fits or nothing is left
        loop {
            let short = all(self, tokens).saturating_sub(left(self));
            if short > 0 {
                // the blocks held back for the disk tier are cached ones here
                self.put_back_held();
            }
            let kept = self.kept_bytes();
            if short == 0 || kept == 0 {
                break;
            }
            self.give(short, Level::Cached)?;
            if self.kept_bytes() >= kept {
                break;
            }
        }
        // and the free blocks of the pools beyond those the step takes: the pools grow by a
        // quarter while the budget has room for it, room that a later step may need
        if all(self, tokens) > left(self) {
            let taken = tokens.div_ceil(size) + readers;
            self.compact((self.cache.used() + taken) as u32)?;
        }
        if all(self, tokens) <= left(self) {
            self.count(need(self, tokens));
            return Ok((tokens, None));
        }
        // then the other holders' cached memory, before the step is made smaller; and for the
        // smallest step, whatever anyone can give back
        let mut level = Level::Disk;
        let with_caches = room(self, level);
        if all(self, tokens) > with_caches {
            if (self.fit_steps || self.whole_pieces()) && tokens > least {
                let (mut fits, mut over) = (least, tokens);
                while fits + 1 < over {
                    let middle = fits + (over - fits) / 2;
                    match all(self, middle) <= with_caches {
                        true => fits = middle,
                        false => over = middle,
                    }
                }
                tokens = fits;
                self.stats.fitted += 1;
                if all(self, tokens) <= left(self) {
                    self.count(need(self, tokens));
                    return Ok((tokens, None));
                }
            }
            if all(self, tokens) > with_caches {
                level = Level::Preempt;
            }
        }
        if all(self, tokens) <= room(self, level) {
            let more = all(self, tokens).saturating_sub(self.reserved);
            match self.account.as_ref().map(|a| a.request(more, level)) {
                None | Some(Grant::Granted) => {
                    // the room was made between the look and the request: the blocks' part of it
                    // is asked for again as they are taken
                    self.reserved += more;
                    self.count(need(self, tokens));
                    return Ok((tokens, None));
                }
                Some(Grant::Wait(wait)) => {
                    self.memory_wait = Some(wait);
                    return Ok((0, None));
                }
                Some(Grant::Refused) => {}
            }
        }
        // nobody could make the room. What is on its way to the disk, or held for a prefix being
        // read from it, comes back
        if self.spilling_bytes() > 0 || !self.loading.is_empty() {
            return Ok((0, None));
        }
        // the least urgent, latest: last in the running order
        let victim = (0..self.running.len()).max_by_key(|&i| (self.running[i].priority.line(), self.running[i].id));
        let Some(victim) = victim else { return Ok((0, None)) };
        if self.running[victim].decoding() {
            self.preempt(victim);
        } else if self.running.iter().any(|s| s.decoding()) {
            // the prompts wait for the decoding sequences before them to end
            return Ok((0, None));
        } else {
            // nothing but prompts, and not even the smallest step of one fits. Read in whole
            // pieces and alone, the next request like it is refused by this before it is read:
            // by the room there was for the step beside the prompt's blocks and its snapshot
            if self.whole_pieces() && self.running.len() == 1 {
                let prompt = &self.running[0];
                let context = prompt.cached + (prompt.tokens.len() - prompt.cached).min(tokens);
                let beside = self.blocks_as_far_as(context) + self.cache.bytes_per_slot();
                let room = self.account.as_ref().map_or(0, |a| a.room()).saturating_sub(beside);
                self.prompt_needs.not_run(tokens, context, room);
            }
            self.fail_for_room(victim);
        }
        Ok((0, Some(victim)))
    }

    /// Takes the requests that came in; returns the number of handles alive.
    fn intake(&mut self, inbox: &Inbox) -> usize {
        let (incoming, handles) = {
            let mut state = inbox.lock();
            (std::mem::take(&mut state.incoming), state.handles)
        };
        for Incoming { id, submitted, work, events, cancel } in incoming {
            let mut sequence = Sequence::new(id, Vec::new(), events, cancel, submitted);
            let media = match work {
                Work::Generate(request) => {
                    let Request {
                        tokens,
                        max_tokens,
                        stop,
                        sampling,
                        priority,
                        cache_salt,
                        media,
                        adapter,
                        speculate,
                        snapshots,
                    } = request;
                    sequence.tokens = tokens;
                    sequence.max_tokens = max_tokens;
                    sequence.stop = stop;
                    sequence.sampling = sampling;
                    sequence.priority = priority;
                    sequence.salt = cache_salt;
                    sequence.adapter = adapter;
                    sequence.speculate = speculate;
                    sequence.snapshots = snapshots;
                    media
                }
                Work::Score(request) => {
                    let ScoreRequest { prompt, continuations, priority, cache_salt, media, adapter, snapshots } =
                        request;
                    // the sequence that reads the prompt goes on with the first continuation of
                    // several tokens; the others of several tokens start from the prompt's end
                    let own = continuations.iter().position(|c| c.len() > 1);
                    let mut targets = vec![continuations.iter().enumerate().map(|(k, c)| (k, 0, c[0])).collect()];
                    let mut branches = Vec::new();
                    sequence.tokens = prompt;
                    let length = sequence.tokens.len();
                    for (k, continuation) in continuations.into_iter().enumerate() {
                        if Some(k) == own {
                            targets.extend((1..continuation.len()).map(|i| vec![(k, i, continuation[i])]));
                            sequence.tokens.extend(&continuation[..continuation.len() - 1]);
                        } else if continuation.len() > 1 {
                            branches.push((k, continuation));
                        }
                    }
                    sequence.score = Some(Score { prompt: length, from: length - 1, targets, branches, fork: None });
                    sequence.priority = priority;
                    sequence.salt = cache_salt;
                    sequence.adapter = adapter;
                    sequence.snapshots = snapshots;
                    media
                }
            };
            let tokens = &sequence.tokens[..sequence.prompt_end()];
            let bad_media = media.iter().any(|m| {
                m.start as usize + m.len as usize > tokens.len()
                    || m.places.as_ref().is_some_and(|places| places.offsets.len() != m.len as usize)
            });
            let mut placements: Vec<Placement> = media
                .iter()
                .filter_map(|m| {
                    let places = m.places.as_ref()?;
                    Some(Placement {
                        start: m.start as i32,
                        offsets: places.offsets.clone(),
                        advance: places.advance as i32,
                    })
                })
                .collect();
            placements.sort_by_key(|run| run.start);
            sequence.placements = placements;
            sequence.media = Arc::new(media);
            if bad_media {
                self.tell_ended(&sequence);
                sequence.send(Event::Failed(Error::new(
                    "media beyond the end of the prompt, or with places for another number of tokens",
                )));
                continue;
            }
            self.waiting.push(sequence);
        }
        handles
    }

    fn drop_cancelled(&mut self) {
        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].cancel.load(Ordering::SeqCst) {
                let sequence = self.running.remove(i);
                let sequence = self.let_go(sequence);
                self.tell_ended(&sequence);
            } else {
                i += 1;
            }
        }
        let mut i = 0;
        while i < self.waiting.len() {
            if self.waiting[i].cancel.load(Ordering::SeqCst) {
                let sequence = self.waiting.remove(i);
                self.tell_ended(&sequence);
            } else {
                i += 1;
            }
        }
        let mut i = 0;
        while i < self.loading.len() {
            if self.loading[i].sequence.cancel.load(Ordering::SeqCst) {
                // the blocks held for it: those of memory are cached again, the new ones free
                let loading = self.loading.remove(i);
                for &block in loading.table.iter().rev() {
                    self.cache.release(block);
                }
                self.tell_ended(&loading.sequence);
            } else {
                i += 1;
            }
        }
    }

    /// Tells the logits hook, if there is one, that a request is gone ([`LogitsHook::ended`]).
    fn tell_ended(&mut self, sequence: &Sequence) {
        // the hook is asked nothing about a request that scores
        if let (Some(hook), None) = (self.hook.as_mut(), &sequence.score) {
            hook.ended(sequence.id);
        }
    }

    /// Frees what a sequence holds.
    fn let_go(&mut self, mut sequence: Sequence) -> Sequence {
        // the last block first: the least recently used of the sequence's cached blocks is then
        // its end, and an eviction shortens a cached prefix instead of cutting its head off
        for block in sequence.table.drain(..).rev() {
            self.cache.release(block);
        }
        if let Some(slot) = sequence.slot.take() {
            self.cache.clear_state(slot);
            self.free_slots.push(slot);
        }
        sequence.names.clear();
        sequence.cuts.clear();
        sequence.cached = 0;
        sequence.proposal.clear();
        sequence.own = 0;
        sequence.held = None;
        sequence.held_state = None;
        sequence.held_chance = None;
        if self.speculation.is_some() && sequence.speculate > 0 {
            self.gone.push(sequence.id);
        }
        sequence
    }

    /// Whether the batcher checks a proposer's tokens at all: there is one, and
    /// [`Engine::spans_possible`]. A request the logits hook wants is asked for none unless the
    /// hook checks proposed tokens ([`Sequence::proposes`]); a model that proposes is given the
    /// tokens of every step all the same, so that what its head keeps of a sequence has no gap.
    fn speculating(&self) -> bool {
        self.speculation.is_some() && self.spans_possible()
    }

    /// Whether a step can read tokens after a sequence's last and keep only some: not for a
    /// model with per-sequence state that neither settles it nor keeps it inside a span (the
    /// state after the last accepted token would be lost).
    fn spans_possible(&self) -> bool {
        !self.has_state || self.keeps_inside || self.settles
    }

    /// Whether the logits hook is at work: there is one, and it wants a running request; and
    /// for each running request whether the hook wants it and checks its proposed tokens. Asked
    /// when the running set of a step is known, and kept for the step ([`Engine::hooked`]).
    fn ask_hook(&mut self) {
        self.hooked = false;
        let Some(hook) = self.hook.as_ref() else { return };
        for s in &mut self.running {
            s.hooked = s.score.is_none() && hook.wants(s.id);
            s.checks = s.hooked && hook.checks_proposed(s.id);
            self.hooked |= s.hooked;
        }
    }

    /// After [`Engine::propose`], for the requests the hook wants and whose proposed tokens it
    /// checks: of the proposer's tokens those the hook admits, and after them the tokens the
    /// hook expects, [`EXPECTED_TOKENS`] together at most (and no more than the request's
    /// `max_tokens` leave), and of the hook's over all requests [`EXPECTED_STEP_TOKENS`] (while a
    /// prompt is being read, no more than half of the step's tokens that prompts would get).
    fn ask_expected(&mut self) {
        if !self.hooked || !self.spans_possible() {
            return;
        }
        let mut left = EXPECTED_STEP_TOKENS;
        if self.running.iter().any(|s| !s.decoding()) {
            let decoding = self.running.iter().filter(|s| s.decoding()).count();
            let proposed: usize = self.running.iter().map(|s| s.proposal.len()).sum();
            left = left.min((self.chunker.size().saturating_sub(decoding) / 2).saturating_sub(proposed));
        }
        let Some(hook) = self.hook.as_mut() else { return };
        for s in &mut self.running {
            if !s.hooked {
                continue;
            }
            if !s.checks || !s.decoding() || s.slot.is_none() {
                s.proposal.clear();
                s.own = 0;
                continue;
            }
            // asked with nothing proposed too: the hook is told the request's tokens at every step
            let admitted = hook.admits(s.id, &s.tokens, &s.proposal).min(s.proposal.len());
            s.proposal.truncate(admitted);
            s.own = admitted;
            // the last token a request may get is read by no step
            let room = (s.max_tokens as usize).saturating_sub(s.generated + 1).min(EXPECTED_TOKENS);
            let most = room.saturating_sub(s.proposal.len()).min(left);
            if most == 0 {
                continue;
            }
            let mut expected = match s.proposal.is_empty() {
                true => hook.expects(s.id, &s.tokens, most),
                false => hook.expects(s.id, &[&s.tokens[..], &s.proposal[..]].concat(), most),
            };
            expected.truncate(most);
            left -= expected.len();
            s.proposal.extend(expected);
        }
    }

    /// Asks the proposer for the next tokens of the decoding sequences whose requests allow it,
    /// and keeps what it gives in [`Sequence::proposal`] for the step being planned: per
    /// sequence no more than its request, [`Speculation::max_tokens`] and its `max_tokens` leave
    /// (and the end of its block, for a model that settles its state), and over all no more than
    /// [`Speculation::step_tokens`] (while a prompt is being read, no more than half of the step's
    /// tokens that prompts would get), the most urgent first and those of one priority in turn.
    fn propose<M: BatchModel>(&mut self, model: &M, cx: &mut Cx<'_>) -> Result<()> {
        let speculating = self.speculating();
        let steps = self.stats.steps as usize;
        let size = self.chunker.size();
        if let Some(speculation) = self.speculation.as_mut() {
            if !self.gone.is_empty() {
                speculation.proposer.ended(cx, &self.gone);
                self.gone.clear();
            }
        }
        if !speculating {
            return Ok(());
        }
        // the order of `plan`: most urgent first, then as they came
        self.running.sort_by_key(|s| (s.priority.line(), s.id));
        let mut asking = self.asking();
        let adaptive = self.speculation.as_ref().is_some_and(|s| s.adaptive);
        if adaptive {
            // proposals only where they pay, and not while a prompt is being read
            let chosen = self.choose(&asking);
            for (k, (i, most)) in asking.iter_mut().enumerate() {
                *most = chosen.as_ref().map_or(0, |chosen| chosen[k]);
                if *most == 0 && chosen.is_some() {
                    self.running[*i].record.passed();
                }
            }
            asking.retain(|&(_, most)| most > 0);
        }
        let from_model = self.model_proposes;
        let drafts = self.model_drafts;
        let model_tokens = self.model_tokens;
        let Engine { speculation, running, clock, .. } = self;
        let Some(speculation) = speculation.as_mut() else { return Ok(()) };
        if asking.is_empty() {
            return Ok(());
        }
        let prefer = speculation.proposer.prefers_own();
        // while a prompt is being read, proposed tokens take no more than half of what the step
        // has for prompts: a request's proposals slow the reading of another's prompt, and
        // never stop it
        let mut left = speculation.step_tokens;
        if running.iter().any(|s| !s.decoding()) {
            let decoding = running.iter().filter(|s| s.decoding()).count();
            left = left.min(size.saturating_sub(decoding) / 2);
        }
        if left == 0 {
            return Ok(());
        }
        for (_, most) in &mut asking {
            *most = (*most).min(left);
        }
        // those of one priority in turn: each run of them starts one further at every step
        let mut start = 0;
        while start < asking.len() {
            let line = running[asking[start].0].priority.line();
            let run = asking[start..].iter().take_while(|&&(i, _)| running[i].priority.line() == line).count();
            asking[start..start + run].rotate_left(steps % run);
            start += run;
        }
        let start = clock.now();
        let proposals = {
            let asks: Vec<Ask<'_>> = asking
                .iter()
                .map(|&(i, most)| {
                    let s = &running[i];
                    Ask { request: s.id, tokens: &s.tokens, prompt: s.tokens.len() - s.generated, most }
                })
                .collect();
            let mut proposals = speculation.proposer.propose(cx, &asks);
            if let (true, Ok(proposals)) = (drafts, proposals.as_mut()) {
                // the model's draft where the proposer gave fewer tokens than it prefers
                let short: Vec<usize> = (0..asks.len()).filter(|&k| proposals[k].len() < prefer).collect();
                let (wanted, rows): (Vec<Ask<'_>>, Vec<DraftRow>) = short
                    .iter()
                    .filter_map(|&k| {
                        let s = &running[asking[k].0];
                        let proposed = s.held.filter(|_| from_model);
                        s.slot.map(|slot| (asks[k].clone(), DraftRow { slot, proposed }))
                    })
                    .unzip();
                // as the check picks: the draw of the token's index, the penalties by the
                // sequence's own tokens
                let places: Vec<usize> = short.iter().map(|&k| asking[k].0).collect();
                let mut pick = |ask: usize, after: usize, scores: &Array| -> Result<Array> {
                    let s = places.get(ask).map(|&i| &running[i]).ok_or_else(|| Error::new("no such ask"))?;
                    one(scores, &Row { sampling: &s.sampling, index: (s.tokens.len() + after) as u64, seen: &s.tokens })
                };
                match model.draft(cx, &wanted, &rows, &mut pick) {
                    Ok(drafted) if drafted.len() == wanted.len() && wanted.len() == short.len() => {
                        for (&k, mut draft) in short.iter().zip(drafted) {
                            draft.truncate(asks[k].most.min(model_tokens));
                            if draft.len() > proposals[k].len() {
                                proposals[k] = draft;
                            }
                        }
                    }
                    Err(error) if error.is_cancelled() => return Err(error),
                    // a step with what the proposer gave
                    _ => {}
                }
            }
            proposals
        };
        // the tokens after the model's own, where its head goes on from it: for the sequences
        // that read the model's proposal and may read more than one token
        let mut further: Vec<Further> = vec![Further::default(); asking.len()];
        let few = self.running.len() + self.waiting.len() <= self.model_further_among;
        if let (true, true, Ok(proposals)) = (from_model, self.model_chains && few, proposals.as_ref()) {
            // only from a token the head gave the chance asked for, where one is asked for
            let from = self.model_further_from;
            let likely = |s: &Sequence| from <= 0.0 || s.held_chance.is_some_and(|chance| chance >= from);
            let wanted: Vec<(usize, usize, usize)> = (0..asking.len())
                .filter(|&k| {
                    let (i, most) = asking[k];
                    let s = &self.running[i];
                    most.min(self.model_tokens) > 1 && proposals[k].len() < prefer && s.goes_further() && likely(s)
                })
                .map(|k| (k, asking[k].0, asking[k].1.min(self.model_tokens) - 1))
                .collect();
            if !wanted.is_empty() {
                let asked: Vec<(usize, usize)> = wanted.iter().map(|&(_, i, more)| (i, more)).collect();
                match self.propose_further(model, cx, &asked) {
                    Ok(made) => {
                        for (&(k, _, _), made) in wanted.iter().zip(made) {
                            further[k] = made;
                        }
                    }
                    Err(error) if error.is_cancelled() => return Err(error),
                    // the model's one token
                    Err(_) => {}
                }
            }
        }
        let ms = self.clock.now().saturating_sub(start).as_secs_f64() * 1e3;
        self.proposing += ms;
        self.proposals.proposing_micros += (ms * 1e3) as u64;
        let proposals = match proposals {
            Ok(proposals) => {
                let longest = proposals.iter().map(Vec::len).max().unwrap_or(0);
                // the head's own time, where it went on: per token after its first
                let went = further.iter().filter(|f| !f.tokens.is_empty()).map(|f| 1 + f.tokens.len());
                let longest = longest.max(went.max().unwrap_or(0));
                self.costs.proposed(ms, longest, asking.len());
                proposals
            }
            Err(error) if error.is_cancelled() => return Err(error),
            // a step without proposed tokens
            Err(_) => return Ok(()),
        };
        let floor = self.model_floor;
        let model_tokens = self.model_tokens;
        let Engine { speculation, running, .. } = self;
        let Some(speculation) = speculation.as_mut() else { return Ok(()) };
        for ((&(i, most), mut proposal), further) in asking.iter().zip(proposals).zip(further) {
            // the model's own proposal, made in the step before, unless the proposer has more
            if let (true, Some(token)) = (from_model, running[i].held) {
                if proposal.len() < prefer {
                    proposal = vec![token];
                    proposal.extend(further.tokens);
                    proposal.truncate(model_tokens);
                    if floor > 0.0 {
                        // as many as the head gives that chance of holding together
                        let chances = running[i].held_chance.into_iter().chain(further.chances);
                        let mut all = 1.0;
                        let likely = chances.take_while(|&chance| {
                            all *= chance;
                            all >= floor
                        });
                        proposal.truncate(likely.count());
                    }
                }
            }
            proposal.truncate(most.min(left));
            left -= proposal.len();
            running[i].own = proposal.len();
            // nothing, from a proposer still reading the request's tokens, is not held against
            // its proposals
            if adaptive && !(proposal.is_empty() && speculation.proposer.reading(cx, running[i].id)) {
                running[i].record.asked(proposal.len());
            }
            running[i].proposal = proposal;
        }
        Ok(())
    }

    /// Has the model's head go on from the token it proposed for each of `asked` (a running
    /// sequence, and how many more tokens it may read): the token after, from that the one
    /// after it, and so on, each picked with the request's sampling at the index it would have.
    /// All of it is one evaluation, of the head alone; with a floor
    /// ([`Proposer::model_floor`](super::Proposer::model_floor)) one evaluation per token, so
    /// that a sequence whose tokens together fall below the floor stops there and the head is
    /// not run for it again. A sequence gets as many as it has blocks for, without anyone being
    /// preempted: the head's entries of those positions are written, and written again by the
    /// step that reads them.
    fn propose_further<M: BatchModel>(
        &mut self,
        model: &M,
        cx: &mut Cx<'_>,
        asked: &[(usize, usize)],
    ) -> Result<Vec<Further>> {
        let size = self.block_size as usize;
        let mut more = Vec::with_capacity(asked.len());
        for &(i, count) in asked {
            self.reserve_proposed(i, count.saturating_sub(1))?;
            let s = &self.running[i];
            more.push(count.min((s.table.len() * size).saturating_sub(s.cached)));
        }
        let floor = self.model_floor;
        // the chance of each sequence's tokens so far: of the model's own token at first
        let mut likely: Vec<f32> = asked.iter().map(|&(i, _)| self.running[i].held_chance.unwrap_or(1.0)).collect();
        let mut out = vec![Further::default(); asked.len()];
        let mut members: Vec<usize> =
            (0..asked.len()).filter(|&k| more[k] > 0 && (floor <= 0.0 || likely[k] >= floor)).collect();
        if members.is_empty() {
            return Ok(out);
        }
        let mut rows = Vec::with_capacity(members.len());
        let mut first = Vec::with_capacity(members.len());
        for &k in &members {
            let s = &self.running[asked[k].0];
            let (Some(token), Some((state, row))) = (s.held, s.held_state.as_ref()) else {
                return Err(Error::new("a sequence without a proposal to go on from"));
            };
            rows.push(state.range(0, *row..*row + 1)?);
            first.push(token as i32);
        }
        let mut state = match rows.len() {
            1 => rows.remove(0),
            _ => concatenate(&rows.iter().collect::<Vec<_>>(), 0)?,
        };
        let mut tokens = Array::from_i32(&first, &[first.len() as i32])?;
        // per call, without a floor: the sequences it was for and their tokens
        let mut made: Vec<(Vec<usize>, Array)> = Vec::new();
        let deepest = more.iter().copied().max().unwrap_or(0);
        for depth in 0..deepest {
            // those that read no more leave
            let staying: Vec<i32> =
                (0..members.len()).filter(|&j| more[members[j]] > depth).map(|j| j as i32).collect();
            if staying.is_empty() {
                break;
            }
            if staying.len() < members.len() {
                let at = Array::from_i32(&staying, &[staying.len() as i32])?;
                (state, tokens) = (state.take(&at, 0)?, tokens.take(&at, 0)?);
                members = staying.iter().map(|&j| members[j as usize]).collect();
            }
            let mut batch = Batch::new(self.block_size);
            for &k in &members {
                let s = &self.running[asked[k].0];
                batch.push(BatchSequence {
                    // its token is in the array below
                    tokens: &[0],
                    position: (s.cached + depth) as i32,
                    table: &s.table,
                    slot: s.slot.ok_or_else(|| Error::new("a running sequence without a slot"))?,
                    fresh: false,
                    sample: true,
                    bidirectional: &[],
                })?;
                batch.set_adapter(batch.spans().len() - 1, s.adapter.as_ref().map(AdapterRef::id))?;
                if !s.placements.is_empty() {
                    batch.set_placements(batch.spans().len() - 1, &s.placements)?;
                }
            }
            batch.set_token_array(tokens.clone());
            let gave = {
                let mut view = self.cache.view(&batch)?;
                model.propose_further(cx, &batch, &mut view, &state, depth)?
            };
            let Some((scores, next)) = gave else { break };
            let count = members.len() as i32;
            if scores.shape().first() != Some(&count) || next.shape().first() != Some(&count) {
                return Err(Error::new(format!(
                    "the model gave scores of shape {:?} and a state of shape {:?} for {count} proposals",
                    scores.shape(),
                    next.shape()
                )));
            }
            // the token after `depth + 1` proposed ones: that many indices further
            let rows: Vec<Row<'_>> = members
                .iter()
                .map(|&k| {
                    let s = &self.running[asked[k].0];
                    Row { sampling: &s.sampling, index: (s.tokens.len() + depth + 1) as u64, seen: &s.tokens }
                })
                .collect();
            let picked = sample(&scores, &rows)?;
            if floor > 0.0 {
                // read now: a sequence whose tokens together fall below the floor stops here
                let chances = chance_of(&scores, &picked)?;
                let mut arrays = self.cache.arrays();
                arrays.extend([&picked, &chances, &next]);
                eval_all(&arrays)?;
                let (read, chances) = (picked.to_vec::<u32>()?, chances.to_vec::<f32>()?);
                for (j, &k) in members.iter().enumerate() {
                    let (Some(&token), Some(&chance)) = (read.get(j), chances.get(j)) else { continue };
                    likely[k] *= chance;
                    match likely[k] >= floor {
                        true => {
                            out[k].tokens.push(token);
                            out[k].chances.push(chance);
                        }
                        false => more[k] = 0,
                    }
                }
            } else {
                made.push((members.clone(), picked.clone()));
            }
            (state, tokens) = (next, picked.astype(Dtype::Int32)?);
        }
        if !made.is_empty() {
            let mut arrays = self.cache.arrays();
            arrays.extend(made.iter().map(|(_, picked)| picked));
            eval_all(&arrays)?;
            for (members, picked) in &made {
                for (&k, token) in members.iter().zip(picked.to_vec::<u32>()?) {
                    out[k].tokens.push(token);
                }
            }
        }
        Ok(out)
    }

    /// With a model that proposes: per running sequence, whether its next step is expected to
    /// read a proposal, so that the model makes one in this step. Every sequence whose request
    /// speculates, or with [`Speculation::adaptive`] those whose proposals pay as things stand:
    /// what [`Engine::choose`] would ask for were every sequence decoding.
    fn wanting(&mut self) -> Vec<bool> {
        let mut wanting: Vec<bool> =
            self.running.iter().map(|s| s.speculate > 0 && s.slot.is_some() && s.proposes()).collect();
        let Some(speculation) = &self.speculation else { return vec![false; wanting.len()] };
        if !speculation.adaptive {
            return wanting;
        }
        let most = speculation.max_tokens.min(speculation.step_tokens);
        let asking: Vec<usize> = (0..wanting.len()).filter(|&i| wanting[i]).collect();
        self.costs.now = self.stats.steps;
        let candidates: Vec<Candidate<'_>> = asking
            .iter()
            .map(|&i| Candidate {
                most: (self.running[i].speculate as usize).min(most),
                record: &self.running[i].record,
            })
            .collect();
        match choose(self.running.len(), &candidates, &self.costs) {
            Some(chosen) => {
                for (&i, &count) in asking.iter().zip(&chosen) {
                    wanting[i] = count > 0;
                }
            }
            // no plain step measured yet: none is asked for
            None => wanting.iter_mut().for_each(|w| *w = false),
        }
        wanting
    }

    /// The decoding sequences that may be asked for proposed tokens in the next step, by index in
    /// `running`, each with the most it may be asked for: its request, [`Speculation::max_tokens`],
    /// [`Speculation::step_tokens`], what its `max_tokens` leave (the last token a request may
    /// get is read by no step), and the end of its block for a model that settles its state.
    fn asking(&self) -> Vec<(usize, usize)> {
        let Some(speculation) = &self.speculation else { return Vec::new() };
        // a span whose state the model settles ends at the end of a block at the latest (`plan`)
        let block = (self.has_state && self.settles && self.most_snapshots() > 0).then_some(self.block_size as usize);
        let mut asking = Vec::new();
        for (i, s) in self.running.iter().enumerate() {
            let left = (s.max_tokens as usize).saturating_sub(s.generated + 1);
            let mut most = (s.speculate as usize).min(speculation.max_tokens).min(speculation.step_tokens).min(left);
            if let Some(block) = block {
                most = most.min((s.cached / block + 1) * block - (s.cached + 1));
            }
            if s.decoding() && s.slot.is_some() && most > 0 && s.proposes() {
                asking.push((i, most));
            }
        }
        asking
    }

    /// With [`Speculation::adaptive`]: how many tokens to ask each of `asking` for ([`choose`]);
    /// none (and nothing said of the sequences' proposals) while a prompt is being read or
    /// before a plain step has been measured.
    fn choose(&mut self, asking: &[(usize, usize)]) -> Option<Vec<usize>> {
        if self.running.iter().any(|s| !s.decoding()) {
            return None;
        }
        self.costs.now = self.stats.steps;
        let candidates: Vec<Candidate<'_>> =
            asking.iter().map(|&(i, most)| Candidate { most, record: &self.running[i].record }).collect();
        choose(self.running.len(), &candidates, &self.costs)
    }

    /// Counts the time since the last step ended, less the proposer's, for the step that ends
    /// now, of `rows` rows (sequences, for a step sent ahead): sent ahead while another step ran,
    /// sent ahead but built while none did, or waited for.
    fn timed(&mut self, ahead: bool, rows: Option<usize>) {
        let now = self.clock.now();
        if let (Some(then), Some(rows)) = (self.done, rows) {
            let ms = (now.saturating_sub(then).as_secs_f64() * 1e3 - self.proposing).max(0.0);
            let curve = match (ahead, self.built_alone) {
                (true, false) => &mut self.costs.ahead,
                (true, true) => &mut self.costs.after,
                (false, _) => &mut self.costs.waited,
            };
            curve.add(rows, ms, self.stats.steps);
        }
        self.done = Some(now);
        self.proposing = 0.0;
    }

    /// Moves waiting requests into the running set, most urgent first, as far as there are slots.
    ///
    /// A request whose prefix is being read from the disk tier keeps its place among the running
    /// ones meanwhile, and takes it as soon as the read is in, before any other waiting request.
    /// What is read back is cached memory like any other, and the snapshot with it the most
    /// recent of the snapshots: left waiting for a sequence to end, the request would find its
    /// blocks taken by the running prompts, or its snapshot gone for
    /// [`BatcherOptions::snapshot_limit`], and read its whole prompt after the files were read
    /// for it. So no more prefixes are read at once than there are places, either.
    fn admit<M: BatchModel>(&mut self, model: &M) {
        // those back from the disk first; stable: requests of one priority in the order they came
        self.waiting.sort_by_key(|s| (!s.loaded, s.priority.line()));
        let mut copies: Vec<(u32, Vec<Array>)> = Vec::new();
        // the names of the running prompts' blocks, made when a waiting request is first held
        // against them
        let mut reading: Option<Vec<Reading>> = None;
        // the waiting requests passed over: those that wait for a running request's reading
        let mut passed = 0;
        self.waiting.iter_mut().for_each(|s| s.following = false);
        while self.running.len() + self.loading.len() < self.max_sequences && passed < self.waiting.len() {
            if self.follows(passed, &mut reading) {
                self.waiting[passed].following = true;
                if !std::mem::replace(&mut self.waiting[passed].followed, true) {
                    self.stats.followed += 1;
                }
                passed += 1;
                continue;
            }
            let Some(slot) = self.free_slots.pop() else { break };
            let mut sequence = self.waiting.remove(passed);
            // what it reads is not among the running prompts yet
            reading = None;
            if let Some(names) = self.disk_prefix(&mut sequence) {
                self.free_slots.push(slot);
                if let Some(sequence) = self.start_loading(sequence, names) {
                    // nothing to read after all: admitted at the next turn of this loop, without
                    // the disk
                    self.waiting.insert(passed, sequence);
                }
                continue;
            }
            sequence.slot = Some(slot);
            sequence.fresh = true;
            sequence.loaded = false;
            // a sequence that starts from the end of a scoring request's prompt takes what the
            // sequence that read it left; and reads the prompt as any request does when that is
            // gone
            let forked = self.start_from_fork(&mut sequence, &mut copies);
            if !forked {
                self.find_prefix(&mut sequence);
            }
            if !sequence.admitted {
                sequence.admitted = true;
                if sequence.score.as_ref().is_none_or(|score| score.fork.is_none()) {
                    // once a request: the sequence that reads its prompt
                    self.stats.cached_tokens += sequence.cached as u64;
                    sequence.send(Event::Admitted { cached: sequence.cached });
                }
                model.admitted(&sequence.tokens, sequence.cached);
            }
            self.running.push(sequence);
        }
        // the copies of the prompts' last blocks, in one write per pool
        if !copies.is_empty() {
            let (blocks, arrays): (Vec<u32>, Vec<Vec<Array>>) = copies.into_iter().unzip();
            if let Err(error) = self.cache.write_blocks(&blocks, &arrays) {
                // nothing was written: the sequences that would have read the copies end
                let mut i = 0;
                while i < self.running.len() {
                    if self.running[i].table.iter().any(|block| blocks.contains(block)) {
                        let sequence = self.running.remove(i);
                        let sequence = self.let_go(sequence);
                        sequence.send(Event::Failed(error.clone()));
                    } else {
                        i += 1;
                    }
                }
            }
        }
    }

    /// Whether waiting request `index` waits for a request that is reading a prompt which
    /// starts as its own ([`BatcherOptions::follow`]): a running request on its way to a place
    /// where this one can resume, at least [`FOLLOW_AT_LEAST`] blocks after where memory and the
    /// disk tier let it resume now; or a request whose prefix is being read from the disk tier,
    /// with blocks of this one's prompt that memory lacks. `reading` is what the running requests are
    /// reading, made here when it is first needed.
    fn follows(&self, index: usize, reading: &mut Option<Vec<Reading>>) -> bool {
        let sequence = &self.waiting[index];
        if !self.follow || sequence.loaded || sequence.score.is_some() {
            return false;
        }
        let size = self.block_size as usize;
        let long = sequence.tokens.len() > FOLLOW_AT_LEAST * size
            && self.running.iter().any(|r| r.cached + 1 < r.prompt_end());
        if !long && self.loading.is_empty() {
            return false;
        }
        let cuts = self.planned_cuts(sequence);
        let names = self.chain(sequence, &cuts);
        // blocks of its prompt that memory lacks are being read from the disk tier for another
        // request: they are in memory when that read is in, and are not read a second time
        let held = names.iter().take_while(|name| self.cache.contains(name)).count();
        let shared = |other: &Loading| names.iter().zip(&other.names).take_while(|(a, b)| a == b).count();
        if self.loading.iter().any(|other| shared(other) > held) {
            return true;
        }
        if !long {
            return false;
        }
        let reading = reading.get_or_insert_with(|| {
            let prompts = self.running.iter().filter(|r| r.cached + 1 < r.prompt_end());
            prompts
                .map(|r| {
                    let cuts = self.planned_cuts(r);
                    let names = self.chain(r, &cuts);
                    // where it keeps a snapshot of its state from here on, in blocks
                    let points = match self.has_state && self.most_snapshots() > 0 {
                        true => self.points_after(r, r.cached).into_iter().filter(|at| at % size == 0).collect(),
                        false => Vec::new(),
                    };
                    Reading { at: r.cached, line: r.priority.line(), names, cuts, points }
                })
                .collect()
        });
        let have = match &self.disk {
            Some(disk) if !sequence.tried_disk => self.restorable_prefix(&cuts, &names, disk),
            _ => self.held_prefix(&cuts, &names),
        };
        // once it waits, it waits for all there is to gain: what it has grows as the other reads
        let least = have + if sequence.followed { 1 } else { FOLLOW_AT_LEAST };
        let line = sequence.priority.line();
        reading.iter().any(|other| {
            let common = names.iter().zip(&other.names).take_while(|(a, b)| a == b).count();
            // not for a less urgent request, whose reading may be the last to have its turn
            if common < least || other.line > line {
                return false;
            }
            match self.has_state {
                // a snapshot it will keep, among the blocks in common, where this one may resume
                true => other.points.iter().any(|&at| {
                    let blocks = at / size;
                    at > other.at
                        && blocks >= least
                        && blocks <= common
                        && self.resumes_after(&cuts, blocks)
                        && self.resumes_after(&other.cuts, blocks)
                }),
                // the blocks in common it has not read yet
                false => other.at < common * size,
            }
        })
    }

    /// For a sequence of a scoring request that starts at the end of the request's prompt
    /// ([`Fork`]): takes the prompt's full blocks by their names, a block of its own for a copy
    /// of the prompt's last one (added to `copies`, written by the caller), and the state at
    /// the end of the prompt. False, with nothing taken, for any other sequence and when a
    /// block is gone or there is none for the copy.
    fn start_from_fork(&mut self, sequence: &mut Sequence, copies: &mut Vec<(u32, Vec<Array>)>) -> bool {
        let Some(fork) = sequence.score.as_ref().and_then(|score| score.fork.clone()) else { return false };
        let Some(slot) = sequence.slot else { return false };
        for name in &fork.names {
            match self.cache.lookup(name) {
                Some(block) => sequence.table.push(block),
                None => {
                    self.let_go_blocks(sequence);
                    return false;
                }
            }
        }
        if let Some(partial) = &fork.partial {
            match self.block_for_restore(1) {
                Some(block) => {
                    sequence.table.push(block);
                    copies.push((block, partial.clone()));
                }
                None => {
                    self.let_go_blocks(sequence);
                    return false;
                }
            }
        }
        if self.has_state && self.cache.write_state(slot, &fork.state).is_err() {
            if fork.partial.is_some() {
                copies.pop();
            }
            self.let_go_blocks(sequence);
            return false;
        }
        sequence.fresh = false;
        sequence.cached = fork.at;
        sequence.names = fork.names.clone();
        true
    }

    /// Takes the blocks of the longest named prefix of the sequence's tokens that the cache has,
    /// up to the last token (which must be read to give logits), and for models with state up to
    /// the last snapshot in it.
    fn find_prefix(&mut self, sequence: &mut Sequence) {
        let size = self.block_size as usize;
        let cuts = self.planned_cuts(sequence);
        let mut names = self.chain(sequence, &cuts);
        let found = names.iter().take_while(|name| self.cache.contains(name)).count();
        names.truncate(found);
        if self.has_state {
            // the longest chain that ends at a snapshot
            let usable = self.held_prefix(&cuts, &names);
            names.truncate(usable);
        }
        if names.is_empty() {
            return;
        }
        for name in &names {
            match self.cache.lookup(name) {
                Some(block) => sequence.table.push(block),
                None => break,
            }
        }
        names.truncate(sequence.table.len());
        if self.has_state {
            match names.last().and_then(|name| self.snapshots.get(name).map(|snapshot| (*name, snapshot))) {
                Some((name, snapshot)) => {
                    let (Some(slot), snapshot) = (sequence.slot, snapshot.clone()) else { return };
                    self.ticks += 1;
                    self.snapshot_used.insert(name, self.ticks);
                    // a request resumed here: kept from now on as those at the ends of prompts are
                    self.on_the_way.remove(&name);
                    if self.has_later_snapshot(&name) {
                        self.branched.insert(name);
                    }
                    if self.cache.write_state(slot, &snapshot).is_err() {
                        self.let_go_blocks(sequence);
                        return;
                    }
                    sequence.fresh = false;
                }
                None => {
                    self.let_go_blocks(sequence);
                    return;
                }
            }
        }
        sequence.cached = names.len() * size;
        sequence.names = names;
        // the pieces of what it found: those it would have read it in
        sequence.cuts = cuts;
        sequence.cuts.retain(|&end| end <= sequence.cached);
    }

    /// The names of the full blocks a prefix hit may take: up to the last token, and not ending
    /// inside a media span (it would split the span). `cuts` is where the pieces end that the
    /// sequence's prompt is read in from its start ([`Engine::planned_cuts`]).
    fn chain(&self, sequence: &Sequence, cuts: &[usize]) -> Vec<BlockName> {
        let size = self.block_size as usize;
        let most = (sequence.prompt_end() - 1) / size;
        let mut names = Vec::new();
        let mut parent = None;
        for i in 0..most {
            if sequence.media_end((i + 1) * size).is_some() {
                break;
            }
            let Some(name) = self.name_after(sequence, parent, i, cuts) else { break };
            names.push(name);
            parent = Some(name);
        }
        names
    }

    /// Whether the name of a block tells the pieces its positions were read in beside their
    /// tokens ([`BatcherOptions::exact_resume`], for a model with state): what a model computes
    /// for a position depends, in its last bits, on the positions read in one pass with it, so
    /// only blocks read in the same pieces hold the same.
    fn pieced(&self) -> bool {
        self.exact_resume && self.has_state
    }

    /// The name of block `block` of the sequence after the block named `parent`, its positions
    /// read in the pieces that end at `cuts`. `None` when the sequence has not all the block's
    /// tokens, or the pieces do not reach the block's end yet.
    fn name_after(
        &self,
        sequence: &Sequence,
        parent: Option<BlockName>,
        block: usize,
        cuts: &[usize],
    ) -> Option<BlockName> {
        let size = self.block_size as usize;
        let range = block * size..(block + 1) * size;
        let tokens = sequence.tokens.get(range.clone())?;
        let media = sequence.media_in(range.clone());
        let adapter = sequence.adapter.as_ref().map(AdapterRef::key);
        let keys = NameKeys { fingerprint: self.fingerprint, salt: sequence.salt, media: &media, adapter };
        let name = BlockName::new(parent, tokens, &keys);
        if !self.pieced() {
            return Some(name);
        }
        // the pieces that the block's positions lie in, each by its start and its end
        let first = cuts.partition_point(|&end| end <= range.start);
        let last = cuts.partition_point(|&end| end < range.end);
        if last >= cuts.len() {
            return None;
        }
        let mut bytes = Vec::with_capacity(16 + 16 * (last + 1 - first));
        bytes.extend_from_slice(&name.0);
        for piece in first..=last {
            let start = if piece == 0 { 0 } else { cuts[piece - 1] };
            bytes.extend_from_slice(&(start as u64).to_le_bytes());
            bytes.extend_from_slice(&(cuts[piece] as u64).to_le_bytes());
        }
        Some(BlockName(siphash128(PIECES_KEY, &bytes)))
    }

    /// Where the pieces end that the sequence's prompt is read in from its start with
    /// [`BatcherOptions::exact_resume`], in steps of the size the batcher reads prompts in now:
    /// what [`Engine::plan`] gives a sequence that finds nothing in the cache. The last of them
    /// is the prompt's end or beyond it.
    fn planned_cuts(&self, sequence: &Sequence) -> Vec<usize> {
        let mut cuts = Vec::new();
        if !self.pieced() {
            return cuts;
        }
        let (size, end) = (self.chunker.size(), sequence.prompt_end());
        let mut at = 0;
        while at < end {
            at += self.piece_from(sequence, at, size).0.max(1);
            cuts.push(at);
        }
        cuts
    }

    /// How many of `names`, the names of a prompt's blocks from its first, a request resumes
    /// after with what memory holds: all that are there, or for a model with state as far as the
    /// last of them that has a snapshot.
    fn held_prefix(&self, cuts: &[usize], names: &[BlockName]) -> usize {
        let found = names.iter().take_while(|name| self.cache.contains(name)).count();
        match self.has_state {
            true => (0..found)
                .rev()
                .find(|&i| self.snapshots.contains_key(&names[i]) && self.resumes_after(cuts, i + 1))
                .map_or(0, |i| i + 1),
            false => found,
        }
    }

    /// Whether a sequence may resume after `blocks` blocks of its prompt, given a snapshot
    /// there: anywhere, or with [`BatcherOptions::exact_resume`] only where one of the pieces
    /// ends that it reads its prompt in from the start (`cuts`, [`Engine::planned_cuts`]).
    fn resumes_after(&self, cuts: &[usize], blocks: usize) -> bool {
        !self.pieced() || cuts.binary_search(&(blocks * self.block_size as usize)).is_ok()
    }

    /// The same with what the disk tier holds too: as far as every block is in memory or in a
    /// file, or for a model with state as far as the last of those that has a snapshot, in memory
    /// or in a file. A block or a snapshot on its way to the tier counts as in a file: the tier's
    /// thread takes its jobs in the order they were sent, so a read sent now comes after its write.
    fn restorable_prefix(&self, cuts: &[usize], names: &[BlockName], disk: &DiskTier) -> usize {
        let block = |name: &BlockName| disk.has(name, Part::Block) || self.sent_blocks.contains(name);
        let state = |name: &BlockName| disk.has(name, Part::State) || self.sent_states.contains(name);
        let found = names.iter().take_while(|name| self.cache.contains(name) || block(name)).count();
        match self.has_state {
            true => (0..found)
                .rev()
                .find(|&i| {
                    (self.snapshots.contains_key(&names[i]) || state(&names[i])) && self.resumes_after(cuts, i + 1)
                })
                .map_or(0, |i| i + 1),
            false => found,
        }
    }

    /// The names of the prefix the sequence can resume after once the disk tier's files are read,
    /// when that is longer than what memory alone gives. `None` when it is not, or the disk was
    /// tried once already.
    fn disk_prefix(&self, sequence: &mut Sequence) -> Option<Vec<BlockName>> {
        let disk = self.disk.as_ref()?;
        if sequence.tried_disk {
            return None;
        }
        sequence.tried_disk = true;
        let cuts = self.planned_cuts(sequence);
        let mut names = self.chain(sequence, &cuts);
        let usable = self.restorable_prefix(&cuts, &names, disk);
        if usable <= self.held_prefix(&cuts, &names) {
            return None;
        }
        names.truncate(usable);
        Some(names)
    }

    /// Starts reading from the disk tier what memory lacks of the prefix `names`: the blocks
    /// memory has are held, a block is taken for each of the others (the pools grow for them as
    /// for a running request, without preempting anyone), and only what got a block is read, as
    /// far as the request can resume after it. Returns the sequence when there is nothing to read
    /// that would give it more than memory does.
    ///
    /// The blocks and snapshots written to the disk tier to make room are written after the read:
    /// the tier's thread does one thing at a time, in order, and the read, which the request
    /// waits for, does not need them.
    fn start_loading(&mut self, sequence: Sequence, names: Vec<BlockName>) -> Option<Sequence> {
        let Some(disk) = self.disk.clone() else { return Some(sequence) };
        self.held_writes = Some(Vec::new());
        let out = self.start_reading(&disk, sequence, names);
        self.send_held_writes(&disk, |_, _| true);
        out
    }

    /// Sends the writes held back that `send` picks, in the order they were made.
    fn send_held_writes(&mut self, disk: &DiskTier, mut send: impl FnMut(&BlockName, Part) -> bool) {
        let Some(held) = self.held_writes.take() else { return };
        let (now, later): (Vec<HeldWrite>, Vec<HeldWrite>) = held.into_iter().partition(|w| send(&w.name, w.part));
        for write in now {
            disk.write_later(write.name, write.part, self.fingerprint, write.tensors, Some(write.lease));
        }
        if !later.is_empty() {
            self.held_writes = Some(later);
        }
    }

    fn start_reading(&mut self, disk: &DiskTier, sequence: Sequence, mut names: Vec<BlockName>) -> Option<Sequence> {
        let cuts = self.planned_cuts(&sequence);
        // what memory has is held first, so that the blocks made room for are not these
        let mut table: Vec<Option<u32>> = names.iter().map(|name| self.cache.lookup(name)).collect();
        let missing: Vec<usize> = (0..names.len()).filter(|&i| table[i].is_none()).collect();
        for (k, &i) in missing.iter().enumerate() {
            match self.block_for_restore(missing.len() - k) {
                Some(block) => table[i] = Some(block),
                None => break,
            }
        }
        // as far as there is a block for everything, and a place to resume in that
        let whole = table.iter().take_while(|block| block.is_some()).count();
        let usable = self.restorable_prefix(&cuts, &names[..whole], disk);
        if usable <= self.held_prefix(&cuts, &names) {
            for block in table.into_iter().flatten().rev() {
                self.cache.release(block);
            }
            return Some(sequence);
        }
        for block in table.drain(usable..).flatten().rev() {
            self.cache.release(block);
        }
        names.truncate(usable);
        let table: Vec<u32> = table.into_iter().flatten().collect();
        let read: Vec<usize> = missing.into_iter().filter(|&i| i < usable).collect();
        let state = self.has_state && !self.snapshots.contains_key(&names[usable - 1]);
        let blocks: Vec<BlockName> = read.iter().map(|&i| names[i]).collect();
        let last = state.then(|| names[usable - 1]);
        // a file the read needs (a snapshot let go of to make room, say) is written before it
        self.send_held_writes(disk, |name, part| match part {
            Part::Block => blocks.contains(name),
            Part::State => last.as_ref() == Some(name),
        });
        let (reply, wait) = disk.read_later(blocks, last, self.fingerprint);
        self.loading.push(Loading { sequence, names, table, read, state, reply, wait });
        None
    }

    /// A block to read a block of the disk tier into, `missing` being how many are still needed:
    /// a free one, a cached one (written to the disk first if it is not there), or one of pools
    /// made larger. `None` when the pools are full and cannot grow now.
    fn block_for_restore(&mut self, missing: usize) -> Option<u32> {
        loop {
            if self.grow_for_cached(missing as u32).ok()? {
                continue;
            }
            self.make_room(missing).ok()?;
            if let Some(block) = self.cache.allocate() {
                return Some(block);
            }
            match self.grow(missing as u32, Level::Cached) {
                Ok(Growth::Grown) => {}
                _ => return None,
            }
        }
    }

    /// Before a block is taken for a sequence: when no block is free and the next would be a
    /// cached one, makes the pools larger for `missing` more blocks instead, as long as what is
    /// kept for later requests stays within [`BatcherOptions::cache_limit`] with them and the
    /// budget has the room without anyone giving memory back. True when the pools grew. So a
    /// limit says how much is kept, whatever size the pools had: without this the cached
    /// blocks were only those the pools happened to have beyond the running requests', and a
    /// prefix left memory for the next request's blocks long before the limit was reached.
    /// Without a limit the cached blocks go on being taken first, as the blocks they are kept
    /// in until they are needed.
    fn grow_for_cached(&mut self, missing: u32) -> Result<bool> {
        self.put_back_unless_free(missing as usize);
        let Some(limit) = self.cache_limit else { return Ok(false) };
        if self.cache.available() > self.cache.cached() || self.cache.cached() == 0 {
            return Ok(false);
        }
        let capacity = self.cache.capacity();
        // by an eighth at the least, all of which the limit has room to keep: near the limit
        // the least recently used cached blocks are taken, and the pools, which are copied
        // when they grow, are not made larger a few blocks at a time. Not by a quarter, as for
        // held blocks: the snapshots kept after a growth count against the same limit, and the
        // blocks they leave no room to cache stay free, as many as the last growth made at most
        let step = (capacity / CACHED_GROWTH).max(missing);
        let room = limit.saturating_sub(self.kept_bytes()) / self.cache.bytes_per_block().max(1);
        if capacity >= self.max_blocks || room < step as usize {
            return Ok(false);
        }
        let grown = (capacity + step).div_ceil(16) * 16;
        let grown = grown.min(self.max_blocks);
        let more = (grown - capacity) as usize * self.cache.bytes_per_block();
        // nobody is asked to give memory back for it: the cached blocks, then
        if self.account.as_ref().is_some_and(|a| !a.fits(more)) {
            return Ok(false);
        }
        match self.account.as_ref().map(|a| a.request(more, Level::Cached)) {
            None | Some(Grant::Granted) => {
                self.cache.grow(grown)?;
                memory::clear_cache()?;
                Ok(true)
            }
            Some(Grant::Wait(_)) | Some(Grant::Refused) => Ok(false),
        }
    }

    /// Makes the pools larger for `missing` more blocks: by a quarter, in multiples of 16 (a pool
    /// about a quarter larger than the most blocks held at once at most, where doubling left it up
    /// to twice as large), or by what is missing alone when the budget has no room for a quarter;
    /// the other holders of the budget are asked for memory up to `level`. Asked to preempt for
    /// it, the batcher first lets go of what only it could give back, as far as the budget is
    /// short: the snapshots it keeps for later requests (the cached blocks, an allocation has
    /// taken before the pools grow).
    fn grow(&mut self, missing: u32, level: Level) -> Result<Growth> {
        let capacity = self.cache.capacity();
        if capacity >= self.max_blocks {
            return Ok(Growth::Full);
        }
        let per_block = self.cache.bytes_per_block();
        let mut grown = (capacity + (capacity / 4).max(missing)).div_ceil(16) * 16;
        grown = grown.min(self.max_blocks);
        if let Some(account) = &self.account {
            if !account.fits((grown - capacity) as usize * per_block) {
                // not a quarter larger, then: what is needed now
                grown = (capacity + missing).min(self.max_blocks);
            }
        }
        let more = (grown - capacity) as usize * per_block;
        if level >= Level::Preempt {
            let short = self.account.as_ref().map_or(0, |a| a.short_of(more));
            self.drop_snapshots(short)?;
        }
        match self.account.as_ref().map(|a| a.request(more, level)) {
            None | Some(Grant::Granted) => {
                self.cache.grow(grown)?;
                // the pools that were copied from are free buffers now: back to the system, as
                // after a shrink, rather than held next to the new pools until the step ends
                memory::clear_cache()?;
                Ok(Growth::Grown)
            }
            Some(Grant::Wait(wait)) => Ok(Growth::Refused(wait)),
            Some(Grant::Refused) => Ok(Growth::NoRoom),
        }
    }

    /// Lets go of the snapshots made or used least recently, about `bytes` of them, whether their
    /// blocks are cached or held (to the disk tier, if there is one), and tells the budget.
    fn drop_snapshots(&mut self, bytes: usize) -> Result<()> {
        if bytes > 0 {
            self.put_back_held();
        }
        let mut freed = 0;
        let mut states: Vec<(BlockName, Vec<Array>)> = Vec::new();
        while freed < bytes {
            let Some((name, snapshot)) = self.drop_oldest_snapshot() else { break };
            freed += bytes_of(&snapshot);
            states.push((name, snapshot));
        }
        if states.is_empty() {
            return Ok(());
        }
        self.stats.reclaimed_snapshots += states.len() as u64;
        self.stats.reclaimed_bytes += freed as u64;
        self.spill_evicted(Vec::new(), &states)?;
        if let Some(account) = &self.account {
            account.set(self.held_bytes());
        }
        Ok(())
    }

    /// Puts what was read from the disk into the blocks held for it, names them, keeps the
    /// snapshot, and lets go of the prefix's blocks, which are cached from then on; the requests
    /// that waited go back to the head of the waiting line, where the prefix lookup finds them
    /// in this step ([`Engine::admit`]).
    fn install_loaded(&mut self) -> Result<()> {
        let mut i = 0;
        while i < self.loading.len() {
            let reply = self.loading[i].reply.lock().unwrap_or_else(PoisonError::into_inner).take();
            let Some(restored) = reply else {
                i += 1;
                continue;
            };
            let loading = self.loading.remove(i);
            self.install(&loading, restored);
            // the last block first, as a finished sequence lets go of its blocks: the end of the
            // prefix is what goes first when blocks are needed
            for &block in loading.table.iter().rev() {
                self.cache.release(block);
            }
            let mut sequence = loading.sequence;
            sequence.loaded = true;
            self.waiting.insert(0, sequence);
        }
        Ok(())
    }

    /// Writes the blocks read for `loading` into its blocks. For a model with state, all of them
    /// and the snapshot or nothing: the prefix is of use only up to the snapshot. Without state,
    /// the blocks before the first that could not be read.
    fn install(&mut self, loading: &Loading, restored: Restored) {
        let pick = |arrays: &[(String, Array)], prefix: &str| -> Vec<Array> {
            let mut picked: Vec<(usize, Array)> = arrays
                .iter()
                .filter_map(|(key, a)| Some((key.strip_prefix(prefix)?.parse().ok()?, a.clone())))
                .collect();
            picked.sort_by_key(|(at, _)| *at);
            picked.into_iter().map(|(_, a)| a).collect()
        };
        let Restored { blocks, state } = restored;
        let mut whole = blocks.len() == loading.read.len();
        let mut numbers = Vec::new();
        let mut contents = Vec::new();
        let mut named = Vec::new();
        for (&at, loaded) in loading.read.iter().zip(blocks) {
            let Some(arrays) = loaded.and_then(|l| l.arrays().ok()) else {
                whole = false;
                break;
            };
            numbers.push(loading.table[at]);
            contents.push(pick(&arrays, "kv."));
            named.push(at);
        }
        let mut snapshot = Vec::new();
        if loading.state {
            match state.and_then(|l| l.arrays().ok()) {
                Some(arrays) => snapshot = pick(&arrays, "state."),
                None => whole = false,
            }
            whole &= !snapshot.is_empty();
        }
        if (self.has_state && !whole) || self.cache.write_blocks(&numbers, &contents).is_err() {
            return;
        }
        for at in named {
            // false when a request read the same tokens meanwhile: its block has the name, and
            // this one is free again once let go of
            self.cache.set_name(loading.table[at], loading.names[at]);
            if at > 0 {
                self.parents.insert(loading.names[at], loading.names[at - 1]);
            }
        }
        self.stats.restored_blocks += numbers.len() as u64;
        if let (false, Some(last)) = (snapshot.is_empty(), loading.names.last()) {
            self.snapshots.insert(*last, snapshot);
            self.on_the_way.remove(last);
            self.ticks += 1;
            self.snapshot_used.insert(*last, self.ticks);
        }
    }

    /// With a disk tier, sends it the cached blocks the next `count` allocations would take, and
    /// their snapshots, when no free block is left, so that they are not lost.
    fn make_room(&mut self, count: usize) -> Result<()> {
        self.put_back_unless_free(count);
        if self.disk.is_none() || self.cache.available() > self.cache.cached() {
            return Ok(());
        }
        let blocks = self.cache.oldest_cached(count.max(8));
        let states: Vec<(BlockName, Vec<Array>)> =
            blocks.iter().filter_map(|(_, name)| Some((*name, self.snapshots.get(name)?.clone()))).collect();
        self.spill(&blocks, &states, self.spill_room())
    }

    /// Before `count` blocks are taken, the blocks held back for the disk tier are cached again
    /// when fewer are free, for the allocation to take them, the least recently used, as it
    /// would without the tier.
    fn put_back_unless_free(&mut self, count: usize) {
        if !self.held_back.is_empty() && self.cache.available() - self.cache.cached() < count {
            self.put_back_held();
        }
    }

    /// Bytes on their way to the disk tier: gathered blocks and snapshots not written yet.
    fn spilling_bytes(&self) -> usize {
        self.spilling.iter().map(|s| s.bytes).sum()
    }

    /// How many more bytes may be sent to the disk tier now ([`BatcherOptions::spill_limit`]).
    fn spill_room(&self) -> usize {
        self.spill_limit.saturating_sub(self.spilling_bytes())
    }

    /// With a disk tier, [`Engine::spill_room`] when what is given back for the prefix-cache
    /// limit beyond it may wait in memory for the writes on their way: `None` without a tier, and
    /// when the tier's write budget has less left than the limit, whose files would not be
    /// written however long they waited.
    fn sendable(&self) -> Option<usize> {
        let disk = self.disk.as_ref()?;
        match disk.write_room() {
            Some(left) if left < self.spill_limit as u64 => None,
            _ => Some(self.spill_room()),
        }
    }

    /// Lets go of the arrays whose files the disk tier's thread has written (or given up on).
    fn settle_spills(&mut self) {
        let mut i = 0;
        while i < self.spilling.len() {
            if self.spilling[i].watch.over() {
                let done = self.spilling.swap_remove(i);
                for name in &done.blocks {
                    self.sent_blocks.remove(name);
                }
                for name in &done.states {
                    self.sent_states.remove(name);
                }
            } else {
                i += 1;
            }
        }
    }

    /// Sends to the disk tier what it does not have of `blocks`, whose keys and values the pools
    /// must still hold, and of `states`, snapshots under the names of the blocks they end; in
    /// those orders, and no more than `room` bytes: the rest is counted and left unwritten.
    ///
    /// On the worker the blocks are gathered out of the pools into buffers of their own and
    /// evaluated here, so that no view of the pools outlives this call (a pool with a view is
    /// copied by its next write) and a block may be written over at once; nothing is copied to
    /// host memory. The tier's thread reads the bytes where MLX keeps them; the arrays are kept
    /// in `spilling` until it has.
    fn spill(&mut self, blocks: &[(u32, BlockName)], states: &[(BlockName, Vec<Array>)], room: usize) -> Result<()> {
        let Some(disk) = self.disk.clone() else { return Ok(()) };
        // nor more than the tier's write budget has left, less what is on its way there, sent or
        // held back here: what it would not write is not gathered
        let held: u64 = self.held_writes.iter().flatten().map(|write| tensor_bytes(&write.tensors)).sum();
        let left = disk.write_room().map(|left| left.saturating_sub(held));
        let room = room.min(left.map_or(usize::MAX, |left| left.min(usize::MAX as u64) as usize));
        let started = Instant::now();
        let out = self.lend(&disk, blocks, states, room);
        let took = started.elapsed().as_micros() as u64;
        self.stats.spill_micros += took;
        self.stats.spill_micros_max = self.stats.spill_micros_max.max(took);
        out
    }

    fn lend(
        &mut self,
        disk: &DiskTier,
        blocks: &[(u32, BlockName)],
        states: &[(BlockName, Vec<Array>)],
        mut room: usize,
    ) -> Result<()> {
        let per_block = self.cache.bytes_per_block();
        let mut picked: Vec<(u32, BlockName)> = Vec::new();
        for &(block, name) in blocks {
            if self.sent_blocks.contains(&name)
                || picked.iter().any(|&(_, n)| n == name)
                || disk.has(&name, Part::Block)
            {
                continue;
            }
            if per_block > room {
                self.stats.unspilled += 1;
                continue;
            }
            room -= per_block;
            picked.push((block, name));
        }
        let mut kept: Vec<(BlockName, &Vec<Array>)> = Vec::new();
        for (name, state) in states {
            if state.is_empty()
                || self.sent_states.contains(name)
                || kept.iter().any(|(n, _)| n == name)
                || disk.has(name, Part::State)
            {
                continue;
            }
            let bytes = bytes_of(state);
            if bytes > room {
                self.stats.unspilled += 1;
                continue;
            }
            room -= bytes;
            kept.push((*name, state));
        }
        if picked.is_empty() && kept.is_empty() {
            return Ok(());
        }
        // everything that can fail first: once a write is sent, the arrays it reads must stay
        let mut arrays = Vec::new();
        let mut bytes = 0;
        let mut lend = |array: &Array, count: usize, arrays: &mut Vec<Array>| -> Result<LentArray> {
            let dtype = array.dtype().ok_or_else(|| Error::new("an array of no element type"))?;
            let shape = array.shape();
            let (held, ptr, len) = array.bytes()?;
            arrays.push(held);
            bytes += len;
            let shape = if count == 0 { shape } else { shape[1..].to_vec() };
            Ok(LentArray { ptr, each: len / count.max(1), dtype, shape })
        };
        let numbers: Vec<u32> = picked.iter().map(|&(block, _)| block).collect();
        let gathered = self.cache.read_blocks(&numbers)?;
        if !gathered.is_empty() {
            eval_all(&gathered.iter().collect::<Vec<_>>())?;
        }
        let mut of_blocks = Vec::new();
        for array in &gathered {
            of_blocks.push(lend(array, picked.len(), &mut arrays)?);
        }
        drop(gathered);
        let mut of_states = Vec::new();
        for (_, state) in &kept {
            let mut lent = Vec::new();
            for array in state.iter() {
                lent.push(lend(array, 0, &mut arrays)?);
            }
            of_states.push(lent);
        }
        // from here on nothing fails
        let inbox = self.inbox.clone();
        let (lease, watch) = Lease::new(move || {
            if let Some(inbox) = inbox.upgrade() {
                inbox.wake();
            }
        });
        let tensor = |key: String, lent: &LentArray, at: usize| Tensor {
            key,
            dtype: lent.dtype,
            shape: lent.shape.clone(),
            // SAFETY: `arrays`, which hold these bytes, go into `spilling` below and stay there,
            // with nothing computed from them, until the lease sent with this write is gone
            bytes: Bytes::Lent(unsafe { Lent::new(lent.ptr.wrapping_add(at * lent.each), lent.each) }),
        };
        let names: Vec<BlockName> = picked.iter().map(|&(_, name)| name).collect();
        let state_names: Vec<BlockName> = kept.iter().map(|(name, _)| *name).collect();
        self.spilling.push(Spilling { arrays, bytes, watch, blocks: names.clone(), states: state_names.clone() });
        let mut write = |name: BlockName, part: Part, tensors: Vec<Tensor>| match &mut self.held_writes {
            Some(held) => held.push(HeldWrite { name, part, tensors, lease: lease.clone() }),
            None => disk.write_later(name, part, self.fingerprint, tensors, Some(lease.clone())),
        };
        for (at, name) in names.iter().enumerate() {
            let tensors = of_blocks.iter().enumerate().map(|(i, lent)| tensor(format!("kv.{i}"), lent, at)).collect();
            write(*name, Part::Block, tensors);
        }
        for (name, lent) in state_names.iter().zip(&of_states) {
            let tensors = lent.iter().enumerate().map(|(i, lent)| tensor(format!("state.{i}"), lent, 0)).collect();
            write(*name, Part::State, tensors);
        }
        drop(lease);
        self.stats.spilled_blocks += names.len() as u64;
        self.stats.spilled_snapshots += state_names.len() as u64;
        self.sent_blocks.extend(names);
        self.sent_states.extend(state_names);
        Ok(())
    }

    /// The batcher's last step: every cached block and its snapshot go to the disk tier, a part
    /// at a time, each written before the next is gathered. Nobody waits for a step any more.
    fn spill_at_end(&mut self) -> Result<()> {
        let Some(disk) = self.disk.clone() else { return Ok(()) };
        self.put_back_held();
        let blocks = self.cache.oldest_cached(self.cache.cached());
        for part in blocks.chunks(LAST_SPILL) {
            let states: Vec<(BlockName, Vec<Array>)> =
                part.iter().filter_map(|(_, name)| Some((*name, self.snapshots.get(name)?.clone()))).collect();
            self.wait_for_spills(&disk);
            self.spill(part, &states, usize::MAX)?;
        }
        self.wait_for_spills(&disk);
        Ok(())
    }

    /// Waits until the disk tier's thread is done with everything lent to it.
    fn wait_for_spills(&mut self, disk: &DiskTier) {
        if self.spilling.is_empty() {
            return;
        }
        disk.flush();
        // the flush returns once the writes are done; their leases go a moment after
        let start = Instant::now();
        loop {
            self.settle_spills();
            if self.spilling.is_empty() {
                return;
            }
            if start.elapsed() > Duration::from_secs(60) {
                // never seen; rather memory that is not given back than bytes read after they are
                for spilling in self.spilling.drain(..) {
                    std::mem::forget(spilling.arrays);
                }
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn let_go_blocks(&mut self, sequence: &mut Sequence) {
        for block in sequence.table.drain(..).rev() {
            self.cache.release(block);
        }
    }

    /// The task's priority: its most urgent request's.
    fn set_priority(&mut self, inbox: &Inbox) {
        let most = self.running.iter().chain(&self.waiting).map(|s| s.priority).min_by_key(|p| p.line());
        let Some(most) = most else { return };
        if self.priority != Some(most) {
            if let Some(control) = inbox.control.lock().unwrap_or_else(PoisonError::into_inner).as_ref() {
                control.set_priority(most);
            }
            self.priority = Some(most);
        }
    }

    /// What this step reads: a token of every decoding sequence, then prompt chunks up to the
    /// budget, most urgent first; with the blocks they need allocated.
    fn plan(&mut self) -> Result<Vec<Piece>> {
        // most urgent first, then in the order they came
        self.running.sort_by_key(|s| (s.priority.line(), s.id));
        // in turn: the step is for one sequence, the next after the last step's among the most
        // urgent, or the first of them
        let only = match (self.in_turn, self.running.first().map(|s| s.priority.line())) {
            (true, Some(line)) => {
                let urgent = || self.running.iter().take_while(|s| s.priority.line() == line).map(|s| s.id);
                let id = urgent().find(|&id| id > self.turn).or_else(|| urgent().next());
                self.turn = id.unwrap_or(0);
                id
            }
            _ => None,
        };
        let mut pieces: Vec<Piece> = Vec::new();
        let mut i = 0;
        // decoding sequences
        while i < self.running.len() {
            if self.running[i].decoding() && only.is_none_or(|id| id == self.running[i].id) {
                match self.reserve(i, 1)? {
                    Reserved::Yes => {
                        let size = self.block_size as usize;
                        let settles = self.has_state && self.settles;
                        if settles && self.most_snapshots() > 0 {
                            // a span that settles its state ends at the end of a block at the
                            // latest: the state there is a snapshot, which the span's own end
                            // gives when every proposed token is accepted
                            let s = &mut self.running[i];
                            let room = (s.cached / size + 1) * size - (s.cached + 1);
                            s.proposal.truncate(room);
                        }
                        // the proposed tokens it has blocks for, without anyone being preempted
                        let proposed = match self.running[i].proposal.len() {
                            0 => 0,
                            proposed => self.reserve_proposed(i, proposed)?,
                        };
                        // no snapshots under a limit smaller than one
                        let snapshots = self.has_state && self.most_snapshots() > 0;
                        let has_state = self.has_state;
                        let s = &mut self.running[i];
                        s.proposal.truncate(proposed);
                        if proposed > 0 && has_state && !settles {
                            // the state after each token: the one after the last accepted token
                            // is the sequence's, and one at the end of a block is a snapshot
                            s.keep_at = (s.cached + 1..=s.cached + proposed).collect();
                        } else if snapshots && s.ends_block(proposed, size) {
                            // kept only if the step's tokens reach it
                            s.snapshot_at = Some(s.cached + 1 + proposed);
                        }
                        pieces.push(Piece { sequence: i, tokens: 1 + proposed })
                    }
                    Reserved::No => self.running[i].proposal.clear(),
                    Reserved::Preempted(index) => {
                        pieces.retain(|p| p.sequence != index);
                        // indices after the removed one moved down
                        for piece in &mut pieces {
                            if piece.sequence > index {
                                piece.sequence -= 1;
                            }
                        }
                        if index < i {
                            i -= 1;
                        }
                        continue;
                    }
                }
            }
            i += 1;
        }
        // those that read one token first, then those with proposed tokens, the fewest first:
        // spans of one length next to each other
        pieces.sort_by_key(|p| p.tokens);
        let decoding: usize = pieces.iter().map(|p| p.tokens).sum();
        // one request, reading its prompt, and nothing else: nobody waits for the step's end
        // but requests that wait for what it reads, which have it sooner the faster it is read.
        // Not for its first piece: those that arrive with it are not here yet
        self.lone_step = self.alone.is_some()
            && !self.in_turn
            && decoding == 0
            && self.running.len() == 1
            && self.running[0].read
            && self.waiting.iter().all(|s| s.following)
            && self.loading.is_empty();
        let size = match (self.lone_step, &self.alone) {
            (true, Some(alone)) => alone.size(),
            _ => self.chunker.size(),
        };
        let mut budget = size.saturating_sub(decoding);
        // no more prompt tokens than the memory left under the budget holds, at what prompt steps
        // have needed per token
        if let (true, None, Some(memory)) = (self.fit_steps, self.step_reserve, &self.budget) {
            let room = memory.limit().saturating_sub(memory.held());
            if let Some(fits) = room.checked_div(self.stats.prompt_token_bytes) {
                let fits = fits.max(LEAST_STEP);
                if fits < budget && self.running.iter().any(|s| !s.decoding()) {
                    budget = fits;
                    self.stats.fitted += 1;
                }
            }
        }
        if decoding == 0 {
            budget = budget.max(1);
        }
        // the step's own memory, counted to the budget before any prompt is read
        let reads = |s: &Sequence| !s.decoding() && only.is_none_or(|id| id == s.id);
        // with whole pieces, the tokens the step's memory was counted for: a piece is read whole
        // or not in this step, never cut to them
        let mut counted = usize::MAX;
        if self.step_reserve.is_some() && budget > 0 && self.running.iter().any(reads) {
            let (tokens, gone) = match self.whole_pieces() {
                false => {
                    // no more than the prompts have left to read
                    let rest: usize = self.running.iter().filter(|s| reads(s)).map(|s| s.tokens.len() - s.cached).sum();
                    let asked = budget.min(rest.max(1));
                    match self.reserve_step(asked, LEAST_STEP)? {
                        (tokens, gone) if tokens == asked => (budget, gone),
                        cut => cut,
                    }
                }
                true => {
                    // the step reads the first prompt's piece, however large, and after it those
                    // the step has tokens left for: no more than the largest of them or its own
                    // tokens, or than all of them, and no less than the smallest
                    let wholes = self.running.iter().filter(|s| reads(s)).map(|s| self.whole_piece(s, size));
                    let (least, most, all) =
                        wholes.fold((usize::MAX, 0, 0), |(least, most, all), n| (least.min(n), most.max(n), all + n));
                    let granted = self.reserve_step(budget.max(most).min(all), least)?;
                    counted = granted.0;
                    (budget.min(granted.0), granted.1)
                }
            };
            budget = tokens;
            if let Some(index) = gone {
                pieces.retain(|p| p.sequence != index);
                // indices after the removed one moved down
                for piece in &mut pieces {
                    if piece.sequence > index {
                        piece.sequence -= 1;
                    }
                }
            }
        }
        // Prompts by priority; within one, the shortest remainder first, so that a short prompt is
        // not held behind a long one of the same priority; but a prompt passed over `MAX_YIELDS`
        // steps in a row goes first among its priority. With `PromptShare::Even` the shortest
        // first is also the order in which an even share is handed out: what one does not take
        // is shared by those after it.
        let mut order: Vec<((usize, bool, usize, u64), u64)> = self
            .running
            .iter()
            .enumerate()
            .filter(|&(i, s)| !s.decoding() && !pieces.iter().any(|p| p.sequence == i))
            .filter(|&(_, s)| only.is_none_or(|id| id == s.id))
            .map(|(_, s)| ((s.priority.line(), s.passed_over < MAX_YIELDS, s.tokens.len() - s.cached, s.id), s.id))
            .collect();
        order.sort();
        let order: Vec<(usize, u64)> = order.into_iter().map(|((line, ..), id)| (line, id)).collect();
        let mut served: Vec<(usize, u64)> = Vec::new();
        let whole = budget;
        let mut paced: Vec<(u64, usize)> = Vec::new();
        let mut k = 0;
        while k < order.len() && budget > 0 && counted > 0 {
            let Some(i) = self.running.iter().position(|s| s.id == order[k].1) else {
                k += 1;
                continue;
            };
            let sequence = &self.running[i];
            if sequence.decoding() {
                k += 1;
                continue;
            }
            let rest = sequence.tokens.len() - sequence.cached;
            let mut n = match self.prompt_share {
                PromptShare::ShortestFirst => rest.min(budget),
                PromptShare::Even => {
                    // this one and those after it at its priority
                    let sharing = order[k..].iter().filter(|(line, _)| *line == order[k].0).count();
                    let share = budget.div_ceil(sharing.max(1));
                    // those of them submitted with it, at most two steps' tokens behind it, are
                    // read at one pace: each a part of its rest in every step, so that they
                    // finish together (and the first does not decode in the steps that finish
                    // the others). The pace is set once a step, by the first of them read
                    if self.together > Duration::ZERO && !paced.iter().any(|&(id, _)| id == sequence.id) {
                        let with: Vec<(u64, usize)> = order[k..]
                            .iter()
                            .filter(|(line, _)| *line == order[k].0)
                            .filter_map(|(_, id)| self.running.iter().find(|s| s.id == *id))
                            .filter(|s| {
                                s.submitted.max(sequence.submitted) - s.submitted.min(sequence.submitted)
                                    <= self.together
                            })
                            .map(|s| (s.id, s.tokens.len() - s.cached))
                            .filter(|&(_, r)| r <= rest + 2 * whole)
                            .collect();
                        if with.len() > 1 {
                            // the steps they take at their part of the budget
                            let part = (budget * with.len() / sharing.max(1)).max(1);
                            let steps = with.iter().map(|&(_, r)| r).sum::<usize>().div_ceil(part);
                            paced.extend(with.iter().map(|&(id, _)| (id, steps)));
                        }
                    }
                    match paced.iter().find(|&&(id, _)| id == sequence.id) {
                        Some(&(_, steps)) => rest.div_ceil(steps).min(budget),
                        None if rest <= 2 * share => rest.min(budget),
                        None => share,
                    }
                }
            };
            let end = sequence.cached + n;
            // a media span whose tokens attend both ways is read in one piece
            if let Some(span_end) = sequence.media_end(end) {
                n = span_end - sequence.cached;
            }
            // the piece that reads the end of a scoring request's prompt ends there, while other
            // sequences are to start from the state it leaves
            let fork_at = sequence.fork_at();
            if let Some(at) = fork_at {
                n = n.min(at - sequence.cached);
            }
            let (mut snapshot_at, mut keep_at) = (None, Vec::new());
            // no snapshots under a limit smaller than one
            if self.has_state && self.most_snapshots() > 0 {
                let points = self.snapshot_points(sequence);
                if self.exact_resume {
                    // as far as the next point, or the prompt's end, and no further than a whole
                    // step's tokens, whatever the step has left: the pieces of a prompt are the
                    // same whenever it is read. A step reads one prompt's piece at the least,
                    // but none that its counted memory has no room for
                    let (whole, at_point) = self.piece_from(sequence, sequence.cached, size);
                    if (whole > budget && !served.is_empty()) || whole > counted {
                        k += 1;
                        continue;
                    }
                    n = whole;
                    snapshot_at = at_point.then_some(sequence.cached + n);
                } else if self.keeps_inside {
                    // in the same pass: the model keeps the state at the points inside the piece
                    keep_at = points.iter().copied().take_while(|&at| at < sequence.cached + n).collect();
                    snapshot_at = points.get(keep_at.len()).copied().filter(|&at| at == sequence.cached + n);
                } else if let Some(&at) = points.first().filter(|&&at| at <= sequence.cached + n) {
                    n = at - sequence.cached;
                    snapshot_at = Some(at);
                }
            }
            match self.reserve(i, n)? {
                Reserved::Yes => {
                    let pieced = self.pieced();
                    let s = &mut self.running[i];
                    s.snapshot_at = snapshot_at;
                    s.keep_at = keep_at;
                    if pieced {
                        // the piece its blocks' names tell: this one ends here
                        let read = s.cached;
                        s.cuts.retain(|&end| end <= read);
                        s.cuts.push(read + n);
                    }
                    pieces.push(Piece { sequence: i, tokens: n });
                    budget = budget.saturating_sub(n);
                    if counted != usize::MAX {
                        counted = counted.saturating_sub(n);
                    }
                    served.push(order[k]);
                    k += 1;
                }
                Reserved::No => k += 1,
                // the same request again, unless it was the one preempted
                Reserved::Preempted(index) => {
                    pieces.retain(|p| p.sequence != index);
                    for piece in &mut pieces {
                        if piece.sequence > index {
                            piece.sequence -= 1;
                        }
                    }
                }
            }
        }
        // a prompt passed over: one of its priority that came after it was read before it
        for &(line, id) in &order {
            let Some(s) = self.running.iter_mut().find(|s| s.id == id) else { continue };
            let first = served.iter().position(|&(_, other)| other == id).unwrap_or(usize::MAX);
            let overtaken = served[..first.min(served.len())].iter().any(|&(l, other)| l == line && other > id);
            s.passed_over = if overtaken { s.passed_over + 1 } else { 0 };
        }
        Ok(pieces)
    }

    /// Whether prompts are read in whole pieces, the same whenever they are read
    /// ([`BatcherOptions::exact_resume`], for a model with state whose snapshots are kept).
    fn whole_pieces(&self) -> bool {
        self.exact_resume && self.has_state && self.most_snapshots() > 0
    }

    /// With whole pieces, the next piece of the sequence's prompt in steps of `size` tokens: as
    /// far as the next snapshot point, the end of a scoring request's prompt that other sequences
    /// start from, or the prompt's end, and no further than a step's tokens.
    fn whole_piece(&self, sequence: &Sequence, size: usize) -> usize {
        self.piece_from(sequence, sequence.cached, size).0
    }

    /// [`Engine::whole_piece`] for the piece that starts at position `at` of the sequence's
    /// prompt, and whether it ends at a snapshot point. A point less than
    /// [`BatcherOptions::point_spacing`] after `at` is passed over, but for the regular ones
    /// ([`BatcherOptions::snapshot_every`]): what a piece is depends on where it starts and on
    /// the points after that, so two requests that have read the same pieces so far and have
    /// the same points ahead read the same piece next.
    fn piece_from(&self, sequence: &Sequence, at: usize, size: usize) -> (usize, bool) {
        let rest = sequence.tokens.len() - at;
        let regular = self.snapshot_every.map(|every| every as usize * self.block_size as usize);
        let point = self
            .points_after(sequence, at)
            .into_iter()
            .find(|&point| point - at >= self.point_spacing || regular.is_some_and(|every| point % every == 0));
        let next = point.map_or(rest, |point| point - at);
        // the piece that reads the end of a scoring request's prompt ends there
        let next = sequence.fork_after(at).map_or(next, |fork| next.min(fork - at));
        let tokens = next.min(size.max(1));
        (tokens, point == Some(at + tokens))
    }

    /// With whole pieces and the steps counted ([`BatcherOptions::step_reserve`]), the most
    /// room that reading the rest of the sequence's prompt takes at once, at the least: over
    /// the pieces it is read in, the blocks of the prompt as far as the piece's end (in pools
    /// of a multiple of 16 blocks), what a step that reads the piece there needs at the least
    /// by the steps measured so far ([`Needs::at_least`]; `unmeasured` when none was), and the
    /// snapshot it keeps.
    fn most_room(&self, sequence: &Sequence, unmeasured: usize) -> usize {
        let size = match (&self.alone, self.lone_step) {
            (Some(alone), true) => alone.size(),
            _ => self.chunker.size(),
        }
        .max(1);
        let length = sequence.tokens.len();
        let (mut at, mut most) = (sequence.cached, 0);
        while at < length {
            let piece = self.piece_from(sequence, at, size).0.max(1);
            at += piece;
            let step = self.prompt_needs.at_least(piece, at).unwrap_or(unmeasured);
            most = most.max(self.blocks_as_far_as(at) + step);
        }
        most + self.cache.bytes_per_slot()
    }

    /// The bytes of the blocks that a prompt read as far as `position` takes, at the least: in
    /// pools of a multiple of 16 blocks, with the block its next piece starts.
    fn blocks_as_far_as(&self, position: usize) -> usize {
        let blocks = position.div_ceil(self.block_size as usize) + 1;
        blocks.div_ceil(16) * 16 * self.cache.bytes_per_block()
    }

    /// The positions of the sequence's prompt after its cached ones at which a snapshot of its
    /// state is kept, in order: every `snapshot_every` blocks, those the request asked for
    /// ([`Request::snapshots`]), and the end of the prompt's last full block. Of a sequence that
    /// scores, the prompt is the request's: none in what it reads after it.
    fn snapshot_points(&self, sequence: &Sequence) -> Vec<usize> {
        self.points_after(sequence, sequence.cached)
    }

    /// [`Engine::snapshot_points`] after position `from` of the sequence's prompt.
    fn points_after(&self, sequence: &Sequence, from: usize) -> Vec<usize> {
        let size = self.block_size as usize;
        let last = (sequence.prompt_end() - 1) / size * size;
        let mut points = Vec::new();
        if let Some(every) = self.snapshot_every {
            let every = every as usize * size;
            points.extend((from / every + 1..).map(|k| k * every).take_while(|&at| at < last));
        }
        let asked = sequence.snapshots.iter().map(|&at| at as usize / size * size);
        points.extend(asked.filter(|&at| at > from && at < last));
        points.sort_unstable();
        points.dedup();
        if last > from {
            points.push(last);
        }
        points
    }

    /// Blocks for `tokens` more positions of running sequence `index`. When none are left and the
    /// pools cannot grow, preempts the least urgent sequence that came last, unless that is this
    /// one, which then waits.
    fn reserve(&mut self, index: usize, tokens: usize) -> Result<Reserved> {
        let size = self.block_size as usize;
        let needed = (self.running[index].cached + tokens).div_ceil(size);
        // what the budget can never hold, whoever gives memory back, fails before any of it is read
        let whole = self.running[index].tokens.len().div_ceil(size).max(needed);
        let blocks = whole * self.cache.bytes_per_block();
        // with the steps counted, a prompt's blocks and the smallest step that reads its end; or,
        // read in whole pieces, the piece whose step and the blocks as far as it take the most
        let most = match (self.step_reserve, self.running[index].decoding()) {
            (Some(unmeasured), false) if self.whole_pieces() => {
                blocks.max(self.most_room(&self.running[index], unmeasured))
            }
            (Some(unmeasured), false) => {
                let length = self.running[index].tokens.len();
                blocks + self.prompt_needs.expect(LEAST_STEP.min(length), length).unwrap_or(unmeasured)
            }
            _ => blocks,
        };
        if self.account.as_ref().is_some_and(|a| most > a.room()) {
            self.fail_for_room(index);
            return Ok(Reserved::Preempted(index));
        }
        while self.running[index].table.len() < needed {
            if self.grow_for_cached((needed - self.running[index].table.len()) as u32)? {
                continue;
            }
            self.make_room(needed - self.running[index].table.len())?;
            if let Some(block) = self.cache.allocate() {
                self.running[index].table.push(block);
                continue;
            }
            let (mut refused, mut never) = (false, false);
            let missing = (needed - self.running[index].table.len()) as u32;
            match self.grow(missing, Level::Preempt)? {
                Growth::Grown => continue,
                Growth::Refused(wait) => {
                    self.memory_wait = Some(wait);
                    refused = true;
                }
                Growth::NoRoom => never = true,
                Growth::Full => {}
            }
            // the least urgent, latest: last in the running order
            let victim = (0..self.running.len()).max_by_key(|&i| (self.running[i].priority.line(), self.running[i].id));
            match victim {
                Some(victim) if victim != index => {
                    self.preempt(victim);
                    return Ok(Reserved::Preempted(victim));
                }
                _ => {
                    // blocks held for a prefix being read from the disk come back when it is in,
                    // and what is on its way to the disk is held until it is written; refused by
                    // the budget, it waits for the others to give memory back
                    let coming = !self.loading.is_empty() || (never && self.spilling_bytes() > 0);
                    if self.running.len() == 1 && !coming && !refused {
                        // alone and still too long, or with nobody left to give memory back, the
                        // batcher's own snapshots gone: it can never run
                        self.fail_for_room(index);
                        return Ok(Reserved::Preempted(index));
                    }
                    return Ok(Reserved::No);
                }
            }
        }
        Ok(Reserved::Yes)
    }

    /// Ends running sequence `index` with the error of a sequence that can never run
    /// ([`Error::is_no_room`]).
    fn fail_for_room(&mut self, index: usize) {
        let sequence = self.running.remove(index);
        let sequence = self.let_go(sequence);
        self.tell_ended(&sequence);
        sequence.send(Event::Failed(Error::no_room(format!(
            "a sequence of {} tokens does not fit in {} blocks of {} or in the memory budget",
            sequence.tokens.len(),
            self.max_blocks,
            self.block_size
        ))));
    }

    /// Blocks for up to `proposed` more positions of running sequence `index` after the one its
    /// last token takes: free or cached blocks, or pools made larger, but nobody is preempted
    /// and nothing is waited for. Returns how many of the positions have a block.
    fn reserve_proposed(&mut self, index: usize, proposed: usize) -> Result<usize> {
        let size = self.block_size as usize;
        let end = self.running[index].cached + 1 + proposed;
        let needed = end.div_ceil(size);
        while self.running[index].table.len() < needed {
            let missing = needed - self.running[index].table.len();
            if self.grow_for_cached(missing as u32)? {
                continue;
            }
            self.make_room(missing)?;
            if let Some(block) = self.cache.allocate() {
                self.running[index].table.push(block);
                continue;
            }
            if !matches!(self.grow(missing as u32, Level::Cached)?, Growth::Grown) {
                break;
            }
        }
        let held = self.running[index].table.len() * size;
        Ok(proposed - end.saturating_sub(held).min(proposed))
    }

    fn preempt(&mut self, index: usize) {
        let sequence = self.running.remove(index);
        let sequence = self.let_go(sequence);
        self.stats.preempted += 1;
        self.waiting.push(sequence);
    }

    /// Builds the step's batch or batches, runs the model and picks the tokens. Returns a token per
    /// sampling piece, in the order of `pieces`, and one per token of a piece with proposed
    /// tokens; and states taken inside or at the end of those pieces, by slot and position, of
    /// which the tokens tell which are of use.
    fn run<M: BatchModel>(&mut self, model: &M, cx: &mut Cx<'_>, pieces: &[Piece]) -> Result<(Vec<u32>, Vec<Kept>)> {
        // the snapshots the step will keep: at the ends of pieces first, in their order, as below.
        // Not those of pieces with proposed tokens: which of them are kept is known with the
        // tokens, and they replace what they replace then (`finish_step`)
        let certain = |p: &&Piece| !(p.tokens > 1 && self.running[p.sequence].decoding());
        let ends = pieces.iter().filter(certain).filter_map(|p| {
            let s = &self.running[p.sequence];
            s.snapshot_at.filter(|&at| at == s.cached + p.tokens).map(|at| (p.sequence, at))
        });
        let inside = pieces
            .iter()
            .filter(certain)
            .flat_map(|p| self.running[p.sequence].keep_at.iter().map(move |&at| (p.sequence, at)));
        let making: Vec<(usize, usize)> = ends.chain(inside).collect();
        self.make_snapshot_room(&making)?;
        let decoding = pieces.iter().take_while(|p| self.running[p.sequence].decoding()).count();
        let groups: Vec<&[Piece]> = match self.mixed || decoding == 0 || decoding == pieces.len() {
            true => vec![pieces],
            false => vec![&pieces[..decoding], &pieces[decoding..]],
        };
        // the rows of the logits: the sequence of each, and how many proposed tokens it comes after
        let rows_of = |group: &[Piece], running: &[Sequence]| -> Vec<(usize, usize)> {
            let mut samples = Vec::new();
            for piece in group {
                let s = &running[piece.sequence];
                if s.score.is_some() {
                    // its rows are scored, not picked from
                } else if s.decoding() && piece.tokens > 1 {
                    samples.extend((0..piece.tokens).map(|after| (piece.sequence, after)));
                } else if s.cached + piece.tokens == s.tokens.len() {
                    samples.push((piece.sequence, 0));
                }
            }
            samples
        };
        let hooked = self.hooked;
        let settles = self.has_state && self.settles;
        // tokens picked group by group where a group's state is settled on them; the logits of
        // the others, picked together at the end
        let mut picked: Vec<Array> = Vec::new();
        let mut logits = Vec::new();
        let mut samples: Vec<(usize, usize)> = Vec::new();
        let mut kept: Vec<Kept> = Vec::new();
        // states at the end of spans with proposed tokens that end a block, taken with the step
        let mut provisional: Vec<Kept> = Vec::new();
        // with a model that proposes: the sequences whose next step is expected to read a
        // proposal, and the tokens proposed, one per sampling row that wanted one
        // the model's head reads the tokens of every step, whether or not anything is asked of it
        let following = self.model_proposes && self.speculating();
        let wanting = match following {
            true => self.wanting(),
            false => Vec::new(),
        };
        let mut proposed_rows: Vec<usize> = Vec::new();
        let mut proposed_tokens: Vec<Array> = Vec::new();
        // what the head goes on from after them, and the chance it gave them: where asked for
        let mut proposed_states: Vec<Option<Array>> = Vec::new();
        let mut proposed_chances: Vec<Option<Array>> = Vec::new();
        let floor = self.model_floor;
        // the log probabilities of the tokens that scoring sequences score, a group's in one
        // array, and whose they are
        let mut scores: Vec<(Array, Vec<Scored>)> = Vec::new();
        for group in groups {
            let batch = self.batch(cx, group)?;
            let mut view = self.cache.view(&batch)?;
            let out = model.forward(cx, &batch, &mut view)?;
            if out.shape().first() != Some(&(batch.samples() as i32)) {
                return Err(Error::new(format!(
                    "the model gave logits of shape {:?} for {} sampling sequences",
                    out.shape(),
                    batch.samples()
                )));
            }
            let rows = rows_of(group, &self.running);
            // the rows of scoring sequences leave the logits here: no token is picked from them
            let apart = Apart::of(group, &self.running, &batch);
            let out = match &apart {
                Some(apart) => {
                    let (picking, scored) = apart.split(&out)?;
                    scores.push((scored, apart.scored.clone()));
                    picking
                }
                None => out,
            };
            let settle = settles && batch.spans().iter().any(|span| span.every);
            if settle || following {
                // the tokens of this group now: the model's head reads them, and the state goes
                // back to the last token they accept
                let tokens = match rows.is_empty() {
                    // prompt pieces that sample nowhere: the head still keeps its cache of them
                    true => Array::zeros(&[0], Dtype::Uint32)?,
                    false => pick(self.hook.as_mut().filter(|_| hooked), &self.running, out, &rows)?,
                };
                // a token for every row of the batch, as the model is told them: at a scored
                // row the token known to follow it
                let (told, row_of) = match &apart {
                    Some(apart) => (Some(apart.with_known(&tokens)?), Some(&apart.picking)),
                    None => (None, None),
                };
                let told = told.as_ref().unwrap_or(&tokens);
                if following {
                    let wanted: Vec<usize> =
                        (0..rows.len()).filter(|&row| wanting.get(rows[row].0).copied().unwrap_or(false)).collect();
                    // among all the rows of the batch
                    let asked: Vec<usize> = match row_of {
                        Some(row_of) => wanted.iter().map(|&row| row_of[row] as usize).collect(),
                        None => wanted.clone(),
                    };
                    if let Some(scores) = model.propose(cx, &batch, &mut view, told, &asked)? {
                        if scores.shape().first() != Some(&(wanted.len() as i32)) {
                            return Err(Error::new(format!(
                                "the model gave scores of shape {:?} for {} proposals",
                                scores.shape(),
                                wanted.len()
                            )));
                        }
                        // picked as the token after the one of its row will be: one index further
                        let after: Vec<(usize, usize)> = wanted.iter().map(|&row| rows[row]).collect();
                        let scores = match hooked && after.iter().any(|&(i, _)| self.running[i].hooked) {
                            // the hook's say on the token after the one picked, which it needs
                            // read: the step's own tokens are computed here, the head's with
                            // the rest
                            true => {
                                eval_all(&[&tokens])?;
                                let read = tokens.to_vec::<u32>()?;
                                let picked: Vec<u32> = wanted.iter().map(|&row| read[row]).collect();
                                let hook = self.hook.as_mut().ok_or_else(|| Error::new("no hook"))?;
                                hooked_after(hook, &self.running, scores, &after, &picked)?
                            }
                            false => scores,
                        };
                        // a request that asks for more than one token has the head go on
                        let few = self.running.len() + self.waiting.len() <= self.model_further_among;
                        let further =
                            self.model_chains && few && after.iter().any(|&(i, _)| self.running[i].speculate > 1);
                        proposed_states.push(match further {
                            true => model.proposal_state(&view),
                            false => None,
                        });
                        let tokens = pick_after(&self.running, scores.clone(), &after)?;
                        // read where a proposal ends at a chance, and where the head goes on
                        // only from a likely token
                        proposed_chances.push(match floor > 0.0 || (further && self.model_further_from > 0.0) {
                            true => Some(chance_of(&scores, &tokens)?),
                            false => None,
                        });
                        proposed_tokens.push(tokens);
                        proposed_rows.extend(wanted.iter().map(|&row| samples.len() + row));
                    }
                }
                if settle {
                    let proposals: Vec<&[u32]> = group.iter().map(|p| &self.running[p.sequence].proposal[..]).collect();
                    let stay = staying(&batch, told, &proposals)?;
                    model.settle_state(cx, &batch, &mut view, &stay)?;
                    drop(view);
                    // the state at the end of a span that ends a block, kept if every token stays
                    for piece in group {
                        let s = &self.running[piece.sequence];
                        if let (Some(at), Some(slot)) = (s.snapshot_at, s.slot) {
                            if piece.tokens > 1 && s.decoding() && at == s.cached + piece.tokens {
                                provisional.push((slot, at, self.cache.read_state(slot)?));
                            }
                        }
                    }
                }
                if !logits.is_empty() {
                    return Err(Error::new("a group whose tokens are picked with it after one without"));
                }
                if !rows.is_empty() {
                    picked.push(tokens);
                }
            } else {
                logits.push(out);
            }
            samples.extend(rows);
        }
        // snapshots of state taken in the same evaluation as the step that makes them: those the
        // model kept inside the pieces, and those at the end of a piece; no more than the snapshot
        // limit holds, which would be given back at the end of the step
        let most = self.most_snapshots();
        let mut ends = Vec::new();
        for piece in pieces {
            let sequence = &self.running[piece.sequence];
            if let (Some(at), Some(slot)) = (sequence.snapshot_at, sequence.slot) {
                let proposed = piece.tokens > 1 && sequence.decoding();
                if at == sequence.cached + piece.tokens && ends.len() < most && !proposed {
                    ends.push((piece.sequence, at, self.cache.read_state(slot)?));
                }
            }
        }
        let mut snapshots = Vec::new();
        for (slot, at, state) in self.cache.take_kept()? {
            let Some(piece) = pieces.iter().find(|p| self.running[p.sequence].slot == Some(slot)) else { continue };
            let s = &self.running[piece.sequence];
            if !s.keep_at.contains(&at) {
                continue;
            }
            match s.decoding() && piece.tokens > 1 {
                // which of them is of use is known with the tokens
                true => kept.push((slot, at, state)),
                false => snapshots.push((piece.sequence, at, state)),
            }
        }
        // of those kept inside the pieces, the last ones the limit has room for
        let room = most - ends.len();
        if snapshots.len() > room {
            snapshots.drain(..snapshots.len() - room);
        }
        snapshots.extend(ends);
        // the rows of the groups not picked yet, which come after those that were
        let rest = &samples[samples.len() - logits.iter().map(|l| l.shape()[0] as usize).sum::<usize>()..];
        if !rest.is_empty() {
            let logits = match logits.len() {
                1 => logits.pop().ok_or_else(|| Error::new("no logits"))?,
                _ => concatenate(&logits.iter().collect::<Vec<_>>(), 0)?,
            };
            picked.push(pick(self.hook.as_mut().filter(|_| hooked), &self.running, logits, rest)?);
        }
        let sampled = match picked.len() {
            0 => None,
            1 => picked.pop(),
            _ => Some(concatenate(&picked.iter().collect::<Vec<_>>(), 0)?),
        };
        let mut arrays = self.cache.arrays();
        arrays.extend(sampled.iter());
        arrays.extend(proposed_tokens.iter());
        arrays.extend(proposed_states.iter().flatten());
        arrays.extend(proposed_chances.iter().flatten());
        arrays.extend(scores.iter().map(|(values, _)| values));
        arrays.extend(snapshots.iter().flat_map(|(_, _, state)| state.iter()));
        arrays.extend(provisional.iter().flat_map(|(_, _, state)| state.iter()));
        eval_all(&arrays)?;
        for (values, scored) in &scores {
            self.hand_scores(values, scored)?;
        }
        self.proposed_next = vec![None; samples.len()];
        self.proposed_state_next = vec![None; samples.len()];
        self.proposed_chance_next = vec![None; samples.len()];
        let mut rows = proposed_rows.iter();
        for ((tokens, state), chances) in proposed_tokens.iter().zip(&proposed_states).zip(&proposed_chances) {
            let chances = match chances {
                Some(chances) => Some(chances.to_vec::<f32>()?),
                None => None,
            };
            for (at, token) in tokens.to_vec::<u32>()?.into_iter().enumerate() {
                if let Some(&row) = rows.next() {
                    self.proposed_next[row] = Some(token);
                    self.proposed_state_next[row] = state.as_ref().map(|state| (state.clone(), at as i32));
                    self.proposed_chance_next[row] = chances.as_ref().and_then(|chances| chances.get(at).copied());
                }
            }
        }
        self.proposed_only =
            !proposed_rows.is_empty() && !pieces.iter().any(|p| p.tokens > 1 && self.running[p.sequence].decoding());
        kept.extend(provisional);
        for (index, at, state) in snapshots {
            self.keep_snapshot(index, at, state);
        }
        match sampled {
            Some(tokens) => Ok((tokens.to_vec::<u32>()?, kept)),
            None => Ok((Vec::new(), kept)),
        }
    }

    /// Sends the scoring sequences of a step the log probabilities it computed for them:
    /// `values` as [`Apart::split`] gave them, evaluated, and `scored` says whose they are. The
    /// values of one continuation that follow one another go in one event.
    fn hand_scores(&self, values: &Array, scored: &[Scored]) -> Result<()> {
        let places = values.shape().get(1).copied().unwrap_or(0) as usize;
        let values = values.to_vec_f32()?;
        let mut at = 0;
        while at < scored.len() {
            let first = &scored[at];
            let mut run = vec![values[first.row * places + first.place]];
            while let Some(next) = scored.get(at + run.len()) {
                let follows = next.sequence == first.sequence
                    && next.continuation == first.continuation
                    && next.index == first.index + run.len();
                if !follows {
                    break;
                }
                run.push(values[next.row * places + next.place]);
            }
            at += run.len();
            let event = Event::Scored { continuation: first.continuation, first: first.index, values: run };
            self.running[first.sequence].send(event);
        }
        Ok(())
    }

    /// Keeps a snapshot of running sequence `index`'s state at `at`, the end of a block, under
    /// the name of that block (named in `finish_step`, computed here). One in its generated
    /// tokens replaces the one it kept before there: the next turn of a conversation resumes after
    /// the answer it continues, and only the last is of use for it.
    fn keep_snapshot(&mut self, index: usize, at: usize, state: Vec<Array>) {
        let sequence = &self.running[index];
        let Some(name) = self.block_name(sequence, at / self.block_size as usize - 1) else { return };
        if at > sequence.tokens.len() - sequence.generated {
            if self.exact_resume {
                return;
            }
            if let Some(before) = self.running[index].generated_snapshot.replace(name) {
                if before != name {
                    self.snapshots.remove(&before);
                    self.snapshot_used.remove(&before);
                }
            }
        }
        // one that requests resume from stays one, whoever passes it on the way afterwards
        let resumed_from = self.snapshots.contains_key(&name) && !self.on_the_way.contains(&name);
        match self.is_on_the_way(&self.running[index], at) && !resumed_from {
            true => self.on_the_way.insert(name),
            false => self.on_the_way.remove(&name),
        };
        self.snapshots.insert(name, state);
        self.ticks += 1;
        self.snapshot_used.insert(name, self.ticks);
    }

    /// Whether a snapshot of the sequence's state at `at` is one kept on the way through its
    /// prompt: at one of the regular points ([`BatcherOptions::snapshot_every`]), before the end
    /// of the prompt's last full block, and not where the request asked for one
    /// ([`Request::snapshots`]). A request that sends the prompt again, or the next turn of its
    /// conversation, resumes at the others; one on the way is of use to a request that shares
    /// less of the prompt, and to the request itself when it is put back in the waiting line.
    fn is_on_the_way(&self, sequence: &Sequence, at: usize) -> bool {
        let size = self.block_size as usize;
        let prompt = sequence.prompt_end().min(sequence.tokens.len() - sequence.generated);
        let last = (prompt.max(1) - 1) / size * size;
        at < last && !sequence.snapshots.iter().any(|&asked| asked as usize / size * size == at)
    }

    /// How many snapshots the snapshot limit holds; no bound without one.
    fn most_snapshots(&self) -> usize {
        match (self.snapshot_limit, self.cache.bytes_per_slot()) {
            (Some(limit), per) if per > 0 => limit / per,
            _ => usize::MAX,
        }
    }

    /// The name of block `block` of the sequence, from the names before it.
    fn block_name(&self, sequence: &Sequence, block: usize) -> Option<BlockName> {
        let mut parent = None;
        for i in 0..=block {
            if let Some(name) = sequence.names.get(i) {
                parent = Some(*name);
                continue;
            }
            parent = Some(self.name_after(sequence, parent, i, &sequence.cuts)?);
        }
        parent
    }

    /// The batch of `pieces`, with media embeddings borrowed from the worker.
    fn batch(&self, cx: &mut Cx<'_>, pieces: &[Piece]) -> Result<Batch> {
        let mut batch = Batch::new(self.block_size);
        for piece in pieces {
            let s = &self.running[piece.sequence];
            let range = s.cached..s.cached + piece.tokens;
            let mut bidirectional = Vec::new();
            let mut embeddings = Vec::new();
            for media in s.media.iter() {
                let (start, end) = (media.start as usize, media.start as usize + media.len as usize);
                if start >= range.end || end <= range.start {
                    continue;
                }
                if media.bidirectional {
                    bidirectional.push(start as i32..end as i32);
                }
                let rows = cx.borrow(&media.embeddings)?;
                let from = range.start.max(start);
                let to = range.end.min(end);
                let part = rows.range(0, (from - start) as i32..(to - start) as i32)?;
                embeddings.push((from - range.start, part));
            }
            // a decoding sequence's last token and the tokens proposed after it
            let proposed = s.decoding() && piece.tokens > 1;
            let read: Vec<u32>;
            let tokens = match proposed {
                true => {
                    read = [&s.tokens[s.cached..], &s.proposal[..piece.tokens - 1]].concat();
                    &read[..]
                }
                false => &s.tokens[range.clone()],
            };
            let scored = s.scored_rows(&range);
            batch.push(BatchSequence {
                tokens,
                position: s.cached as i32,
                table: &s.table,
                slot: s.slot.ok_or_else(|| Error::new("a running sequence without a slot"))?,
                fresh: s.fresh,
                sample: scored.is_none() && (proposed || range.end == s.tokens.len()),
                bidirectional: &bidirectional,
            })?;
            if let Some(rows) = scored {
                // a row for each of its positions whose scores are read
                batch.sample_last(batch.spans().len() - 1, rows)?;
            }
            batch.set_adapter(batch.spans().len() - 1, s.adapter.as_ref().map(AdapterRef::id))?;
            if !s.placements.is_empty() {
                batch.set_placements(batch.spans().len() - 1, &s.placements)?;
            }
            if self.history > 0 {
                let before = &s.tokens[s.cached.saturating_sub(self.history)..s.cached];
                batch.set_history(batch.spans().len() - 1, before)?;
            }
            if proposed {
                batch.sample_every(batch.spans().len() - 1)?;
            }
            if self.model_proposes && !proposed {
                if let Some(&next) = s.tokens.get(range.end) {
                    batch.set_next(batch.spans().len() - 1, next)?;
                }
            }
            if !s.keep_at.is_empty() {
                let after: Vec<usize> = s.keep_at.iter().map(|&at| at - s.cached).collect();
                batch.keep_state(batch.spans().len() - 1, &after)?;
            }
            for (at, rows) in embeddings {
                batch.add_embeddings(batch.spans().len() - 1, at, rows)?;
            }
        }
        Ok(batch)
    }

    /// Whether a step of `pieces` can be sent to the GPU before its tokens are needed, and the next
    /// built on them: decoding only, every sequence of the running set in it, nobody waiting to
    /// join, no request the logits hook wants, no penalties (they need the token before).
    fn can_go_ahead(&self, pieces: &[Piece]) -> bool {
        !self.hooked
            && !(self.model_proposes && self.running.iter().any(|s| s.speculate > 0))
            && self.waiting.is_empty()
            && !pieces.is_empty()
            && pieces.len() == self.running.len()
            && pieces.iter().all(|p| p.tokens == 1 && self.running[p.sequence].decoding())
            && self.running.iter().all(|s| {
                s.sampling.repetition_penalty.is_none() && s.sampling.presence_penalty.is_none() && s.slot.is_some()
            })
    }

    /// Sends a decoding step of `pieces` to the GPU and returns without waiting for it. With
    /// `after`, the step reads the token after each sequence's last, which `after` is computing.
    fn decode_ahead<M: BatchModel>(
        &mut self,
        model: &M,
        cx: &mut Cx<'_>,
        pieces: &[Piece],
        after: Option<&Array>,
    ) -> Result<Ahead> {
        let shift = after.is_some() as usize;
        if self.has_state && after.is_none() {
            let making: Vec<(usize, usize)> = pieces
                .iter()
                .filter(|p| self.running[p.sequence].ends_block(0, self.block_size as usize))
                .map(|p| (p.sequence, self.running[p.sequence].cached + 1))
                .collect();
            self.make_snapshot_room(&making)?;
        }
        let mut batch = Batch::new(self.block_size);
        for piece in pieces {
            let s = &self.running[piece.sequence];
            batch.push(BatchSequence {
                tokens: &s.tokens[s.cached..s.cached + 1],
                position: (s.cached + shift) as i32,
                table: &s.table,
                slot: s.slot.ok_or_else(|| Error::new("a running sequence without a slot"))?,
                fresh: s.fresh,
                sample: true,
                bidirectional: &[],
            })?;
            batch.set_adapter(batch.spans().len() - 1, s.adapter.as_ref().map(AdapterRef::id))?;
            if !s.placements.is_empty() {
                batch.set_placements(batch.spans().len() - 1, &s.placements)?;
            }
            if self.history > 0 {
                // of a step built on the tokens of the step before, the token that step reads
                // is the last before this one's
                let end = s.cached + shift;
                let before = &s.tokens[end.saturating_sub(self.history)..end];
                batch.set_history(batch.spans().len() - 1, before)?;
            }
        }
        if let Some(tokens) = after {
            batch.set_token_array(tokens.astype(Dtype::Int32)?);
        }
        let logits = {
            let mut view = self.cache.view(&batch)?;
            model.forward(cx, &batch, &mut view)?
        };
        if logits.shape().first() != Some(&(pieces.len() as i32)) {
            return Err(Error::new(format!(
                "the model gave logits of shape {:?} for {} sampling sequences",
                logits.shape(),
                pieces.len()
            )));
        }
        let rows: Vec<Row<'_>> = pieces
            .iter()
            .map(|p| {
                let s = &self.running[p.sequence];
                Row { sampling: &s.sampling, index: (s.tokens.len() + shift) as u64, seen: &[] }
            })
            .collect();
        let tokens = sample(&logits, &rows)?;
        // no more snapshots than the snapshot limit holds. Those of a step built on the tokens of
        // the step before are taken once that step has been read, which may end the sequence
        // ([`Engine::take_deferred`])
        let most = self.most_snapshots();
        let (mut snapshots, mut deferred) = (Vec::new(), Vec::new());
        for piece in pieces {
            let s = &self.running[piece.sequence];
            let ends = snapshots.len() + deferred.len() < most && s.ends_block(shift, self.block_size as usize);
            match (self.has_state && ends, s.slot) {
                (true, Some(_)) if after.is_some() => deferred.push((s.id, s.cached + shift + 1)),
                (true, Some(slot)) => snapshots.push((s.id, s.cached + shift + 1, self.cache.read_state(slot)?)),
                _ => {}
            }
        }
        // not the attention pools: held by this evaluation while the next step is built, each
        // would be copied by it instead of written in place
        let mut arrays = self.cache.state_arrays();
        arrays.push(&tokens);
        arrays.extend(snapshots.iter().flat_map(|(_, _, state)| state.iter()));
        async_eval(&arrays)?;
        for piece in pieces {
            self.running[piece.sequence].fresh = false;
        }
        Ok(Ahead { ids: pieces.iter().map(|p| self.running[p.sequence].id).collect(), tokens, snapshots, deferred })
    }

    /// The next decoding step on the tokens `ahead` is computing, if the running set is still
    /// the one of `ahead` and every sequence has a block for the position after.
    fn step_ahead<M: BatchModel>(&mut self, model: &M, cx: &mut Cx<'_>, ahead: &Ahead) -> Result<Option<Ahead>> {
        if !self.waiting.is_empty() || self.hooked || self.running.len() != ahead.ids.len() {
            return Ok(None);
        }
        if self.host_ids {
            // the model reads the ids of its step on the host: those of the next step are the
            // tokens `ahead` is computing
            return Ok(None);
        }
        // a proposer is asked with the tokens of the step before, once they are read: with
        // adaptive speculation only when proposals would be asked for
        let mut passing = Vec::new();
        if self.speculating() && self.running.iter().any(|s| s.speculate > 0) {
            if !self.speculation.as_ref().is_some_and(|s| s.adaptive) {
                return Ok(None);
            }
            passing = self.asking();
            match self.choose(&passing) {
                Some(chosen) if chosen.iter().any(|&most| most > 0) => return Ok(None),
                Some(_) => {}
                None => passing.clear(),
            }
        }
        if !self.loading.is_empty() || self.asked.request.lock().unwrap_or_else(PoisonError::into_inner).is_some() {
            // prefixes read from the disk to install, or memory to give back, first
            return Ok(None);
        }
        // the order of the rows of `ahead`
        let mut pieces = Vec::new();
        for id in &ahead.ids {
            let Some(index) = self.running.iter().position(|s| s.id == *id) else { return Ok(None) };
            pieces.push(Piece { sequence: index, tokens: 1 });
        }
        if !self.can_go_ahead(&pieces) {
            return Ok(None);
        }
        for piece in &pieces {
            // the last token and the one after it
            if !matches!(self.reserve(piece.sequence, 2)?, Reserved::Yes) {
                return Ok(None);
            }
        }
        match self.decode_ahead(model, cx, &pieces, Some(&ahead.tokens)) {
            Ok(next) => {
                self.stats.ahead += 1;
                for (i, _) in passing {
                    self.running[i].record.passed();
                }
                Ok(Some(next))
            }
            Err(error) if error.is_cancelled() => Err(error),
            Err(_) => Ok(None),
        }
    }

    /// Takes the snapshots that `ahead`, a step built on the tokens of the step before it, makes
    /// at the ends of blocks, now that the step before has been read: had it ended a sequence,
    /// the snapshot of its generated tokens before would stay, `ahead` reading a token after the
    /// end. Each lets go of the one it replaces first ([`Engine::make_snapshot_room`]). The state
    /// is the one `ahead` computes, still in the pools: no step after it has been built.
    fn take_deferred(&mut self, ahead: &mut Ahead) -> Result<()> {
        let mut making = Vec::new();
        for (id, at) in std::mem::take(&mut ahead.deferred) {
            let Some(index) = self.running.iter().position(|s| s.id == id) else { continue };
            let s = &self.running[index];
            if s.decoding() && s.cached + 1 == at && s.slot.is_some() {
                making.push((index, at));
            }
        }
        if making.is_empty() {
            return Ok(());
        }
        self.make_snapshot_room(&making)?;
        let mut taken = Vec::new();
        for &(index, at) in making.iter().take(self.most_snapshots()) {
            let s = &self.running[index];
            let slot = s.slot.ok_or_else(|| Error::new("a running sequence without a slot"))?;
            taken.push((s.id, at, self.cache.read_state(slot)?));
        }
        async_eval(&taken.iter().flat_map(|(_, _, state)| state.iter()).collect::<Vec<_>>())?;
        ahead.snapshots.extend(taken);
        Ok(())
    }

    /// Reads the tokens of a step sent ahead and hands them out, for the sequences of it still
    /// running.
    fn settle(&mut self, ahead: Ahead) -> Result<()> {
        let read = match ahead.tokens.to_vec::<u32>() {
            Ok(read) => read,
            Err(error) if error.is_cancelled() => return Err(error),
            Err(error) => {
                self.fail_running(&error);
                return Ok(());
            }
        };
        let mut pieces = Vec::new();
        let mut tokens = Vec::new();
        for (id, token) in ahead.ids.iter().zip(read) {
            let Some(index) = self.running.iter().position(|s| s.id == *id) else { continue };
            if !self.running[index].decoding() {
                continue;
            }
            pieces.push(Piece { sequence: index, tokens: 1 });
            tokens.push(token);
        }
        // the token that ends the block is the one this step read: known since the step before
        for (id, at, state) in ahead.snapshots {
            let Some(index) = self.running.iter().position(|s| s.id == id) else { continue };
            let s = &self.running[index];
            if s.decoding() && s.cached + 1 == at {
                self.keep_snapshot(index, at, state);
            }
        }
        self.finish_step(&pieces, &tokens, Vec::new())
    }

    /// After the step: positions counted, full blocks named, tokens handed out, finished sequences
    /// let go of. A piece with proposed tokens has a token per token it read: the sequence gets
    /// them up to and including the first that is not the proposed token after it, and only the
    /// positions of the tokens it got stay in its cache; `kept` has the states the model kept
    /// inside such pieces.
    fn finish_step(&mut self, pieces: &[Piece], tokens: &[u32], kept: Vec<Kept>) -> Result<()> {
        let size = self.block_size as usize;
        let mut tokens = tokens.iter();
        let proposed_next = std::mem::take(&mut self.proposed_next);
        let mut proposed_state_next = std::mem::take(&mut self.proposed_state_next);
        let proposed_chance_next = std::mem::take(&mut self.proposed_chance_next);
        let mut row = 0;
        let mut ended: Vec<(usize, std::result::Result<Finish, Error>)> = Vec::new();
        // snapshots at block ends among accepted positions, and whether a state was put back
        let mut snapshots: Vec<(usize, usize, Vec<Array>)> = Vec::new();
        let mut restored = false;
        // snapshots at the end of spans whose state the model settled, evaluated with the step
        let mut settled: Vec<(usize, usize, Vec<Array>)> = Vec::new();
        for piece in pieces {
            let index = piece.sequence;
            let s = &self.running[index];
            let proposed = match s.decoding() && piece.tokens > 1 {
                true => piece.tokens - 1,
                false => 0,
            };
            let samples = s.score.is_none() && (proposed > 0 || s.cached + piece.tokens == s.tokens.len());
            // what the sequence gets
            let mut out: Vec<u32> = Vec::new();
            let (mut held, mut held_state, mut held_chance) = (None, None, None);
            if samples {
                let picked: Vec<u32> = tokens.by_ref().take(1 + proposed).copied().collect();
                if picked.len() != 1 + proposed {
                    return Err(Error::new("fewer tokens than sampling sequences"));
                }
                let accepted = (0..proposed).take_while(|&i| picked[i] == s.proposal[i]).count();
                out.extend(&picked[..=accepted]);
                // what the model proposed to follow the last token the sequence gets
                held = proposed_next.get(row + accepted).copied().flatten();
                held_state = proposed_state_next.get_mut(row + accepted).and_then(Option::take);
                held_chance = proposed_chance_next.get(row + accepted).copied().flatten();
                row += 1 + proposed;
                if proposed > 0 {
                    self.stats.verified += 1;
                    self.stats.proposed += proposed as u64;
                    self.stats.accepted += accepted as u64;
                    self.proposals.accepted_by[accepted.min(16)] += 1;
                }
            }
            let s = &mut self.running[index];
            // of the proposer's tokens only: those the hook expected are not its doing
            let own = s.own.min(proposed);
            if own > 0 {
                s.record.checked(own, (out.len() - 1).min(own));
            }
            let before = s.cached;
            let mut finish = None;
            let mut handed = 0;
            for &token in &out {
                s.tokens.push(token);
                s.generated += 1;
                handed += 1;
                s.send(Event::Token(token));
                let generated = &s.tokens[s.tokens.len() - s.generated..];
                if s.stop.iter().any(|stop| !stop.is_empty() && generated.ends_with(stop)) {
                    finish = Some(Finish::Stop);
                } else if s.generated >= s.max_tokens as usize {
                    finish = Some(Finish::Length);
                }
                if finish.is_some() {
                    break;
                }
            }
            // of proposed tokens, the positions of those handed out stay: the last token handed
            // out is the one the next step reads
            let read = if proposed > 0 { handed } else { piece.tokens };
            s.cached += read;
            s.fresh = false;
            s.read = true;
            s.snapshot_at = None;
            s.keep_at.clear();
            s.proposal.clear();
            s.own = 0;
            s.held = held;
            s.held_state = held_state;
            s.held_chance = held_chance;
            // name the blocks that are full now
            loop {
                let s = &self.running[index];
                let named = s.names.len();
                if (named + 1) * size > s.cached {
                    break;
                }
                // with `exact_resume`, only what was read as a prompt is found again: what a
                // sequence computed as it generated is rounded as a prompt's pieces are not
                if self.exact_resume && (named + 1) * size > s.tokens.len() - s.generated {
                    break;
                }
                // of a sequence that scores, the blocks of the prompt: what it reads after it
                // is not kept for later requests
                if s.score.is_some() && (named + 1) * size > s.prompt_end() {
                    break;
                }
                let Some(name) = self.block_name(s, named) else { break };
                let (block, parent) = (s.table[named], s.names.last().copied());
                if self.cache.name(block).is_none() {
                    self.cache.set_name(block, name);
                }
                if let Some(parent) = parent {
                    self.parents.insert(name, parent);
                }
                self.running[index].names.push(name);
            }
            if let Some(finish) = &finish {
                ended.push((index, Ok(finish.clone())));
            }
            if self.running[index].score.is_some() {
                // at the end of the prompt, the request's other continuations start from here
                if let Err(error) = self.branch(index) {
                    ended.push((index, Err(error)));
                } else if self.running[index].cached == self.running[index].tokens.len() {
                    // it has read all it scores: its values were sent with the step
                    ended.push((index, Ok(Finish::Length)));
                }
            }
            if proposed == 0 || !self.has_state {
                continue;
            }
            // the state as it was after the last token that stays: the step's own after all of
            // them, or one the model kept inside the span
            let Some(slot) = self.running[index].slot else { continue };
            let at = before + read;
            if self.settles {
                // the state is that after the last token that stays already
                // (`BatchModel::settle_state`); one at the span's end, taken with the step, is a
                // snapshot where every token stayed
                if read == piece.tokens && self.most_snapshots() > 0 {
                    if let Some(k) = kept.iter().find(|k| k.0 == slot && k.1 == at) {
                        settled.push((index, at, k.2.clone()));
                    }
                }
                continue;
            }
            let state_at = |engine: &Engine, at: usize| -> Result<Vec<Array>> {
                match at == before + piece.tokens {
                    true => engine.cache.read_state(slot),
                    false => kept
                        .iter()
                        .find(|k| k.0 == slot && k.1 == at)
                        .map(|k| k.2.clone())
                        .ok_or_else(|| Error::new(format!("the model kept no state at position {at} of a span"))),
                }
            };
            // a snapshot at the last end of a block among the positions that stay
            let block_end = at / size * size;
            let snapshot = match block_end > before && self.most_snapshots() > 0 {
                true => state_at(self, block_end).map(Some),
                false => Ok(None),
            };
            let put_back = match read < piece.tokens && finish.is_none() {
                true => state_at(self, at).and_then(|state| self.cache.write_state(slot, &state)).map(|_| true),
                false => Ok(false),
            };
            match (snapshot, put_back) {
                (Ok(snapshot), Ok(put_back)) => {
                    restored |= put_back;
                    snapshots.extend(snapshot.map(|state| (index, block_end, state)));
                }
                (Err(error), _) | (_, Err(error)) => {
                    ended.retain(|(ended, _)| *ended != index);
                    ended.push((index, Err(error)));
                }
            }
        }
        drop(kept);
        if restored || !snapshots.is_empty() {
            let mut arrays = self.cache.state_arrays();
            arrays.extend(snapshots.iter().flat_map(|(_, _, state)| state.iter()));
            eval_all(&arrays)?;
        }
        for (index, at, state) in snapshots.into_iter().chain(settled) {
            self.keep_snapshot(index, at, state);
        }
        // from the back, so the indices stay right
        ended.sort_by_key(|&(index, _)| std::cmp::Reverse(index));
        for (index, finish) in ended {
            let sequence = self.running.remove(index);
            let sequence = self.let_go(sequence);
            self.tell_ended(&sequence);
            match finish {
                // a scoring request ends with the last of its values
                Ok(_) if sequence.score.is_some() => {}
                Ok(finish) => sequence.send(Event::End(finish)),
                Err(error) => sequence.send(Event::Failed(error)),
            }
        }
        let upkeep = Instant::now();
        self.prune_snapshots();
        let trimmed = self.trim();
        self.upkeep += upkeep.elapsed();
        trimmed
    }

    /// For running sequence `index` of a scoring request that has just read the end of the
    /// prompt, with continuations still to be read from there ([`Score::branches`]): a sequence
    /// for each joins the waiting line, to start from what this one leaves at the end of the
    /// prompt ([`Fork`]): the names of its full blocks, a copy of its last block when that is
    /// not full, and of its state. The copies are buffers of their own, computed here.
    fn branch(&mut self, index: usize) -> Result<()> {
        let size = self.block_size as usize;
        let s = &self.running[index];
        let Some(score) = s.score.as_ref().filter(|score| !score.branches.is_empty() && s.cached == score.prompt)
        else {
            return Ok(());
        };
        let at = score.prompt;
        let slot = s.slot.ok_or_else(|| Error::new("a running sequence without a slot"))?;
        let names = s.names.get(..at / size).ok_or_else(|| Error::new("a prompt's blocks without their names"))?;
        let partial = match at % size {
            0 => None,
            _ => Some(self.cache.read_blocks(&[s.table[at / size]])?),
        };
        let state = match self.has_state {
            true => self.cache.read_state(slot)?,
            false => Vec::new(),
        };
        eval_all(&partial.iter().flatten().chain(&state).collect::<Vec<_>>())?;
        // each array of a block as `PagedCache::write_blocks` takes it
        let partial =
            partial.map(|arrays| arrays.iter().map(|a| a.at(0, 0)).collect::<Result<Vec<_>>>()).transpose()?;
        let fork = Rc::new(Fork { at, names: names.to_vec(), partial, state });
        let inbox = self.inbox.upgrade().ok_or_else(|| Error::new("the batcher's handles are gone"))?;
        let s = &mut self.running[index];
        let branches = s.score.as_mut().map(|score| std::mem::take(&mut score.branches)).unwrap_or_default();
        let s = &self.running[index];
        let mut waiting = Vec::new();
        for (continuation, tokens) in branches {
            let id = inbox.next_id.fetch_add(1, Ordering::Relaxed);
            let read = [&s.tokens[..at], &tokens[..tokens.len() - 1]].concat();
            let mut sequence = Sequence::new(id, read, s.events.clone(), s.cancel.clone(), s.submitted);
            sequence.priority = s.priority;
            sequence.salt = s.salt;
            sequence.media = s.media.clone();
            sequence.placements = s.placements.clone();
            sequence.adapter = s.adapter.clone();
            sequence.snapshots = s.snapshots.clone();
            // what it starts from is in memory, or it reads the prompt as a request does
            sequence.tried_disk = true;
            sequence.score = Some(Score {
                prompt: at,
                from: at,
                targets: (1..tokens.len()).map(|i| vec![(continuation, i, tokens[i])]).collect(),
                branches: Vec::new(),
                fork: Some(fork.clone()),
            });
            waiting.push(sequence);
        }
        self.waiting.extend(waiting);
        Ok(())
    }

    /// Ends every running sequence with the error of a failed step.
    fn fail_running(&mut self, error: &Error) {
        for sequence in std::mem::take(&mut self.running) {
            let sequence = self.let_go(sequence);
            self.tell_ended(&sequence);
            sequence.send(Event::Failed(error.clone()));
        }
    }

    /// Forgets the snapshots of blocks the cache no longer has: a cached block taken by an
    /// allocation loses its name, and its snapshot is of no use from then on.
    fn prune_snapshots(&mut self) {
        let forgotten = self.cache.forgotten();
        if !self.branched.is_empty() {
            let snapshots = &self.snapshots;
            self.branched.retain(|name| snapshots.contains_key(name));
        }
        if !self.on_the_way.is_empty() {
            let snapshots = &self.snapshots;
            self.on_the_way.retain(|name| snapshots.contains_key(name));
        }
        if forgotten != self.parents_checked {
            let cache = &self.cache;
            self.parents.retain(|name, _| cache.contains(name));
            self.parents_checked = forgotten;
        }
        if forgotten != self.snapshots_checked {
            let cache = &self.cache;
            self.snapshots.retain(|name, _| cache.contains(name));
            let snapshots = &self.snapshots;
            self.snapshot_used.retain(|name, _| snapshots.contains_key(name));
            self.snapshots_checked = forgotten;
        }
    }

    /// Before a step that keeps snapshots of the state at `making` (running sequence, position;
    /// those at the ends of pieces first, as the step takes them), lets go of what keeping them
    /// lets go of after it, so that the step does not hold both: the snapshot of generated
    /// tokens that each one in generated tokens replaces, and what is kept beyond
    /// [`BatcherOptions::snapshot_limit`] and [`BatcherOptions::cache_limit`] with them counted,
    /// the least recently used first, as [`Engine::trim`] does after the step.
    fn make_snapshot_room(&mut self, making: &[(usize, usize)]) -> Result<()> {
        if making.is_empty() || !self.has_state {
            return Ok(());
        }
        let count = making.len().min(self.most_snapshots());
        // what goes for them is the same arrays as they are: MLX's cache keeps its buffers for
        // them, rather than giving them back and making new ones
        self.hold_in_mlx_cache(count * self.cache.bytes_per_slot())?;
        // the snapshots on the way through these prompts are stood in for by the ones to come
        let size = self.block_size as usize;
        for &(index, at) in &making[..count] {
            let before = self.running[index].names.iter().take((at / size).saturating_sub(1));
            self.standing.extend(before.filter(|name| self.on_the_way.contains(*name)));
        }
        // those in generated tokens are at the ends of pieces, the first ones taken
        for &(index, at) in &making[..count] {
            let s = &mut self.running[index];
            if at > s.tokens.len() - s.generated {
                if let Some(before) = s.generated_snapshot.take() {
                    self.snapshots.remove(&before);
                    self.snapshot_used.remove(&before);
                }
            }
        }
        // and so are those the step takes on the way to a later one of its own: nothing goes
        // for them here, and the trim after the step lets go of them first
        let taken = &making[..count];
        let passed = |&&(index, at): &&(usize, usize)| {
            self.is_on_the_way(&self.running[index], at)
                && taken.iter().any(|&(other, later)| other == index && later > at)
        };
        let room = (count - taken.iter().filter(passed).count()) * self.cache.bytes_per_slot();
        let upkeep = Instant::now();
        let trimmed = self.trim_with(room);
        self.upkeep += upkeep.elapsed();
        self.standing.clear();
        trimmed
    }

    /// Bytes kept for later requests: the cached blocks and the snapshots.
    fn kept_bytes(&self) -> usize {
        self.cache.cached() * self.cache.bytes_per_block() + self.snapshots.values().map(|s| bytes_of(s)).sum::<usize>()
    }

    /// Gives back the least recently used cached blocks and their snapshots: what is kept beyond
    /// [`BatcherOptions::cache_limit`], and as much as the budget's total is over its limit. The
    /// blocks go back to the pools' free blocks; the pools shrink when the batcher is idle or the
    /// budget asks. With a disk tier, what is given back is sent to it first.
    fn trim(&mut self) -> Result<()> {
        self.trim_with(0)
    }

    /// [`Engine::trim`] with room for `incoming` more bytes of snapshots, which a step is about to
    /// make; the budget's part is left to the trim after the step.
    fn trim_with(&mut self, incoming: usize) -> Result<()> {
        let per_block = self.cache.bytes_per_block();
        // what leaves memory here, the least recently used first
        let mut blocks: Vec<(u32, BlockName)> = Vec::new();
        let mut states: Vec<(BlockName, Vec<Array>)> = Vec::new();
        if let Some(limit) = self.snapshot_limit {
            let mut kept: usize = self.snapshots.values().map(|s| bytes_of(s)).sum::<usize>() + incoming;
            while kept > limit {
                let Some((name, snapshot)) = self.drop_oldest_snapshot() else { break };
                kept = kept.saturating_sub(bytes_of(&snapshot));
                states.push((name, snapshot));
            }
        }
        let limit_from = states.len();
        if let Some(limit) = self.cache_limit {
            let mut kept = self.kept_bytes() + incoming;
            while kept > limit {
                // the snapshots on the way through prompts first, when they are enough
                let on_the_way = self.give_on_the_way(kept - limit);
                if !on_the_way.is_empty() {
                    kept = kept.saturating_sub(on_the_way.iter().map(|(_, state)| bytes_of(state)).sum());
                    states.extend(on_the_way);
                    continue;
                }
                // before a cached block that ends at a snapshot, the snapshots that one stands
                // in for, when they are enough
                let stood_in_for = self.stood_in_for(kept - limit);
                if !stood_in_for.is_empty() {
                    for name in stood_in_for {
                        self.snapshot_used.remove(&name);
                        if let Some(snapshot) = self.snapshots.remove(&name) {
                            kept = kept.saturating_sub(bytes_of(&snapshot));
                            states.push((name, snapshot));
                        }
                    }
                    continue;
                }
                // cached blocks first, with their snapshots; then the snapshots of blocks that
                // running sequences hold, which are kept for later requests too
                match self.cache.evict(1).pop() {
                    Some((block, name)) => {
                        kept = kept.saturating_sub(per_block);
                        blocks.push((block, name));
                        if let Some(snapshot) = self.snapshots.remove(&name) {
                            kept = kept.saturating_sub(bytes_of(&snapshot));
                            states.push((name, snapshot));
                        }
                    }
                    None => match self.drop_oldest_snapshot() {
                        Some((name, snapshot)) => {
                            kept = kept.saturating_sub(bytes_of(&snapshot));
                            states.push((name, snapshot));
                        }
                        None => break,
                    },
                }
            }
        }
        // what the disk tier has not the room for of what the limit took stays in memory instead
        self.keep_beyond_room(&mut blocks, &mut states, limit_from);
        if let (Some(account), 0) = (&self.account, incoming) {
            account.set(self.held_bytes());
            // what is on its way to the disk goes without anything more being given back
            let mut over = account.excess().saturating_sub(self.spilling_bytes());
            if over > 0 {
                self.put_back_held();
            }
            let (blocks_before, states_before) = (blocks.len(), states.len());
            // only the snapshots free memory at once; the blocks stay in the pools until they shrink
            while over > 0 {
                let on_the_way = self.give_on_the_way(over);
                if !on_the_way.is_empty() {
                    over = over.saturating_sub(on_the_way.iter().map(|(_, state)| bytes_of(state)).sum());
                    states.extend(on_the_way);
                    continue;
                }
                match self.cache.evict(1).pop() {
                    Some((block, name)) => {
                        blocks.push((block, name));
                        if let Some(snapshot) = self.snapshots.remove(&name) {
                            over = over.saturating_sub(bytes_of(&snapshot));
                            states.push((name, snapshot));
                        }
                    }
                    None => match self.drop_oldest_snapshot() {
                        Some((name, snapshot)) => {
                            over = over.saturating_sub(bytes_of(&snapshot));
                            states.push((name, snapshot));
                        }
                        None => break,
                    },
                }
            }
            self.snapshots_checked = self.cache.forgotten();
            let (gone, dropped) = (blocks.len() - blocks_before, &states[states_before..]);
            self.stats.reclaimed_blocks += gone as u64;
            self.stats.reclaimed_snapshots += dropped.len() as u64;
            let given = gone * per_block + dropped.iter().map(|(_, state)| bytes_of(state)).sum::<usize>();
            self.stats.reclaimed_bytes += given as u64;
        }
        self.spill_evicted(blocks, &states)
    }

    /// No sequence running, waiting or being read from the disk.
    fn nothing_to_do(&self) -> bool {
        self.running.is_empty() && self.waiting.is_empty() && self.loading.is_empty()
    }

    /// Whether blocks or snapshots are kept back for the disk tier ([`Engine::keep_beyond_room`]).
    fn kept_back(&self) -> bool {
        !self.held_back.is_empty() || !self.kept_states.is_empty()
    }

    /// Blocks kept for later requests: the cached ones and those held back for the disk tier,
    /// which an allocation or the budget takes as cached ones.
    fn cached_blocks(&self) -> usize {
        self.cache.cached() + self.held_back.len()
    }

    /// Blocks held by sequences.
    fn held_blocks(&self) -> usize {
        self.cache.held().saturating_sub(self.held_back.len())
    }

    /// Bytes of the snapshots kept back for the disk tier.
    fn kept_state_bytes(&self) -> usize {
        self.kept_states.values().map(|&(bytes, _)| bytes).sum()
    }

    /// Lets go of what is kept back for the disk tier: the blocks cached again in their places,
    /// the least recently used, and the snapshots of blocks the cache still has back with the
    /// others, for the next trim or allocation to take. A snapshot whose block is gone is of no
    /// use and is dropped.
    fn put_back_held(&mut self) {
        for name in std::mem::take(&mut self.held_back) {
            self.cache.put_back(&name);
        }
        for (name, (_, state)) in std::mem::take(&mut self.kept_states) {
            match self.cache.contains(&name) {
                true => drop(self.snapshots.insert(name, state)),
                false => self.stats.unspilled += 1,
            }
        }
    }

    /// Of the blocks just evicted and the snapshots just let go of, those taken for
    /// [`BatcherOptions::cache_limit`] (the blocks, and the snapshots from `limit_from` on) that
    /// [`Engine::spill_evicted`] would leave unwritten for want of room on the way to the disk
    /// tier stay in memory, over the limit, until the writes on their way are done and the
    /// batcher is idle: the same choice of what is written now, the heads of prefixes first,
    /// nothing dropped, and no step that a request waits for made longer by what was kept
    /// back. The blocks are held as by a sequence and the snapshots kept apart from the others,
    /// so that no trim goes through them, until an allocation finds no block free or the budget
    /// asks for memory: then they are cached again, in their places, and taken first as without
    /// the tier. At most the limit's bytes are kept back, the heads of prefixes first, and a
    /// snapshot only with its block still in memory; not without a tier, nor when its write
    /// budget would not write them however long they waited.
    fn keep_beyond_room(
        &mut self,
        blocks: &mut Vec<(u32, BlockName)>,
        states: &mut Vec<(BlockName, Vec<Array>)>,
        limit_from: usize,
    ) {
        if blocks.is_empty() && states.is_empty() {
            return;
        }
        let (Some(mut room), Some(disk)) = (self.sendable(), self.disk.clone()) else { return };
        let per_block = self.cache.bytes_per_block();
        // what may be kept back besides what is already
        let mut spare = self.spill_limit.saturating_sub(self.held_back.len() * per_block + self.kept_state_bytes());
        // as `lend` picks from what `spill_evicted` sends it: the blocks used last first, and
        // then the snapshots
        let mut back = vec![false; blocks.len()];
        for (i, (_, name)) in blocks.iter().enumerate().rev() {
            if self.sent_blocks.contains(name) || disk.has(name, Part::Block) {
                continue;
            }
            match (per_block > room, per_block <= spare) {
                (false, _) => room -= per_block,
                (true, true) => {
                    back[i] = true;
                    spare -= per_block;
                }
                (true, false) => {}
            }
        }
        let mut i = 0;
        let mut held = Vec::new();
        blocks.retain(|&(block, name)| {
            i += 1;
            let back = back[i - 1] && self.cache.hold_back(block, name);
            if back {
                held.push(name);
            }
            !back
        });
        self.held_back.extend(held);
        let mut i = 0;
        states.retain_mut(|(name, state)| {
            i += 1;
            if state.is_empty() || self.sent_states.contains(name) || disk.has(name, Part::State) {
                return true;
            }
            let bytes = bytes_of(state);
            if bytes <= room {
                room -= bytes;
                return true;
            }
            let back = i > limit_from && bytes <= spare && self.cache.contains(name);
            if back {
                spare -= bytes;
                self.kept_states.insert(*name, (bytes, std::mem::take(state)));
            }
            !back
        });
    }

    /// Sends to the disk tier the blocks just evicted, which no allocation has taken yet, and the
    /// snapshots just let go of, both the least recently used first. When there is not room for
    /// all ([`BatcherOptions::spill_limit`]), the blocks used last are written first: a prefix's
    /// blocks are let go of from its end, and a file of its end is of no use without its head.
    /// The snapshots stay in their order: of a prefix, the one at its end is the one a request
    /// that sends the whole prompt again resumes from.
    fn spill_evicted(&mut self, mut blocks: Vec<(u32, BlockName)>, states: &[(BlockName, Vec<Array>)]) -> Result<()> {
        if self.disk.is_none() || (blocks.is_empty() && states.is_empty()) {
            return Ok(());
        }
        blocks.reverse();
        self.spill(&blocks, states, self.spill_room())
    }

    /// Whether a snapshot is kept at a later block of a prompt that goes through block `name`,
    /// every block between the two in memory.
    fn has_later_snapshot(&self, name: &BlockName) -> bool {
        // the blocks walked from the other snapshots already, none of which led to `name`
        let mut walked: HashSet<BlockName> = HashSet::new();
        for later in self.snapshots.keys().filter(|later| *later != name) {
            let mut block = *later;
            while let Some(parent) = self.parents.get(&block) {
                if parent == name {
                    return true;
                }
                if !self.cache.contains(parent) || !walked.insert(*parent) {
                    break;
                }
                block = *parent;
            }
        }
        false
    }

    /// When the cached block that would be let go of next ends at a snapshot: the snapshots that
    /// one stands in for, the least recently used first, as many as make up `bytes`; none when
    /// all of them together do not. They are the snapshots at earlier blocks of the same prompt,
    /// every block between still in memory, but for those a request resumed from while a later
    /// one was kept ([`BatcherOptions::cache_limit`]).
    fn stood_in_for(&self, bytes: usize) -> Vec<BlockName> {
        if self.snapshots.len() < 2 {
            return Vec::new();
        }
        let Some((_, last)) = self.cache.oldest_cached(1).pop() else { return Vec::new() };
        if !self.snapshots.contains_key(&last) {
            return Vec::new();
        }
        let mut earlier: Vec<(u64, BlockName, usize)> = Vec::new();
        let mut block = last;
        while let Some(parent) = self.parents.get(&block) {
            if !self.cache.contains(parent) {
                break;
            }
            if let (Some(snapshot), false) = (self.snapshots.get(parent), self.branched.contains(parent)) {
                let used = self.snapshot_used.get(parent).copied().unwrap_or(0);
                earlier.push((used, *parent, bytes_of(snapshot)));
            }
            block = *parent;
        }
        earlier.sort_by_key(|&(used, _, _)| used);
        let mut given = 0;
        let mut names = Vec::new();
        for (_, name, size) in earlier {
            if given >= bytes {
                break;
            }
            given += size;
            names.push(name);
        }
        match given >= bytes {
            true => names,
            false => Vec::new(),
        }
    }

    /// Lets go of the snapshot made or used least recently, whether its block is cached or held,
    /// those on the way through a prompt that a later one stands in for before the others
    /// ([`Engine::stood_in_on_the_way`]); returns it, with the name of the block it ends.
    fn drop_oldest_snapshot(&mut self) -> Option<(BlockName, Vec<Array>)> {
        let oldest = match self.stood_in_on_the_way().first() {
            Some(&(_, name, _)) => name,
            None => {
                let used = &self.snapshot_used;
                *self.snapshots.keys().min_by_key(|name| used.get(*name).copied().unwrap_or(0))?
            }
        };
        self.snapshot_used.remove(&oldest);
        self.snapshots.remove(&oldest).map(|snapshot| (oldest, snapshot))
    }

    /// The snapshots kept on the way through a prompt that a later snapshot stands in for, the
    /// least recently made first, with their bytes: those with a snapshot at a later block of a
    /// prompt through theirs, every block between the two in memory, and those the step being
    /// built is about to take such a snapshot for. A request that sends the prompt again, or the
    /// next turn of its conversation, resumes at the later one, so these go before any cached
    /// block and before any other snapshot. One a request has resumed from is not among them
    /// (it is no longer on the way), nor is the last one of a prompt that is still being read
    /// or whose end has left memory: that one is where the prompt is resumed.
    fn stood_in_on_the_way(&self) -> Vec<(u64, BlockName, usize)> {
        if self.on_the_way.is_empty() {
            return Vec::new();
        }
        // the blocks with a snapshot after them, walked back from every snapshot once
        let mut before: HashSet<BlockName> = HashSet::new();
        for later in self.snapshots.keys() {
            let mut block = *later;
            while let Some(parent) = self.parents.get(&block) {
                if !self.cache.contains(parent) || !before.insert(*parent) {
                    break;
                }
                block = *parent;
            }
        }
        let mut stood_in: Vec<(u64, BlockName, usize)> = Vec::new();
        for name in &self.on_the_way {
            if let (Some(snapshot), true) =
                (self.snapshots.get(name), before.contains(name) || self.standing.contains(name))
            {
                stood_in.push((self.snapshot_used.get(name).copied().unwrap_or(0), *name, bytes_of(snapshot)));
            }
        }
        stood_in.sort_unstable_by_key(|&(used, name, _)| (used, name));
        stood_in
    }

    /// Lets go of snapshots on the way through prompts that later ones stand in for
    /// ([`Engine::stood_in_on_the_way`]), the least recently made first, as many as make up
    /// `bytes`; none when all of them together do not: what must then go besides may be the
    /// snapshot that stands in for them, and they are where its prompt is resumed after that.
    fn give_on_the_way(&mut self, bytes: usize) -> Vec<(BlockName, Vec<Array>)> {
        let stood_in = self.stood_in_on_the_way();
        if bytes == 0 || stood_in.iter().map(|&(_, _, size)| size).sum::<usize>() < bytes {
            return Vec::new();
        }
        let mut given = 0;
        let mut states = Vec::new();
        for (_, name, size) in stood_in {
            if given >= bytes {
                break;
            }
            given += size;
            self.snapshot_used.remove(&name);
            if let Some(snapshot) = self.snapshots.remove(&name) {
                states.push((name, snapshot));
            }
        }
        states
    }

    /// Bytes the batcher holds on purpose: the pools, the snapshots, what is on its way to the
    /// disk tier, and what is counted for the step being run ([`BatcherOptions::step_reserve`]).
    fn held_bytes(&self) -> usize {
        let snapshots: usize = self.snapshots.values().map(|s| bytes_of(s)).sum::<usize>() + self.kept_state_bytes();
        self.cache.bytes() + snapshots + self.spilling_bytes() + self.reserved
    }

    /// Gives back what the budget asked for: cached blocks and their snapshots first, then, if
    /// asked to preempt, running sequences of the lowest priority, the latest first; then shrinks
    /// the pools to what is left.
    fn give_back(&mut self) -> Result<()> {
        let asked = self.asked.request.lock().unwrap_or_else(PoisonError::into_inner).take();
        let Some((bytes, level)) = asked else { return Ok(()) };
        self.give(bytes, level)
    }

    /// Lets go of about `bytes`, up to `level`, as [`Engine::give_back`] does for the budget.
    fn give(&mut self, bytes: usize, level: Level) -> Result<()> {
        self.put_back_held();
        let per_block = self.cache.bytes_per_block().max(1);
        let mut freed = 0;
        // what leaves memory here, for the disk tier
        let mut blocks: Vec<(u32, BlockName)> = Vec::new();
        let mut states: Vec<(BlockName, Vec<Array>)> = self.give_on_the_way(bytes);
        freed += states.iter().map(|(_, state)| bytes_of(state)).sum::<usize>();
        for (block, name) in self.cache.evict(bytes.saturating_sub(freed).div_ceil(per_block)) {
            freed += per_block;
            blocks.push((block, name));
            if let Some(snapshot) = self.snapshots.remove(&name) {
                freed += bytes_of(&snapshot);
                states.push((name, snapshot));
            }
        }
        // the snapshots of blocks that running sequences hold: counted as cached memory
        // (`Asked::cached`), they go before any sequence is preempted
        while freed < bytes {
            match self.drop_oldest_snapshot() {
                Some((name, snapshot)) => {
                    freed += bytes_of(&snapshot);
                    states.push((name, snapshot));
                }
                None => break,
            }
        }
        if level >= Level::Preempt {
            while freed < bytes && !self.running.is_empty() {
                let victim = (0..self.running.len())
                    .max_by_key(|&i| (self.running[i].priority.line(), self.running[i].id))
                    .unwrap_or(0);
                let held = self.running[victim].table.len();
                self.preempt(victim);
                freed += held * per_block;
                // what it held is cached now, or free
                for (block, name) in self.cache.evict(held) {
                    blocks.push((block, name));
                    if let Some(snapshot) = self.snapshots.remove(&name) {
                        states.push((name, snapshot));
                    }
                }
            }
            if self.running.is_empty() {
                // no step to run: what was counted for one goes back too
                self.reserved = 0;
            }
        }
        self.stats.reclaimed_blocks += blocks.len() as u64;
        self.stats.reclaimed_snapshots += states.len() as u64;
        let given = blocks.len() * per_block + states.iter().map(|(_, state)| bytes_of(state)).sum::<usize>();
        self.stats.reclaimed_bytes += given as u64;
        // gathered out of the pools before they shrink
        self.spill_evicted(blocks, &states)?;
        let floor = (self.cache.used() as u32).max(1);
        self.compact(floor)?;
        // told also when the pools stay as they are and only snapshots went
        if let Some(account) = &self.account {
            account.set(self.held_bytes());
        }
        Ok(())
    }

    /// Shrinks the pools to `blocks`, rounded up to a multiple of 16, and moves the sequences'
    /// tables along.
    fn compact(&mut self, blocks: u32) -> Result<()> {
        let target = blocks.div_ceil(16) * 16;
        if target >= self.cache.capacity() {
            return Ok(());
        }
        let moves: HashMap<u32, u32> = self.cache.shrink(target)?.into_iter().collect();
        // the blocks of running sequences, and those held for prefixes being read from the disk
        let tables = self.running.iter_mut().map(|s| &mut s.table).chain(self.loading.iter_mut().map(|l| &mut l.table));
        for table in tables {
            for block in table {
                if let Some(&to) = moves.get(block) {
                    *block = to;
                }
            }
        }
        eval_all(&self.cache.arrays())?;
        memory::clear_cache()?;
        if let Some(account) = &self.account {
            account.set(self.held_bytes());
        }
        Ok(())
    }

    fn publish(&mut self, inbox: &Inbox) {
        if let Some(account) = &self.account {
            account.set(self.held_bytes());
            let per_block = self.cache.bytes_per_block();
            let snapshots: usize =
                self.snapshots.values().map(|s| bytes_of(s)).sum::<usize>() + self.kept_state_bytes();
            self.asked.cached.store(self.cached_blocks() * per_block + snapshots, Ordering::SeqCst);
            // what is counted for a step goes back with the running work
            self.asked.running.store(self.held_blocks() * per_block + self.reserved, Ordering::SeqCst);
        }
        self.stats.step_reserved = self.reserved;
        self.stats.lone_piece = self.alone.as_ref().map_or(0, Chunker::size);
        self.stats.running = self.running.len();
        self.stats.waiting = self.waiting.len();
        self.stats.blocks = self.cache.capacity();
        self.stats.held = self.held_blocks();
        self.stats.cached = self.cached_blocks();
        self.stats.bytes = self.cache.bytes();
        self.stats.snapshots = self.snapshots.len() + self.kept_states.len();
        let snapshot_bytes: usize = self.snapshots.values().map(|s| bytes_of(s)).sum();
        self.stats.snapshot_bytes = snapshot_bytes + self.kept_state_bytes();
        self.stats.kept_bytes = self.cache.cached() * self.cache.bytes_per_block() + snapshot_bytes;
        self.stats.spilling_bytes = self.spilling_bytes();
        self.stats.idle_bytes = self.idle.as_ref().map_or(0, IdleState::bytes);
        *inbox.stats.lock().unwrap_or_else(PoisonError::into_inner) = self.stats.clone();
        *inbox.proposals.lock().unwrap_or_else(PoisonError::into_inner) = self.proposals.clone();
    }
}

impl Drop for Engine {
    /// The disk tier's thread reads the arrays lent to it: they are let go of only once it has.
    /// MLX's command buffers go back to the program's limit.
    fn drop(&mut self) {
        if let Some(disk) = self.disk.clone() {
            self.wait_for_spills(&disk);
        }
        if let Some((_, program)) = self.decode_buffer_megabytes {
            if self.buffer_megabytes != program {
                let _ = metal::set_command_buffer_limits(CommandBufferLimits { ops: 0, megabytes: program });
            }
        }
    }
}

enum Reserved {
    Yes,
    /// Not now: the sequence waits for a later step
    No,
    /// The running sequence of this index was taken out (preempted, or failed)
    Preempted(usize),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_is_taken_to_need_what_steps_like_it_took() {
        let mut needs = Needs::default();
        assert_eq!(needs.expect(64, 1000), None);
        // at a context of 512 to 1023 positions: steps of 64 and of 256 tokens
        needs.measured(64, 1000, 100);
        needs.measured(256, 1000, 400);
        needs.measured(256, 1000, 420);
        needs.measured(256, 900, 410);
        needs.measured(128, 800, 9999);
        // evenly between the two; beyond them along the line through them, 320 for 192 tokens
        assert_eq!(needs.expect(64, 1000), Some(100));
        assert_eq!(needs.expect(256, 512), Some(420));
        assert_eq!(needs.expect(160, 600), Some(260));
        assert_eq!(needs.expect(512, 600), Some(840));
        assert_eq!(needs.expect(448, 600), Some(735));
        assert_eq!(needs.expect(16, 600), Some(25));
        assert_eq!(needs.expect(48, 600), Some(75));
        // a longer context with nothing measured: as at the nearest shorter one; a shorter one,
        // as at the nearest longer
        assert_eq!(needs.expect(256, 1500), Some(420));
        assert_eq!(needs.expect(256, 5000), Some(420));
        assert_eq!(needs.expect(256, 10), Some(420));
        needs.measured(256, 5000, 900);
        assert_eq!(needs.expect(256, 4096), Some(900));
        assert_eq!(needs.expect(256, 6000), Some(900));
        assert_eq!(needs.expect(256, 3000), Some(420));
        assert_eq!(needs.expect(256, 100_000), Some(900));
        // a smaller step that takes more than a larger one: still between the two, and in
        // proportion beyond them
        needs.measured(32, 5000, 1000);
        assert_eq!(needs.expect(144, 5000), Some(950));
        assert_eq!(needs.expect(16, 5000), Some(500));
        assert_eq!(needs.expect(512, 5000), Some(1800));
    }

    #[test]
    fn one_measured_size_is_not_many_times_over_for_a_step_of_many_more_tokens() {
        // one short prompt: a step of 129 tokens, most of whose bytes do not grow with the tokens
        let mut needs = Needs::default();
        needs.measured(129, 129, 400);
        // a step of 2048 tokens, sixteen times as many: no more than twice what was measured,
        // also at a longer context
        assert_eq!(needs.expect(2048, 129), Some(800));
        assert_eq!(needs.expect(2048, 2048), Some(800));
        assert_eq!(needs.expect(200, 200), Some(620));
        // fewer tokens: in proportion
        assert_eq!(needs.expect(43, 43), Some(133));
        // with the long step measured, steps at its context are taken by it; and at the short
        // one, a step of as many tokens along the line through the two sizes there
        needs.measured(2048, 2048, 1400);
        assert_eq!(needs.expect(2048, 4096), Some(1400));
        needs.measured(1, 130, 300);
        assert_eq!(needs.expect(2048, 129), Some(400 + 100 * (2048 - 129) / 128));
        // the short end of a prompt, alone at its context: a full step there is taken by the
        // full steps of the nearest shorter context, a short one by the short one
        needs.measured(8, 4100, 320);
        assert_eq!(needs.expect(2048, 4200), Some(1400));
        assert_eq!(needs.expect(8, 4200), Some(320));
        assert_eq!(needs.expect(4096, 4200), Some(2800));
    }

    #[test]
    fn a_request_is_refused_by_what_is_known_of_a_step() {
        // steps of 2048 tokens: 1100 at 2048 positions, 1500 at 6144, 1160 at 8192
        let mut needs = Needs::default();
        assert_eq!(needs.at_least(2048, 2048), None);
        needs.measured(2048, 2048, 1100);
        needs.measured(2048, 4096, 1160);
        needs.measured(2048, 6144, 1500);
        // at a context not read yet a step is counted as at the nearest one, and known to need
        // the least that steps of as many tokens took at any
        assert_eq!((needs.expect(2048, 10_000), needs.at_least(2048, 10_000)), (Some(1500), Some(1100)));
        // between the contexts of two steps of a size, evenly between what they took
        assert_eq!((needs.expect(2048, 5120), needs.at_least(2048, 5120)), (Some(1330), Some(1330)));
        assert_eq!((needs.expect(2048, 4096), needs.at_least(2048, 7000)), (Some(1160), Some(1500)));
        needs.measured(2048, 8192, 1160);
        assert_eq!((needs.expect(2048, 10_000), needs.at_least(2048, 10_000)), (Some(1160), Some(1160)));
        // the short end of a prompt says nothing of a full step
        needs.measured(24, 19_128, 50);
        assert_eq!(needs.at_least(2048, 20_000), Some(1100));
        assert_eq!(needs.at_least(24, 20_000), Some(50));
        // a step not run for want of room: a step like it at that context, or at a longer one
        // under the same power of two, is known to need more than the room there was. A step
        // is counted as before
        needs.not_run(2048, 70_000, 1800);
        assert_eq!((needs.expect(2048, 70_000), needs.at_least(2048, 80_000)), (Some(1160), Some(1801)));
        assert_eq!(needs.at_least(4096, 70_000), Some(1801));
        assert_eq!(needs.at_least(1024, 80_000), Some(550));
        assert_eq!(needs.at_least(2048, 68_000), Some(1100));
        assert_eq!(needs.at_least(2048, 40_000), Some(1100));
        assert_eq!(needs.at_least(2048, 140_000), Some(1100));
        // also where steps of as many tokens were measured before it, which said less
        needs.measured(2048, 66_000, 1650);
        assert_eq!((needs.at_least(2048, 68_000), needs.at_least(2048, 80_000)), (Some(1650), Some(1801)));
        // until one like it is measured there
        needs.measured(2048, 72_000, 1700);
        assert_eq!((needs.expect(2048, 80_000), needs.at_least(2048, 80_000)), (Some(1700), Some(1700)));
    }
}
