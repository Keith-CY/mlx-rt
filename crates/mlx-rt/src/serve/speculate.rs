//! Speculative decoding: tokens proposed for a decoding sequence, checked by the model in one
//! forward pass.
use std::collections::HashMap;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::eval::eval_all;
use crate::worker::{Cx, Owned};

use super::batcher::BatchModel;
use super::budget::{Account, MemoryBudget};
use super::cache::{Batch, BatchSequence, HeldState, PagedCache};

/// A decoding sequence a [`Proposer`] is asked about.
#[derive(Clone, Debug)]
pub struct Ask<'a> {
    /// [`Generation::id`](super::Generation::id) of the request
    pub request: u64,
    /// The sequence so far: the prompt, then what has been generated. The last of them is the
    /// token the model reads next.
    pub tokens: &'a [u32],
    /// How many of `tokens` are the prompt
    pub prompt: usize,
    /// The most tokens that will be checked: more are dropped
    pub most: usize,
}

/// Proposes the next tokens of decoding sequences, for the [`Batcher`](super::Batcher) to check
/// ([`Speculation`]).
///
/// Whatever a proposer gives, a request's tokens are those it gets without one: a proposed token
/// is handed out only if it is the token the model picks at that place. A proposer decides how
/// many forward passes a request takes, not what comes out of them.
///
/// Called on the batcher's worker, inside the batcher's step: the time it takes is time every
/// request of the batcher waits.
pub trait Proposer: Send + 'static {
    /// For each of `asks`, in order, the tokens expected to follow its sequence: up to
    /// [`Ask::most`] of them, none when there is nothing to propose. An error ends speculation
    /// for this step only; the sequences decode as without a proposer.
    fn propose(&mut self, cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>>;

    /// The requests of these ids are no longer decoding (ended, cancelled, failed or put back in
    /// the waiting line): what was kept for them can go. A request put back in the waiting line
    /// is asked about again, under the same id, once it has read its prompt again.
    fn ended(&mut self, _cx: &mut Cx<'_>, _requests: &[u64]) {}

    /// Whether the proposer gave the request of this id nothing in its last call because it
    /// is still reading the request's tokens (a draft model behind on a long prompt), and will
    /// propose once it has: an adaptive batcher does not count that against its proposals.
    /// False by default.
    fn reading(&mut self, _cx: &mut Cx<'_>, _request: u64) -> bool {
        false
    }
}

/// Speculative decoding in a [`Batcher`](super::Batcher): [`BatcherOptions::speculation`].
///
/// At each step the proposer is asked for the next tokens of the decoding sequences whose
/// requests allow it ([`Request::speculate`](super::Request::speculate)). A sequence with
/// proposed tokens reads its last token and the proposed ones in this step, as one span that
/// samples at every token ([`Span::every`](super::Span::every)); the token picked at each is
/// compared with the proposed token after it, and the sequence gets the tokens up to and
/// including the first that differs: one forward pass for up to `1 + proposed` tokens.
///
/// Promised: a proposed token is handed out only if it is the token picked at its place, so a
/// request's tokens are those it gets without speculation, with the same sampling and seed,
/// wherever the model's scores are the same. They are rounded otherwise in a step with
/// proposed tokens: it has more rows (the batcher's own reservation for products whose kernel
/// depends on the number of rows of a step), and a model's layers with a state read the span
/// as a piece of several tokens. Where a real model's two best tokens are within that
/// rounding, the other can be picked, and the text goes on from it; with exact arithmetic
/// every token is the same. A draw depends on the seed and the token's index
/// alone, so the token picked at a place is the same whether the place is read alone or behind
/// proposed tokens: sampled output is checked token by token like greedy output, not by a
/// rejection rule on probabilities.
///
/// The positions of proposed tokens that were not accepted stay in the sequence's own last
/// blocks, beyond its length, and are written over by the tokens that come instead. A block is
/// named, shared, kept for later requests or written to the disk tier only once it is full of
/// accepted positions; the state of layers that keep one per sequence is set to what it was
/// after the last accepted token, and snapshots are taken of accepted positions only. A model
/// that settles its state ([`BatchModel::settle_state`](super::BatchModel::settle_state)) does
/// that in the step itself, from a number of accepted tokens computed with the step's tokens, in
/// the same evaluation; its spans end at the end of a block at the latest, where the span's own
/// state is the snapshot when every proposed token is accepted. For one that keeps its state
/// inside a span ([`BatchModel::keeps_state_inside`](super::BatchModel::keeps_state_inside)),
/// the state after every token of the span is kept and the one after the last accepted token
/// written back after the step.
///
/// Not speculated: requests with `speculate` zero; a batcher with a
/// [`LogitsHook`](super::LogitsHook) (a hook sees every token before the next is picked); a model
/// with per-sequence state that neither settles it nor keeps it inside a span.
pub struct Speculation {
    pub proposer: Box<dyn Proposer>,
    /// The most proposed tokens one sequence reads in a step, whatever its request asks for: 16
    /// by default
    pub max_tokens: usize,
    /// The most proposed tokens a step reads over all its sequences, the most urgent requests
    /// served first and those of one priority in turn: 32 by default. They come out of the
    /// step's tokens ([`BatcherOptions::step`](super::BatcherOptions::step)): a step with
    /// proposed tokens reads that many fewer prompt tokens. While some request is reading its
    /// prompt, a step reads no more proposed tokens than half of what it has for prompts once
    /// every decoding sequence has its one token: the proposals of one request slow the reading
    /// of another's prompt to half at worst, however small the step is.
    pub step_tokens: usize,
    /// Whether proposals are asked for only where they are expected to pay (true by default);
    /// otherwise every step asks for as many as the bounds allow.
    ///
    /// A step with proposed tokens costs more than a plain one: its rows, the proposer's time,
    /// and it is not sent before the step before it is read (a plain decoding step is, so that
    /// building it costs no time), nor is the step after it. With this, the batcher measures
    /// what plain steps and steps with proposed tokens cost by their size, and the proposer's
    /// time apart, keeps per request what share of its proposed tokens were accepted lately and
    /// how often the proposer gave any, and asks for proposals only when the tokens expected
    /// per second are 5% more than those of the plain step, and no request's expected rate of
    /// tokens falls below 95% of what the plain step gives it: one request's proposals do not
    /// slow the others. Nothing is proposed while a prompt is read. A request whose proposals
    /// were not worth asking for is asked again as at the start after 16 steps, then after
    /// twice as many as long as those tries fail, up to 256. The tokens are the same either
    /// way.
    pub adaptive: bool,
}

impl Speculation {
    /// With this proposer, the default bounds, adaptive.
    pub fn new(proposer: impl Proposer) -> Speculation {
        Speculation { proposer: Box::new(proposer), max_tokens: 16, step_tokens: 32, adaptive: true }
    }
}

/// Proposals looked up in the sequence itself, with no second model: when the last tokens of a
/// sequence occurred in it before, what followed them then is proposed to follow them now
/// (prompt lookup decoding). Of use where the output repeats the input: quoting a document,
/// editing code, extraction; of none in free text, where little is proposed and less accepted.
///
/// The longest run of last tokens between `min_ngram` and `max_ngram` that occurs earlier in the
/// sequence (prompt and generated tokens alike) is taken, at its latest occurrence that has
/// something after it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptLookup {
    /// The most last tokens matched: 3 by default
    pub max_ngram: usize,
    /// The fewest: 3 by default. With 2, text that counts or lists proposes at many places what
    /// is not accepted; with 1, any token seen before proposes what followed it.
    pub min_ngram: usize,
}

impl Default for PromptLookup {
    fn default() -> PromptLookup {
        PromptLookup { max_ngram: 3, min_ngram: 3 }
    }
}

impl PromptLookup {
    /// What followed the latest earlier occurrence of the last tokens of `tokens`: up to `most`
    /// tokens, none without an occurrence.
    pub fn lookup<'a>(&self, tokens: &'a [u32], most: usize) -> &'a [u32] {
        let len = tokens.len();
        let longest = self.max_ngram.min(len.saturating_sub(1));
        for n in (self.min_ngram.max(1)..=longest).rev() {
            let suffix = &tokens[len - n..];
            // the latest occurrence that ends before the sequence does
            for start in (0..len - n).rev() {
                if &tokens[start..start + n] == suffix {
                    let after = start + n;
                    return &tokens[after..len.min(after + most)];
                }
            }
        }
        &[]
    }
}

impl Proposer for PromptLookup {
    fn propose(&mut self, _cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        Ok(asks.iter().map(|ask| self.lookup(ask.tokens, ask.most).to_vec()).collect())
    }
}

/// How a [`Draft`] keeps its model's cache.
#[derive(Clone)]
pub struct DraftOptions {
    /// Positions per block of the draft model's cache: 32 by default
    pub block_size: i32,
    /// Blocks made at the start, and the most the pools grow to (by a quarter at a time): 64 and
    /// 4096 by default. A request whose sequence has no blocks left gets no proposals.
    pub blocks: u32,
    pub max_blocks: u32,
    /// The most requests the draft model keeps a cache for at once: 16 by default. Beyond them a
    /// request gets no proposals.
    pub max_sequences: usize,
    /// The most tokens of one request the draft model reads in one call before it proposes: 256
    /// by default. A request further behind (its prompt, at its first steps) has that many read
    /// per step and gets no proposals until the draft model has caught up: no step of the
    /// batcher waits for the draft model to read a whole prompt.
    pub catch_up: usize,
    /// The budget the draft model's weights and pools are counted in (they are not given back on
    /// request: the pools are bounded by `max_blocks`). `None` by default.
    pub budget: Option<MemoryBudget>,
}

impl Default for DraftOptions {
    fn default() -> DraftOptions {
        DraftOptions { block_size: 32, blocks: 64, max_blocks: 4096, max_sequences: 16, catch_up: 256, budget: None }
    }
}

/// Proposals from a second, smaller model with the same vocabulary: a draft model.
///
/// The draft model is a [`BatchModel`] on the batcher's worker (an [`Owned`] of that worker),
/// with a [`PagedCache`] of its own. For the sequences asked about it reads, in one forward pass
/// for all of them, the tokens it has not read yet, and then picks its own most likely next
/// tokens one after the other, a forward pass of one token per sequence each: `1 + most - 1`
/// passes of the draft model in a step of the batcher, built as one graph and evaluated once.
/// After that its cache is back at the end of what the sequence really holds: the positions of
/// its own guesses are written over by the next call, and the state of layers that keep one per
/// sequence is the one held before the guesses. So a draft model with per-sequence state needs
/// nothing more than a [`BatchModel`] gives (it need not keep its state inside a span).
///
/// The draft model's choices are greedy whatever the request's sampling: a request that draws
/// its tokens gets proposals accepted only where the draw is the draft model's best token.
/// Embeddings of images or sound are not given to the draft model: it reads the placeholder
/// tokens as they are.
///
/// What it costs: the time of the draft model's passes is spent inside the batcher's step, so
/// every request of the batcher waits for it, whether it has proposals or not.
pub struct Draft<D: BatchModel> {
    model: Owned<D>,
    options: DraftOptions,
    state: Option<Owned<DraftState>>,
}

impl<D: BatchModel> Draft<D> {
    /// A proposer of `model`, which the worker of the batcher owns.
    pub fn new(model: Owned<D>, options: DraftOptions) -> Draft<D> {
        Draft { model, options, state: None }
    }
}

/// One request in the draft model's cache.
struct Drafted {
    table: Vec<u32>,
    /// Positions of the request's sequence the draft model has read
    read: usize,
    slot: u32,
    fresh: bool,
    /// Whether it was too far behind to propose in the last call
    behind: bool,
}

/// What a [`Draft`] keeps on the worker.
struct DraftState {
    cache: PagedCache,
    block_size: usize,
    max_blocks: u32,
    catch_up: usize,
    requests: HashMap<u64, Drafted>,
    free_slots: Vec<u32>,
    weights: usize,
    account: Option<Account>,
}

/// One request's part of a call.
struct Drafting {
    /// Its index among the asks
    ask: usize,
    request: u64,
    /// The tokens of the sequence it reads first, and how many it then proposes
    len: usize,
    most: usize,
}

impl DraftState {
    fn new<D: BatchModel>(model: &D, options: &DraftOptions) -> Result<DraftState> {
        if options.block_size <= 0 || options.blocks == 0 || options.max_sequences == 0 || options.catch_up == 0 {
            return Err(Error::new("a draft model with blocks of no positions, no blocks, no sequences or no tokens"));
        }
        let slots = options.max_sequences as u32;
        let cache = PagedCache::new(model.layers(), options.block_size, options.blocks, slots)?;
        let state = DraftState {
            cache,
            block_size: options.block_size as usize,
            max_blocks: options.max_blocks.max(options.blocks),
            catch_up: options.catch_up,
            requests: HashMap::new(),
            free_slots: (0..slots).rev().collect(),
            weights: model.weight_bytes(),
            account: options.budget.as_ref().map(|budget| budget.account("draft model")),
        };
        state.count();
        Ok(state)
    }

    fn count(&self) {
        if let Some(account) = &self.account {
            account.set(self.weights + self.cache.bytes());
        }
    }

    /// Blocks for the first `positions` positions of `request`; false when there are none left.
    fn reserve(&mut self, request: u64, positions: usize) -> Result<bool> {
        let needed = positions.div_ceil(self.block_size);
        loop {
            let Some(drafted) = self.requests.get_mut(&request) else { return Ok(false) };
            if drafted.table.len() >= needed {
                return Ok(true);
            }
            if let Some(block) = self.cache.allocate() {
                drafted.table.push(block);
                continue;
            }
            let capacity = self.cache.capacity();
            if capacity >= self.max_blocks {
                return Ok(false);
            }
            let missing = (needed - drafted.table.len()) as u32;
            let grown = (capacity + (capacity / 4).max(missing)).div_ceil(16) * 16;
            self.cache.grow(grown.min(self.max_blocks))?;
            self.count();
        }
    }

    fn forget(&mut self, request: u64) {
        if let Some(drafted) = self.requests.remove(&request) {
            for block in drafted.table.into_iter().rev() {
                self.cache.release(block);
            }
            self.cache.clear_state(drafted.slot);
            self.free_slots.push(drafted.slot);
        }
    }

    fn propose<D: BatchModel>(&mut self, model: &D, cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        let mut proposals = vec![Vec::new(); asks.len()];
        let mut drafting: Vec<Drafting> = Vec::new();
        for (index, ask) in asks.iter().enumerate() {
            let known = ask.tokens.len();
            if !self.requests.contains_key(&ask.request) {
                let Some(slot) = self.free_slots.pop() else { continue };
                let drafted = Drafted { table: Vec::new(), read: 0, slot, fresh: true, behind: false };
                self.requests.insert(ask.request, drafted);
            }
            let Some(drafted) = self.requests.get_mut(&ask.request) else { continue };
            if drafted.read >= known {
                // not the sequence that was read: from its start again
                drafted.read = 0;
                drafted.fresh = true;
            }
            let read = drafted.read;
            let behind = known - read;
            drafted.behind = behind > self.catch_up;
            let (len, most) = match drafted.behind {
                true => (self.catch_up, 0),
                false => (behind, ask.most),
            };
            // the tokens read now, and its own guesses but the last, which it does not read
            if !self.reserve(ask.request, read + len + most.saturating_sub(1))? {
                self.forget(ask.request);
                continue;
            }
            drafting.push(Drafting { ask: index, request: ask.request, len, most });
        }
        if drafting.is_empty() {
            return Ok(proposals);
        }
        // spans of one token first: the paged kernel reads those
        drafting.sort_by_key(|d| d.len);
        // what the sequences hold that the draft model has not read, in one pass
        let mut batch = Batch::new(self.block_size as i32);
        for d in &drafting {
            let drafted = &self.requests[&d.request];
            batch.push(BatchSequence {
                tokens: &asks[d.ask].tokens[drafted.read..drafted.read + d.len],
                position: drafted.read as i32,
                table: &drafted.table,
                slot: drafted.slot,
                fresh: drafted.fresh,
                sample: d.most > 0,
                bidirectional: &[],
            })?;
        }
        let pick = |cache: &mut PagedCache, batch: &Batch, cx: &mut Cx<'_>| -> Result<Option<Array>> {
            let logits = {
                let mut view = cache.view(batch)?;
                model.forward(cx, batch, &mut view)?
            };
            if logits.shape().first() != Some(&(batch.samples() as i32)) {
                return Err(Error::new(format!(
                    "the draft model gave logits of shape {:?} for {} sampling sequences",
                    logits.shape(),
                    batch.samples()
                )));
            }
            match batch.samples() {
                0 => Ok(None),
                _ => logits.argmax(Some(-1), false)?.astype(Dtype::Uint32).map(Some),
            }
        };
        let first = match pick(&mut self.cache, &batch, cx) {
            Ok(first) => first,
            Err(error) => {
                // what the pass wrote of the state is not to be trusted
                for d in &drafting {
                    self.forget(d.request);
                }
                return Err(error);
            }
        };
        drop(batch);
        let mut held: Vec<(u32, HeldState)> = Vec::new();
        for d in &drafting {
            if let Some(drafted) = self.requests.get_mut(&d.request) {
                drafted.read += d.len;
                drafted.fresh = false;
                if d.most > 0 {
                    // where the draft model goes back to after its guesses
                    held.push((drafted.slot, self.cache.hold_state(drafted.slot)));
                }
            }
        }
        // its guesses, each pass reading the tokens the pass before picked, not yet computed
        let mut rows: Vec<usize> = (0..drafting.len()).filter(|&i| drafting[i].most > 0).collect();
        let mut picked: Vec<(Vec<usize>, Array)> = Vec::new();
        let mut failed = None;
        if let Some(first) = first {
            picked.push((rows.clone(), first));
            let longest = drafting.iter().map(|d| d.most).max().unwrap_or(0);
            for guess in 2..=longest {
                let Some((before, tokens)) = picked.last() else { break };
                let next: Vec<usize> = rows.iter().copied().filter(|&i| drafting[i].most >= guess).collect();
                let mut step = || -> Result<Option<Array>> {
                    let tokens = match next.len() == before.len() {
                        true => tokens.clone(),
                        false => {
                            let index: Vec<i32> = next
                                .iter()
                                .filter_map(|i| before.iter().position(|b| b == i))
                                .map(|at| at as i32)
                                .collect();
                            tokens.take(&Array::from_i32(&index, &[index.len() as i32])?, 0)?
                        }
                    };
                    let mut batch = Batch::new(self.block_size as i32);
                    for &i in &next {
                        let drafted = &self.requests[&drafting[i].request];
                        batch.push(BatchSequence {
                            tokens: &[0],
                            position: (drafted.read + guess - 2) as i32,
                            table: &drafted.table,
                            slot: drafted.slot,
                            fresh: false,
                            sample: true,
                            bidirectional: &[],
                        })?;
                    }
                    batch.set_token_array(tokens.astype(Dtype::Int32)?);
                    pick(&mut self.cache, &batch, cx)
                };
                match step() {
                    Ok(Some(tokens)) => picked.push((next.clone(), tokens)),
                    Ok(None) => break,
                    Err(error) => {
                        failed = Some(error);
                        break;
                    }
                }
                rows = next;
            }
        }
        // back to the end of what the sequences hold
        for (slot, state) in held {
            self.cache.restore_state(slot, state)?;
        }
        let mut arrays = self.cache.arrays();
        arrays.extend(picked.iter().map(|(_, tokens)| tokens));
        let evaluated = eval_all(&arrays);
        drop(arrays);
        if let Some(error) = failed.or(evaluated.err()) {
            for d in &drafting {
                self.forget(d.request);
            }
            return Err(error);
        }
        for (rows, tokens) in &picked {
            for (&i, token) in rows.iter().zip(tokens.to_vec::<u32>()?) {
                proposals[drafting[i].ask].push(token);
            }
        }
        Ok(proposals)
    }
}

impl<D: BatchModel> Proposer for Draft<D> {
    fn propose(&mut self, cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        let model = cx.borrow(&self.model)?;
        if self.state.is_none() {
            self.state = Some(cx.own(DraftState::new(&*model, &self.options)?));
        }
        let Some(state) = self.state.as_ref() else { return Err(Error::new("the draft model's cache is gone")) };
        let mut state = cx.borrow_mut(state)?;
        state.propose(&*model, cx, asks)
    }

    fn ended(&mut self, cx: &mut Cx<'_>, requests: &[u64]) {
        let Some(state) = self.state.as_ref() else { return };
        if let Ok(mut state) = cx.borrow_mut(state) {
            for &request in requests {
                state.forget(request);
            }
        }
    }

    fn reading(&mut self, cx: &mut Cx<'_>, request: u64) -> bool {
        let Some(state) = self.state.as_ref() else { return false };
        cx.borrow(state).is_ok_and(|state| state.requests.get(&request).is_some_and(|d| d.behind))
    }
}

#[cfg(test)]
mod tests {
    use super::PromptLookup;

    #[test]
    fn the_latest_occurrence_of_the_longest_run_is_followed() {
        let lookup = PromptLookup { max_ngram: 3, min_ngram: 2 };
        // 1 2 3 occurs at the start; what followed it is 4 5 6
        assert_eq!(lookup.lookup(&[1, 2, 3, 4, 5, 6, 9, 1, 2, 3], 2), &[4, 5]);
        assert_eq!(lookup.lookup(&[1, 2, 3, 4, 5, 6, 9, 1, 2, 3], 8), &[4, 5, 6, 9, 1, 2, 3]);
        // two tokens match where three do not; the later of two occurrences is taken
        assert_eq!(lookup.lookup(&[2, 3, 7, 5, 2, 3, 8, 6, 2, 3], 1), &[8]);
        assert_eq!(lookup.lookup(&[9, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3], 1), &[8]);
        // by default two tokens are not enough
        assert!(PromptLookup::default().lookup(&[2, 3, 7, 5, 2, 3, 8, 6, 2, 3], 1).is_empty());
        assert_eq!(PromptLookup::default().lookup(&[1, 2, 3, 4, 5, 6, 9, 1, 2, 3], 2), &[4, 5]);
        // one token is not enough with `min_ngram` 2, and is with 1
        assert!(lookup.lookup(&[5, 6, 7, 5], 4).is_empty());
        assert_eq!(PromptLookup { max_ngram: 3, min_ngram: 1 }.lookup(&[5, 6, 7, 5], 4), &[6, 7, 5]);
        // a run of one token repeated: its latest occurrence has one token after it
        assert_eq!(lookup.lookup(&[4, 4, 4, 4], 3), &[4]);
        assert!(lookup.lookup(&[], 3).is_empty());
        assert!(lookup.lookup(&[1], 3).is_empty());
        assert!(lookup.lookup(&[1, 2, 3], 0).is_empty());
    }
}
