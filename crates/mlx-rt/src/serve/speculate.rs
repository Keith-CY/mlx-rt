//! Speculative decoding: tokens proposed for a decoding sequence, checked by the model in one
//! forward pass.
use std::collections::HashMap;

use crate::error::Result;
use crate::worker::Cx;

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

    /// Whether the batcher may take a sequence's proposal from its model
    /// ([`BatchModel::proposes`](super::BatchModel::proposes)) where this proposer gives fewer
    /// than [`Proposer::prefers_own`] tokens: [`ModelProposer`]. False by default.
    fn with_model(&self) -> bool {
        false
    }

    /// With [`Proposer::with_model`]: from how many tokens on this proposer's own proposal is
    /// taken rather than the model's one token. 2 by default.
    fn prefers_own(&self) -> usize {
        2
    }

    /// With [`Proposer::with_model`]: the chance below which the model's own proposal ends.
    /// The proposal is as many of its tokens, from the first, as the model's head gives that
    /// chance of all holding: the product of the chances it gave each. 0, the default, for no
    /// floor: every token the head proposes is checked.
    fn model_floor(&self) -> f32 {
        0.0
    }

    /// With [`Proposer::with_model`]: the chance the model's head must have given its own token
    /// for it to go on from that token to the ones after
    /// ([`BatchModel::proposes_further`](super::BatchModel::proposes_further)). Below it the
    /// sequence's next step checks the head's one token, and the head's pass for a second and
    /// the row that would check it are not spent after a token that is unlikely to hold. 0, the
    /// default: the head goes on wherever the request allows more than one token.
    fn model_further_from(&self) -> f32 {
        0.0
    }

    /// With [`Proposer::with_model`]: the most requests the batcher may hold for the model's
    /// head to go on from its own token. With more, every request's step checks the head's one
    /// token: a further token is a row more of a step that the other requests wait for too.
    /// `usize::MAX`, the default: however many.
    fn model_further_among(&self) -> usize {
        usize::MAX
    }

    /// With [`Proposer::with_model`]: the most tokens of the model's own proposal, its head's
    /// token and those the head goes on to, or the tokens of its draft, whatever more a request
    /// allows: the other proposer's proposals may be longer than the model's. `usize::MAX`, the
    /// default: as many as the request allows.
    fn model_tokens(&self) -> usize {
        usize::MAX
    }
}

/// Proposals made by the model that is served, with a head of its own for it (a multi-token
/// prediction head): [`BatchModel::proposes`](super::BatchModel::proposes). The model makes the
/// proposal for a sequence's next step in the step before, in the same evaluation, from the
/// token that step picks; the batcher picks the proposed token from the head's scores with the
/// request's own sampling, at the index the token will have, and the next step checks it like
/// any proposal ([`Speculation`]). A model that proposes nothing is served as without
/// speculation.
///
/// A request that asks for more than one proposed token gets more where the model's head can go
/// on from its own token ([`BatchModel::proposes_further`](super::BatchModel::proposes_further)):
/// once a step is read, the head guesses the token after the one it proposed, then the one
/// after that, up to what the request and the batcher allow, in one evaluation of the head
/// alone before the next step. Each guess is made from the one before it and not from the
/// model's own pass, so it holds less often the further it is; [`ModelProposer::floor`] ends a
/// proposal where the head itself gives it little chance.
///
/// With another proposer beside it ([`ModelProposer::with`]: [`PromptLookup`], say), a sequence
/// reads that proposer's tokens when it gives at least `prefer` of them, where text is being
/// copied, and the model's one token otherwise.
pub struct ModelProposer {
    other: Option<Box<dyn Proposer>>,
    /// From how many tokens on the other proposer's proposal is taken: 2 by default
    pub prefer: usize,
    /// The chance of all its tokens holding, as the model's head gives it, below which the
    /// model's proposal ends ([`Proposer::model_floor`]): 0 by default, for no floor
    pub floor: f32,
    /// The chance the model's head must have given its own token for it to go on from it
    /// ([`Proposer::model_further_from`]): 0 by default, for going on wherever a request allows
    pub further_from: f32,
    /// The most requests held at once for the model's head to go on
    /// ([`Proposer::model_further_among`]): `usize::MAX` by default, for however many
    pub further_among: usize,
    /// The most tokens of the model's own proposal ([`Proposer::model_tokens`]): `usize::MAX`
    /// by default, for as many as a request allows
    pub tokens: usize,
}

impl ModelProposer {
    /// The model's proposals alone.
    pub fn new() -> ModelProposer {
        ModelProposer {
            other: None,
            prefer: 2,
            floor: 0.0,
            further_from: 0.0,
            further_among: usize::MAX,
            tokens: usize::MAX,
        }
    }

    /// The model's proposals, and `other`'s where it gives at least two tokens.
    pub fn with(other: impl Proposer) -> ModelProposer {
        ModelProposer {
            other: Some(Box::new(other)),
            prefer: 2,
            floor: 0.0,
            further_from: 0.0,
            further_among: usize::MAX,
            tokens: usize::MAX,
        }
    }

    /// With this [floor](ModelProposer::floor) under the model's proposals.
    pub fn with_floor(mut self, floor: f32) -> ModelProposer {
        self.floor = floor;
        self
    }

    /// With the head going on only from a token it gave at least this
    /// [chance](ModelProposer::further_from).
    pub fn with_further_from(mut self, chance: f32) -> ModelProposer {
        self.further_from = chance;
        self
    }

    /// With the head going on only where the batcher holds at most
    /// [this many requests](ModelProposer::further_among).
    pub fn with_further_among(mut self, requests: usize) -> ModelProposer {
        self.further_among = requests;
        self
    }

    /// With the model's own proposals at most [this many tokens](ModelProposer::tokens) long,
    /// however many a request allows the other proposer.
    pub fn with_tokens(mut self, tokens: usize) -> ModelProposer {
        self.tokens = tokens;
        self
    }
}

impl Default for ModelProposer {
    fn default() -> ModelProposer {
        ModelProposer::new()
    }
}

impl Proposer for ModelProposer {
    fn propose(&mut self, cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        match &mut self.other {
            Some(other) => other.propose(cx, asks),
            None => Ok(vec![Vec::new(); asks.len()]),
        }
    }

    fn ended(&mut self, cx: &mut Cx<'_>, requests: &[u64]) {
        if let Some(other) = &mut self.other {
            other.ended(cx, requests);
        }
    }

    fn with_model(&self) -> bool {
        true
    }

    fn prefers_own(&self) -> usize {
        self.prefer.max(1)
    }

    fn model_floor(&self) -> f32 {
        self.floor
    }

    fn model_further_from(&self) -> f32 {
        self.further_from
    }

    fn model_further_among(&self) -> usize {
        self.further_among
    }

    fn model_tokens(&self) -> usize {
        self.tokens.max(1)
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
/// Not speculated: requests with `speculate` zero; a request a [`LogitsHook`](super::LogitsHook)
/// wants, unless the hook checks proposed tokens
/// ([`LogitsHook::checks_proposed`](super::LogitsHook::checks_proposed)); a model with
/// per-sequence state that neither settles it nor keeps it inside a span.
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

/// Proposals copied from the sequence itself where it repeats a long run: when its last
/// `min_match` tokens occurred earlier in it (prompt and generated tokens alike), what followed
/// their latest such occurrence is proposed. Made to go beside a model's own proposals
/// ([`ModelProposer::with`]), which it gives way to everywhere else: where an answer copies out
/// a file being edited, a quoted passage or a table, the tokens after the earlier occurrence
/// hold for longer than a model's head guesses ahead; in free text, short runs recur at many
/// places where what followed them is not what comes, which is why only a long one is taken.
///
/// A copy proposes `first` tokens, and twice as many as the last after a copy that held whole,
/// up to what the request allows; a copy that did not hold whole starts again from `first`. A
/// request whose last `misses` copies had nothing hold is given nothing for its next `quiet`
/// asks, the model's proposals in their place. Whether a copy held is read from the tokens the
/// sequence has the next time it is asked about.
#[derive(Clone, Debug)]
pub struct CopyLookup {
    /// The last tokens that must have occurred before: 12 by default
    pub min_match: usize,
    /// The tokens of a first copy: 8 by default
    pub first: usize,
    /// The copies in a row with nothing held after which a request is left alone: 4 by default
    pub misses: u32,
    /// The asks it is then left alone for: 8 by default
    pub quiet: u32,
    copying: HashMap<u64, Copying>,
}

/// What a [`CopyLookup`] keeps of one request.
#[derive(Clone, Debug, Default)]
struct Copying {
    /// The length of the sequence when the last copy was proposed, and the copy
    at: usize,
    proposed: Vec<u32>,
    /// The tokens of the next copy
    length: usize,
    /// Copies in a row with nothing held
    missed: u32,
    /// Asks left to give nothing for
    quiet: u32,
}

impl Default for CopyLookup {
    fn default() -> CopyLookup {
        CopyLookup { min_match: 12, first: 8, misses: 4, quiet: 8, copying: HashMap::new() }
    }
}

impl CopyLookup {
    /// With the default lengths and pauses.
    pub fn new() -> CopyLookup {
        CopyLookup::default()
    }

    /// What followed the latest earlier occurrence of the last `min_match` tokens of `tokens`:
    /// up to `most` tokens, none without an occurrence.
    pub fn lookup<'a>(&self, tokens: &'a [u32], most: usize) -> &'a [u32] {
        copied(tokens, self.min_match, most)
    }

    fn propose_one(&mut self, ask: &Ask<'_>) -> Vec<u32> {
        let first = self.first.max(1);
        let state = self.copying.entry(ask.request).or_insert_with(|| Copying { length: first, ..Copying::default() });
        // what came of the last copy: the tokens of the sequence since, against it
        if !state.proposed.is_empty() && ask.tokens.len() > state.at {
            let since = &ask.tokens[state.at..];
            let held = since.iter().zip(&state.proposed).take_while(|(a, b)| a == b).count();
            if held == state.proposed.len() {
                state.length = state.length.saturating_mul(2);
                state.missed = 0;
            } else {
                state.length = first;
                state.missed = if held == 0 { state.missed + 1 } else { 0 };
            }
            if state.missed >= self.misses.max(1) {
                state.missed = 0;
                state.quiet = self.quiet;
            }
            state.proposed.clear();
        }
        if state.quiet > 0 {
            state.quiet -= 1;
            return Vec::new();
        }
        let most = ask.most.min(state.length.max(first));
        let copy = copied(ask.tokens, self.min_match, most);
        state.at = ask.tokens.len();
        state.proposed = copy.to_vec();
        copy.to_vec()
    }
}

/// What followed the latest earlier occurrence of the last `n` tokens of `tokens`: up to `most`
/// tokens, none without an occurrence.
fn copied(tokens: &[u32], n: usize, most: usize) -> &[u32] {
    let (len, n) = (tokens.len(), n.max(1));
    if most == 0 || len <= n {
        return &[];
    }
    let suffix = &tokens[len - n..];
    let last = suffix[n - 1];
    // the latest occurrence that ends before the sequence does, its last token compared first:
    // the cheapest test that fails
    (n..len)
        .rev()
        .find(|&end| tokens[end - 1] == last && &tokens[end - n..end] == suffix)
        .map_or(&[], |end| &tokens[end..len.min(end + most)])
}

impl Proposer for CopyLookup {
    fn propose(&mut self, _cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        Ok(asks.iter().map(|ask| self.propose_one(ask)).collect())
    }

    fn ended(&mut self, _cx: &mut Cx<'_>, requests: &[u64]) {
        for request in requests {
            self.copying.remove(request);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Ask, CopyLookup, PromptLookup};

    fn ask(tokens: &[u32], most: usize) -> Ask<'_> {
        Ask { request: 1, tokens, prompt: 0, most }
    }

    #[test]
    fn a_copy_follows_the_latest_occurrence_of_a_long_run() {
        let copy = CopyLookup { min_match: 3, ..CopyLookup::default() };
        // 1 2 3 occurs twice before the end; the later is followed by 7 8
        assert_eq!(copy.lookup(&[1, 2, 3, 4, 5, 1, 2, 3, 7, 8, 1, 2, 3], 4), &[7, 8, 1, 2]);
        // two tokens of the run are not enough
        assert!(copy.lookup(&[1, 2, 3, 4, 9, 2, 3], 4).is_empty());
        // by default twelve tokens must have occurred
        let run: Vec<u32> = (0..12).collect();
        let mut tokens = run.clone();
        tokens.extend([40, 41]);
        tokens.extend(&run[1..]);
        assert!(CopyLookup::default().lookup(&tokens, 4).is_empty());
        // with its first token back, the run of twelve recurs: what followed it is copied
        tokens.splice(14..14, [0]);
        assert_eq!(CopyLookup::default().lookup(&tokens, 4), &[40, 41, 0, 1]);
        assert!(copy.lookup(&[1, 2, 3], 4).is_empty());
        assert!(copy.lookup(&[1, 2, 3, 1, 2, 3], 0).is_empty());
    }

    #[test]
    fn a_copy_grows_while_it_holds_and_pauses_after_misses() {
        let mut copy = CopyLookup { min_match: 2, first: 2, misses: 2, quiet: 3, ..CopyLookup::default() };
        // 0..40 then 0 1 again: every copy holds as the sequence goes on copying
        let source: Vec<u32> = (0..40).collect();
        let mut tokens = source.clone();
        tokens.extend([0, 1]);
        let mut lengths = Vec::new();
        for _ in 0..4 {
            let proposed = copy.propose_one(&ask(&tokens, 16));
            lengths.push(proposed.len());
            tokens.extend(&proposed);
            // the token the model picks after them, the copy's next
            let next = *tokens.last().unwrap() + 1;
            tokens.push(next);
        }
        assert_eq!(lengths, [2, 4, 8, 16]);
        // a copy that does not hold whole starts again from the first length
        let proposed = copy.propose_one(&ask(&tokens, 16));
        assert_eq!(proposed.len(), 16);
        tokens.extend([proposed[0], 99]);
        let proposed = copy.propose_one(&ask(&tokens, 16));
        assert!(proposed.len() <= 2, "{proposed:?}");
        // copies of which nothing holds, twice: the next three asks give nothing
        let mut tokens: Vec<u32> = vec![5, 6, 7, 5, 6, 8, 5, 6];
        let mut copy = CopyLookup { min_match: 2, first: 2, misses: 2, quiet: 3, ..CopyLookup::default() };
        for picked in [100, 101] {
            let proposed = copy.propose_one(&ask(&tokens, 4));
            assert!(!proposed.is_empty());
            tokens.extend([picked, 5, 6]);
        }
        let quiet: Vec<usize> = (0..4).map(|_| copy.propose_one(&ask(&tokens, 4)).len()).collect();
        assert_eq!(&quiet[..3], &[0, 0, 0]);
        assert!(quiet[3] > 0, "{quiet:?}");
    }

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
