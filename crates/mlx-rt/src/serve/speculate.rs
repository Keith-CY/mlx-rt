//! Speculative decoding: tokens proposed for a decoding sequence, checked by the model in one
//! forward pass.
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
/// Promised: a request's tokens are those it gets without speculation, with the same sampling
/// and seed, under the batcher's own promise (up to the rounding of products whose kernel
/// depends on the number of rows of a step). A draw depends on the seed and the token's index
/// alone, so the token picked at a place is the same whether the place is read alone or behind
/// proposed tokens: sampled output is checked token by token like greedy output, not by a
/// rejection rule on probabilities.
///
/// The positions of proposed tokens that were not accepted stay in the sequence's own last
/// blocks, beyond its length, and are written over by the tokens that come instead. A block is
/// named, shared, kept for later requests or written to the disk tier only once it is full of
/// accepted positions; the state of layers that keep one per sequence is put back to where it
/// was after the last accepted token (the model keeps it inside the span:
/// [`BatchModel::keeps_state_inside`](super::BatchModel::keeps_state_inside)), and snapshots are
/// taken of accepted positions only.
///
/// Not speculated: requests with `speculate` zero; a batcher with a
/// [`LogitsHook`](super::LogitsHook) (a hook sees every token before the next is picked); a model
/// with per-sequence state that does not keep it inside a span.
pub struct Speculation {
    pub proposer: Box<dyn Proposer>,
    /// The most proposed tokens one sequence reads in a step, whatever its request asks for: 16
    /// by default
    pub max_tokens: usize,
    /// The most proposed tokens a step reads over all its sequences, the most urgent requests
    /// served first and those of one priority in turn: 32 by default. They come out of the
    /// step's tokens ([`BatcherOptions::step`](super::BatcherOptions::step)): a step with
    /// proposed tokens reads that many fewer prompt tokens.
    pub step_tokens: usize,
}

impl Speculation {
    /// With this proposer and the default bounds.
    pub fn new(proposer: impl Proposer) -> Speculation {
        Speculation { proposer: Box::new(proposer), max_tokens: 16, step_tokens: 32 }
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
    /// The fewest: 2 by default. With 1, any token seen before proposes what followed it.
    pub min_ngram: usize,
}

impl Default for PromptLookup {
    fn default() -> PromptLookup {
        PromptLookup { max_ngram: 3, min_ngram: 2 }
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

#[cfg(test)]
mod tests {
    use super::PromptLookup;

    #[test]
    fn the_latest_occurrence_of_the_longest_run_is_followed() {
        let lookup = PromptLookup::default();
        // 1 2 3 occurs at the start; what followed it is 4 5 6
        assert_eq!(lookup.lookup(&[1, 2, 3, 4, 5, 6, 9, 1, 2, 3], 2), &[4, 5]);
        assert_eq!(lookup.lookup(&[1, 2, 3, 4, 5, 6, 9, 1, 2, 3], 8), &[4, 5, 6, 9, 1, 2, 3]);
        // two tokens match where three do not; the later of two occurrences is taken
        assert_eq!(lookup.lookup(&[2, 3, 7, 5, 2, 3, 8, 6, 2, 3], 1), &[8]);
        assert_eq!(lookup.lookup(&[9, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3], 1), &[8]);
        // one token is not enough by default, and is with `min_ngram` 1
        assert!(lookup.lookup(&[5, 6, 7, 5], 4).is_empty());
        assert_eq!(PromptLookup { max_ngram: 3, min_ngram: 1 }.lookup(&[5, 6, 7, 5], 4), &[6, 7, 5]);
        // a run of one token repeated: its latest occurrence has one token after it
        assert_eq!(lookup.lookup(&[4, 4, 4, 4], 3), &[4]);
        assert!(lookup.lookup(&[], 3).is_empty());
        assert!(lookup.lookup(&[1], 3).is_empty());
        assert!(lookup.lookup(&[1, 2, 3], 0).is_empty());
    }
}
