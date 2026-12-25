//! The tokens the multi-token-prediction head scores: a list of them in place of the whole
//! vocabulary ([`Model::shortlist_proposals`](super::model::Model::shortlist_proposals)).
//!
//! The head's pass ends in the model's output layer, a product with one row per token of the
//! vocabulary (248,320 for Qwen4-35B-A3B), and on a machine whose memory is slow beside its GPU
//! that product is most of the head's time. A token the head proposes is checked by the model
//! before it is given out ([`mlx_rt::serve::ModelProposer`]), so the head may score fewer
//! tokens: a token it cannot propose costs the step in which it would have held, nothing else.
//! What is given out is what the model picks, with the list as without.
//!
//! # Which tokens
//!
//! Nothing is read from a file. The list is made of what the model reads and picks while it
//! serves: every token of the prompts it reads and every token it picks is counted, and the
//! tokens counted come first, the most often counted first. The rest of the list is filled in
//! the order of the share each token has had of the head's own probabilities: some of the
//! head's latest inputs are kept, and when the list is made the output layer scores them, and
//! the mean of their probabilities, with half the weight of the mean before, orders the
//! tokens not yet counted. A server that answers in one language, or about code, lists the
//! tokens of that.
//!
//! # When it is used
//!
//! The list is judged by the tokens the model picks, [`WINDOW`] of them at a time: the head
//! scores the list alone while at least [`FLOOR`] of the last window's picks were in the list
//! as it was then, and the whole vocabulary otherwise. So a process starts with the whole
//! vocabulary, goes over to the list once its picks are known to be in it, and goes back when
//! they stop being (another language, another subject) until the list has caught up: it is
//! made again after every window that had a pick outside it.
//!
//! # What it costs
//!
//! The rows of the output layer for the listed tokens, gathered into a matrix of their own:
//! for 65,536 tokens of Qwen4-35B-A3B's 8-bit layer, 0.14 GB beside the layer's 0.53 GB. Making
//! the list scores at most [`KEPT`] kept inputs over the vocabulary and sorts the vocabulary
//! once, at most once a window.
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use mlx_rt::serve::Batch;
use mlx_rt::{concatenate, eval_all, Array, Dtype, Linear, Parameters, Result};

/// The picks a list is judged by at a time.
pub const WINDOW: u32 = 512;

/// The share of a window's picks that must have been in the list for the head to score the
/// list alone.
pub const FLOOR: f32 = 0.85;

/// The most inputs of the head kept to order the tokens not yet met; one of every
/// [`KEEP_EVERY`] passes is kept.
pub const KEPT: usize = 128;
const KEEP_EVERY: u64 = 4;

/// How a model's list has been used, read from any thread: given to
/// [`Model::shortlist_proposals`](super::model::Model::shortlist_proposals).
#[derive(Clone, Debug, Default)]
pub struct ShortlistUse(Arc<Counters>);

#[derive(Debug, Default)]
struct Counters {
    rows: AtomicU64,
    made: AtomicU64,
    windows: AtomicU64,
    trusted: AtomicU64,
    picks: AtomicU64,
    listed: AtomicU64,
    short: AtomicU64,
    whole: AtomicU64,
}

/// What [`ShortlistUse::get`] reports.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShortlistStats {
    /// The tokens in the list now
    pub rows: u64,
    /// How many times the list was made
    pub made: u64,
    /// The windows of picks judged, and those after which the head scored the list alone
    pub windows: u64,
    pub trusted: u64,
    /// The tokens the model picked, and those of them that were in the list
    pub picks: u64,
    pub listed: u64,
    /// The passes of the head that scored the list alone, and those that scored the vocabulary
    pub short: u64,
    pub whole: u64,
}

impl ShortlistUse {
    pub fn new() -> ShortlistUse {
        ShortlistUse::default()
    }

    pub fn get(&self) -> ShortlistStats {
        let read = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        let c = &*self.0;
        ShortlistStats {
            rows: read(&c.rows),
            made: read(&c.made),
            windows: read(&c.windows),
            trusted: read(&c.trusted),
            picks: read(&c.picks),
            listed: read(&c.listed),
            short: read(&c.short),
            whole: read(&c.whole),
        }
    }
}

/// The list, and what it is made from.
pub struct Shortlist {
    most: usize,
    vocabulary: usize,
    state: RefCell<State>,
    watch: ShortlistUse,
}

struct State {
    /// How often each token was read in a prompt or picked
    counts: Vec<u32>,
    /// Whether each token is in the list
    listed: Vec<bool>,
    list: Option<Listed>,
    /// Whether the last window's picks were in the list often enough
    trusted: bool,
    /// Whether the list is to be made again before it is used
    due: bool,
    /// Of the window being counted: the picks, and those in the list
    picked: u32,
    held: u32,
    /// Per row of the state pools, the decoding span its sequence had last: the position of its
    /// first token and its tokens, the proposed ones after the first
    last: HashMap<u32, (i32, Vec<u32>)>,
    /// Some of the latest inputs of the output layer, `[rows, hidden]` each
    kept: Vec<Array>,
    passes: u64,
    /// The share of each token in the head's probabilities, float32 `[vocabulary]`, once a list
    /// has been made
    shares: Option<Array>,
}

struct Listed {
    /// int32 `[1, rows]`, rising
    ids: Array,
    head: Linear,
}

impl Shortlist {
    /// A list of at most `most` tokens of a vocabulary of `vocabulary`, empty: the head scores
    /// the vocabulary until a list has been made and judged. `most` is rounded down to a
    /// multiple of 8, the rows MLX's faster product of a packed matrix and a vector takes. Its
    /// use is counted in `watch`.
    pub fn new(most: usize, vocabulary: usize, watch: ShortlistUse) -> Shortlist {
        let state = State {
            counts: vec![0; vocabulary],
            listed: vec![false; vocabulary],
            list: None,
            trusted: false,
            due: false,
            picked: 0,
            held: 0,
            last: HashMap::new(),
            kept: Vec::new(),
            passes: 0,
            shares: None,
        };
        Shortlist { most: (most.min(vocabulary) / 8 * 8).max(8), vocabulary, state: RefCell::new(state), watch }
    }

    /// The most tokens the list has.
    pub fn most(&self) -> usize {
        self.most
    }

    /// Counts the tokens of a step: those of the prompts' pieces, and those the model picked
    /// since the step before. A decoding sequence's span is the token picked last and the
    /// tokens proposed after it; the proposed tokens of its span before that held are the ones
    /// its position has moved over.
    pub fn read(&self, batch: &Batch) {
        let mut state = self.state.borrow_mut();
        let ids = batch.token_ids();
        for span in batch.spans() {
            let Some(tokens) = ids.get(span.start..span.start + span.len).filter(|tokens| !tokens.is_empty()) else {
                continue;
            };
            if !(span.sample && (span.every || span.len == 1)) {
                for &token in tokens {
                    state.count(token);
                }
                state.last.remove(&span.slot);
                continue;
            }
            let held: Vec<u32> = match state.last.get(&span.slot) {
                Some((position, before)) if span.position > *position => {
                    let moved = (span.position - position) as usize;
                    before.get(1..moved).map(<[u32]>::to_vec).unwrap_or_default()
                }
                _ => Vec::new(),
            };
            for token in held.into_iter().chain([tokens[0]]) {
                state.pick(token, &self.watch.0);
            }
            state.last.insert(span.slot, (span.position, tokens.to_vec()));
        }
    }

    /// The scores the output layer `head` gives `stream`, `[rows, hidden]`, as `[rows,
    /// vocabulary]`: of the listed tokens alone, the others at minus infinity, while the list is
    /// trusted; of every token otherwise.
    pub fn scores(&self, head: &Linear, stream: &Array) -> Result<Array> {
        let mut state = self.state.borrow_mut();
        if state.due {
            state.due = false;
            state.make(head, self.most, &self.watch.0)?;
        }
        let shape = stream.shape();
        state.passes += 1;
        if shape.len() == 2 && state.passes % KEEP_EVERY == 1 {
            if state.kept.len() == KEPT {
                state.kept.remove(0);
            }
            state.kept.push(stream.clone());
        }
        match (&state.list, state.trusted, shape.len()) {
            (Some(list), true, 2) => {
                self.watch.0.short.fetch_add(1, Ordering::Relaxed);
                let short = list.head.forward(stream)?;
                let (rows, listed) = (shape[0], list.ids.shape()[1]);
                let floor = Array::full(&[rows, self.vocabulary as i32], f32::NEG_INFINITY)?;
                let floor = match short.dtype() {
                    Some(dtype) => floor.astype(dtype)?,
                    None => floor,
                };
                floor.put_along_axis(&list.ids.broadcast_to(&[rows, listed])?, &short, 1)
            }
            _ => {
                self.watch.0.whole.fetch_add(1, Ordering::Relaxed);
                head.forward(stream)
            }
        }
    }
}

impl State {
    fn count(&mut self, token: u32) {
        if let Some(count) = self.counts.get_mut(token as usize) {
            *count = count.saturating_add(1);
        }
    }

    fn pick(&mut self, token: u32, watch: &Counters) {
        self.count(token);
        let listed = self.listed.get(token as usize).copied().unwrap_or(false);
        self.picked += 1;
        self.held += u32::from(listed);
        watch.picks.fetch_add(1, Ordering::Relaxed);
        watch.listed.fetch_add(u64::from(listed), Ordering::Relaxed);
        if self.picked < WINDOW {
            return;
        }
        self.trusted = self.list.is_some() && self.held as f32 >= FLOOR * self.picked as f32;
        self.due = self.list.is_none() || self.held < self.picked;
        watch.windows.fetch_add(1, Ordering::Relaxed);
        watch.trusted.fetch_add(u64::from(self.trusted), Ordering::Relaxed);
        (self.picked, self.held) = (0, 0);
    }

    /// Makes the list: the tokens counted, most often first, then the others by their share of
    /// the head's probabilities, at most `most`, and the output layer of those rows; nothing if
    /// the list would be the one there is, or before any input of the head was kept.
    fn make(&mut self, head: &Linear, most: usize, watch: &Counters) -> Result<()> {
        if !self.kept.is_empty() {
            let states = concatenate(&self.kept.iter().collect::<Vec<_>>(), 0)?;
            let count = states.shape()[0].min(KEPT as i32);
            let now =
                head.forward(&states.range(0, 0..count)?)?.astype(Dtype::Float32)?.softmax(-1)?.mean(Some(0), false)?;
            self.shares = Some(match self.shares.take() {
                Some(before) => before.mul_scalar(0.5)?.add(&now.mul_scalar(0.5)?)?,
                None => now,
            });
            self.kept.clear();
        }
        let Some(shares) = &self.shares else { return Ok(()) };
        let by_share = shares.neg()?.argsort(0)?.astype(Dtype::Uint32)?;
        eval_all(&[shares, &by_share])?;
        let by_share = by_share.to_vec::<u32>()?;
        let counts = &self.counts;
        let mut order: Vec<u32> = (0..counts.len() as u32).filter(|&id| counts[id as usize] > 0).collect();
        order.sort_unstable_by(|&a, &b| counts[b as usize].cmp(&counts[a as usize]).then(a.cmp(&b)));
        order.extend(by_share.into_iter().filter(|&id| counts.get(id as usize).is_some_and(|&count| count == 0)));
        let mut ids: Vec<u32> = order.into_iter().take(most / 8 * 8).collect();
        ids.truncate(ids.len() / 8 * 8);
        let mut listed = vec![false; counts.len()];
        for &id in &ids {
            listed[id as usize] = true;
        }
        if ids.is_empty() || (self.list.is_some() && listed == self.listed) {
            return Ok(());
        }
        ids.sort_unstable();
        let rows: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
        let rows = Array::from_i32(&rows, &[rows.len() as i32])?;
        let short = head.outputs(&rows)?;
        let ids = rows.reshape(&[1, ids.len() as i32])?;
        let mut arrays = vec![&ids];
        short.parameters(&mut |_, array| arrays.push(array));
        eval_all(&arrays)?;
        watch.rows.store(ids.shape()[1] as u64, Ordering::Relaxed);
        watch.made.fetch_add(1, Ordering::Relaxed);
        self.listed = listed;
        self.list = Some(Listed { ids, head: short });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use mlx_rt::serve::BatchSequence;

    use super::*;

    const VOCABULARY: usize = 64;
    const HIDDEN: i32 = 8;

    /// A decoding step of one sequence at `position` whose last picked token is `token`.
    fn picked(position: i32, token: u32) -> Batch {
        let mut batch = Batch::new(16);
        let tokens = [token];
        let table: Vec<u32> = (0..position as u32 / 16 + 1).collect();
        batch
            .push(BatchSequence {
                tokens: &tokens,
                position,
                table: &table,
                slot: 0,
                fresh: false,
                sample: true,
                bidirectional: &[],
            })
            .unwrap();
        batch
    }

    #[test]
    fn most_is_a_multiple_of_eight_within_the_vocabulary() {
        assert_eq!(Shortlist::new(65_536, 248_320, ShortlistUse::new()).most(), 65_536);
        assert_eq!(Shortlist::new(1_000_003, 248_320, ShortlistUse::new()).most(), 248_320);
        assert_eq!(Shortlist::new(13, 100, ShortlistUse::new()).most(), 8);
        assert_eq!(Shortlist::new(3, 100, ShortlistUse::new()).most(), 8);
    }

    /// The vocabulary until a window of picks has been judged with a list there; then the list
    /// alone, the others at minus infinity, while the picks are in it; the vocabulary again after
    /// a window of picks outside it.
    #[test]
    fn the_list_is_scored_while_the_picks_are_in_it() {
        let key = mlx_rt::random::key(3).unwrap();
        let weight =
            mlx_rt::random::normal(&[VOCABULARY as i32, HIDDEN], Dtype::Float32, 0.0, 1.0, Some(&key)).unwrap();
        let head = Linear::new(weight, None);
        let stream = mlx_rt::random::normal(&[1, HIDDEN], Dtype::Float32, 0.0, 1.0, Some(&key)).unwrap();
        let watch = ShortlistUse::new();
        let list = Shortlist::new(16, VOCABULARY, watch.clone());
        let whole = head.forward(&stream).unwrap().to_vec::<f32>().unwrap();
        let mut position = 100;
        let mut window = |tokens: &[u32]| {
            for i in 0..WINDOW as usize {
                list.read(&picked(position, tokens[i % tokens.len()]));
                position += 1;
                // a pass of the head after every step, some of whose inputs are kept
                list.scores(&head, &stream).unwrap();
            }
        };
        let scores = |list: &Shortlist| list.scores(&head, &stream).unwrap().to_vec::<f32>().unwrap();

        // no list before the first window is judged, and none trusted after it: the vocabulary
        window(&[3, 5, 7]);
        assert_eq!(scores(&list), whole);
        let used = watch.get();
        assert_eq!((used.windows, used.trusted, used.picks, used.listed, used.short), (1, 0, 512, 0, 0));
        assert_eq!((used.made, used.rows), (1, 16));

        // every pick of the second window is in the list: the list alone from then on
        window(&[3, 5, 7]);
        let used = watch.get();
        assert_eq!((used.windows, used.trusted, used.listed), (2, 1, 512));
        let short = scores(&list);
        let kept: Vec<usize> = (0..VOCABULARY).filter(|&id| short[id] != f32::NEG_INFINITY).collect();
        assert_eq!(kept.len(), 16);
        assert!([3, 5, 7].iter().all(|id| kept.contains(id)), "{kept:?}");
        for &id in &kept {
            assert!((short[id] - whole[id]).abs() <= 1e-5, "token {id}: {} against {}", short[id], whole[id]);
        }
        assert!(watch.get().short > 0);

        // a window of which most picks are outside the list: the vocabulary again
        let outside: Vec<u32> = (0..VOCABULARY as u32).filter(|id| !kept.contains(&(*id as usize))).collect();
        window(&outside);
        let used = watch.get();
        assert_eq!((used.windows, used.trusted), (3, 1));
        assert_eq!(scores(&list), whole);
    }
}
