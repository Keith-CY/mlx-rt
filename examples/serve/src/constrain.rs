//! A request's `response_format` on the batcher: the logits hook that leaves a request held to
//! JSON only the tokens its answer can go on with ([`mlx_rt_chat::json`]).
//!
//! The hook wants the requests held and no other, so the batcher works as without a hook while
//! none is running, and proposes tokens to the requests beside one as it does without it.
//!
//! A held request's proposed tokens are checked too. What the hook does to a row depends on the
//! tokens the row comes after and on nothing else: a proposed token's row is masked by the
//! grammar advanced through the proposed tokens before it, a proposed token the grammar cannot
//! take is not read, and the model's own proposal is drawn from scores masked by the grammar
//! after the token it follows. The answer is the one the request gets with nothing proposed.
//!
//! The hook proposes tokens itself where the grammar tells what comes ([`LogitsHook::expects`]):
//! the one token it leaves, and between the values of an answer the tokens the answers held to
//! the same format wrote there before (the keys of a schema, the quotes and commas around them),
//! once two answers agreed on them. They are read in one step with the token
//! before them, and checked like any proposed token.
//!
//! A mask is a boolean per token of the vocabulary, built once per state of a format's grammar
//! and kept on the device for the requests held to that format: a step stacks the masks of its
//! rows.
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use mlx_rt::serve::{BatchHandle, Generation, HookRow, LogitsHook, Request};
use mlx_rt::{stack, where_, Array, Result};
use mlx_rt_chat::json::{Grammar, State, Vocabulary};

/// The most states a mask is kept for, over all formats (a boolean per token of the vocabulary
/// each, on the device), the least recently used making room: an answer to a schema of a dozen keys
/// passes through a hundred or so, the same ones as the answers before it but for the values
/// it chooses, and inside a string the state is the same token after token, but for an escape
/// or a character begun. A string whose length the schema holds is in another state after every
/// token, and so is a bounded integer: a long one takes the places of the other masks, which the
/// next answer builds again.
const MASKS: usize = 256;
/// The most formats kept for the requests to come.
const FORMATS: usize = 4;
/// How sure a state's token must be to be expected there, and the surest it gets: one more each
/// time an answer goes on from the state with the token, two fewer each time with another, which
/// takes its place once nothing is left. Two answers that agree are enough; after a few, one
/// that differs (a date where there is mostly none) does not stop the token being expected.
const AGREED: u8 = 2;
const SUREST: u8 = 4;

/// What the answers went on with from a state, and how sure that is.
#[derive(Clone, Copy)]
struct Follow {
    token: u32,
    sure: u8,
}

impl Follow {
    /// An answer went on with `token`.
    fn saw(&mut self, token: u32) {
        if self.token == token {
            self.sure = (self.sure + 1).min(SUREST);
        } else if self.sure > 2 {
            self.sure -= 2;
        } else {
            *self = Follow { token, sure: 1 };
        }
    }
}

/// A `response_format`: its grammar, and what the answers held to it wrote between their values.
pub struct Schema {
    id: u64,
    grammar: Grammar,
    follows: Mutex<HashMap<State, Follow>>,
    /// The states nothing can follow, of those a row was masked at
    dead: Mutex<HashSet<State>>,
}

/// What holds a request's answer.
pub struct Format {
    pub schema: Arc<Schema>,
    /// The token after which the answer starts, for a request whose answer starts with the
    /// model's reasoning: the reasoning is not held
    pub after: Option<u32>,
    /// The tokens that end the answer, allowed once it is complete
    pub stops: Vec<u32>,
}

/// Where an answer is after some of its tokens.
// the state by value: it is read at every token, and a box would cost an allocation each
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// Before [`Format::after`]
    Before,
    In(State),
    /// It has left the grammar: a token that ends it was read
    Out,
}

struct Held {
    format: Format,
    /// The tokens of the prompt
    prompt: usize,
    /// The generated tokens last asked about, and where the answer is after each number of them
    path: Vec<u32>,
    places: Vec<Place>,
    /// How many of `path`, tokens the request has, [`Schema::follows`] has been told
    learned: usize,
}

/// What the hook did, for `GET /v1/stats`.
#[derive(Default)]
pub struct Counts {
    /// Masks built, and the microseconds it took
    pub masks: AtomicU64,
    pub mask_micros: AtomicU64,
    /// Rows masked
    pub rows: AtomicU64,
    /// Microseconds in the hook over all its calls
    pub micros: AtomicU64,
    /// Tokens of held answers seen between steps, and of them those the grammar left no choice of,
    /// the runs of such tokens and the longest
    pub tokens: AtomicU64,
    pub forced: AtomicU64,
    pub forced_runs: AtomicU64,
    pub forced_longest: AtomicU64,
    /// Tokens the hook expected: the only ones the grammar left, and those answers agreed on
    pub expected_forced: AtomicU64,
    pub expected_agreed: AtomicU64,
    /// Proposed tokens the grammar refused
    pub refused: AtomicU64,
}

struct Shared {
    vocabulary: OnceLock<Vocabulary>,
    held: Mutex<HashMap<u64, Held>>,
    schemas: Mutex<Vec<(String, Arc<Schema>)>>,
    next: AtomicU64,
    /// The width of the logits, once a row was masked
    width: AtomicUsize,
    /// Whether tokens are proposed to the requests held
    proposals: bool,
    counts: Counts,
}

/// The requests held to a format, and the batcher's hook for them.
#[derive(Clone)]
pub struct Constraints(Arc<Shared>);

/// A request held while this lives.
pub struct Hold {
    shared: Arc<Shared>,
    id: u64,
    schema: Arc<Schema>,
    after: Option<u32>,
    stops: Vec<u32>,
    /// Where the answer is after the tokens the request was given
    place: Place,
}

impl Hold {
    /// Whether the answer ended before `token`, the next the request is given: there is nothing
    /// to end it with (no end-of-sequence token, or the request passes over them) and nothing
    /// can follow what it has. Asked with every token of the request, in order.
    pub fn ended_before(&mut self, token: u32) -> bool {
        if let Place::In(state) = self.place {
            if self.schema.dead.lock().unwrap_or_else(|e| e.into_inner()).contains(&state) {
                return true;
            }
        }
        if let Some(vocabulary) = self.shared.vocabulary.get() {
            self.place = advance(&self.schema.grammar, vocabulary, self.after, &self.stops, self.place, token);
        }
        false
    }
}

/// Where an answer held to `grammar` is after `token`, read at `place`: it starts after the
/// token `after` if there is one, and one of `stops` ends it.
fn advance(
    grammar: &Grammar,
    vocabulary: &Vocabulary,
    after: Option<u32>,
    stops: &[u32],
    place: Place,
    token: u32,
) -> Place {
    match place {
        Place::Before if after == Some(token) => Place::In(grammar.start()),
        Place::Before => Place::Before,
        Place::In(state) => match vocabulary.bytes(token).filter(|_| !stops.contains(&token)) {
            Some(bytes) => grammar.feed(&state, bytes).map_or(Place::Out, Place::In),
            None => Place::Out,
        },
        Place::Out => Place::Out,
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.shared.held.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.id);
    }
}

/// A state's mask on the device, and what it leaves.
struct Mask {
    allowed: Array,
    /// When it was last used, on [`Masks::clock`]
    used: u64,
    /// The one token it leaves, if it leaves one
    only: Option<u32>,
    /// It leaves none: nothing can follow and there is nothing to end the answer with
    none: bool,
}

/// The masks: by format ([`Schema::id`]), by state, and by whether the tokens that end an answer
/// are allowed.
#[derive(Default)]
struct Masks {
    by_state: HashMap<(u64, State, bool), Mask>,
    clock: u64,
}

thread_local! {
    /// The masks: arrays stay on the worker's thread, where the hook runs
    static MASKS_KEPT: RefCell<Masks> = RefCell::new(Masks::default());
    /// A row that allows every token, by its width
    static FREE: RefCell<Option<(usize, Array)>> = const { RefCell::new(None) };
}

impl Constraints {
    /// With `proposals`, the tokens proposed to a held request are checked, and the hook
    /// proposes its own; without, every token of a held answer is picked before the next is read.
    pub fn new(proposals: bool) -> Constraints {
        Constraints(Arc::new(Shared {
            vocabulary: OnceLock::new(),
            held: Mutex::new(HashMap::new()),
            schemas: Mutex::new(Vec::new()),
            next: AtomicU64::new(0),
            width: AtomicUsize::new(0),
            proposals,
            counts: Counts::default(),
        }))
    }

    pub fn counts(&self) -> &Counts {
        &self.0.counts
    }

    /// The format written as `key` (a request's `response_format`), built with `grammar` unless
    /// a request before had the same: its masks and what its answers wrote are kept for the
    /// requests to come, of the last few formats.
    pub fn schema<E>(
        &self,
        key: &str,
        grammar: impl FnOnce() -> std::result::Result<Grammar, E>,
    ) -> std::result::Result<Arc<Schema>, E> {
        let mut schemas = self.0.schemas.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = schemas.iter().position(|(known, _)| known == key) {
            let found = schemas.remove(at);
            schemas.push(found);
        } else {
            let id = self.0.next.fetch_add(1, Ordering::SeqCst);
            let schema = Schema {
                id,
                grammar: grammar()?,
                follows: Mutex::new(HashMap::new()),
                dead: Mutex::new(HashSet::new()),
            };
            if schemas.len() >= FORMATS {
                schemas.remove(0);
            }
            schemas.push((key.to_string(), Arc::new(schema)));
        }
        Ok(schemas.last().map(|(_, schema)| schema.clone()).expect("a format was just put there"))
    }

    /// Submits `request`, held to `format` if there is one. `tokens` gives what each token
    /// writes, the first time a request is held.
    pub fn submit(
        &self,
        batcher: &BatchHandle,
        request: Request,
        format: Option<Format>,
        tokens: impl FnOnce() -> Vec<Option<Vec<u8>>>,
    ) -> Result<(Generation, Option<Hold>)> {
        let Some(format) = format else { return Ok((batcher.submit(request)?, None)) };
        self.0.vocabulary.get_or_init(|| Vocabulary::new(tokens()));
        let prompt = request.tokens.len();
        // the worker asks about the request only once it is in the table: it waits for this lock
        let mut held = self.0.held.lock().unwrap_or_else(|e| e.into_inner());
        let generation = batcher.submit(request)?;
        let first = match format.after {
            Some(_) => Place::Before,
            None => Place::In(format.schema.grammar.start()),
        };
        let hold = Hold {
            shared: self.0.clone(),
            id: generation.id(),
            schema: format.schema.clone(),
            after: format.after,
            stops: format.stops.clone(),
            place: first,
        };
        held.insert(generation.id(), Held { format, prompt, path: Vec::new(), places: vec![first], learned: 0 });
        Ok((generation, Some(hold)))
    }
}

impl Held {
    /// Where the answer is after `token`, read at `place`.
    fn after(&self, vocabulary: &Vocabulary, place: Place, token: u32) -> Place {
        advance(&self.format.schema.grammar, vocabulary, self.format.after, &self.format.stops, place, token)
    }

    /// Where the answer is after `generated`, its tokens so far (some of them proposed, perhaps:
    /// what is kept of the tokens asked about before is what they share with these).
    fn place(&mut self, vocabulary: &Vocabulary, generated: &[u32]) -> Place {
        let shared = self.path.iter().zip(generated).take_while(|(a, b)| a == b).count();
        self.path.truncate(shared);
        self.places.truncate(shared + 1);
        self.learned = self.learned.min(shared);
        for &token in &generated[shared..] {
            let next = self.after(vocabulary, self.places[self.path.len()], token);
            self.path.push(token);
            self.places.push(next);
        }
        self.places[self.path.len()]
    }

    /// Tells [`Schema::follows`] what the answer wrote between its values since it was last
    /// told: `generated` are tokens the request has, none of them proposed.
    fn learn(&mut self, vocabulary: &Vocabulary, counts: &Counts, generated: &[u32]) {
        self.place(vocabulary, generated);
        if generated.len() <= self.learned {
            return;
        }
        let schema = self.format.schema.clone();
        let stops = !self.format.stops.is_empty();
        let mut follows = schema.follows.lock().unwrap_or_else(|e| e.into_inner());
        let (mut run, mut longest, mut runs, mut forced) = (0u64, 0u64, 0u64, 0u64);
        with_masks(|masks| {
            for at in self.learned..generated.len() {
                let Place::In(state) = self.places[at] else { continue };
                let token = self.path[at];
                counts.tokens.fetch_add(1, Ordering::Relaxed);
                match masks.by_state.get(&(schema.id, state, stops)).and_then(|mask| mask.only) {
                    Some(_) => {
                        run += 1;
                        forced += 1;
                        runs += (run == 1) as u64;
                        longest = longest.max(run);
                    }
                    None => run = 0,
                }
                if schema.grammar.open(&state) {
                    continue;
                }
                follows.entry(state).and_modify(|follow| follow.saw(token)).or_insert(Follow { token, sure: 1 });
            }
        });
        counts.forced.fetch_add(forced, Ordering::Relaxed);
        counts.forced_runs.fetch_add(runs, Ordering::Relaxed);
        counts.forced_longest.fetch_max(longest, Ordering::Relaxed);
        self.learned = generated.len();
    }

    /// Whether the answer at `state` can go on with `token`.
    fn takes(&self, vocabulary: &Vocabulary, state: &State, token: u32) -> bool {
        let grammar = &self.format.schema.grammar;
        match self.format.stops.contains(&token) {
            true => grammar.complete(state),
            false => {
                vocabulary.bytes(token).is_some_and(|bytes| !bytes.is_empty() && grammar.feed(state, bytes).is_some())
            }
        }
    }

    /// The mask of `state` among `masks`, built if it is not there: the tokens the answer can go
    /// on with, and those that end it where it is complete or where nothing can follow (nested
    /// deeper than the grammar reads).
    fn mask<'a>(
        &self,
        vocabulary: &Vocabulary,
        counts: &Counts,
        masks: &'a mut Masks,
        state: &State,
        width: usize,
    ) -> Result<&'a Mask> {
        let key = (self.format.schema.id, *state, !self.format.stops.is_empty());
        masks.clock += 1;
        let now = masks.clock;
        if !masks.by_state.contains_key(&key) {
            let start = Instant::now();
            let grammar = &self.format.schema.grammar;
            let mut allowed = vocabulary.allowed(grammar, state);
            allowed.resize(width, false);
            let mut count = allowed.iter().filter(|allowed| **allowed).count();
            if grammar.complete(state) || count == 0 {
                for &stop in &self.format.stops {
                    if let Some(slot) = allowed.get_mut(stop as usize).filter(|slot| !**slot) {
                        *slot = true;
                        count += 1;
                    }
                }
            }
            let only = match count {
                1 => allowed.iter().position(|allowed| *allowed).map(|id| id as u32),
                _ => None,
            };
            if masks.by_state.len() >= MASKS {
                let oldest = masks.by_state.iter().min_by_key(|(_, mask)| mask.used).map(|(key, _)| *key);
                if let Some(oldest) = oldest {
                    masks.by_state.remove(&oldest);
                }
            }
            let allowed = Array::from_slice(&allowed, &[width as i32])?;
            masks.by_state.insert(key, Mask { allowed, used: now, only, none: count == 0 });
            counts.masks.fetch_add(1, Ordering::Relaxed);
            counts.mask_micros.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let mask = masks.by_state.get_mut(&key).ok_or_else(|| mlx_rt::Error::new("a mask just built is not there"))?;
        mask.used = now;
        Ok(mask)
    }
}

/// Runs `with` on the masks.
fn with_masks<T>(with: impl FnOnce(&mut Masks) -> T) -> T {
    MASKS_KEPT.with(|masks| with(&mut masks.borrow_mut()))
}

/// A row of `width` that allows every token.
fn free(width: usize) -> Result<Array> {
    FREE.with(|kept| {
        let mut kept = kept.borrow_mut();
        match kept.as_ref() {
            Some((of, row)) if *of == width => Ok(row.clone()),
            _ => {
                let row = Array::from_slice(&vec![true; width], &[width as i32])?;
                *kept = Some((width, row.clone()));
                Ok(row)
            }
        }
    })
}

impl LogitsHook for Constraints {
    fn logits(&mut self, _rows: &[HookRow], logits: Array) -> Result<Array> {
        Ok(logits)
    }

    fn logits_after(&mut self, rows: &[HookRow], seen: &[&[u32]], logits: Array) -> Result<Array> {
        let Some(vocabulary) = self.0.vocabulary.get() else { return Ok(logits) };
        let start = Instant::now();
        let counts = &self.0.counts;
        let width = logits.shape().last().copied().unwrap_or(0) as usize;
        self.0.width.store(width, Ordering::Relaxed);
        let mut masks: Vec<Option<Array>> = Vec::with_capacity(rows.len());
        {
            let mut held = self.0.held.lock().unwrap_or_else(|e| e.into_inner());
            for (row, seen) in rows.iter().zip(seen) {
                let Some(held) = held.get_mut(&row.request) else {
                    masks.push(None);
                    continue;
                };
                let Some(generated) = seen.get(held.prompt..) else {
                    masks.push(None);
                    continue;
                };
                let Place::In(state) = held.place(vocabulary, generated) else {
                    masks.push(None);
                    continue;
                };
                let (allowed, none) = with_masks(|masks| {
                    held.mask(vocabulary, counts, masks, &state, width).map(|mask| (mask.allowed.clone(), mask.none))
                })?;
                if none {
                    // nothing to end it with: the server ends it here ([`Hold::ended_before`])
                    held.format.schema.dead.lock().unwrap_or_else(|e| e.into_inner()).insert(state);
                    masks.push(None);
                    continue;
                }
                masks.push(Some(allowed));
            }
        }
        let masked = masks.iter().filter(|mask| mask.is_some()).count();
        if masked == 0 {
            return Ok(logits);
        }
        let free = match masked == masks.len() {
            true => None,
            false => Some(free(width)?),
        };
        let per_row: Vec<&Array> = masks
            .iter()
            .map(|mask| mask.as_ref().or(free.as_ref()))
            .collect::<Option<_>>()
            .ok_or_else(|| mlx_rt::Error::new("a row without a mask"))?;
        let allowed = stack(&per_row, 0)?;
        let mut never = Array::from_f32(&[f32::NEG_INFINITY], &[1])?;
        if let Some(dtype) = logits.dtype() {
            never = never.astype(dtype)?;
        }
        let out = where_(&allowed, &logits, &never);
        counts.rows.fetch_add(masked as u64, Ordering::Relaxed);
        counts.micros.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        out
    }

    fn wants(&self, request: u64) -> bool {
        self.0.held.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&request)
    }

    fn checks_proposed(&self, request: u64) -> bool {
        self.0.proposals && self.wants(request)
    }

    fn admits(&mut self, request: u64, seen: &[u32], proposed: &[u32]) -> usize {
        let Some(vocabulary) = self.0.vocabulary.get() else { return 0 };
        let start = Instant::now();
        let mut held = self.0.held.lock().unwrap_or_else(|e| e.into_inner());
        let Some(held) = held.get_mut(&request) else { return proposed.len() };
        let Some(generated) = seen.get(held.prompt..) else { return 0 };
        // asked at every step with the tokens the request has: what they tell is kept
        held.learn(vocabulary, &self.0.counts, generated);
        let mut place = held.place(vocabulary, generated);
        let mut admitted = 0;
        for &token in proposed {
            match place {
                Place::In(state) if !held.takes(vocabulary, &state, token) => break,
                Place::Out => break,
                _ => {}
            }
            admitted += 1;
            place = held.after(vocabulary, place, token);
        }
        self.0.counts.refused.fetch_add((proposed.len() - admitted) as u64, Ordering::Relaxed);
        self.0.counts.micros.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        admitted
    }

    fn expects(&mut self, request: u64, seen: &[u32], most: usize) -> Vec<u32> {
        let Some(vocabulary) = self.0.vocabulary.get() else { return Vec::new() };
        let start = Instant::now();
        let counts = &self.0.counts;
        let mut held = self.0.held.lock().unwrap_or_else(|e| e.into_inner());
        let Some(held) = held.get_mut(&request) else { return Vec::new() };
        let Some(generated) = seen.get(held.prompt..) else { return Vec::new() };
        let mut place = held.place(vocabulary, generated);
        let schema = held.format.schema.clone();
        let grammar = &schema.grammar;
        let follows = schema.follows.lock().unwrap_or_else(|e| e.into_inner());
        let width = self.0.width.load(Ordering::Relaxed);
        let mut expected = Vec::new();
        while expected.len() < most {
            let Place::In(state) = place else { break };
            if grammar.open(&state) {
                break;
            }
            // the one token the grammar leaves, or the one the answers before went on with
            let only = with_masks(|masks| match width {
                // no row masked yet: the width of a mask is not known
                0 => None,
                _ => held.mask(vocabulary, counts, masks, &state, width).map(|mask| mask.only).unwrap_or(None),
            });
            let token = match only {
                Some(token) => {
                    counts.expected_forced.fetch_add(1, Ordering::Relaxed);
                    token
                }
                None => match follows.get(&state) {
                    Some(follow) if follow.sure >= AGREED && held.takes(vocabulary, &state, follow.token) => {
                        counts.expected_agreed.fetch_add(1, Ordering::Relaxed);
                        follow.token
                    }
                    _ => break,
                },
            };
            expected.push(token);
            place = held.after(vocabulary, place, token);
        }
        counts.micros.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        expected
    }
}
