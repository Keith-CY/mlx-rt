//! A request's `response_format` on mlx-rt's batcher (the `batcher` feature, which is what makes
//! this crate depend on mlx-rt): the logits hook that leaves a request held to JSON only the
//! tokens its answer can go on with ([`crate::json`]).
//!
//! An engine makes one [`Constraints`], gives a clone of it to the batcher as its hook, and
//! submits its requests through [`Constraints::submit`]: with a [`Format`] for a request that is
//! held, without for the others.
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
//! the same task wrote there before (the keys of a schema, the quotes and commas around them, a
//! value every answer has). They are read in one step with the token before them, and checked
//! like any proposed token. A task is what the engine names one ([`Constraints::task`]): the
//! requests whose answers it expects to be alike, those with one system prompt and one format,
//! say. The answers of another task tell nothing, and a request of no task is told nothing and
//! tells nothing. How long an answer takes shows how like the answers before it is, so requests
//! that must learn nothing of each other belong to different tasks.
//!
//! A format held compact ([`Format::compact`]) has the same grammar and one rule more: outside a
//! string no token of white space alone, but one space right after a colon or a comma, so the
//! model writes its answer on one line; where the grammar leaves nothing else, they stay. The
//! white space inside the tokens that carry something else is for the engine to take out of what
//! it sends ([`Squeeze`](crate::Squeeze)).
//!
//! A mask is a boolean per token of the vocabulary, built once per state of a format's grammar
//! and kept on the device for the requests held to that format: a step stacks the masks of its
//! rows.
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use mlx_rt::serve::{BatchHandle, Generation, HookRow, LogitsHook, Request};
use mlx_rt::{stack, where_, Array, Result};

use crate::compact::{is_blank, JsonText as Text, ANY, NONE, SPACE};
use crate::json::{Grammar, State, Vocabulary};

/// The most states a mask is kept for, over all formats (a boolean per token of the vocabulary
/// each, on the device), the least recently used making room: an answer to a schema of a dozen keys
/// passes through a hundred or so, the same ones as the answers before it but for the values
/// it chooses, and inside a string the state is the same token after token, but for an escape
/// or a character begun.
const MASKS: usize = 256;
/// The most formats kept for the requests to come, and the most tasks.
const FORMATS: usize = 4;
const TASKS: usize = 32;
/// How sure a state's token must be to be expected there, and the surest it gets: one more each
/// time an answer goes on from the state with the token, two fewer each time with another, which
/// takes its place once nothing is left. One answer is enough; after a few, one that differs
/// (a date where there is mostly none) does not stop the token being expected.
const AGREED: u8 = 1;
const SUREST: u8 = 4;

/// What the answers went on with from a state, and how sure that is.
#[derive(Clone, Copy)]
struct Follow {
    token: u32,
    sure: u8,
    /// The request whose answer put the token here
    by: u64,
}

impl Follow {
    /// The answer of request `by` went on with `token`.
    fn saw(&mut self, token: u32, by: u64) {
        if self.token == token {
            self.sure = (self.sure + 1).min(SUREST);
        } else if self.sure > 2 {
            self.sure -= 2;
        } else {
            *self = Follow { token, sure: 1, by };
        }
    }
}

/// What a token writes, for a compact answer: something else than white space, one space, or
/// other white space alone.
const SOLID: u8 = 0;
const ONE_SPACE: u8 = 1;
const BLANK: u8 = 2;

/// What the answers of a task wrote between their values.
#[derive(Default)]
pub struct Task {
    follows: Mutex<HashMap<State, Follow>>,
}

/// What the tokens expected from a task's answers did for a request.
#[derive(Default)]
pub struct Drafted {
    /// Steps in which the request read tokens of its answer
    pub passes: AtomicU32,
    /// Tokens expected from the answers before, and of them those the request has
    pub offered: AtomicU32,
    pub accepted: AtomicU32,
}

/// A `response_format`: its grammar.
pub struct Schema {
    id: u64,
    grammar: Grammar,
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
    /// No white space outside the strings, but one space after a colon or a comma
    pub compact: bool,
    /// The task the request is of, if it has one ([`Constraints::task`])
    pub task: Option<Arc<Task>>,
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
    /// Where the text of the answer is at each of `places`, for a compact format
    texts: Vec<Text>,
    /// How many of `path`, tokens the request has, [`Task::follows`] has been told
    learned: usize,
    drafted: Arc<Drafted>,
    /// The tokens last expected and whether each came from the answers before, and how many
    /// tokens of the answer they follow
    expected: Vec<(u32, bool)>,
    expected_after: usize,
}

/// What the hook did, counted over all its requests: for an engine's statistics.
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
    /// By token: [`SOLID`], [`ONE_SPACE`] or [`BLANK`]
    blank: OnceLock<Vec<u8>>,
    held: Mutex<HashMap<u64, Held>>,
    schemas: Mutex<Vec<(String, Arc<Schema>)>>,
    tasks: Mutex<Vec<(String, Arc<Task>)>>,
    /// The most tokens expected in one step: none with 0
    most: usize,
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
    /// For a request of a task
    pub drafted: Option<Arc<Drafted>>,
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
    /// Of a compact format: the grammar takes white space alone here, so it is left
    blank_only: bool,
}

/// The masks: by format ([`Schema::id`]), by state, by whether the tokens that end an answer
/// are allowed, and by the white space left (all, one space, or none).
#[derive(Default)]
struct Masks {
    by_state: HashMap<(u64, State, bool, u8), Mask>,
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
    /// proposes its own, `most` in a step; without, every token of a held answer is picked before
    /// the next is read.
    pub fn new(proposals: bool, most: usize) -> Constraints {
        Constraints(Arc::new(Shared {
            vocabulary: OnceLock::new(),
            blank: OnceLock::new(),
            held: Mutex::new(HashMap::new()),
            schemas: Mutex::new(Vec::new()),
            tasks: Mutex::new(Vec::new()),
            most,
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
            let schema = Schema { id, grammar: grammar()?, dead: Mutex::new(HashSet::new()) };
            if schemas.len() >= FORMATS {
                schemas.remove(0);
            }
            schemas.push((key.to_string(), Arc::new(schema)));
        }
        Ok(schemas.last().map(|(_, schema)| schema.clone()).expect("a format was just put there"))
    }

    /// The task named `key` (a system prompt and a format, say), of the last few: `None` when
    /// nothing is expected from the answers before (the hook was made with `most` 0).
    pub fn task(&self, key: &str) -> Option<Arc<Task>> {
        if self.0.most == 0 {
            return None;
        }
        let mut tasks = self.0.tasks.lock().unwrap_or_else(|e| e.into_inner());
        match tasks.iter().position(|(known, _)| known == key) {
            Some(at) => {
                let found = tasks.remove(at);
                tasks.push(found);
            }
            None => {
                if tasks.len() >= TASKS {
                    tasks.remove(0);
                }
                tasks.push((key.to_string(), Arc::default()));
            }
        }
        tasks.last().map(|(_, task)| task.clone())
    }

    /// Reads what each token writes (`tokens`) now, and not with the first request held to a
    /// format, so that the first such request does not wait for it; `compact` for the table a
    /// compact format needs too. The size of the vocabulary.
    pub fn prepare(&self, compact: bool, tokens: impl FnOnce() -> Vec<Option<Vec<u8>>>) -> usize {
        let vocabulary = self.0.vocabulary.get_or_init(|| Vocabulary::new(tokens()));
        if compact {
            self.blank_kinds(vocabulary);
        }
        vocabulary.len()
    }

    /// By token, whether it writes white space alone, for a compact format.
    fn blank_kinds(&self, vocabulary: &Vocabulary) {
        self.0.blank.get_or_init(|| {
            let kind = |id| match vocabulary.bytes(id) {
                Some(b" ") => ONE_SPACE,
                Some(bytes) if !bytes.is_empty() && bytes.iter().all(|byte| is_blank(*byte)) => BLANK,
                _ => SOLID,
            };
            (0..vocabulary.len() as u32).map(kind).collect()
        });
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
        let vocabulary = self.0.vocabulary.get_or_init(|| Vocabulary::new(tokens()));
        if format.compact {
            self.blank_kinds(vocabulary);
        }
        let prompt = request.tokens.len();
        // the worker asks about the request only once it is in the table: it waits for this lock
        let mut held = self.0.held.lock().unwrap_or_else(|e| e.into_inner());
        let generation = batcher.submit(request)?;
        let first = match format.after {
            Some(_) => Place::Before,
            None => Place::In(format.schema.grammar.start()),
        };
        let drafted = Arc::new(Drafted::default());
        let hold = Hold {
            shared: self.0.clone(),
            id: generation.id(),
            schema: format.schema.clone(),
            after: format.after,
            stops: format.stops.clone(),
            place: first,
            drafted: format.task.is_some().then(|| drafted.clone()),
        };
        let held_request = Held {
            format,
            prompt,
            path: Vec::new(),
            places: vec![first],
            texts: vec![Text::default()],
            learned: 0,
            drafted,
            expected: Vec::new(),
            expected_after: 0,
        };
        held.insert(generation.id(), held_request);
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
        self.texts.truncate(shared + 1);
        self.learned = self.learned.min(shared);
        for &token in &generated[shared..] {
            let next = self.after(vocabulary, self.places[self.path.len()], token);
            let text = self.read(vocabulary, self.texts[self.path.len()], self.places[self.path.len()], token);
            self.path.push(token);
            self.places.push(next);
            self.texts.push(text);
        }
        self.places[self.path.len()]
    }

    /// Where the text is after `token`, read at `place` with the text at `text`.
    fn read(&self, vocabulary: &Vocabulary, mut text: Text, place: Place, token: u32) -> Text {
        if self.format.compact && matches!(place, Place::In(_)) && !self.format.stops.contains(&token) {
            for &byte in vocabulary.bytes(token).unwrap_or_default() {
                text.feed(byte);
            }
        }
        text
    }

    /// The white space a mask leaves where the text is at `text`.
    fn blanks(&self, text: &Text) -> u8 {
        match self.format.compact {
            true => text.blanks(),
            false => ANY,
        }
    }

    /// Tells [`Task::follows`] what the answer wrote between its values since it was last
    /// told: `generated` are tokens the request has, none of them proposed.
    fn learn(&mut self, vocabulary: &Vocabulary, counts: &Counts, request: u64, generated: &[u32]) {
        self.place(vocabulary, generated);
        // of the tokens last expected from the answers before, those the request has
        if generated.len() > self.expected_after {
            let has = generated[self.expected_after..].iter().zip(&self.expected).take_while(|(a, (b, _))| *a == b);
            let accepted = has.filter(|(_, (_, from_answers))| *from_answers).count();
            self.drafted.accepted.fetch_add(accepted as u32, Ordering::Relaxed);
        }
        self.expected.clear();
        if generated.len() <= self.learned {
            return;
        }
        let schema = self.format.schema.clone();
        let task = self.format.task.clone();
        let stops = !self.format.stops.is_empty();
        let mut follows = task.as_ref().map(|task| task.follows.lock().unwrap_or_else(|e| e.into_inner()));
        let (mut run, mut longest, mut runs, mut forced) = (0u64, 0u64, 0u64, 0u64);
        with_masks(|masks| {
            for at in self.learned..generated.len() {
                let Place::In(state) = self.places[at] else { continue };
                let token = self.path[at];
                counts.tokens.fetch_add(1, Ordering::Relaxed);
                let blanks = self.blanks(&self.texts[at]);
                match masks.by_state.get(&(schema.id, state, stops, blanks)).and_then(|mask| mask.only) {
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
                if let Some(follows) = follows.as_mut() {
                    let new = Follow { token, sure: 1, by: request };
                    follows.entry(state).and_modify(|follow| follow.saw(token, request)).or_insert(new);
                }
            }
        });
        counts.forced.fetch_add(forced, Ordering::Relaxed);
        counts.forced_runs.fetch_add(runs, Ordering::Relaxed);
        counts.forced_longest.fetch_max(longest, Ordering::Relaxed);
        self.learned = generated.len();
    }

    /// Whether the answer at `state`, its text at `text`, can go on with `token`: what the mask
    /// there says. `blank` and `width` are those of [`Held::mask`].
    #[allow(clippy::too_many_arguments)]
    fn takes(
        &self,
        vocabulary: &Vocabulary,
        blank: &[u8],
        counts: &Counts,
        width: usize,
        state: &State,
        text: &Text,
        token: u32,
    ) -> bool {
        let grammar = &self.format.schema.grammar;
        if self.format.stops.contains(&token) {
            return grammar.complete(state);
        }
        if !vocabulary.bytes(token).is_some_and(|bytes| !bytes.is_empty() && grammar.feed(state, bytes).is_some()) {
            return false;
        }
        let blanks = self.blanks(text);
        let kind = blank.get(token as usize).copied().unwrap_or(SOLID);
        if blanks == ANY || kind == SOLID || (blanks == SPACE && kind == ONE_SPACE) {
            return true;
        }
        // white space the mask leaves only where the grammar takes nothing else; before a row
        // was masked the width of a mask is not known, and the token is not read
        width > 0
            && with_masks(|masks| {
                self.mask(vocabulary, blank, counts, masks, state, text, width).is_ok_and(|mask| mask.blank_only)
            })
    }

    /// The mask of `state` among `masks`, built if it is not there: the tokens the answer can go
    /// on with, and those that end it where it is complete or where nothing can follow (nested
    /// deeper than the grammar reads). Of a compact format, with the text at `text`: without
    /// the tokens of white space alone it does not leave there (`blank` tells them), unless the
    /// grammar takes nothing else.
    #[allow(clippy::too_many_arguments)]
    fn mask<'a>(
        &self,
        vocabulary: &Vocabulary,
        blank: &[u8],
        counts: &Counts,
        masks: &'a mut Masks,
        state: &State,
        text: &Text,
        width: usize,
    ) -> Result<&'a Mask> {
        let blanks = self.blanks(text);
        let key = (self.format.schema.id, *state, !self.format.stops.is_empty(), blanks);
        masks.clock += 1;
        let now = masks.clock;
        if !masks.by_state.contains_key(&key) {
            let start = Instant::now();
            let grammar = &self.format.schema.grammar;
            let mut allowed = vocabulary.allowed(grammar, state);
            allowed.resize(width, false);
            let mut blank_only = false;
            if blanks != ANY {
                let stays = |id: usize| match blank.get(id).copied().unwrap_or(SOLID) {
                    SOLID => true,
                    ONE_SPACE => blanks == SPACE,
                    _ => false,
                };
                blank_only = !allowed.iter().enumerate().any(|(id, allowed)| *allowed && stays(id));
                if !blank_only {
                    for (id, allowed) in allowed.iter_mut().enumerate() {
                        *allowed = *allowed && stays(id);
                    }
                }
            }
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
            masks.by_state.insert(key, Mask { allowed, used: now, only, none: count == 0, blank_only });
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
        let blank = self.0.blank.get().map_or(&[][..], Vec::as_slice);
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
                let text = held.texts[held.path.len()];
                let (allowed, none) = with_masks(|masks| {
                    held.mask(vocabulary, blank, counts, masks, &state, &text, width)
                        .map(|mask| (mask.allowed.clone(), mask.none))
                })?;
                if none {
                    // nothing to end it with: the engine ends it here ([`Hold::ended_before`])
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
        let blank = self.0.blank.get().map_or(&[][..], Vec::as_slice);
        let width = self.0.width.load(Ordering::Relaxed);
        let counts = &self.0.counts;
        let start = Instant::now();
        let mut held = self.0.held.lock().unwrap_or_else(|e| e.into_inner());
        let Some(held) = held.get_mut(&request) else { return proposed.len() };
        let Some(generated) = seen.get(held.prompt..) else { return 0 };
        // asked at every step with the tokens the request has: what they tell is kept
        held.learn(vocabulary, counts, request, generated);
        held.drafted.passes.fetch_add(1, Ordering::Relaxed);
        let mut place = held.place(vocabulary, generated);
        let mut text = held.texts[held.path.len()];
        let mut admitted = 0;
        for &token in proposed {
            match place {
                Place::In(state) if !held.takes(vocabulary, blank, counts, width, &state, &text, token) => break,
                Place::Out => break,
                _ => {}
            }
            admitted += 1;
            text = held.read(vocabulary, text, place, token);
            place = held.after(vocabulary, place, token);
        }
        self.0.counts.refused.fetch_add((proposed.len() - admitted) as u64, Ordering::Relaxed);
        self.0.counts.micros.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        admitted
    }

    fn expects(&mut self, request: u64, seen: &[u32], most: usize) -> Vec<u32> {
        let Some(vocabulary) = self.0.vocabulary.get() else { return Vec::new() };
        let blank = self.0.blank.get().map_or(&[][..], Vec::as_slice);
        let start = Instant::now();
        let counts = &self.0.counts;
        let mut held = self.0.held.lock().unwrap_or_else(|e| e.into_inner());
        let Some(held) = held.get_mut(&request) else { return Vec::new() };
        let Some(generated) = seen.get(held.prompt..) else { return Vec::new() };
        let mut place = held.place(vocabulary, generated);
        let mut text = held.texts[held.path.len()];
        let schema = held.format.schema.clone();
        let grammar = &schema.grammar;
        let task = held.format.task.clone();
        let follows = task.as_ref().map(|task| task.follows.lock().unwrap_or_else(|e| e.into_inner()));
        let width = self.0.width.load(Ordering::Relaxed);
        let most = most.min(self.0.most);
        let mut expected = Vec::new();
        let mut from_answers = Vec::new();
        while expected.len() < most {
            let Place::In(state) = place else { break };
            if grammar.open(&state) {
                break;
            }
            // the one token the grammar leaves, or the one the answers before went on with
            let only = with_masks(|masks| match width {
                // no row masked yet: the width of a mask is not known
                0 => None,
                _ => held
                    .mask(vocabulary, blank, counts, masks, &state, &text, width)
                    .map(|mask| mask.only)
                    .unwrap_or(None),
            });
            let token = match only {
                Some(token) => {
                    counts.expected_forced.fetch_add(1, Ordering::Relaxed);
                    from_answers.push(false);
                    token
                }
                None => match follows.as_ref().and_then(|follows| follows.get(&state)) {
                    Some(follow)
                        if follow.sure >= AGREED
                            && held.takes(vocabulary, blank, counts, width, &state, &text, follow.token) =>
                    {
                        counts.expected_agreed.fetch_add(1, Ordering::Relaxed);
                        // what this answer wrote itself earlier is no answer before it
                        from_answers.push(follow.by != request);
                        follow.token
                    }
                    _ => break,
                },
            };
            expected.push(token);
            text = held.read(vocabulary, text, place, token);
            place = held.after(vocabulary, place, token);
        }
        drop(follows);
        let offered = from_answers.iter().filter(|from| **from).count();
        held.drafted.offered.fetch_add(offered as u32, Ordering::Relaxed);
        held.expected = expected.iter().copied().zip(from_answers).collect();
        held.expected_after = generated.len();
        counts.micros.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        expected
    }
}
