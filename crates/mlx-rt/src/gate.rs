//! A token that workers pass between them, so that one of them at a time runs a step, by priority.
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use crate::worker::{first_line, LINES};

/// Numbers for gates and for the workers behind them.
static NEXT: AtomicU64 = AtomicU64::new(1);

/// Lets several workers share the GPU by priority.
///
/// Each [`Worker`](crate::Worker) has its own thread and its own Metal command queue, and nothing
/// decides between two of them: measured on an M3 Ultra, a decode step on one worker took about 70
/// times as long while another worker read a long prompt. Workers made with the same gate
/// ([`WorkerOptions::gate`](crate::WorkerOptions::gate)) pass a token between them, and only the
/// worker that holds it runs a step. The order of steps a worker keeps for its own tasks then holds
/// across all the workers behind the gate:
///
/// - At the end of a step, the worker keeps the token unless another worker behind the gate waits
///   with a task of a higher priority than its own most urgent one, or of the same priority: then
///   the other worker gets it. So workers with tasks of the same priority take turns, a step each,
///   in the order they asked for the token.
/// - At a yield point ([`Cx::yield_point`](crate::Cx::yield_point)), the tasks of a higher priority
///   than the yielding one run first, the most urgent first, on whichever worker they are; at the
///   same priority the yielding worker's own go first, and then they take turns with the others. For
///   a task of another worker, the yielding worker hands the token over, and it goes on once it has
///   the token back and no such task waits any more.
/// - Before it hands the token over, a worker waits until the GPU has done the work it gave it
///   ([`synchronize`](crate::synchronize)), so the next holder finds the GPU free of it. That costs
///   the overlap of a decode loop that runs one step ahead, at a hand-over only: a worker that keeps
///   the token does not wait.
/// - A worker waiting for the token sleeps on a condition variable. Its tasks can still be queued,
///   raised, lowered and cancelled meanwhile, and values whose last handle is dropped are still
///   dropped: none of that needs the token.
/// - A task that waits for work outside the worker ([`Step::Wait`](crate::Step::Wait)) is in none
///   of its worker's lines, so its worker does not ask for the token for it: while the Neural
///   Engine works for it, the GPU goes to the other tasks behind the gate. Once woken, it asks for
///   the token like a task that was just queued.
///
/// Promised, in addition to what [`Worker`](crate::Worker) promises for one worker: once a task
/// has been submitted to a worker behind the gate, no step of a task of a lower priority starts on
/// any worker behind the gate before it has ended, has been cancelled or has been lowered, except
/// while it waits for work outside its worker; and at a yield point a task of a higher priority waiting on any worker behind the gate runs before the
/// yielding step goes on. A worker that panics in a step, or is dropped, does not keep the token.
///
/// What a gate does not solve:
///
/// - MLX's own limits are one for the whole process: at most ten command buffers in flight (its
///   scheduler counts them for all threads together, and an evaluation waits while there are more),
///   and its memory counters and limits. Behind a gate only the holder commits work, so among the
///   workers behind it the count is the holder's; but the work of every other thread that uses MLX,
///   ungated workers included, still counts against the same limits, and still makes the holder
///   wait. Memory is not divided between the workers either; see [`memory`](crate::memory).
/// - Anything about other processes, the window server or Core ML using the GPU.
/// - Work outside the steps. Dropping a value does not take the token, even if its destructor
///   evaluates something.
/// - A step that waits for something only another worker behind the same gate can do. The token is
///   held for the whole step, so that would never come: waiting for a task of a worker behind the
///   same gate from a step is an error ([`Task::wait`](crate::Task::wait)), and other ways of
///   waiting are the step's own to avoid.
/// - Any bound in time, as for one worker: a task waits for the running step of whichever worker
///   holds the token to end or to reach a yield point.
///
/// ```
/// use mlx_rt::{Array, Gate, Priority, Step, Worker, WorkerOptions};
///
/// let gate = Gate::new();
/// let reader = Worker::spawn_with("reader", WorkerOptions::new().gate(&gate)).unwrap();
/// let talker = Worker::spawn_with("talker", WorkerOptions::new().gate(&gate)).unwrap();
/// let background = reader.spawn_task(Priority::Background, |_| Array::scalar(1.0f32)?.item_f32().map(Step::Done));
/// let interactive = talker.spawn_task(Priority::Interactive, |_| Array::scalar(2.0f32)?.item_f32().map(Step::Done));
/// assert_eq!((background.wait().unwrap(), interactive.wait().unwrap()), (1.0, 2.0));
/// ```
#[derive(Clone)]
pub struct Gate {
    inner: Arc<Inner>,
}

impl Gate {
    pub fn new() -> Gate {
        let inner = Inner {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
            wanted: AtomicU8::new(0),
            holder: AtomicU64::new(0),
        };
        Gate { inner: Arc::new(inner) }
    }

    /// A place at the gate for one more worker.
    pub(crate) fn link(&self) -> Link {
        Link { inner: self.inner.clone(), worker: NEXT.fetch_add(1, Ordering::Relaxed) }
    }
}

impl Default for Gate {
    fn default() -> Gate {
        Gate::new()
    }
}

impl std::fmt::Debug for Gate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Gate(#{})", self.inner.id)
    }
}

struct Inner {
    id: u64,
    state: Mutex<State>,
    /// Woken whenever the holder or a worker's wish changes
    changed: Condvar,
    /// Bit `i` is set while a worker waits for the token for line `i`: what a yield point of the
    /// holder reads, without the lock
    wanted: AtomicU8,
    /// The worker that holds the token, 0 for none, as `State::holder` says it
    holder: AtomicU64,
}

/// Who holds the token and who waits for it.
#[derive(Default)]
struct State {
    holder: Option<u64>,
    /// The line the holder was given the token for
    granted: usize,
    /// The workers that wait for the token, which the holder never does
    wants: HashMap<u64, Want>,
    next_turn: u64,
}

/// What a worker waiting for the token wants it for.
struct Want {
    /// The most urgent line of the worker's tasks, [`LINES`] if it has none
    local: usize,
    /// The line of a step that handed the token over at a yield point and waits to go on,
    /// [`LINES`] if none
    paused: usize,
    /// When it started to wait for its line: workers of one line take turns in this order
    turn: u64,
    /// Values are to be dropped on the worker: its wait returns, and it waits again afterwards
    poked: bool,
}

impl Want {
    fn line(&self) -> usize {
        self.local.min(self.paused)
    }
}

impl State {
    /// The waiting worker that should have the token next: the most urgent line; within a line, a
    /// worker whose step is paused at a yield point for that line, so that it goes on before others
    /// of its priority start; and then the one that has waited longest.
    fn next(&self) -> Option<(u64, usize)> {
        let waiting = self.wants.iter().filter(|(_, want)| want.line() < LINES);
        let first = waiting.min_by_key(|(_, want)| (want.line(), want.paused > want.local, want.turn));
        first.map(|(&worker, want)| (worker, want.line()))
    }

    /// Gives the free token to the worker that should have it, if one waits.
    fn grant(&mut self) {
        let next = self.next();
        if let Some((worker, line)) = next {
            self.wants.remove(&worker);
            self.granted = line;
        }
        self.holder = next.map(|(worker, _)| worker);
    }

    /// Whether a waiting worker should have the token rather than the holder, whose most urgent
    /// line is `local`: one that waits for a more urgent line; or for the same line once the holder
    /// has run a step, or once what the holder was given the token for has gone.
    fn others_first(&self, local: usize, stepped: bool) -> bool {
        let turns = stepped || local > self.granted;
        self.next().is_some_and(|(_, line)| line < local || (turns && line == local))
    }

    /// Records that `worker`, which does not hold the token, wants it for `local` and `paused` (or
    /// not at all if both are [`LINES`]); and gives it out if it is free.
    fn wish(&mut self, worker: u64, local: usize, paused: usize) {
        let line = local.min(paused);
        if line >= LINES {
            self.wants.remove(&worker);
        } else {
            let turn = &mut self.next_turn;
            let want = self.wants.entry(worker).or_insert(Want { local, paused, turn: *turn, poked: false });
            // a worker that comes to want another line waits behind those already waiting for it
            if want.line() != line || want.turn == *turn {
                want.turn = *turn;
                *turn += 1;
            }
            want.local = local;
            want.paused = paused;
        }
        if self.holder.is_none() {
            self.grant();
        }
    }

    fn wanted(&self) -> u8 {
        self.wants.values().filter(|want| want.line() < LINES).fold(0u8, |mask, want| mask | (1 << want.line()))
    }
}

/// One worker's place at a gate.
pub(crate) struct Link {
    inner: Arc<Inner>,
    worker: u64,
}

impl Link {
    pub(crate) fn gate(&self) -> u64 {
        self.inner.id
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // no code of a task runs while the lock is held, but a poisoned lock is no reason to stop
        self.inner.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Tells the others that something changed, after `state` has.
    fn changed(&self, state: &State) {
        self.inner.wanted.store(state.wanted(), Ordering::SeqCst);
        self.inner.holder.store(state.holder.unwrap_or(0), Ordering::SeqCst);
        self.inner.changed.notify_all();
    }

    fn holds(&self, state: &State) -> bool {
        state.holder == Some(self.worker)
    }

    /// The worker's tasks changed: `local` is its most urgent line with a task, [`LINES`] if none.
    /// Called under the worker's lock, so a task is waiting at the gate as soon as it is queued.
    pub(crate) fn local(&self, local: usize) {
        // The holder looks at its tasks itself, at the end of every step. Only the holder's own
        // thread gives the token up, under the worker's lock, which the caller holds: if the
        // worker holds the token now, it keeps it until this returns. And while the holder picks its
        // next step under the gate's lock ([`Link::keep`]), this must not take that lock again.
        if self.inner.holder.load(Ordering::SeqCst) == self.worker {
            return;
        }
        let mut state = self.lock();
        if self.holds(&state) {
            return;
        }
        let paused = state.wants.get(&self.worker).map_or(LINES, |want| want.paused);
        state.wish(self.worker, local, paused);
        self.changed(&state);
    }

    /// Wakes the worker if it waits for the token: it has values to drop.
    pub(crate) fn poke(&self) {
        let mut state = self.lock();
        if let Some(want) = state.wants.get_mut(&self.worker) {
            want.poked = true;
            self.inner.changed.notify_all();
        }
    }

    /// A task of the worker whose step runs was raised to `line`: a step of the worker paused at a
    /// yield point now asks for the token for that line, if it is more urgent. Called under the
    /// worker's lock.
    pub(crate) fn raise(&self, line: usize) {
        let mut state = self.lock();
        let (local, paused) = match state.wants.get(&self.worker) {
            Some(want) if want.paused < LINES => (want.local, want.paused.min(line)),
            _ => return,
        };
        state.wish(self.worker, local, paused);
        self.changed(&state);
    }

    /// A worker paused at a yield point asks again for the token, for `local` and `paused`, keeping
    /// a more urgent line it was raised to meanwhile. True if it holds the token. Called under the
    /// worker's lock.
    pub(crate) fn renew(&self, local: usize, paused: usize) -> bool {
        let mut state = self.lock();
        if !self.holds(&state) {
            let paused = state.wants.get(&self.worker).map_or(paused, |want| want.paused.min(paused));
            state.wish(self.worker, local, paused);
            self.changed(&state);
        }
        self.holds(&state)
    }

    /// Whether the worker holds the token, after asking for it for `local` if it does not. Called
    /// under the worker's lock.
    pub(crate) fn ask(&self, local: usize) -> bool {
        let mut state = self.lock();
        if !self.holds(&state) {
            let paused = state.wants.get(&self.worker).map_or(LINES, |want| want.paused);
            state.wish(self.worker, local, paused);
            self.changed(&state);
        }
        self.holds(&state)
    }

    /// Waits until the worker holds the token, until it wants it no more, or until it is poked.
    /// True if it holds it.
    pub(crate) fn wait(&self) -> bool {
        let mut state = self.lock();
        loop {
            if self.holds(&state) {
                return true;
            }
            match state.wants.get_mut(&self.worker) {
                None => return false,
                Some(want) if want.poked => {
                    want.poked = false;
                    return false;
                }
                Some(_) => {}
            }
            state = self.inner.changed.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// At the end of a step: unless another worker should have the token rather than the holder,
    /// whose most urgent line is `local` ([`State::others_first`]), runs `then`, in which the holder
    /// picks its next step, with the gate's lock held, so that no worker can ask for the token
    /// between the look and the pick; and returns what it gave. `None` if another worker should
    /// have the token. Called under the worker's lock.
    pub(crate) fn keep<R>(&self, local: usize, stepped: bool, then: impl FnOnce() -> R) -> Option<R> {
        let state = self.lock();
        match state.others_first(local, stepped) {
            true => None,
            false => Some(then()),
        }
    }

    /// The most urgent line a worker waits for the token for, [`LINES`] if none waits. Read without
    /// the lock: a worker that asks at this moment may be seen only at the next look.
    pub(crate) fn most_urgent(&self) -> usize {
        first_line(self.inner.wanted.load(Ordering::SeqCst))
    }

    /// The holder gives the token up, wanting it back for `local` and `paused` (or not at all if
    /// both are [`LINES`]), and the token goes to whoever should have it, which may be this worker
    /// again. True if it holds the token afterwards. Called under the worker's lock.
    pub(crate) fn pass(&self, local: usize, paused: usize) -> bool {
        let mut state = self.lock();
        if self.holds(&state) {
            state.holder = None;
        }
        state.wish(self.worker, local, paused);
        self.changed(&state);
        self.holds(&state)
    }

    /// The worker's thread ends: it wants nothing, and the token goes on if it held it.
    pub(crate) fn leave(&self) {
        let mut state = self.lock();
        state.wants.remove(&self.worker);
        if self.holds(&state) {
            state.holder = None;
            state.grant();
        }
        self.changed(&state);
    }
}
