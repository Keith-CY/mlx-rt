//! Waiting for work outside a worker: what a step returns in [`Step::Wait`](crate::Step::Wait), and
//! what wakes the task again.
use std::sync::{Arc, Mutex, PoisonError};

/// What a task waits for when a step returns [`Step::Wait`](crate::Step::Wait): work that runs
/// outside the worker, such as a prediction on the Neural Engine
/// ([`coreml::Prediction::wait`](crate::coreml::Prediction::wait)), and that wakes the task through
/// the [`Waker`] made with it.
///
/// While a task waits it is in none of the worker's lines, so the worker runs other tasks' steps,
/// whatever their priority; once woken it is back at the end of the line of its priority. See
/// [`Worker`](crate::Worker) for what that promises.
///
/// A `Wait` is `Send`, `Sync` and `Clone`: a task keeps one in its closure between steps and returns
/// a clone. Once woken it stays woken; a step that returns it again is called again at once, so
/// every new wait needs a new pair.
///
/// ```
/// use std::sync::Mutex;
/// use std::thread;
///
/// use mlx_rt::{Priority, Step, Wait, Worker};
///
/// let worker = Worker::spawn("example").unwrap();
/// let mut started = false;
/// let answer = std::sync::Arc::new(Mutex::new(None));
/// let task = worker.spawn_task(Priority::Interactive, move |_| {
///     if started {
///         return Ok(Step::Done(answer.lock().unwrap().take().unwrap()));
///     }
///     started = true;
///     // work outside the worker: here a thread, in an engine Core ML
///     let (wait, waker) = Wait::new();
///     let answer = answer.clone();
///     thread::spawn(move || {
///         *answer.lock().unwrap() = Some(42);
///         waker.wake();
///     });
///     Ok(Step::Wait(wait))
/// });
/// assert_eq!(task.wait().unwrap(), 42);
/// ```
#[derive(Clone)]
pub struct Wait {
    signal: Arc<Signal>,
}

/// Wakes the task that waits on the [`Wait`] made with it.
///
/// `Send`, `Sync` and `Clone`, for the thread on which the work outside the worker ends. The first
/// call to [`Waker::wake`] wakes, and so does dropping the last clone without calling it: a task
/// never waits for work that was dropped, its next step finds out what happened. Later calls
/// change nothing.
#[derive(Clone)]
pub struct Waker {
    last: Arc<Last>,
}

/// What every clone of a waker shares: its drop is the drop of the last clone.
struct Last {
    signal: Arc<Signal>,
}

impl Drop for Last {
    fn drop(&mut self) {
        self.signal.wake();
    }
}

/// Whether the work has ended, and what to do when it does.
struct Signal {
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    woken: bool,
    /// Run once, on the thread that wakes, outside the lock
    waiters: Vec<Box<dyn FnOnce() + Send>>,
}

impl Signal {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        // nothing that can panic runs under this lock
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wake(&self) {
        let waiters = {
            let mut state = self.lock();
            if state.woken {
                return;
            }
            state.woken = true;
            std::mem::take(&mut state.waiters)
        };
        for waiter in waiters {
            waiter();
        }
    }
}

impl Wait {
    /// A wait and the waker that ends it.
    pub fn new() -> (Wait, Waker) {
        let signal = Arc::new(Signal { state: Mutex::new(State::default()) });
        let waker = Waker { last: Arc::new(Last { signal: signal.clone() }) };
        (Wait { signal }, waker)
    }

    /// True once the waker has been called or dropped.
    pub fn is_woken(&self) -> bool {
        self.signal.lock().woken
    }

    /// Has `then` run once woken, on the thread that wakes. False, and `then` is dropped without
    /// running, if it is woken already.
    pub(crate) fn on_wake(&self, then: Box<dyn FnOnce() + Send>) -> bool {
        let mut state = self.signal.lock();
        if state.woken {
            return false;
        }
        state.waiters.push(then);
        true
    }
}

impl Waker {
    /// Wakes the task, if this is the first call of any clone of this waker.
    pub fn wake(&self) {
        self.last.signal.wake();
    }
}

impl std::fmt::Debug for Wait {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Wait({})", if self.is_woken() { "woken" } else { "waiting" })
    }
}

impl std::fmt::Debug for Waker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Waker")
    }
}
