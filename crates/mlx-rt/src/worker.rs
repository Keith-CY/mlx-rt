//! The thread that owns arrays, and the order in which it works. What the order promises is in the
//! documentation of [`Worker`].
use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::marker::PhantomData;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::Duration;

use crate::error::{Error, Result};
use crate::eval::synchronize;
use crate::memory;

/// The values the worker keeps between steps, by the number in their [`Owned`] handle. The table
/// is a local variable of the worker thread and never leaves it.
type Slots = HashMap<u64, Box<dyn Any>>;

/// Numbers for [`Owned`] values. One counter for the whole process, so a handle shown to a worker
/// other than its own finds nothing there.
static NEXT_SLOT: AtomicU64 = AtomicU64::new(0);

/// How urgent a task is. The worker runs a step of the most urgent task that has one to run; see
/// [`Worker`] for what that promises and what it does not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Priority {
    /// Someone is waiting for the result: the first token of a reply, the next token of a stream.
    Interactive,
    /// The default, and what [`Worker::run`] and [`Worker::submit`] use.
    #[default]
    Normal,
    /// Work that may wait: reading a long document in, a summary nobody watches.
    Background,
}

impl Priority {
    /// The number of its line, the most urgent first.
    fn line(self) -> usize {
        self as usize
    }

    fn from_line(line: u8) -> Priority {
        match line {
            0 => Priority::Interactive,
            1 => Priority::Normal,
            _ => Priority::Background,
        }
    }
}

/// What a step returns: whether its task has more to do.
#[derive(Debug)]
pub enum Step<T> {
    /// Call the task again. Its next step comes after the steps of the tasks ahead of it.
    More,
    /// The task has ended and this is its result, for [`Task::wait`].
    Done(T),
}

/// How a worker looks after memory, for [`Worker::spawn_with`]. The default is what
/// [`Worker::spawn`] uses: neither of the two.
#[derive(Clone, Debug, Default)]
pub struct WorkerOptions {
    idle_clear: Option<Duration>,
    task_memory: bool,
}

impl WorkerOptions {
    /// Neither option set.
    pub fn new() -> WorkerOptions {
        WorkerOptions::default()
    }

    /// Returns MLX's cache of free buffers to the system ([`memory::clear_cache`]) once the worker
    /// has had nothing to do for `after`, and again each later time it has worked and then been
    /// idle as long.
    ///
    /// MLX keeps memory it has used for reuse rather than giving it back, up to the memory limit;
    /// while a long prompt is read, that cache can grow to several times what the work holds at
    /// any moment. This gives it back when nothing uses it. The first step after it allocates
    /// anew, which costs a little time.
    pub fn clear_cache_when_idle(mut self, after: Duration) -> WorkerOptions {
        self.idle_clear = Some(after);
        self
    }

    /// Has the worker read MLX's allocator around every step, for [`Task::memory`].
    ///
    /// Before a step the worker reads the active memory and resets the process's peak counter
    /// ([`memory::reset_peak`]); after it, it reads the peak. The figure belongs to the task
    /// because one worker runs one step at a time. It is the process's memory all the same: other
    /// threads using MLX meanwhile show in it, and so do other workers measuring the same way.
    /// Whoever else reads [`memory::peak`] finds it reset at every step.
    pub fn measure_task_memory(mut self, on: bool) -> WorkerOptions {
        self.task_memory = on;
        self
    }
}

/// What a task's handle, its place in the queue and its steps share.
struct Flags {
    cancelled: AtomicBool,
    /// A [`Priority`] as the number of its line; changed only under the queue's lock
    priority: AtomicU8,
    steps: AtomicU64,
    measured: AtomicBool,
    peak: AtomicUsize,
    rise: AtomicUsize,
}

impl Flags {
    fn new(priority: Priority) -> Flags {
        Flags {
            cancelled: AtomicBool::new(false),
            priority: AtomicU8::new(priority.line() as u8),
            steps: AtomicU64::new(0),
            measured: AtomicBool::new(false),
            peak: AtomicUsize::new(0),
            rise: AtomicUsize::new(0),
        }
    }

    fn priority(&self) -> Priority {
        Priority::from_line(self.priority.load(Ordering::SeqCst))
    }

    /// Takes in what the allocator said around one step: the active memory before it and the peak
    /// after it.
    fn note_memory(&self, active: usize, peak: usize) {
        // the peak counter moves only when something is allocated, and starts from 0 after a reset
        let peak = peak.max(active);
        self.peak.fetch_max(peak, Ordering::Relaxed);
        self.rise.fetch_max(peak - active, Ordering::Relaxed);
        self.measured.store(true, Ordering::Release);
    }
}

/// A task with its type of result hidden, as the queue holds it.
trait Run: Send {
    /// Runs one step. True when the task has ended; its waiter has its result then.
    fn step(&mut self, cx: &mut Cx<'_>) -> bool;

    /// Ends the task without another step: its waiter gets an error that says so.
    fn cancel(&mut self);
}

struct Typed<T, F> {
    /// `None` once the task has ended
    step: Option<F>,
    answer: Sender<Result<T>>,
}

impl<T, F> Typed<T, F> {
    /// Drops the closure, and with it what the task held, then hands the waiter the result: by the
    /// time [`Task::wait`] returns, the handles the task kept are gone.
    fn end(&mut self, outcome: Result<T>) {
        let step = self.step.take();
        // a panicking destructor is the task's own business; the worker carries on
        let _ = catch_unwind(AssertUnwindSafe(move || drop(step)));
        // nobody is waiting if the task's handle was dropped; the result is dropped here then
        let _ = self.answer.send(outcome);
    }
}

impl<T, F> Run for Typed<T, F>
where
    T: Send + 'static,
    F: FnMut(&mut Cx<'_>) -> Result<Step<T>> + Send + 'static,
{
    fn step(&mut self, cx: &mut Cx<'_>) -> bool {
        let step = match self.step.as_mut() {
            Some(step) => step,
            None => return true,
        };
        let shared = cx.shared;
        let outcome = match catch_unwind(AssertUnwindSafe(|| step(cx))) {
            Ok(Ok(Step::More)) => return false,
            Ok(Ok(Step::Done(value))) => Ok(value),
            Ok(Err(error)) => Err(error),
            Err(panic) => {
                let text = panic_text(panic.as_ref());
                Err(Error::new(format!("a task on worker {:?} panicked: {text}", shared.name)))
            }
        };
        self.end(outcome);
        true
    }

    fn cancel(&mut self) {
        self.end(Err(Error::cancelled("the task was cancelled before it ended")));
    }
}

/// A task in the queue.
struct Entry {
    flags: Arc<Flags>,
    /// `None` while one of its steps runs: the worker holds it then
    run: Option<Box<dyn Run>>,
}

/// What the worker and the threads that hand it work share, under one lock.
#[derive(Default)]
struct State {
    /// The tasks waiting for their next step, a line per priority, the most urgent first
    lines: [VecDeque<u64>; 3],
    tasks: HashMap<u64, Entry>,
    /// Values whose last handle was dropped, to drop before the next step
    releases: Vec<u64>,
    next_task: u64,
    /// The worker was dropped: its thread ends once nothing is left to run
    stop: bool,
    /// The thread has ended, and its values with it
    ended: bool,
}

impl State {
    /// Nothing to run, nothing to drop and no reason to end.
    fn idle(&self) -> bool {
        self.releases.is_empty() && self.lines.iter().all(VecDeque::is_empty) && !self.stop
    }
}

struct Shared {
    name: String,
    options: WorkerOptions,
    state: Mutex<State>,
    /// Tells the worker thread there is something new
    wake: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // no code of a task runs while the lock is held, but a poisoned lock is no reason to stop
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One thread, the values it keeps, and the tasks it runs.
///
/// An array must be used on the thread that built it, so an engine keeps one thread per model (or
/// one for all of them) and every other thread hands it work. A `Worker` is that thread. Arrays
/// cannot leave it: what crosses threads has to be `Send` and [`Array`](crate::Array) is not. What
/// must outlive one piece of work, a model's weights or a KV cache, stays on the worker as an
/// [`Owned`] value and is named from other threads by its handle.
///
/// A `Worker` can be shared between threads by reference or in an `Arc`; every method takes
/// `&self`.
///
/// # Tasks and steps
///
/// Work is a [`Task`]: a closure that the worker calls once per step until it returns
/// [`Step::Done`] ([`Worker::spawn_task`]). A step is whatever the closure evaluates in one go, such
/// as a decode step or one chunk of a prompt. A step borrows the values it needs through its [`Cx`]
/// and gives them back when it returns, so nothing stays borrowed between two steps and two tasks
/// can take turns on the same model.
///
/// Steps run one at a time. After every step the worker picks the next one:
///
/// - from the task of the highest [`Priority`] that has a step to run;
/// - within one priority, the tasks take turns: they wait in a line, the worker runs one step of
///   the task at the front, and a task with more to do goes to the back. A new task joins at the
///   back.
///
/// [`Worker::run`] and [`Worker::submit`] (and their `_with` variants) are tasks of one step at
/// [`Priority::Normal`]. With nothing else on the worker they run one at a time in the order they
/// were submitted, as they always have.
///
/// # What priority means
///
/// Promised:
///
/// - Once [`Worker::spawn_task`] has returned, no step of a task with a lower priority starts
///   before this task has ended, has been cancelled or has had its priority lowered. The same holds
///   from the moment [`Task::set_priority`] raises a task.
/// - A cancelled task runs no further step ([`Task::cancel`]).
///
/// Not promised:
///
/// - Any bound in time. A task that becomes runnable waits for the step that is running to end,
///   however long its author made it, and the GPU then still has whatever that step left running
///   (work started with [`async_eval`](crate::async_eval)). For a prompt,
///   [`ChunkSize::Target`](crate::ChunkSize::Target) makes the length of a step a number the
///   author chooses; for other steps it is the author's to keep short.
/// - Interrupting work already given to the GPU. There is no way to: a step runs to its end.
/// - Anything about other processes, the window server or Core ML using the GPU. The order is this
///   worker's own.
/// - Progress of lower priorities under a constant load of higher ones. A `Background` task waits
///   for as long as `Interactive` or `Normal` tasks keep having steps to run.
/// - Memory isolation. MLX's memory counters and limits are one for the whole process; see
///   [`memory`](crate::memory).
///
/// # Several models
///
/// Put several models on one worker. Steps of their tasks then take turns under the rules above.
/// Two workers each have their own thread and their own Metal command queue, and nothing decides
/// between them: measured on an M3 Ultra, a decode step on one worker took about 70 times as long
/// while the other worker read a long prompt. A gate that lets several workers share the GPU by
/// priority is planned.
///
/// # Failures, the end, and what crosses threads
///
/// A step that panics does not take the thread down: its task ends with an error that has the
/// panic's message, and the other tasks carry on.
///
/// Dropping the `Worker` lets every task already submitted run to its end, drops every [`Owned`]
/// value still there (on the worker thread) and joins the thread. A task that never ends keeps the
/// drop waiting; cancel it first.
///
/// A job's closure and its result cross threads and must be `Send` and `'static`; what the closure
/// builds while it runs need not be. So this works:
///
/// ```
/// use mlx_rt::{Array, Worker};
///
/// let worker = Worker::spawn("example").unwrap();
/// let sum = worker.run(|| Array::from_f32(&[1.0, 2.0], &[2])?.sum(None, false)?.item_f32()).unwrap();
/// assert_eq!(sum, 3.0);
/// ```
///
/// and returning the array itself does not compile, because [`Array`](crate::Array) is not `Send`:
///
/// ```compile_fail
/// use mlx_rt::{Array, Worker};
///
/// let worker = Worker::spawn("example").unwrap();
/// let array = worker.run(|| Array::from_f32(&[1.0, 2.0], &[2])).unwrap();
/// ```
///
/// Neither does moving an array made elsewhere into a job:
///
/// ```compile_fail
/// use mlx_rt::{Array, Worker};
///
/// let worker = Worker::spawn("example").unwrap();
/// let array = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
/// let sum = worker.run(move || array.sum(None, false)?.item_f32()).unwrap();
/// ```
pub struct Worker {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    thread_id: ThreadId,
}

impl Worker {
    /// Starts the thread. `name` is the thread's name, as debuggers and panic messages show it.
    pub fn spawn(name: &str) -> Result<Worker> {
        Worker::spawn_with(name, WorkerOptions::new())
    }

    /// [`Worker::spawn`] with options for memory.
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use mlx_rt::{Worker, WorkerOptions};
    ///
    /// let options = WorkerOptions::new().clear_cache_when_idle(Duration::from_secs(2)).measure_task_memory(true);
    /// let worker = Worker::spawn_with("model", options).unwrap();
    /// ```
    pub fn spawn_with(name: &str, options: WorkerOptions) -> Result<Worker> {
        let shared = Arc::new(Shared {
            name: name.to_string(),
            options,
            state: Mutex::new(State::default()),
            wake: Condvar::new(),
        });
        let inside = shared.clone();
        let thread = thread::Builder::new()
            .name(name.to_string())
            .spawn(move || work(inside))
            .map_err(|e| Error::new(format!("starting the worker thread {name:?}: {e}")))?;
        let thread_id = thread.thread().id();
        Ok(Worker { shared, thread: Some(thread), thread_id })
    }

    pub fn name(&self) -> &str {
        &self.shared.name
    }

    /// Queues a task of `priority` and returns at once. The worker calls `step` once per step,
    /// with the [`Cx`] through which it borrows values, until it returns [`Step::Done`] or an
    /// error, or panics; [`Task::wait`] gives what it ended with.
    ///
    /// A task that streams sends what each step makes on a channel of its own and returns
    /// [`Step::More`]:
    ///
    /// ```
    /// use std::sync::mpsc::channel;
    ///
    /// use mlx_rt::{Array, Priority, Step, Worker};
    ///
    /// let worker = Worker::spawn("example").unwrap();
    /// let counter = worker.own(|| Array::scalar(0.0f32)).unwrap();
    /// let (send, received) = channel();
    /// let task = worker.spawn_task(Priority::Interactive, move |cx| {
    ///     // the value is borrowed for this step only
    ///     let value = cx.with(&counter, |counter| {
    ///         *counter = counter.add(&Array::scalar(1.0f32)?)?;
    ///         counter.item_f32()
    ///     })?;
    ///     let _ = send.send(value);
    ///     Ok(if value < 5.0 { Step::More } else { Step::Done(value) })
    /// });
    /// assert_eq!(task.wait().unwrap(), 5.0);
    /// // the task's closure, and the sender in it, are gone once `wait` has returned
    /// assert_eq!(received.iter().collect::<Vec<f32>>(), [1.0, 2.0, 3.0, 4.0, 5.0]);
    /// ```
    pub fn spawn_task<T, F>(&self, priority: Priority, step: F) -> Task<T>
    where
        T: Send + 'static,
        F: FnMut(&mut Cx<'_>) -> Result<Step<T>> + Send + 'static,
    {
        let (answer, result) = channel();
        let flags = Arc::new(Flags::new(priority));
        let run: Box<dyn Run> = Box::new(Typed { step: Some(step), answer });
        let mut state = self.shared.lock();
        let id = state.next_task;
        state.next_task += 1;
        let refused = if state.ended {
            Some(run)
        } else {
            state.tasks.insert(id, Entry { flags: flags.clone(), run: Some(run) });
            state.lines[priority.line()].push_back(id);
            None
        };
        drop(state);
        // the thread has ended: dropping the task tells its waiter so
        drop(refused);
        self.shared.wake.notify_one();
        let control = TaskControl { id, flags, shared: self.shared.clone() };
        Task { control, result, worker: self.thread_id }
    }

    /// Runs `job` on the worker thread and waits for it.
    ///
    /// Calling this from inside a job of the same worker is an error: the job waited for could
    /// only start once the one waiting has finished.
    pub fn run<T, F>(&self, job: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        self.outside()?;
        self.submit(job).wait()
    }

    /// Queues `job` and returns at once; [`Ticket::wait`] gives its result. A job is a task of one
    /// step at [`Priority::Normal`].
    pub fn submit<T, F>(&self, job: F) -> Ticket<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        Ticket { task: self.spawn_task(Priority::Normal, once(move |_: &mut Cx<'_>| job())) }
    }

    /// Runs `make` on the worker thread and keeps what it returns there. The value does not have
    /// to be `Send`: it never leaves the worker. See [`Owned`].
    pub fn own<S, F>(&self, make: F) -> Result<Owned<S>>
    where
        S: 'static,
        F: FnOnce() -> Result<S> + Send + 'static,
    {
        self.outside()?;
        self.spawn_task(Priority::Normal, once(move |cx: &mut Cx<'_>| Ok(cx.own(make()?)))).wait()
    }

    /// Runs `job` on the worker thread with the value behind `state` and waits for it.
    ///
    /// If the job panics the value stays, in whatever condition the job left it.
    pub fn run_with<S, T, F>(&self, state: &Owned<S>, job: F) -> Result<T>
    where
        S: 'static,
        T: Send + 'static,
        F: FnOnce(&mut S) -> Result<T> + Send + 'static,
    {
        self.outside()?;
        self.submit_with(state, job).wait()
    }

    /// [`Worker::run_with`] without waiting. The job holds a handle of its own to the value until
    /// it has run, so dropping `state` meanwhile does not take the value away from it.
    pub fn submit_with<S, T, F>(&self, state: &Owned<S>, job: F) -> Ticket<T>
    where
        S: 'static,
        T: Send + 'static,
        F: FnOnce(&mut S) -> Result<T> + Send + 'static,
    {
        let state = state.clone();
        Ticket { task: self.spawn_task(Priority::Normal, once(move |cx: &mut Cx<'_>| cx.with(&state, job))) }
    }

    /// [`Worker::run_with`] for two values at once, such as a model and the KV cache of one
    /// request. Naming the same value twice is an error.
    pub fn run_with2<A, B, T, F>(&self, first: &Owned<A>, second: &Owned<B>, job: F) -> Result<T>
    where
        A: 'static,
        B: 'static,
        T: Send + 'static,
        F: FnOnce(&mut A, &mut B) -> Result<T> + Send + 'static,
    {
        self.outside()?;
        self.submit_with2(first, second, job).wait()
    }

    /// [`Worker::run_with2`] without waiting.
    pub fn submit_with2<A, B, T, F>(&self, first: &Owned<A>, second: &Owned<B>, job: F) -> Ticket<T>
    where
        A: 'static,
        B: 'static,
        T: Send + 'static,
        F: FnOnce(&mut A, &mut B) -> Result<T> + Send + 'static,
    {
        let (first, second) = (first.clone(), second.clone());
        let step = once(move |cx: &mut Cx<'_>| cx.with2(&first, &second, job));
        Ticket { task: self.spawn_task(Priority::Normal, step) }
    }

    /// An error on the worker's own thread, where waiting for another job would never end.
    fn outside(&self) -> Result<()> {
        if thread::current().id() == self.thread_id {
            return Err(Error::new(format!(
                "a job on worker {:?} cannot wait for another job on the same worker",
                self.shared.name
            )));
        }
        Ok(())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        self.shared.wake.notify_one();
        if let Some(thread) = self.thread.take() {
            // a task that held the last reference to its own worker cannot join itself
            if thread::current().id() != self.thread_id {
                let _ = thread.join();
            }
        }
    }
}

impl std::fmt::Debug for Worker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Worker({:?})", self.shared.name)
    }
}

/// A task of one step, made from a closure that is called once.
fn once<T, F>(job: F) -> impl FnMut(&mut Cx<'_>) -> Result<Step<T>> + Send + 'static
where
    T: Send + 'static,
    F: FnOnce(&mut Cx<'_>) -> Result<T> + Send + 'static,
{
    let mut job = Some(job);
    move |cx: &mut Cx<'_>| match job.take() {
        Some(job) => job(cx).map(Step::Done),
        None => Err(Error::new("a task of one step was called a second time")),
    }
}

/// Marks the worker as ended when its thread leaves [`work`], however it leaves, and ends the tasks
/// still queued: their waiters learn that the worker stopped.
struct Ending<'a>(&'a Shared);

impl Drop for Ending<'_> {
    fn drop(&mut self) {
        let left = {
            let mut state = self.0.lock();
            state.ended = true;
            state.lines.iter_mut().for_each(VecDeque::clear);
            state.releases.clear();
            std::mem::take(&mut state.tasks)
        };
        // outside the lock: what the tasks held may hold handles, whose drop takes the lock
        let _ = catch_unwind(AssertUnwindSafe(move || drop(left)));
    }
}

/// The worker thread: runs steps until it is told to stop and nothing is left, then drops the
/// values it still holds.
fn work(shared: Arc<Shared>) {
    // dropped after `_ending`, when no handle can queue anything for the values any more
    let mut slots = Slots::new();
    let _ending = Ending(&shared);
    // whether a step ran since the cache was last cleared for being idle
    let mut busy = false;
    loop {
        let mut state = shared.lock();
        if !state.releases.is_empty() {
            let releases = std::mem::take(&mut state.releases);
            drop(state);
            for slot in releases {
                let value = slots.remove(&slot);
                // a panicking destructor is the value's own business; the thread carries on
                let _ = catch_unwind(AssertUnwindSafe(move || drop(value)));
            }
            continue;
        }
        if let Some(id) = state.lines.iter_mut().find_map(VecDeque::pop_front) {
            // a task that waits in a line always has its closure
            let run = state.tasks.get_mut(&id).and_then(|entry| entry.run.take());
            let flags = state.tasks.get(&id).map(|entry| entry.flags.clone());
            drop(state);
            if let (Some(run), Some(flags)) = (run, flags) {
                busy = true;
                step(&shared, &mut slots, id, run, &flags);
            }
            continue;
        }
        if state.stop {
            break;
        }
        match shared.options.idle_clear {
            Some(after) if busy => {
                let (state, waited) = shared.wake.wait_timeout(state, after).unwrap_or_else(PoisonError::into_inner);
                let idle = waited.timed_out() && state.idle();
                drop(state);
                if idle {
                    // the last steps' work is over by now, and what it held is back in the cache
                    let _ = synchronize();
                    let _ = memory::clear_cache();
                    busy = false;
                }
            }
            _ => drop(shared.wake.wait(state).unwrap_or_else(PoisonError::into_inner)),
        }
    }
}

/// Runs one step of task `id`, then puts the task at the back of its line or ends it.
fn step(shared: &Arc<Shared>, slots: &mut Slots, id: u64, mut run: Box<dyn Run>, flags: &Flags) {
    let before = shared.options.task_memory.then(|| {
        let active = memory::active().unwrap_or(0);
        let _ = memory::reset_peak();
        active
    });
    let ended = run.step(&mut Cx { slots, shared, flags });
    flags.steps.fetch_add(1, Ordering::Relaxed);
    if let Some(active) = before {
        flags.note_memory(active, memory::peak().unwrap_or(0));
    }
    let mut state = shared.lock();
    if ended {
        state.tasks.remove(&id);
        drop(state);
    } else if flags.cancelled.load(Ordering::SeqCst) {
        state.tasks.remove(&id);
        drop(state);
        run.cancel();
    } else {
        // the priority may have changed during the step
        let line = flags.priority().line();
        if let Some(entry) = state.tasks.get_mut(&id) {
            entry.run = Some(run);
            state.lines[line].push_back(id);
        }
        return;
    }
    // outside the lock: what the task held may hold handles, whose drop takes the lock
    let _ = catch_unwind(AssertUnwindSafe(move || drop(run)));
}

fn missing() -> Error {
    Error::new("the value behind this handle is not on this worker")
}

fn borrow<S: 'static>(slots: &mut Slots, slot: u64) -> Result<&mut S> {
    slots.get_mut(&slot).and_then(|value| value.downcast_mut::<S>()).ok_or_else(missing)
}

pub(crate) fn panic_text(panic: &(dyn Any + Send)) -> &str {
    if let Some(text) = panic.downcast_ref::<&str>() {
        text
    } else if let Some(text) = panic.downcast_ref::<String>() {
        text
    } else {
        "(no message)"
    }
}

/// What a step works with: the values on the worker, and the state of its task.
///
/// A value is borrowed for as long as the closure given to [`Cx::with`] runs, and given back when
/// it returns. So no value stays borrowed between two steps, and tasks that take turns can use the
/// same model.
pub struct Cx<'a> {
    slots: &'a mut Slots,
    shared: &'a Arc<Shared>,
    flags: &'a Flags,
}

impl Cx<'_> {
    /// Runs `f` with the value behind `value`. A handle of another worker's value is an error.
    ///
    /// If `f` panics the value stays, in whatever condition `f` left it.
    pub fn with<S: 'static, R>(&mut self, value: &Owned<S>, f: impl FnOnce(&mut S) -> Result<R>) -> Result<R> {
        f(borrow(self.slots, value.slot())?)
    }

    /// [`Cx::with`] for two values at once, such as a model and the KV cache of one request.
    /// Naming the same value twice is an error.
    pub fn with2<A: 'static, B: 'static, R>(
        &mut self,
        first: &Owned<A>,
        second: &Owned<B>,
        f: impl FnOnce(&mut A, &mut B) -> Result<R>,
    ) -> Result<R> {
        let (first, second) = (first.slot(), second.slot());
        if first == second {
            return Err(Error::new("the same value was named twice for one step"));
        }
        // the first value leaves the table while `f` runs, so both can be borrowed
        let mut taken = self.slots.remove(&first).ok_or_else(missing)?;
        let slots = &mut *self.slots;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let a = taken.downcast_mut::<A>().ok_or_else(missing)?;
            f(a, borrow(slots, second)?)
        }));
        self.slots.insert(first, taken);
        outcome.unwrap_or_else(|panic| resume_unwind(panic))
    }

    /// Keeps `value` on the worker and returns its handle, as [`Worker::own`] does from another
    /// thread. A task can make what it needs at its first step this way, a KV cache for instance,
    /// and keep the handle in its closure: when the task ends or is cancelled, the closure goes,
    /// with it the handle, and the value is dropped on the worker.
    pub fn own<S: 'static>(&mut self, value: S) -> Owned<S> {
        let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
        self.slots.insert(slot, Box::new(value));
        Owned { handle: Arc::new(Handle { slot, shared: self.shared.clone() }), _kind: PhantomData }
    }

    /// True once the task has been cancelled. The worker runs no step after a cancelled one; a
    /// long step can look here to stop early.
    pub fn cancelled(&self) -> bool {
        self.flags.cancelled.load(Ordering::SeqCst)
    }

    /// The task's priority now.
    pub fn priority(&self) -> Priority {
        self.flags.priority()
    }
}

/// What the allocator showed during the steps of a task, on a worker that measures it
/// ([`WorkerOptions::measure_task_memory`]). In bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskMemory {
    /// The highest active memory of the process during any step of the task: the weights, the
    /// caches and everything else that was held at the time included.
    pub peak: usize,
    /// The most that active memory rose during one step above what it was when the step started:
    /// what the task's steps needed on top of what was already held.
    pub rise: usize,
}

/// What other threads can do to a task without waiting for it: cancel it, change its priority,
/// read how far it got. It can be cloned and sent anywhere, and outlives the [`Task`] it came from.
#[derive(Clone)]
pub struct TaskControl {
    id: u64,
    flags: Arc<Flags>,
    shared: Arc<Shared>,
}

impl TaskControl {
    /// Cancels the task: it runs no further step. If a step of it is running, that step finishes
    /// first; [`Cx::cancelled`] tells the step. If the task has ended already, or the running step
    /// ends it, this changes nothing.
    ///
    /// A cancelled task's [`Task::wait`] returns an error for which [`Error::is_cancelled`] is
    /// true. By then its closure has been dropped, and the [`Owned`] values whose last handle it
    /// held are dropped on the worker before the worker's next step.
    pub fn cancel(&self) {
        let mut run = {
            let mut state = self.shared.lock();
            let entry = match state.tasks.get_mut(&self.id) {
                Some(entry) => entry,
                None => return,
            };
            self.flags.cancelled.store(true, Ordering::SeqCst);
            match entry.run.take() {
                // a step of it is running: the worker ends it when the step returns
                None => return,
                Some(run) => {
                    state.tasks.remove(&self.id);
                    let id = self.id;
                    state.lines[self.flags.priority().line()].retain(|&waiting| waiting != id);
                    run
                }
            }
        };
        // outside the lock: what the task held may hold handles, whose drop takes the lock
        let _ = catch_unwind(AssertUnwindSafe(move || run.cancel()));
    }

    /// Moves the task to the line of `priority`, at its back. Moving it to the priority it has
    /// changes nothing, and so does moving a task that has ended or was cancelled. During a step
    /// the change takes effect when the step returns.
    pub fn set_priority(&self, priority: Priority) {
        let mut state = self.shared.lock();
        let queued = match state.tasks.get(&self.id) {
            Some(entry) => entry.run.is_some(),
            None => return,
        };
        let before = self.flags.priority();
        if before == priority || self.flags.cancelled.load(Ordering::SeqCst) {
            return;
        }
        self.flags.priority.store(priority.line() as u8, Ordering::SeqCst);
        if queued {
            let id = self.id;
            state.lines[before.line()].retain(|&waiting| waiting != id);
            state.lines[priority.line()].push_back(id);
        }
    }

    /// The task's priority now.
    pub fn priority(&self) -> Priority {
        self.flags.priority()
    }

    /// How many of the task's steps have run.
    pub fn steps(&self) -> u64 {
        self.flags.steps.load(Ordering::Relaxed)
    }

    /// What the allocator showed during the task's steps so far; `None` before the first step and
    /// on a worker that does not measure.
    pub fn memory(&self) -> Option<TaskMemory> {
        if !self.flags.measured.load(Ordering::Acquire) {
            return None;
        }
        let (peak, rise) = (self.flags.peak.load(Ordering::Relaxed), self.flags.rise.load(Ordering::Relaxed));
        Some(TaskMemory { peak, rise })
    }
}

impl std::fmt::Debug for TaskControl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Task(#{} on {:?}, {:?})", self.id, self.shared.name, self.priority())
    }
}

/// A task on a worker, made by [`Worker::spawn_task`]: its result once it has ended, and the
/// controls of [`TaskControl`].
///
/// `Send`, so the thread that waits need not be the one that submitted. Dropping it does not cancel
/// the task: the task runs to its end and its result is dropped.
#[must_use = "a task's error is only seen by waiting for it; dropping a task does not cancel it"]
pub struct Task<T> {
    control: TaskControl,
    result: Receiver<Result<T>>,
    worker: ThreadId,
}

impl<T> Task<T> {
    /// Blocks until the task has ended and returns what it ended with: the value of its
    /// [`Step::Done`], its error, an error with the message of a panic, or an error for which
    /// [`Error::is_cancelled`] is true.
    ///
    /// Waiting from inside a step on the same worker is an error; the task waited for stays queued
    /// and still runs.
    pub fn wait(self) -> Result<T> {
        if thread::current().id() == self.worker {
            return Err(Error::new("a task cannot wait for another task on the same worker"));
        }
        self.result.recv().unwrap_or_else(|_| Err(Error::new("the worker stopped before the task ended")))
    }

    /// A control for other threads, which stays usable after this handle has been waited on.
    pub fn control(&self) -> TaskControl {
        self.control.clone()
    }

    /// See [`TaskControl::cancel`].
    pub fn cancel(&self) {
        self.control.cancel();
    }

    /// See [`TaskControl::set_priority`].
    pub fn set_priority(&self, priority: Priority) {
        self.control.set_priority(priority);
    }

    /// See [`TaskControl::priority`].
    pub fn priority(&self) -> Priority {
        self.control.priority()
    }

    /// See [`TaskControl::steps`].
    pub fn steps(&self) -> u64 {
        self.control.steps()
    }

    /// See [`TaskControl::memory`].
    pub fn memory(&self) -> Option<TaskMemory> {
        self.control.memory()
    }
}

impl<T> std::fmt::Debug for Task<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.control, f)
    }
}

/// The result of a job that may not have run yet: what [`Worker::submit`] returns.
#[must_use = "a job's error is only seen by waiting for it"]
pub struct Ticket<T> {
    task: Task<T>,
}

impl<T> Ticket<T> {
    /// Blocks until the job has run and returns what it returned, or an error if it panicked.
    ///
    /// Waiting from inside a job of the same worker is an error; the job waited for stays queued
    /// and still runs.
    pub fn wait(self) -> Result<T> {
        self.task.wait()
    }
}

/// A handle to a value that lives on a [`Worker`]'s thread, made by [`Worker::own`] or
/// [`Cx::own`].
///
/// This is how an engine keeps a model and its KV cache, which are full of arrays, on the worker
/// and still refers to them from anywhere. The value sits in a table on the worker thread; the
/// handle holds only its number in that table and the worker's queue. So the handle is `Send` and
/// `Sync` whatever `S` is, without any `unsafe`: no method gives access to the value except on the
/// worker ([`Worker::run_with`], [`Cx::with`]), and the value is created, used and dropped on that
/// one thread.
///
/// A clone is another handle to the same value. When the last handle is dropped, the value is
/// dropped on the worker thread, before the worker's next step. A job of
/// [`Worker::submit_with`] and a task's closure hold handles of their own, so the value is there
/// for them however the caller's handles come and go. If the worker has stopped by then, the
/// value went with it.
///
/// A table and a step per access were chosen over a wrapper that asserts the thread at run time
/// because the compiler then checks what crosses threads, and over a closure that owns all state
/// for the worker's lifetime because requests come and go: each one's cache can be its own
/// `Owned` value, dropped when the request ends.
pub struct Owned<S> {
    handle: Arc<Handle>,
    /// Stands for the kind of value without holding one, so the handle can cross threads
    _kind: PhantomData<fn() -> S>,
}

impl<S> Owned<S> {
    fn slot(&self) -> u64 {
        self.handle.slot
    }
}

impl<S> Clone for Owned<S> {
    fn clone(&self) -> Self {
        Owned { handle: self.handle.clone(), _kind: PhantomData }
    }
}

impl<S> std::fmt::Debug for Owned<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Owned<{}>(#{})", std::any::type_name::<S>(), self.handle.slot)
    }
}

/// What all handles of one value share. Its drop is the drop of the last handle.
struct Handle {
    slot: u64,
    shared: Arc<Shared>,
}

impl Drop for Handle {
    fn drop(&mut self) {
        let mut state = self.shared.lock();
        // a worker that has ended took its values with it
        if !state.ended {
            state.releases.push(self.slot);
            drop(state);
            self.shared.wake.notify_one();
        }
    }
}
