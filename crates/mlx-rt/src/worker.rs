//! The thread that owns arrays, and the order in which it works. What the order promises is in the
//! documentation of [`Worker`].
use std::any::{type_name, Any};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::{Duration, Instant};

use crate::array::Array;
use crate::error::{Error, Result};
use crate::eval::{async_eval, eval_all, synchronize};
use crate::gate::{Gate, Link};
use crate::memory;
use crate::wait::Wait;

/// The number of priorities, and of lines of waiting tasks.
pub(crate) const LINES: usize = 3;

thread_local! {
    /// The number of the gate of the worker whose thread this is, 0 for none
    static ON_GATE: Cell<u64> = const { Cell::new(0) };
}

/// A value the worker keeps between steps, and the steps that have it borrowed.
///
/// Steps nest: a step that reaches a yield point can let other tasks' steps run inside it. The
/// nesting depth of a step is 0 when the worker picked it between two steps, and one more than the
/// depth of the step at whose yield point it was let in.
struct Slot {
    /// `None` while a step has it borrowed to change it
    value: Option<Rc<dyn Any>>,
    /// The depth of the step that has it borrowed to change it
    writer: Option<usize>,
    /// The depths of the steps that have it borrowed to read it, one entry per borrow
    readers: Vec<usize>,
    /// Kept for an engine outside the worker that reads its memory ([`Cx::pin`])
    pinned: bool,
}

impl Slot {
    fn busy(&self) -> bool {
        self.writer.is_some() || !self.readers.is_empty()
    }
}

/// The values the worker keeps between steps, by the number in their [`Owned`] handle. The table
/// is a local variable of the worker thread and never leaves it.
type Table = HashMap<u64, Slot>;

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
    pub(crate) fn line(self) -> usize {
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
    /// The task waits for work outside the worker, such as a prediction on the Neural Engine, and
    /// has a next step once that work wakes it ([`Wait`]). Meanwhile it is in none of the lines,
    /// so other tasks' steps run, whatever their priority; once woken it goes to the back of the
    /// line of its priority. If it was woken before the step returned, it goes there at once.
    Wait(Wait),
}

/// How a worker looks after memory, and whether it shares the GPU through a [`Gate`], for
/// [`Worker::spawn_with`]. The default is what [`Worker::spawn`] uses: none of the three.
#[derive(Clone, Debug, Default)]
pub struct WorkerOptions {
    idle_clear: Option<Duration>,
    task_memory: bool,
    gate: Option<Gate>,
}

impl WorkerOptions {
    /// No option set.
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
    /// Whoever else reads [`memory::peak`] finds it reset at every step. The steps let in at a
    /// yield point are measured as steps of their own tasks, and left out of the figure of the
    /// step that yielded.
    pub fn measure_task_memory(mut self, on: bool) -> WorkerOptions {
        self.task_memory = on;
        self
    }

    /// Puts the worker behind `gate`, with every other worker made with the same gate: only one of
    /// them runs a step at a time, and which one goes by priority, as among the tasks of one worker.
    /// See [`Gate`].
    pub fn gate(mut self, gate: &Gate) -> WorkerOptions {
        self.gate = Some(gate.clone());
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

/// How a step left its task.
#[derive(Debug)]
enum Outcome {
    /// The task has more steps
    More,
    /// The task has ended; its waiter has its result
    Ended,
    /// The step was let in at a yield point and asked for a value that the step at this depth
    /// holds: it runs again once that step has returned
    Deferred(usize),
    /// The task waits for work outside the worker, and has its next step once woken
    Wait(Wait),
}

/// A task with its type of result hidden, as the queue holds it.
trait Run: Send {
    /// Runs one step.
    fn step(&mut self, cx: &mut Cx<'_>) -> Outcome;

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
    fn step(&mut self, cx: &mut Cx<'_>) -> Outcome {
        let step = match self.step.as_mut() {
            Some(step) => step,
            None => return Outcome::Ended,
        };
        let (shared, depth) = (cx.shared, cx.depth);
        let outcome = match catch_unwind(AssertUnwindSafe(|| step(cx))) {
            Ok(Ok(Step::More)) => return Outcome::More,
            Ok(Ok(Step::Wait(wait))) => return Outcome::Wait(wait),
            Ok(Ok(Step::Done(value))) => Ok(value),
            Ok(Err(error)) => match error.lent_by() {
                // held by a step this one was let in by: not this step's turn yet
                Some(holder) if holder < depth => return Outcome::Deferred(holder),
                _ => Err(error),
            },
            Err(panic) => {
                let text = panic_text(panic.as_ref());
                Err(Error::new(format!("a task on worker {:?} panicked: {text}", shared.name)))
            }
        };
        // counted before the result goes to the waiter: once `Task::wait` has returned, so has this
        cx.count_step();
        self.end(outcome);
        Outcome::Ended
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
    /// The task waits for work outside the worker ([`Step::Wait`]) and is in no line
    waiting: bool,
}

/// The tasks waiting for their next step, a line per priority, the most urgent first. Which lines
/// have tasks is also kept in an atomic, which a yield point reads without taking the lock; and on a
/// worker behind a gate, the gate learns the most urgent of them as soon as it changes.
struct Lines {
    queues: [VecDeque<u64>; LINES],
    /// Bit `i` is set while line `i` has a task
    waiting: Arc<AtomicU8>,
    gate: Option<Arc<Link>>,
}

impl Lines {
    fn new(waiting: Arc<AtomicU8>, gate: Option<Arc<Link>>) -> Lines {
        Lines { queues: Default::default(), waiting, gate }
    }

    fn push_back(&mut self, line: usize, id: u64) {
        self.queues[line].push_back(id);
        self.publish();
    }

    fn push_front(&mut self, line: usize, id: u64) {
        self.queues[line].push_front(id);
        self.publish();
    }

    /// The task at the front of the most urgent line below `ceiling`, taken out of it.
    fn pop_below(&mut self, ceiling: usize) -> Option<u64> {
        let id = self.queues[..ceiling].iter_mut().find_map(VecDeque::pop_front);
        self.publish();
        id
    }

    fn remove(&mut self, line: usize, id: u64) {
        self.queues[line].retain(|&waiting| waiting != id);
        self.publish();
    }

    fn clear(&mut self) {
        self.queues.iter_mut().for_each(VecDeque::clear);
        self.publish();
    }

    fn is_empty(&self) -> bool {
        self.queues.iter().all(VecDeque::is_empty)
    }

    /// The most urgent line that has a task, [`LINES`] if none has.
    fn most_urgent(&self) -> usize {
        (0..LINES).find(|&line| !self.queues[line].is_empty()).unwrap_or(LINES)
    }

    fn publish(&self) {
        let mask = (0..LINES).filter(|&line| !self.queues[line].is_empty()).fold(0u8, |mask, line| mask | (1 << line));
        self.waiting.store(mask, Ordering::SeqCst);
        if let Some(gate) = &self.gate {
            gate.local(self.most_urgent());
        }
    }
}

/// What the worker and the threads that hand it work share, under one lock.
struct State {
    lines: Lines,
    tasks: HashMap<u64, Entry>,
    /// Tasks whose step, let in at a yield point, asked for a value that a step paused there holds:
    /// with the depth of that step, they wait here until it has returned
    deferred: Vec<(usize, u64)>,
    /// Values whose last handle was dropped, to drop before the next step
    releases: Vec<u64>,
    next_task: u64,
    /// How many tasks wait for work outside the worker ([`Step::Wait`])
    waiting: usize,
    /// How many values are kept for an engine outside the worker that reads their memory
    /// ([`Cx::pin`])
    pins: usize,
    /// The worker was dropped: its thread ends once nothing is left to run, to wait for and pinned
    stop: bool,
    /// The thread has ended, and its values with it
    ended: bool,
}

impl State {
    fn new(waiting: Arc<AtomicU8>, gate: Option<Arc<Link>>) -> State {
        State {
            lines: Lines::new(waiting, gate),
            tasks: HashMap::new(),
            deferred: Vec::new(),
            releases: Vec::new(),
            next_task: 0,
            waiting: 0,
            pins: 0,
            stop: false,
            ended: false,
        }
    }

    /// Puts task `id`, which waits for work outside the worker, at the back of the line of its
    /// priority. False if it does not wait: it has ended, was cancelled, or was put back already.
    fn wake(&mut self, id: u64) -> bool {
        let line = match self.tasks.get_mut(&id) {
            Some(entry) if entry.waiting => {
                entry.waiting = false;
                entry.flags.priority().line()
            }
            _ => return false,
        };
        self.waiting -= 1;
        self.lines.push_back(line, id);
        true
    }

    /// Nothing to run, nothing to drop and no reason to end.
    fn idle(&self) -> bool {
        self.releases.is_empty() && self.lines.is_empty() && self.deferred.is_empty() && !self.stop
    }

    /// The most urgent line of the worker's tasks that wait, set aside or not.
    fn local_line(&self) -> usize {
        self.lines.most_urgent().min(self.deferred_line())
    }

    /// The most urgent line of the tasks set aside, [`LINES`] if there are none.
    fn deferred_line(&self) -> usize {
        let lines = self.deferred.iter().filter_map(|(_, id)| self.tasks.get(id));
        lines.map(|entry| entry.flags.priority().line()).min().unwrap_or(LINES)
    }

    /// Puts the tasks set aside for a value held by a step at `depth` or deeper back at the front
    /// of their lines, in the order they came: that step has returned.
    fn undefer(&mut self, depth: usize) {
        if self.deferred.is_empty() {
            return;
        }
        let (now, later): (Vec<_>, Vec<_>) = self.deferred.drain(..).partition(|&(holder, _)| holder >= depth);
        self.deferred = later;
        for &(_, id) in now.iter().rev() {
            if let Some(line) = self.tasks.get(&id).map(|entry| entry.flags.priority().line()) {
                self.lines.push_front(line, id);
            }
        }
    }
}

struct Shared {
    name: String,
    options: WorkerOptions,
    state: Mutex<State>,
    /// Tells the worker thread there is something new
    wake: Condvar,
    /// The lines that have tasks, as [`Lines`] keeps it
    waiting: Arc<AtomicU8>,
    /// The worker's place at its gate, if it has one
    gate: Option<Arc<Link>>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // no code of a task runs while the lock is held, but a poisoned lock is no reason to stop
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The most urgent line that has a task waiting, [`LINES`] if none has. Read without the lock: a
    /// task queued at this moment may be seen only at the next look.
    fn most_urgent(&self) -> usize {
        first_line(self.waiting.load(Ordering::SeqCst))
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
/// # Yield points
///
/// Once a step's work is given to the GPU it runs to its end. A step that takes long, such as a
/// chunk of a prompt read through all the layers of a model, can instead offer places where it
/// lets more urgent tasks in before it goes on: [`Cx::yield_point`], which a forward pass calls
/// between two layers. There the step evaluates what it has built so far and, if a task of a higher
/// priority than its own is waiting, runs that task's steps on the worker thread, inside its own.
/// [`Prefill::spawn_yielding`](crate::Prefill::spawn_yielding) reads a prompt that way.
///
/// The steps let in run while the step that yielded still has its values borrowed. They can read
/// what it reads ([`Cx::borrow`]), so a request can use a model while a prompt is being read with
/// it; they cannot have what it changes, nor change what it reads. A step let in that asks for such
/// a value gets an error for which [`Error::is_lent`](crate::Error::is_lent) is true, and if it
/// returns that error the worker calls it again, from its start, once the step that yielded has
/// returned. So a step that can be let in somewhere should borrow what it needs before it changes
/// anything, as the library's own tasks do.
///
/// # Waiting for work outside the worker
///
/// A step that has started work elsewhere, such as a prediction on the Neural Engine
/// ([`coreml::Model::predict`](crate::coreml::Model::predict)), returns [`Step::Wait`] with the
/// [`Wait`] of that work instead of waiting for it. The task then leaves the lines: it is not picked,
/// and the worker runs other tasks' steps, those of lower priorities included, so the GPU is not left
/// idle while the Neural Engine works. When the work wakes it ([`Waker`](crate::Waker)), from
/// whatever thread, the task goes to the back of the line of its priority, and from then on the rules
/// below hold for it again. Its arrays stay on the worker throughout: the work outside gets memory
/// and gives memory back, never an array.
///
/// # What priority means
///
/// Promised:
///
/// - Once [`Worker::spawn_task`] has returned, no step of a task with a lower priority starts
///   before this task has ended, has been cancelled or has had its priority lowered, except while it
///   waits for work outside the worker ([`Step::Wait`]): from the step that returned `Step::Wait`
///   until the work wakes it, other tasks' steps run, whatever their priority. The same holds from
///   the moment [`Task::set_priority`] raises a task; a waiting task that is raised goes to the line
///   of its new priority when it is woken.
/// - At a yield point, a task of a higher priority than the yielding task that is waiting when the
///   yield point is reached starts its next step before the yielding step goes on, and so do the
///   steps of every other task of a higher priority, until none is left waiting. Tasks of the same
///   or a lower priority are not let in, so steps nest at most two deep. The exception is a step
///   that asks for a value the yielding step holds: it runs again after that step, as above, and
///   before any further step that is not more urgent than it; meanwhile the yield points let in
///   only tasks more urgent than it.
/// - A cancelled task runs no further step ([`Task::cancel`]). A step of it that is running when it
///   is cancelled gets an error from its next yield point instead of going on. A task cancelled
///   while it waits for work outside the worker ends at once; that work runs on to its end, since
///   Core ML has no way to stop a prediction, and what it was given is released when it ends.
///
/// Not promised:
///
/// - Anything about the work outside the worker: when it ends, in which order the Neural Engine
///   takes it, or what else uses the Neural Engine. A task that is woken waits for the running step
///   to end or to reach a yield point, like any task that becomes runnable.
///
/// - Any bound in time. A task that becomes runnable waits for the step that is running to end or
///   to reach a yield point, however long its author made it, and the GPU then still has whatever
///   that step left running (work started with [`async_eval`](crate::async_eval)). For a prompt,
///   [`ChunkSize::Target`](crate::ChunkSize::Target) makes the length of a step a number the
///   author chooses, and yield points between layers make the wait one layer; for other steps it
///   is the author's to keep short.
/// - Interrupting work already given to the GPU. There is no way to: an evaluation runs to its
///   end.
/// - Anything about other processes, the window server or Core ML using the GPU. The order is this
///   worker's own.
/// - Progress of lower priorities under a constant load of higher ones. A `Background` task waits
///   for as long as `Interactive` or `Normal` tasks keep having steps to run.
/// - Memory isolation. MLX's memory counters and limits are one for the whole process; see
///   [`memory`](crate::memory).
///
/// # Several models
///
/// Put several models on one worker, or on workers behind one [`Gate`]. Steps of their tasks then
/// take turns under the rules above, on one worker because it runs one step at a time, behind a gate
/// because only the worker that holds its token runs a step. Two workers that share no gate each
/// have their own thread and their own Metal command queue, and nothing decides between them:
/// measured on an M3 Ultra, a decode step on one worker took about 70 times as long while the other
/// worker read a long prompt. Workers behind a gate are what to use when the CPU work of several
/// models (building graphs, sampling, detokenizing) should overlap, or when a model should be
/// dropped with its thread; one worker for all models costs no hand-over at all.
///
/// # Failures, the end, and what crosses threads
///
/// A step that panics does not take the thread down: its task ends with an error that has the
/// panic's message, and the other tasks carry on.
///
/// Dropping the `Worker` lets every task already submitted run to its end, those that wait for work
/// outside the worker included, drops every [`Owned`] value still there (on the worker thread) and
/// joins the thread. A task that never ends keeps the drop waiting; cancel it first. It does not
/// wait for Core ML or Core AI to let go of the arrays they were given to read, which they can keep
/// for as long as the model lives (Core ML keeps a model's latest inputs until its next prediction):
/// those arrays outlive the worker, and each is dropped when the framework lets go of it, on the
/// framework's thread. Dropped from a step of another worker behind the same [`Gate`], a
/// worker does not wait: that step holds the token its tasks need, and the thread ends on its own
/// once they have run.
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

    /// [`Worker::spawn`] with options for memory, and a gate to share the GPU with other workers.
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
        let waiting = Arc::new(AtomicU8::new(0));
        let gate = options.gate.as_ref().map(|gate| Arc::new(gate.link()));
        let shared = Arc::new(Shared {
            name: name.to_string(),
            options,
            state: Mutex::new(State::new(waiting.clone(), gate.clone())),
            wake: Condvar::new(),
            waiting,
            gate,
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
            state.tasks.insert(id, Entry { flags: flags.clone(), run: Some(run), waiting: false });
            state.lines.push_back(priority.line(), id);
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
    /// only start once the one waiting has finished. So is calling it from a job of a worker behind
    /// the same [`Gate`].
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
        let mut job = Some(job);
        let step = move |cx: &mut Cx<'_>| {
            // borrowed before the job is taken: a step that finds the value lent at a yield point
            // is called again later, and the job has to be there then
            let mut value = cx.borrow_mut(&state)?;
            let job = job.take().ok_or_else(called_twice)?;
            job(&mut *value).map(Step::Done)
        };
        Ticket { task: self.spawn_task(Priority::Normal, step) }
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
        let mut job = Some(job);
        let step = move |cx: &mut Cx<'_>| {
            // as in `submit_with`: both borrowed before the job is taken
            let result = cx.with2(&first, &second, |a, b| {
                let job = job.take().ok_or_else(called_twice)?;
                job(a, b)
            });
            result.map(Step::Done)
        };
        Ticket { task: self.spawn_task(Priority::Normal, step) }
    }

    /// How many values are kept for an engine outside the worker ([`Cx::pin`]).
    #[cfg(test)]
    pub(crate) fn pins(&self) -> usize {
        self.shared.lock().pins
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
            // a task that held the last reference to its own worker cannot join itself; and a step of
            // another worker behind the same gate holds the token that this one needs to end
            let same_gate = self.shared.gate.as_ref().is_some_and(|gate| ON_GATE.with(Cell::get) == gate.gate());
            if thread::current().id() != self.thread_id && !same_gate {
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

/// Why a step on a worker behind a gate cannot wait for a task of another worker behind it.
const SAME_GATE: &str = "a step cannot wait for a task of another worker behind the same gate: it holds the token";

fn called_twice() -> Error {
    Error::new("a task of one step was called a second time")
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
        None => Err(called_twice()),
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
            state.lines.clear();
            state.deferred.clear();
            state.releases.clear();
            std::mem::take(&mut state.tasks)
        };
        // however the thread ends, it does not keep the token of its gate
        if let Some(gate) = &self.0.gate {
            gate.leave();
        }
        // outside the lock: what the tasks held may hold handles, whose drop takes the lock
        let _ = catch_unwind(AssertUnwindSafe(move || drop(left)));
    }
}

/// Leaks the pinned values still in the table when the worker thread ends, instead of dropping
/// them: an engine outside the worker may still read their memory. The thread ends normally only
/// once none is left; this is for a thread that ends otherwise.
struct KeepPinned<'a>(&'a RefCell<Table>);

impl Drop for KeepPinned<'_> {
    fn drop(&mut self) {
        if let Ok(mut table) = self.0.try_borrow_mut() {
            table.retain(|_, slot| {
                if slot.pinned {
                    std::mem::forget(slot.value.take());
                }
                !slot.pinned
            });
        }
    }
}

/// The worker thread: runs steps until it is told to stop and nothing is left, then drops the
/// values it still holds.
fn work(shared: Arc<Shared>) {
    // dropped after `_ending`, when no handle can queue anything for the values any more
    let table = RefCell::new(Table::new());
    let _pinned = KeepPinned(&table);
    let _ending = Ending(&shared);
    if let Some(gate) = &shared.gate {
        ON_GATE.with(|on| on.set(gate.gate()));
    }
    // whether a step ran since the cache was last cleared for being idle
    let mut busy = false;
    // whether the worker has run a step since it got the token of its gate
    let mut stepped = false;
    loop {
        let mut state = shared.lock();
        if !state.releases.is_empty() {
            let releases = std::mem::take(&mut state.releases);
            drop(state);
            // between two steps nothing can be borrowed
            release(&shared, &table, releases, true);
            continue;
        }
        let picked = match &shared.gate {
            None => pick(&mut state, LINES),
            Some(gate) => {
                // the token can also have come while the worker slept: from a task queued on it
                let local = state.lines.most_urgent();
                if !gate.ask(local) {
                    stepped = false;
                    if local < LINES {
                        drop(state);
                        gate.wait();
                        continue;
                    }
                    None
                } else {
                    // after a step, a worker waiting with tasks of the same priority goes first: they
                    // take turns
                    let kept = match local < LINES {
                        true => gate.keep(local, stepped, || pick(&mut state, LINES)),
                        false => None,
                    };
                    match kept {
                        Some(picked) => picked,
                        None => {
                            drop(state);
                            // the next holder is to find the GPU free of this worker's work
                            let _ = synchronize();
                            let state = shared.lock();
                            gate.pass(state.lines.most_urgent(), LINES);
                            stepped = false;
                            continue;
                        }
                    }
                }
            }
        };
        if let Some((id, run, flags)) = picked {
            drop(state);
            (busy, stepped) = (true, true);
            step(&shared, &table, id, run, &flags, 0, LINES);
            continue;
        }
        // a task that waits for work outside the worker still has steps to run. Memory that an
        // engine outside it still reads is not waited for: Core ML keeps a model's latest inputs
        // for as long as the model lives, which can be longer than the worker
        if state.stop && state.waiting == 0 {
            orphan(&table, &mut state);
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

/// Arrays whose worker has ended while an engine outside it still read their memory, by the number
/// of their handle. Each is dropped when its handle goes ([`Handle`]'s drop).
static ORPHANS: Mutex<BTreeMap<u64, Orphan>> = Mutex::new(BTreeMap::new());

/// A pinned array that has outlived its worker.
struct Orphan(#[allow(dead_code)] Array);

// SAFETY: an array is not `Send` because MLX's graph and stream state belong to the thread that
// built it. An orphan is an evaluated array (Core ML and Core AI are given evaluated arrays only)
// whose worker thread has ended and dropped every other array: nothing else can reach it, and all
// that is left to do with it is to drop it, which counts down shared references and gives its
// buffer back to MLX's allocator, whose state is guarded by a lock of its own.
unsafe impl Send for Orphan {}

/// Moves the arrays still pinned in `table` to [`ORPHANS`] and marks the worker ended, under the
/// lock of `state`: a handle dropped after this finds its array there, one dropped before was
/// released by the worker already.
fn orphan(table: &RefCell<Table>, state: &mut State) {
    state.ended = true;
    if state.pins == 0 {
        return;
    }
    let mut table = table.borrow_mut();
    let mut orphans = ORPHANS.lock().unwrap_or_else(PoisonError::into_inner);
    table.retain(|&slot, entry| {
        if !entry.pinned {
            return true;
        }
        match entry.value.take().map(|value| value.downcast::<Array>().map(Rc::try_unwrap)) {
            Some(Ok(Ok(array))) => {
                orphans.insert(slot, Orphan(array));
            }
            // borrowed by a guard that was leaked: leaked with it
            Some(Ok(Err(shared))) => std::mem::forget(shared),
            Some(Err(other)) => std::mem::forget(other),
            None => {}
        }
        state.pins -= 1;
        false
    });
}

/// Whether the array of handle `slot` has outlived its worker and is still there.
#[cfg(test)]
fn orphaned(slot: u64) -> bool {
    ORPHANS.lock().unwrap_or_else(PoisonError::into_inner).contains_key(&slot)
}

/// Takes the task at the front of the most urgent line below `ceiling` out of its line, with its
/// closure and its flags.
fn pick(state: &mut State, ceiling: usize) -> Option<(u64, Box<dyn Run>, Arc<Flags>)> {
    while let Some(id) = state.lines.pop_below(ceiling) {
        // a task that waits in a line always has its closure
        if let Some(entry) = state.tasks.get_mut(&id) {
            if let Some(run) = entry.run.take() {
                return Some((id, run, entry.flags.clone()));
            }
        }
    }
    None
}

/// Drops the values of `slots`, whose last handle has gone. A value that a step has borrowed waits
/// for the next time, unless `all`: between two steps nothing can be borrowed, except by a guard
/// that was leaked, and the value goes then.
fn release(shared: &Shared, table: &RefCell<Table>, slots: Vec<u64>, all: bool) {
    let mut kept = Vec::new();
    let mut gone = Vec::new();
    {
        let mut table = table.borrow_mut();
        for slot in slots {
            match table.get(&slot).is_some_and(Slot::busy) && !all {
                true => kept.push(slot),
                false => gone.extend(table.remove(&slot)),
            }
        }
    }
    if !kept.is_empty() {
        shared.lock().releases.extend(kept);
    }
    let unpinned = gone.iter().filter(|slot| slot.pinned).count();
    for value in gone {
        // a panicking destructor is the value's own business; the thread carries on
        let _ = catch_unwind(AssertUnwindSafe(move || drop(value)));
    }
    if unpinned > 0 {
        shared.lock().pins -= unpinned;
    }
}

#[cfg(test)]
thread_local! {
    /// How long the worker thread waits once a step has returned, before it goes on with what
    /// follows the step: a test's step sets it for the step it returns from, as if the thread were
    /// descheduled there
    static PAUSE_AFTER_STEP: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

/// Runs one step of task `id` at nesting depth `depth`, letting in at its yield points only tasks
/// of a line below `bound`. Then puts the task at the back of its line, or aside until the step
/// that holds a value it asked for has returned, or ends it.
fn step(
    shared: &Arc<Shared>,
    table: &RefCell<Table>,
    id: u64,
    mut run: Box<dyn Run>,
    flags: &Flags,
    depth: usize,
    bound: usize,
) {
    let before = shared.options.task_memory.then(|| {
        let active = memory::active().unwrap_or(0);
        let _ = memory::reset_peak();
        active
    });
    let mut cx = Cx {
        table,
        shared,
        flags,
        depth,
        bound,
        before,
        counted: false,
        carried: 0,
        yielded: Duration::ZERO,
        sent: Vec::new(),
    };
    // on the GPU stream, also when let in at a yield point of a step inside `on_cpu`
    let outcome = crate::cpu::on_gpu(|| run.step(&mut cx));
    #[cfg(test)]
    thread::sleep(PAUSE_AFTER_STEP.with(Cell::take));
    // A step that ended its task was counted by the task, before its waiter had the result; one
    // set aside to run again is not a step, nor is an ended task's call that ran nothing.
    if matches!(outcome, Outcome::More | Outcome::Wait(_)) {
        cx.count_step();
    }
    let mut state = shared.lock();
    // what waited for a value this step held can have its turn again
    state.undefer(depth);
    let cancel = match outcome {
        Outcome::Ended => false,
        _ if flags.cancelled.load(Ordering::SeqCst) => true,
        outcome => {
            // the priority may have changed during the step
            let line = flags.priority().line();
            if let Some(entry) = state.tasks.get_mut(&id) {
                entry.run = Some(run);
                entry.waiting = matches!(outcome, Outcome::Wait(_));
                match outcome {
                    Outcome::Deferred(holder) => state.deferred.push((holder, id)),
                    Outcome::Wait(wait) => {
                        state.waiting += 1;
                        // the waker runs this on its own thread, after it has let go of the wait's lock
                        let worker = Arc::downgrade(shared);
                        let woken = move || {
                            if let Some(shared) = worker.upgrade() {
                                if shared.lock().wake(id) {
                                    shared.wake.notify_one();
                                }
                            }
                        };
                        // woken before the step returned: back into its line at once
                        if !wait.on_wake(Box::new(woken)) {
                            state.wake(id);
                        }
                    }
                    _ => state.lines.push_back(line, id),
                }
            }
            return;
        }
    };
    state.tasks.remove(&id);
    drop(state);
    // outside the lock: what the task held may hold handles, whose drop takes the lock
    let _ = catch_unwind(AssertUnwindSafe(move || {
        if cancel {
            run.cancel();
        }
        drop(run)
    }));
}

/// The most urgent line of a mask of lines, [`LINES`] for none.
pub(crate) fn first_line(mask: u8) -> usize {
    (mask.trailing_zeros() as usize).min(LINES)
}

fn missing() -> Error {
    Error::new("the value behind this handle is not on this worker")
}

/// Why a step at `depth` cannot borrow the value of `slot`, to change it if `change`; `None` if it
/// can.
fn refusal<S>(slot: u64, entry: &Slot, depth: usize, change: bool) -> Option<Error> {
    let holder = match entry.writer {
        Some(writer) => writer,
        None if change => entry.readers.iter().copied().min()?,
        None => return None,
    };
    let what = format!("Owned<{}>(#{slot})", type_name::<S>());
    let how = if entry.writer.is_some() { "to change it" } else { "to read it" };
    if holder < depth {
        let message = format!("{what} is borrowed {how} by a step paused at a yield point; {AGAIN}");
        return Some(Error::lent(holder, message));
    }
    Some(Error::new(format!("{what} is borrowed {how} by this step already")))
}

/// What a step let in at a yield point does with the error of a value it cannot have.
const AGAIN: &str = "returned as it is, this error has the worker run the step again after that one";

pub(crate) fn panic_text(panic: &(dyn Any + Send)) -> &str {
    if let Some(text) = panic.downcast_ref::<&str>() {
        text
    } else if let Some(text) = panic.downcast_ref::<String>() {
        text
    } else {
        "(no message)"
    }
}

/// What a step works with: the values on the worker, the state of its task, and its yield points.
///
/// A step borrows the values it uses: [`Cx::borrow`] to read one and [`Cx::borrow_mut`] to change
/// it, or [`Cx::with`] and [`Cx::with2`] with a closure. A borrow lasts until its guard is dropped,
/// at the latest when the step returns, so no value stays borrowed between two steps and tasks that
/// take turns can use the same model. The rules are those of a `RefCell`, checked when a value is
/// borrowed: any number of borrows to read it, or one to change it. A borrow that would break them
/// is an error, not a panic.
///
/// A step that takes long can let more urgent tasks in before it ends: see [`Cx::yield_point`].
pub struct Cx<'a> {
    table: &'a RefCell<Table>,
    shared: &'a Arc<Shared>,
    flags: &'a Flags,
    /// 0 for a step the worker picked between two steps, one more for each yield point it was let
    /// in at
    depth: usize,
    /// A yield point of this step lets in tasks of a line below this one and below its own task's
    bound: usize,
    /// The active memory before the step, on a worker that measures
    before: Option<usize>,
    /// Whether the step has been counted as one of its task's ([`Cx::count_step`])
    counted: bool,
    /// The allocator's peak during the parts of the step before its yield points let others in,
    /// on a worker that measures
    carried: usize,
    /// How long the step's yield points have run other tasks' steps
    yielded: Duration,
    /// What the last yield point sent to the GPU and did not wait for
    sent: Vec<Array>,
}

impl<'a> Cx<'a> {
    /// Borrows the value behind `value` to read it, until the guard is dropped. Other borrows to
    /// read it can be there meanwhile, those of steps let in at a yield point of this one among
    /// them; none to change it.
    ///
    /// An error if the value is borrowed to be changed, by this step or by a step paused at a
    /// yield point (then [`Error::is_lent`] is true); and if it is not on this worker.
    pub fn borrow<S: 'static>(&self, value: &Owned<S>) -> Result<Ref<'a, S>> {
        let slot = value.slot();
        let mut table = self.table.borrow_mut();
        let entry = table.get_mut(&slot).ok_or_else(missing)?;
        if let Some(error) = refusal::<S>(slot, entry, self.depth, false) {
            return Err(error);
        }
        let value = entry.value.clone().ok_or_else(missing)?.downcast::<S>().map_err(|_| missing())?;
        entry.readers.push(self.depth);
        Ok(Ref { value, table: self.table, slot, depth: self.depth })
    }

    /// Borrows the value behind `value` to change it, until the guard is dropped. No other step can
    /// read it or change it meanwhile.
    ///
    /// An error if the value is borrowed, by this step or by a step paused at a yield point (then
    /// [`Error::is_lent`] is true); and if it is not on this worker.
    pub fn borrow_mut<S: 'static>(&self, value: &Owned<S>) -> Result<RefMut<'a, S>> {
        let slot = value.slot();
        let mut table = self.table.borrow_mut();
        let entry = table.get_mut(&slot).ok_or_else(missing)?;
        if let Some(error) = refusal::<S>(slot, entry, self.depth, true) {
            return Err(error);
        }
        let taken = entry.value.take().ok_or_else(missing)?;
        let mut value = match taken.downcast::<S>() {
            Ok(value) => value,
            Err(taken) => {
                entry.value = Some(taken);
                return Err(missing());
            }
        };
        // with no borrow to read it, this is the only reference to the value
        if Rc::get_mut(&mut value).is_none() {
            entry.value = Some(value);
            return Err(Error::new(format!("Owned<{}>(#{slot}) is still borrowed", type_name::<S>())));
        }
        entry.writer = Some(self.depth);
        Ok(RefMut { value: Some(value), table: self.table, slot })
    }

    /// Runs `f` with the value behind `value`, borrowed to change it ([`Cx::borrow_mut`]). A handle
    /// of another worker's value is an error.
    ///
    /// If `f` panics the value stays, in whatever condition `f` left it.
    pub fn with<S: 'static, R>(&mut self, value: &Owned<S>, f: impl FnOnce(&mut S) -> Result<R>) -> Result<R> {
        let mut value = self.borrow_mut(value)?;
        f(&mut *value)
    }

    /// [`Cx::with`] for two values at once, such as a model and the KV cache of one request.
    /// Naming the same value twice is an error.
    pub fn with2<A: 'static, B: 'static, R>(
        &mut self,
        first: &Owned<A>,
        second: &Owned<B>,
        f: impl FnOnce(&mut A, &mut B) -> Result<R>,
    ) -> Result<R> {
        if first.slot() == second.slot() {
            return Err(Error::new("the same value was named twice for one step"));
        }
        let mut a = self.borrow_mut(first)?;
        let mut b = self.borrow_mut(second)?;
        f(&mut *a, &mut *b)
    }

    /// Keeps `value` on the worker and returns its handle, as [`Worker::own`] does from another
    /// thread. A task can make what it needs at its first step this way, a KV cache for instance,
    /// and keep the handle in its closure: when the task ends or is cancelled, the closure goes,
    /// with it the handle, and the value is dropped on the worker.
    pub fn own<S: 'static>(&mut self, value: S) -> Owned<S> {
        self.keep(value, false)
    }

    /// [`Cx::own`] for an evaluated array whose memory an engine outside the worker reads, such
    /// as an input that Core ML reads in place. The engine holds the handle and drops it, on
    /// whatever thread, once it is done with the memory; the array is then dropped on the worker
    /// as any other value.
    ///
    /// The worker does not wait for that to end. If it ends first, the arrays still pinned outlive
    /// it ([`orphan`]): each is dropped when its handle goes, on the thread that drops the handle.
    /// If the worker thread ends otherwise (a panic outside a step), they are leaked rather than
    /// dropped, so the memory stays valid.
    #[cfg_attr(not(feature = "coreml"), allow(dead_code))]
    pub(crate) fn pin(&mut self, array: Array) -> Owned<Array> {
        self.shared.lock().pins += 1;
        self.keep(array, true)
    }

    fn keep<S: 'static>(&mut self, value: S, pinned: bool) -> Owned<S> {
        let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
        let value: Rc<dyn Any> = Rc::new(value);
        self.table.borrow_mut().insert(slot, Slot { value: Some(value), writer: None, readers: Vec::new(), pinned });
        Owned { handle: Arc::new(Handle { slot, shared: self.shared.clone() }), _kind: PhantomData }
    }

    /// True once the task has been cancelled. The worker runs no step after a cancelled one, and
    /// the step's yield points return an error; a long step can also look here to stop early.
    pub fn cancelled(&self) -> bool {
        self.flags.cancelled.load(Ordering::SeqCst)
    }

    /// The task's priority now.
    pub fn priority(&self) -> Priority {
        self.flags.priority()
    }

    /// Lets tasks more urgent than this one run here, in the middle of the step, if any is
    /// waiting.
    ///
    /// The work of a step runs on the GPU when it is evaluated, which for a forward pass is at its
    /// end, and once an evaluation has started nothing can run before it ends. A forward pass that
    /// calls this between two layers, with the arrays it has built up to there (the stream and
    /// what the layer wrote to its cache), cuts its step into evaluations of one layer each, and
    /// between two of them more urgent work can go first. In order:
    ///
    /// 1. If the task has been cancelled, returns an error for which [`Error::is_cancelled`] is
    ///    true, and evaluates nothing. The step should return it.
    /// 2. If no task can be more urgent than this one (it is [`Priority::Interactive`]), returns
    ///    at once: such a task is never interrupted, so its yield points evaluate nothing and cost
    ///    nothing.
    /// 3. Sends `arrays` to the GPU without waiting for them ([`async_eval`]), and waits for what
    ///    the yield point before it in the step sent: the GPU has this part of the step before it
    ///    has ended the one before, and the host builds the next part meanwhile. If a task that
    ///    this one would let in is waiting, waits for `arrays` too, so that the step's work up to
    ///    here is done before it runs.
    /// 4. If a task of a higher priority than this one is waiting on the worker, runs its steps on
    ///    this thread, and those of every other task of a higher priority than this one, until none
    ///    of them is left; then returns (with the error of step 1 if the task was cancelled
    ///    meanwhile). Tasks of the same or a lower priority wait for the end of the step. On a worker
    ///    behind a [`Gate`], the tasks of the other workers behind it count as well: for one of
    ///    them, the worker hands the gate's token over and waits here until it comes back.
    ///
    /// A task queued at the moment the yield point looks may be seen only at the next one.
    ///
    /// What it costs when nobody is waiting is the evaluation of step 3: the step is evaluated in
    /// pieces instead of at once. With yield points after every layer, measured with `sched_bench`
    /// on Qwen3.5-9B (4-bit) on an M3 Ultra under other load (indicative numbers), that showed no
    /// cost for chunks of a prompt of 256 tokens and made a decode step 83 % longer: yield points
    /// are for prefill, not for decoding. A layer of a 2048-token chunk took 63 ms (median), the
    /// slowest layer of a chunk 118 ms (median over the chunks): that is the wait they leave there,
    /// against about 2 s for the whole chunk. Evaluating earlier changes no result: on the test
    /// model and on that one, a prompt read with yield points gives the same bits as without.
    ///
    /// The steps let in may read the values this step has borrowed to read, and nothing else of
    /// what it has borrowed. One that asks for anything else gets an error for which
    /// [`Error::is_lent`] is true; if it returns that error (with `?`), the worker calls it again,
    /// from its start, once this step has returned, and before this task's next step; until then the
    /// yield points of this step let in nothing that is not more urgent than it. A step that can be
    /// let in somewhere should therefore borrow before it changes anything of its own.
    /// [`Worker::run_with`], the other jobs and [`Prefill`](crate::Prefill) do.
    ///
    /// The steps let in run inside this one, on the same thread: whatever this step would do after
    /// the yield point, they cannot wait for. A step let in can reach yield points of its own,
    /// which let in only tasks more urgent than it, so steps nest at most two deep.
    pub fn yield_point(&mut self, arrays: &[&Array]) -> Result<()> {
        if self.cancelled() {
            return Err(stopped());
        }
        if self.ceiling() == 0 {
            return Ok(());
        }
        // sent to the GPU, and what the yield point before this one sent waited for: the GPU has
        // this part of the step before it has ended that one, while the host builds the next
        async_eval(arrays)?;
        let before = std::mem::replace(&mut self.sent, arrays.iter().map(|&array| array.clone()).collect());
        eval_all(&before.iter().collect::<Vec<_>>())?;
        if self.others_waiting() {
            // the step's work up to here done before the others start theirs
            eval_all(arrays)?;
            self.sent.clear();
            self.let_in();
        }
        match self.cancelled() {
            true => Err(stopped()),
            false => Ok(()),
        }
    }

    /// How long this step has spent so far running other tasks' steps at its yield points. A step
    /// that times itself, as [`Prefill`](crate::Prefill) does to size its chunks, leaves it out.
    pub fn yielded(&self) -> Duration {
        self.yielded
    }

    /// The tasks a yield point of this step may let in are of a line below this.
    fn ceiling(&self) -> usize {
        self.bound.min(self.flags.priority().line())
    }

    /// Whether a task that a yield point of this step would let in is waiting, here or behind
    /// the worker's gate: two atomic loads.
    fn others_waiting(&self) -> bool {
        let ceiling = self.ceiling();
        let elsewhere = self.shared.gate.as_ref().map_or(LINES, |gate| gate.most_urgent());
        self.shared.most_urgent() < ceiling || elsewhere < ceiling
    }

    /// Runs the steps of the tasks of a line below [`Cx::ceiling`] until none is left waiting: the
    /// worker's own, here, and those of other workers behind its gate, by handing the token over.
    /// The more urgent go first; between a task of this worker and one of another worker of the
    /// same line, this worker's goes first, and then they take turns, a step each.
    fn let_in(&mut self) {
        let gate = self.shared.gate.clone();
        let elsewhere = || gate.as_ref().map_or(LINES, |gate| gate.most_urgent());
        if !self.others_waiting() {
            return;
        }
        let measuring = self.shared.options.task_memory;
        if measuring {
            self.carried = self.carried.max(memory::peak().unwrap_or(0));
        }
        let start = Instant::now();
        // whether a step was let in here since the worker last had the token back
        let mut stepped = false;
        loop {
            let (releases, deferred) = {
                let mut state = self.shared.lock();
                (std::mem::take(&mut state.releases), state.deferred_line())
            };
            release(self.shared, self.table, releases, false);
            // a task set aside until this step returns waits for whatever is let in here: nothing
            // less urgent than it may be
            let ceiling = self.ceiling().min(deferred);
            let (here, there) = (self.shared.most_urgent(), elsewhere());
            let first_there = there < ceiling && (there < here || (stepped && there == here));
            if let (true, Some(gate)) = (first_there, &gate) {
                self.hand_over(gate);
                stepped = false;
                continue;
            }
            if here >= ceiling {
                break;
            }
            let picked = pick(&mut self.shared.lock(), ceiling);
            match picked {
                Some((id, run, flags)) => step(self.shared, self.table, id, run, &flags, self.depth + 1, ceiling),
                None => continue,
            }
            stepped = true;
        }
        self.yielded += start.elapsed();
        if measuring {
            // the rest of this step is measured from here
            let _ = memory::reset_peak();
        }
    }

    /// Gives the token of the worker's gate to the worker that waits for it for a more urgent
    /// line, and waits until it comes back.
    fn hand_over(&mut self, gate: &Link) {
        // the next holder is to find the GPU free of this worker's work
        let _ = synchronize();
        let mut holding = {
            let state = self.shared.lock();
            gate.pass(state.local_line(), self.paused_line())
        };
        while !holding {
            // Values whose last handle has gone are dropped before the worker waits, and each time
            // one wakes it; so is a change to this task: what the worker asks for is renewed then.
            let releases = std::mem::take(&mut self.shared.lock().releases);
            release(self.shared, self.table, releases, false);
            holding = {
                let state = self.shared.lock();
                gate.renew(state.local_line(), self.paused_line())
            };
            if !holding {
                holding = gate.wait();
            }
        }
    }

    /// Counts the step as one of its task's ([`TaskControl::steps`]) and, on a worker that
    /// measures, takes in what the allocator showed during it ([`TaskControl::memory`]). Once a
    /// step: a second call does nothing.
    fn count_step(&mut self) {
        if std::mem::replace(&mut self.counted, true) {
            return;
        }
        self.flags.steps.fetch_add(1, Ordering::Relaxed);
        if let Some(active) = self.before {
            self.flags.note_memory(active, memory::peak().unwrap_or(0).max(self.carried));
        }
    }

    /// The line for which a step paused at a yield point asks for the token back: its own, or the
    /// most urgent if its task was cancelled, so that it ends soon.
    fn paused_line(&self) -> usize {
        match self.cancelled() {
            true => 0,
            false => self.ceiling(),
        }
    }
}

fn stopped() -> Error {
    Error::cancelled("the task was cancelled; its step stopped at a yield point")
}

/// A value of a worker borrowed to read it, from [`Cx::borrow`]. The borrow ends when this is
/// dropped, at the latest with the step.
pub struct Ref<'a, S> {
    value: Rc<S>,
    table: &'a RefCell<Table>,
    slot: u64,
    depth: usize,
}

impl<S> Deref for Ref<'_, S> {
    type Target = S;

    fn deref(&self) -> &S {
        &self.value
    }
}

impl<S> Drop for Ref<'_, S> {
    fn drop(&mut self) {
        // the table is borrowed only inside this module's functions, never while a step's code runs
        let mut table = self.table.borrow_mut();
        if let Some(entry) = table.get_mut(&self.slot) {
            if let Some(at) = entry.readers.iter().position(|&depth| depth == self.depth) {
                entry.readers.swap_remove(at);
            }
        }
    }
}

impl<S: std::fmt::Debug> std::fmt::Debug for Ref<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, f)
    }
}

/// A value of a worker borrowed to change it, from [`Cx::borrow_mut`]. The borrow ends when this is
/// dropped, at the latest with the step; the value is back in the worker's table then.
pub struct RefMut<'a, S: 'static> {
    /// The only reference to the value while it is borrowed; `None` once it is back in the table
    value: Option<Rc<S>>,
    table: &'a RefCell<Table>,
    slot: u64,
}

impl<S: 'static> Deref for RefMut<'_, S> {
    type Target = S;

    fn deref(&self) -> &S {
        self.value.as_deref().expect("a borrowed value is there until the borrow ends")
    }
}

impl<S: 'static> DerefMut for RefMut<'_, S> {
    fn deref_mut(&mut self) -> &mut S {
        // the value is out of the table and no borrow to read it was there: nothing else refers to it
        self.value.as_mut().and_then(Rc::get_mut).expect("a value borrowed to change it has no other reference")
    }
}

impl<S: 'static> Drop for RefMut<'_, S> {
    fn drop(&mut self) {
        let value: Rc<dyn Any> = match self.value.take() {
            Some(value) => value,
            None => return,
        };
        let left = {
            let mut table = self.table.borrow_mut();
            match table.get_mut(&self.slot) {
                Some(entry) => {
                    entry.value = Some(value);
                    entry.writer = None;
                    None
                }
                None => Some(value),
            }
        };
        drop(left);
    }
}

impl<S: std::fmt::Debug + 'static> std::fmt::Debug for RefMut<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, f)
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
    /// first, unless it reaches a yield point, which returns an error then; [`Cx::cancelled`] tells
    /// the step. If the task has ended already, or the running step ends it, this changes nothing.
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
            let waiting = entry.waiting;
            match entry.run.take() {
                // a step of it is running: the worker ends it when the step returns; a step that waits at
                // a yield point for the token of a gate asks for it again, to end soon
                None => {
                    if let Some(gate) = &self.shared.gate {
                        gate.poke();
                    }
                    return;
                }
                Some(run) => {
                    state.tasks.remove(&self.id);
                    let id = self.id;
                    // a task that waits for work outside the worker is in no line; that work runs on
                    // to its end and wakes nothing
                    if waiting {
                        state.waiting -= 1;
                    }
                    state.lines.remove(self.flags.priority().line(), id);
                    state.deferred.retain(|&(_, aside)| aside != id);
                    run
                }
            }
        };
        // outside the lock: what the task held may hold handles, whose drop takes the lock
        let _ = catch_unwind(AssertUnwindSafe(move || run.cancel()));
        // a worker that was dropped may have been waiting for this task
        self.shared.wake.notify_one();
    }

    /// Moves the task to the line of `priority`, at its back. Moving it to the priority it has
    /// changes nothing, and so does moving a task that has ended or was cancelled. During a step
    /// the change takes effect when the step returns, and at the step's yield points.
    pub fn set_priority(&self, priority: Priority) {
        let mut state = self.shared.lock();
        let (queued, waiting) = match state.tasks.get(&self.id) {
            Some(entry) => (entry.run.is_some(), entry.waiting),
            None => return,
        };
        let before = self.flags.priority();
        if before == priority || self.flags.cancelled.load(Ordering::SeqCst) {
            return;
        }
        self.flags.priority.store(priority.line() as u8, Ordering::SeqCst);
        let id = self.id;
        // a task set aside, or waiting for work outside the worker, goes to the line of its priority
        // when it comes back
        let aside = state.deferred.iter().any(|&(_, deferred)| deferred == id);
        if queued && !aside && !waiting {
            state.lines.remove(before.line(), id);
            state.lines.push_back(priority.line(), id);
        } else if let (false, Some(gate)) = (queued, &self.shared.gate) {
            // a step of its worker that waits at a yield point for the token of a gate asks for it at
            // the new priority, if that is more urgent
            gate.raise(priority.line());
        }
    }

    /// The task's priority now.
    pub fn priority(&self) -> Priority {
        self.flags.priority()
    }

    /// How many of the task's steps have run. Once [`Task::wait`] has returned, the last one is
    /// counted.
    pub fn steps(&self) -> u64 {
        self.flags.steps.load(Ordering::Relaxed)
    }

    /// What the allocator showed during the task's steps so far; `None` before the first step and
    /// on a worker that does not measure. Once [`Task::wait`] has returned, the last step is in it.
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
    /// Waiting from inside a step on the same worker is an error, and so is waiting from a step on a
    /// worker behind the same [`Gate`]: the step holds the gate's token, which the task waited for
    /// needs. The task waited for stays queued and still runs.
    pub fn wait(self) -> Result<T> {
        if thread::current().id() == self.worker {
            return Err(Error::new("a task cannot wait for another task on the same worker"));
        }
        if let Some(gate) = &self.control.shared.gate {
            if ON_GATE.with(Cell::get) == gate.gate() {
                return Err(Error::new(SAME_GATE));
            }
        }
        self.result.recv().unwrap_or_else(|_| Err(Error::new("the worker stopped before the task ended")))
    }

    /// What the task ended with, if it ends within `within`: what [`Task::wait`] would return.
    /// Taken once: `None` after it was given.
    pub(crate) fn ended_within(&self, within: Duration) -> Option<Result<T>> {
        match self.result.recv_timeout(within) {
            Ok(result) => Some(result),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => Some(Err(Error::new("the worker stopped before the task ended"))),
        }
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
/// worker ([`Worker::run_with`], [`Cx::with`], [`Cx::borrow`]), and the value is created, used and
/// dropped on that one thread.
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
        // a worker that has ended took its values with it, but for the pinned arrays it left
        if state.ended {
            drop(state);
            let orphan = ORPHANS.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.slot);
            drop(orphan);
            return;
        }
        state.releases.push(self.slot);
        drop(state);
        self.shared.wake.notify_one();
        // a worker waiting for the token of its gate drops the value meanwhile
        if let Some(gate) = &self.shared.gate {
            gate.poke();
        }
    }
}

#[cfg(test)]
mod tests {
    use mlx_rt_sys as sys;

    use super::*;

    /// Whether MLX has computed `array`.
    fn available(array: &Array) -> bool {
        let mut available = false;
        assert_eq!(unsafe { sys::_mlx_array_is_available(&mut available, array.raw) }, 0);
        available
    }

    #[test]
    fn the_step_that_ends_a_task_is_counted_by_the_time_its_waiter_has_the_result() {
        // each step here holds the worker thread after it returns, as if the thread were
        // descheduled there: whatever is counted only after that is missing when `wait` returns
        fn hold() {
            PAUSE_AFTER_STEP.with(|pause| pause.set(Duration::from_millis(100)));
        }
        let worker = Worker::spawn_with("counted", WorkerOptions::new().measure_task_memory(true)).unwrap();
        let mut wrong = Vec::new();
        let mut check = |case: &str, task: Task<()>, steps: u64| {
            let control = task.control();
            let _ = task.wait();
            let (counted, measured) = (control.steps(), control.memory().is_some());
            // and counted once: the same after the worker has gone on
            worker.run(|| Ok(())).unwrap();
            let later = control.steps();
            if (counted, measured, later) != (steps, true, steps) {
                wrong.push(format!("{case}: {counted} steps, measured {measured}, then {later} steps"));
            }
        };
        let task = worker.spawn_task(Priority::Normal, |_| {
            hold();
            Ok(Step::Done(()))
        });
        check("ended with a value", task, 1);
        let task = worker.spawn_task(Priority::Normal, |_| {
            hold();
            Err(Error::new("the last step failed"))
        });
        check("ended with an error", task, 1);
        let mut step = 0;
        let task = worker.spawn_task(Priority::Normal, move |_| {
            step += 1;
            hold();
            Ok(if step == 2 { Step::Done(()) } else { Step::More })
        });
        check("ended with a value after a step with more", task, 2);
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn a_yield_point_evaluates_what_it_is_given_unless_nothing_can_be_more_urgent() {
        let worker = Worker::spawn("yield points evaluate").unwrap();
        let cases = [(Priority::Interactive, false), (Priority::Normal, true), (Priority::Background, true)];
        for (priority, evaluated) in cases {
            let task = worker.spawn_task(priority, |cx| {
                let one = Array::from_f32(&[1.0, 2.0], &[2])?;
                let sum = one.add(&one)?;
                let before = available(&sum);
                cx.yield_point(&[&sum])?;
                // sent; computed by the time the next yield point returns
                let next = sum.add(&one)?;
                cx.yield_point(&[&next])?;
                // nobody was waiting: nothing ran in between
                Ok(Step::Done((before, available(&sum), cx.yielded())))
            });
            assert_eq!(task.wait().unwrap(), (false, evaluated, Duration::ZERO), "{priority:?}");
        }
    }

    /// An array pinned on `worker`, as Core ML's inputs are.
    fn pinned(worker: &Worker) -> Owned<Array> {
        let pin = worker.spawn_task(Priority::Normal, |cx| {
            let array = Array::from_f32(&[1.0, 2.0], &[2])?;
            array.eval()?;
            Ok(Step::Done(cx.pin(array)))
        });
        pin.wait().unwrap()
    }

    #[test]
    fn a_pinned_array_whose_handle_goes_on_another_thread_is_dropped_on_the_worker() {
        let worker = Worker::spawn("pins").unwrap();
        let pin = pinned(&worker);
        let slot = pin.handle.slot;
        assert_eq!(worker.pins(), 1);
        thread::spawn(move || drop(pin)).join().unwrap();
        // the count is settled before the next step
        worker.run(|| Ok(())).unwrap();
        assert_eq!(worker.pins(), 0);
        drop(worker);
        // released while the worker ran, not left behind at its end
        assert!(!orphaned(slot));
    }

    #[test]
    fn dropping_a_worker_does_not_wait_for_its_pinned_arrays() {
        let worker = Worker::spawn("pins at the end").unwrap();
        let pin = pinned(&worker);
        let slot = pin.handle.slot;
        assert_eq!(worker.pins(), 1);
        // an engine outside the worker still reads the array's memory, and the worker ends anyway
        let (ended, has_ended) = channel::<()>();
        let dropper = thread::spawn(move || {
            drop(worker);
            ended.send(()).unwrap();
        });
        has_ended.recv_timeout(Duration::from_secs(30)).expect("dropping the worker waited for its pinned array");
        dropper.join().unwrap();
        // the array is kept past the worker, and dropped with its handle on another thread
        assert!(orphaned(slot));
        thread::spawn(move || drop(pin)).join().unwrap();
        assert!(!orphaned(slot));
    }
}
