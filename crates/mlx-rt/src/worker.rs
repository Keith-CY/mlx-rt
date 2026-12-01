//! The thread that owns arrays.
//!
//! An array must be used on the thread that built it, so an engine keeps one thread per model (or
//! one for all of them) and every other thread hands it work. A [`Worker`] is that thread: jobs are
//! closures, they run one at a time in the order they were submitted, and what a job returns goes
//! back to the thread that submitted it.
//!
//! Arrays cannot leave the worker: a job's result has to be `Send` and [`Array`](crate::Array) is
//! not. What must outlive one job, a model's weights or a KV cache, stays on the worker as an
//! [`Owned`] value and is named from other threads by its handle.
use std::any::Any;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread::{self, JoinHandle, ThreadId};

use crate::error::{Error, Result};

/// The values the worker keeps between jobs, by the number in their [`Owned`] handle. The table is
/// a local variable of the worker thread and never leaves it.
type Slots = HashMap<u64, Box<dyn Any>>;

type Job = Box<dyn FnOnce(&mut Slots) + Send>;

enum Message {
    Job(Job),
    /// The handle of this value was dropped
    Release(u64),
    Stop,
}

/// Numbers for [`Owned`] values. One counter for the whole process, so a handle shown to a worker
/// other than its own finds nothing there.
static NEXT_SLOT: AtomicU64 = AtomicU64::new(0);

/// One thread and the queue of jobs it runs.
///
/// A `Worker` can be shared between threads by reference or in an `Arc`; every method takes
/// `&self`. Jobs run one at a time, in the order they were submitted.
///
/// A job that panics does not take the thread down: its submitter gets an error with the panic's
/// message and the jobs after it run as usual.
///
/// Dropping the `Worker` runs the jobs already queued, drops every [`Owned`] value still there (on
/// the worker thread) and joins the thread.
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
    name: String,
    queue: Sender<Message>,
    thread: Option<JoinHandle<()>>,
    thread_id: ThreadId,
}

impl Worker {
    /// Starts the thread. `name` is the thread's name, as debuggers and panic messages show it.
    pub fn spawn(name: &str) -> Result<Worker> {
        let (queue, jobs) = channel();
        let thread = thread::Builder::new()
            .name(name.to_string())
            .spawn(move || work(jobs))
            .map_err(|e| Error::new(format!("starting the worker thread {name:?}: {e}")))?;
        let thread_id = thread.thread().id();
        Ok(Worker { name: name.to_string(), queue, thread: Some(thread), thread_id })
    }

    pub fn name(&self) -> &str {
        &self.name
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

    /// Queues `job` and returns at once; [`Ticket::wait`] gives its result.
    pub fn submit<T, F>(&self, job: F) -> Ticket<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        self.enqueue(move |_| job())
    }

    /// Runs `make` on the worker thread and keeps what it returns there. The value does not have
    /// to be `Send`: it never leaves the worker. See [`Owned`].
    pub fn own<S, F>(&self, make: F) -> Result<Owned<S>>
    where
        S: 'static,
        F: FnOnce() -> Result<S> + Send + 'static,
    {
        self.outside()?;
        let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
        self.enqueue(move |slots| {
            slots.insert(slot, Box::new(make()?));
            Ok(())
        })
        .wait()?;
        Ok(Owned { slot, queue: self.queue.clone(), _kind: PhantomData })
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

    /// [`Worker::run_with`] without waiting.
    pub fn submit_with<S, T, F>(&self, state: &Owned<S>, job: F) -> Ticket<T>
    where
        S: 'static,
        T: Send + 'static,
        F: FnOnce(&mut S) -> Result<T> + Send + 'static,
    {
        let slot = state.slot;
        self.enqueue(move |slots| job(borrow(slots, slot)?))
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
        let (first, second) = (first.slot, second.slot);
        self.enqueue(move |slots| {
            if first == second {
                return Err(Error::new("the same value was named twice for one job"));
            }
            // the first value leaves the table while the job runs, so both can be borrowed
            let mut taken = slots.remove(&first).ok_or_else(missing)?;
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                let a = taken.downcast_mut::<A>().ok_or_else(missing)?;
                job(a, borrow(slots, second)?)
            }));
            slots.insert(first, taken);
            outcome.unwrap_or_else(|panic| resume_unwind(panic))
        })
    }

    fn enqueue<T, F>(&self, job: F) -> Ticket<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Slots) -> Result<T> + Send + 'static,
    {
        let (answer, result) = channel();
        let name = self.name.clone();
        let job: Job = Box::new(move |slots| {
            let outcome = catch_unwind(AssertUnwindSafe(|| job(slots))).unwrap_or_else(|panic| {
                Err(Error::new(format!("a job on worker {name:?} panicked: {}", panic_text(panic.as_ref()))))
            });
            // nobody is waiting if the ticket was dropped; the result is dropped here then
            let _ = answer.send(outcome);
        });
        // if the thread is gone the job is dropped unrun and `wait` says so
        let _ = self.queue.send(Message::Job(job));
        Ticket { result, worker: self.thread_id }
    }

    /// An error on the worker's own thread, where waiting for another job would never end.
    fn outside(&self) -> Result<()> {
        if thread::current().id() == self.thread_id {
            return Err(Error::new(format!(
                "a job on worker {:?} cannot wait for another job on the same worker",
                self.name
            )));
        }
        Ok(())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.queue.send(Message::Stop);
        if let Some(thread) = self.thread.take() {
            // a job that held the last reference to its own worker cannot join itself
            if thread::current().id() != self.thread_id {
                let _ = thread.join();
            }
        }
    }
}

impl std::fmt::Debug for Worker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Worker({:?})", self.name)
    }
}

/// The worker thread: runs what arrives until told to stop, then drops the values it still holds.
fn work(jobs: Receiver<Message>) {
    let mut slots = Slots::new();
    for message in jobs {
        match message {
            Message::Job(job) => job(&mut slots),
            Message::Release(slot) => {
                let value = slots.remove(&slot);
                // a panicking destructor is the value's own business; the thread carries on
                let _ = catch_unwind(AssertUnwindSafe(move || drop(value)));
            }
            Message::Stop => break,
        }
    }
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

/// The result of a job that may not have run yet.
#[must_use = "a job's error is only seen by waiting for it"]
pub struct Ticket<T> {
    result: Receiver<Result<T>>,
    worker: ThreadId,
}

impl<T> Ticket<T> {
    /// Blocks until the job has run and returns what it returned, or an error if it panicked.
    ///
    /// Waiting from inside a job of the same worker is an error; the job waited for stays queued
    /// and still runs.
    pub fn wait(self) -> Result<T> {
        if thread::current().id() == self.worker {
            return Err(Error::new("a job cannot wait for another job on the same worker"));
        }
        self.result.recv().unwrap_or_else(|_| Err(Error::new("the worker stopped before running the job")))
    }
}

/// A handle to a value that lives on a [`Worker`]'s thread, made by [`Worker::own`].
///
/// This is how an engine keeps a model and its KV cache, which are full of arrays, on the worker
/// and still refers to them from anywhere. The value sits in a table on the worker thread; the
/// handle holds only its number in that table and the worker's queue. So the handle is `Send` and
/// `Sync` whatever `S` is, without any `unsafe`: no method gives access to the value except by
/// running a job on the worker ([`Worker::run_with`]), and the value is created, used and dropped
/// on that one thread.
///
/// Dropping the handle queues the drop of the value: it happens on the worker thread, after the
/// jobs submitted before and ahead of those submitted after. If the worker has stopped by then,
/// the value went with it.
///
/// A table and a job per access were chosen over a wrapper that asserts the thread at run time
/// because the compiler then checks what crosses threads, and over a closure that owns all state
/// for the worker's lifetime because requests come and go: each one's cache can be its own
/// `Owned` value, dropped when the request ends.
pub struct Owned<S> {
    slot: u64,
    queue: Sender<Message>,
    /// Stands for the kind of value without holding one, so the handle can cross threads
    _kind: PhantomData<fn() -> S>,
}

impl<S> Drop for Owned<S> {
    fn drop(&mut self) {
        // fails only when the worker thread has ended, and its values with it
        let _ = self.queue.send(Message::Release(self.slot));
    }
}

impl<S> std::fmt::Debug for Owned<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Owned<{}>(#{})", std::any::type_name::<S>(), self.slot)
    }
}
