//! Tasks that wait for work outside the worker (`Step::Wait`): what runs while they wait, where
//! they go when woken, and cancelling, raising and dropping while they wait. The work outside is a
//! fake engine: the step hands its waker to the test, which wakes the task when it chooses. Nothing
//! here depends on timing, except two checks that something does not happen within 200 ms.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use mlx_rt::{Array, Gate, Priority, Step, Task, Wait, Waker, Worker, WorkerOptions};

/// The steps in the order they ran, by name.
type Log = Arc<Mutex<Vec<String>>>;

fn note(log: &Log, text: String) {
    log.lock().unwrap().push(text);
}

fn seen(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

/// Keeps the worker inside a step until the returned sender is used or dropped.
fn hold(worker: &Worker) -> (Sender<()>, Task<()>) {
    let (release, released) = channel::<()>();
    let (started, has_started) = channel::<()>();
    let task = worker.spawn_task(Priority::Interactive, move |_| {
        let _ = started.send(());
        let _ = released.recv();
        Ok(Step::Done(()))
    });
    has_started.recv().unwrap();
    (release, task)
}

fn let_go((release, held): (Sender<()>, Task<()>)) {
    release.send(()).unwrap();
    held.wait().unwrap();
}

/// A task that notes `<name><step>` at each step. Its first step hands a waker to `engine` and
/// waits; it ends after its second step, with the number of steps.
fn waits_once(
    worker: &Worker,
    priority: Priority,
    name: &'static str,
    log: &Log,
    engine: Sender<Waker>,
) -> Task<usize> {
    let log = log.clone();
    let mut step = 0;
    worker.spawn_task(priority, move |_| {
        step += 1;
        note(&log, format!("{name}{step}"));
        if step == 1 {
            let (wait, waker) = Wait::new();
            engine.send(waker).unwrap();
            return Ok(Step::Wait(wait));
        }
        Ok(Step::Done(step))
    })
}

/// A task of `count` steps that notes `<name><step>` and, at step `at`, runs `then`.
fn steps(
    worker: &Worker,
    priority: Priority,
    name: &'static str,
    count: usize,
    log: &Log,
    at: usize,
    then: impl FnMut() + Send + 'static,
) -> Task<usize> {
    let log = log.clone();
    let mut then = then;
    let mut step = 0;
    worker.spawn_task(priority, move |_| {
        step += 1;
        note(&log, format!("{name}{step}"));
        if step == at {
            then();
        }
        Ok(if step == count { Step::Done(step) } else { Step::More })
    })
}

#[test]
fn while_a_task_waits_lower_priorities_run_and_once_woken_it_goes_first_again() {
    let worker = Worker::spawn("wait order").unwrap();
    let log = Log::default();
    let (to_engine, engine) = channel::<Waker>();
    let held = hold(&worker);
    let interactive = waits_once(&worker, Priority::Interactive, "i", &log, to_engine);
    // the background task's second step plays the engine and wakes the interactive task
    let background = steps(&worker, Priority::Background, "b", 4, &log, 2, move || engine.recv().unwrap().wake());
    let_go(held);
    assert_eq!(interactive.wait().unwrap(), 2);
    assert_eq!(background.wait().unwrap(), 4);
    assert_eq!(seen(&log), ["i1", "b1", "b2", "i2", "b3", "b4"]);
}

#[test]
fn a_task_woken_from_another_thread_is_back_before_the_next_step_of_a_lower_priority() {
    let worker = Worker::spawn("woken elsewhere").unwrap();
    let log = Log::default();
    let (to_engine, engine) = channel::<Waker>();
    let (go, wait_for_go) = channel::<()>();
    let (woke, has_woken) = channel::<()>();
    // the engine: a thread that wakes the task when told to, and says when it has
    let outside = thread::spawn(move || {
        let waker = engine.recv().unwrap();
        wait_for_go.recv().unwrap();
        waker.wake();
        woke.send(()).unwrap();
    });
    let held = hold(&worker);
    let interactive = waits_once(&worker, Priority::Interactive, "i", &log, to_engine);
    let normal = steps(&worker, Priority::Normal, "n", 3, &log, 2, move || {
        go.send(()).unwrap();
        has_woken.recv().unwrap();
    });
    let_go(held);
    assert_eq!(interactive.wait().unwrap(), 2);
    assert_eq!(normal.wait().unwrap(), 3);
    outside.join().unwrap();
    assert_eq!(seen(&log), ["i1", "n1", "n2", "i2", "n3"]);
}

#[test]
fn a_task_woken_before_its_step_returns_goes_to_the_back_of_its_line() {
    let worker = Worker::spawn("woken early").unwrap();
    let log = Log::default();
    let held = hold(&worker);
    let early = {
        let log = log.clone();
        let mut step = 0;
        worker.spawn_task(Priority::Normal, move |_| {
            step += 1;
            note(&log, format!("a{step}"));
            if step == 1 {
                let (wait, waker) = Wait::new();
                waker.wake();
                assert!(wait.is_woken());
                return Ok(Step::Wait(wait));
            }
            Ok(Step::Done(step))
        })
    };
    let other = steps(&worker, Priority::Normal, "b", 2, &log, 0, || {});
    let_go(held);
    assert_eq!(early.wait().unwrap(), 2);
    assert_eq!(other.wait().unwrap(), 2);
    assert_eq!(seen(&log), ["a1", "b1", "a2", "b2"]);
}

#[test]
fn a_waker_dropped_without_being_called_wakes_the_task() {
    let worker = Worker::spawn("dropped waker").unwrap();
    let log = Log::default();
    let (to_engine, engine) = channel::<Waker>();
    let task = waits_once(&worker, Priority::Normal, "a", &log, to_engine);
    // work that was given up: its waker goes without a call, on another thread, clones first
    let waker = engine.recv().unwrap();
    let clone = waker.clone();
    drop(waker);
    thread::spawn(move || drop(clone)).join().unwrap();
    assert_eq!(task.wait().unwrap(), 2);
    assert_eq!(seen(&log), ["a1", "a2"]);
}

#[test]
fn cancelling_a_waiting_task_ends_it_at_once_and_a_late_wake_changes_nothing() {
    let worker = Worker::spawn("cancel while waiting").unwrap();
    let (to_engine, engine) = channel::<Waker>();
    let dropped = Arc::new(AtomicBool::new(false));
    struct Noted(Arc<AtomicBool>);
    impl Drop for Noted {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let noted = Noted(dropped.clone());
    let task = worker.spawn_task(Priority::Interactive, move |_| {
        let _held = &noted;
        let (wait, waker) = Wait::new();
        to_engine.send(waker).unwrap();
        Ok(Step::<()>::Wait(wait))
    });
    let waker = engine.recv().unwrap();
    // the step may not have returned yet: cancelling then ends the task when it does
    task.cancel();
    let control = task.control();
    let error = task.wait().unwrap_err();
    assert!(error.is_cancelled(), "{error}");
    // the task's closure, and what it held, went with it
    assert!(dropped.load(Ordering::SeqCst));
    // the work outside ends later and wakes nobody; the worker carries on
    waker.wake();
    assert_eq!(control.steps(), 1);
    assert_eq!(worker.run(|| Array::scalar(3.0f32)?.item_f32()).unwrap(), 3.0);
}

#[test]
fn a_waiting_task_that_is_raised_goes_to_the_line_of_its_new_priority_when_woken() {
    let worker = Worker::spawn("raised while waiting").unwrap();
    let log = Log::default();
    let (to_engine, engine) = channel::<Waker>();
    let background = waits_once(&worker, Priority::Background, "b", &log, to_engine);
    // the background task has run its first step and waits
    let waker = engine.recv().unwrap();
    let control = background.control();
    // during the normal task's first step the waiting task is raised, then woken
    let normal = steps(&worker, Priority::Normal, "n", 2, &log, 1, move || {
        control.set_priority(Priority::Interactive);
        waker.wake();
    });
    assert_eq!(background.wait().unwrap(), 2);
    assert_eq!(normal.wait().unwrap(), 2);
    assert_eq!(seen(&log), ["b1", "n1", "b2", "n2"]);
}

#[test]
fn dropping_the_worker_waits_for_a_task_that_waits() {
    let worker = Worker::spawn("drop while waiting").unwrap();
    let log = Log::default();
    let (to_engine, engine) = channel::<Waker>();
    let task = waits_once(&worker, Priority::Normal, "a", &log, to_engine);
    let waker = engine.recv().unwrap();
    let (ended, has_ended) = channel::<()>();
    let dropper = thread::spawn(move || {
        drop(worker);
        ended.send(()).unwrap();
    });
    // the task still has a step to run: the worker does not end without it
    assert!(has_ended.recv_timeout(Duration::from_millis(200)).is_err());
    waker.wake();
    has_ended.recv().unwrap();
    dropper.join().unwrap();
    assert_eq!(task.wait().unwrap(), 2);
    assert_eq!(seen(&log), ["a1", "a2"]);
}

#[test]
fn a_task_waiting_on_a_worker_behind_a_gate_holds_no_token() {
    let gate = Gate::new();
    let first = Worker::spawn_with("gate a", WorkerOptions::new().gate(&gate)).unwrap();
    let second = Worker::spawn_with("gate b", WorkerOptions::new().gate(&gate)).unwrap();
    let log = Log::default();
    let (to_engine, engine) = channel::<Waker>();
    let interactive = waits_once(&first, Priority::Interactive, "i", &log, to_engine);
    let waker = engine.recv().unwrap();
    // the other worker's background task runs while the interactive one waits, and wakes it in its
    // second step; the token comes back to the first worker before the background task's next step
    let background = steps(&second, Priority::Background, "b", 3, &log, 2, move || waker.wake());
    assert_eq!(interactive.wait().unwrap(), 2);
    assert_eq!(background.wait().unwrap(), 3);
    assert_eq!(seen(&log), ["i1", "b1", "b2", "i2", "b3"]);
}

#[test]
fn a_task_woken_during_a_step_is_let_in_at_its_yield_point() {
    let worker = Worker::spawn("woken at a yield point").unwrap();
    let log = Log::default();
    let (to_engine, engine) = channel::<Waker>();
    let held = hold(&worker);
    let interactive = waits_once(&worker, Priority::Interactive, "i", &log, to_engine);
    let background = {
        let log = log.clone();
        worker.spawn_task(Priority::Background, move |cx| {
            note(&log, String::from("b1"));
            engine.recv().unwrap().wake();
            let x = Array::from_f32(&[1.0, 2.0], &[2])?.sum(None, false)?;
            cx.yield_point(&[&x])?;
            note(&log, String::from("b1 after the yield point"));
            Ok(Step::Done(x.item_f32()?))
        })
    };
    let_go(held);
    assert_eq!(interactive.wait().unwrap(), 2);
    assert_eq!(background.wait().unwrap(), 3.0);
    assert_eq!(seen(&log), ["i1", "b1", "i2", "b1 after the yield point"]);
}
