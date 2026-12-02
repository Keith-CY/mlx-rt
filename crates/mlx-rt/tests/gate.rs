//! Workers behind one gate: the order of steps across them, turns within a priority, yield points
//! that hand the gate over, failures and drops while holding it, waits that could never end, and a
//! stress test. A test that needs a worker busy while tasks are queued holds it inside a step until
//! it lets go; nothing depends on timing.
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use mlx_rt::{Array, Gate, Priority, Step, Task, Worker, WorkerOptions};

/// The steps in the order they ran, by name.
type Log = Arc<Mutex<Vec<String>>>;

fn note(log: &Log, text: impl Into<String>) {
    log.lock().unwrap().push(text.into());
}

fn seen(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

fn gated(name: &str, gate: &Gate) -> Worker {
    Worker::spawn_with(name, WorkerOptions::new().gate(gate)).unwrap()
}

/// Keeps `worker` inside a step, and so the gate's token with it, until the returned sender is
/// used or dropped.
fn hold(worker: &Worker, log: &Log) -> (Sender<()>, Task<()>) {
    let (release, released) = channel::<()>();
    let (started, has_started) = channel::<()>();
    let noted = log.clone();
    let task = worker.spawn_task(Priority::Interactive, move |_| {
        note(&noted, "hold");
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

/// A task of `count` steps that notes `<name><step>` at each and ends with the number of steps.
fn steps(worker: &Worker, priority: Priority, name: &'static str, count: usize, log: &Log) -> Task<usize> {
    let log = log.clone();
    let mut done = 0;
    worker.spawn_task(priority, move |_| {
        done += 1;
        note(&log, format!("{name}{done}"));
        Ok(if done == count { Step::Done(done) } else { Step::More })
    })
}

#[test]
fn the_most_urgent_task_behind_a_gate_goes_first_whichever_worker_has_it() {
    let gate = Gate::new();
    let (a, b) = (gated("a", &gate), gated("b", &gate));
    let log = Log::default();
    let held = hold(&a, &log);
    let background = steps(&a, Priority::Background, "a", 2, &log);
    let normal = steps(&b, Priority::Normal, "b", 2, &log);
    let interactive = steps(&b, Priority::Interactive, "i", 1, &log);
    let_go(held);
    for task in [background, normal, interactive] {
        task.wait().unwrap();
    }
    assert_eq!(seen(&log), ["hold", "i1", "b1", "b2", "a1", "a2"]);
}

#[test]
fn workers_with_tasks_of_one_priority_take_turns_a_step_each() {
    let gate = Gate::new();
    let (a, b) = (gated("turns a", &gate), gated("turns b", &gate));
    let log = Log::default();
    let held = hold(&a, &log);
    let first = steps(&a, Priority::Normal, "a", 3, &log);
    // asks for the token while `a` holds it: it goes first among the normal ones
    let second = steps(&b, Priority::Normal, "b", 3, &log);
    let_go(held);
    assert_eq!((first.wait().unwrap(), second.wait().unwrap()), (3, 3));
    assert_eq!(seen(&log), ["hold", "b1", "a1", "b2", "a2", "b3", "a3"]);
}

#[test]
fn a_yield_point_hands_the_gate_to_a_more_urgent_task_of_another_worker() {
    let gate = Gate::new();
    let (a, b) = (gated("yields a", &gate), gated("yields b", &gate));
    let log = Log::default();
    let (there, reached) = channel::<()>();
    let (go, wait_for_go) = channel::<()>();
    let noted = log.clone();
    let yielding = a.spawn_task(Priority::Background, move |cx| {
        note(&noted, "a:start");
        there.send(()).unwrap();
        wait_for_go.recv().unwrap();
        cx.yield_point(&[])?;
        note(&noted, "a:end");
        Ok(Step::Done(cx.yielded()))
    });
    reached.recv().unwrap();
    let interactive = steps(&b, Priority::Interactive, "i", 2, &log);
    // of the same priority as the step that yields: it waits for that step to end
    let same = steps(&b, Priority::Background, "same", 1, &log);
    go.send(()).unwrap();
    assert!(yielding.wait().unwrap() > Duration::ZERO);
    interactive.wait().unwrap();
    same.wait().unwrap();
    assert_eq!(seen(&log), ["a:start", "i1", "i2", "a:end", "same1"]);
}

#[test]
fn at_a_yield_point_the_most_urgent_task_goes_first_whichever_worker_has_it() {
    let gate = Gate::new();
    let (a, b) = (gated("urgent a", &gate), gated("urgent b", &gate));
    let log = Log::default();
    let (there, reached) = channel::<()>();
    let (go, wait_for_go) = channel::<()>();
    let noted = log.clone();
    let yielding = a.spawn_task(Priority::Background, move |cx| {
        note(&noted, "a:start");
        there.send(()).unwrap();
        wait_for_go.recv().unwrap();
        cx.yield_point(&[])?;
        note(&noted, "a:end");
        Ok(Step::Done(()))
    });
    reached.recv().unwrap();
    // a normal task on the worker that yields, an interactive one on the other: the interactive first
    let normal = steps(&a, Priority::Normal, "n", 1, &log);
    let interactive = steps(&b, Priority::Interactive, "i", 1, &log);
    go.send(()).unwrap();
    yielding.wait().unwrap();
    normal.wait().unwrap();
    interactive.wait().unwrap();
    assert_eq!(seen(&log), ["a:start", "i1", "n1", "a:end"]);
}

#[test]
fn a_step_paused_at_a_yield_point_gets_the_gate_back_at_its_raised_priority() {
    let gate = Gate::new();
    let (a, b, c) = (gated("raised a", &gate), gated("raised b", &gate), gated("raised c", &gate));
    let log = Log::default();
    let (there, reached) = channel::<()>();
    let (go, wait_for_go) = channel::<()>();
    let noted = log.clone();
    let yielding = a.spawn_task(Priority::Background, move |cx| {
        note(&noted, "a:start");
        there.send(()).unwrap();
        wait_for_go.recv().unwrap();
        cx.yield_point(&[])?;
        note(&noted, "a:end");
        Ok(Step::Done(()))
    });
    reached.recv().unwrap();
    // an interactive task on `b` that holds the token until the test lets it go
    let (b_there, b_reached) = channel::<()>();
    let (b_go, b_wait_for_go) = channel::<()>();
    let noted = log.clone();
    let interactive = b.spawn_task(Priority::Interactive, move |_| {
        note(&noted, "b:start");
        b_there.send(()).unwrap();
        b_wait_for_go.recv().unwrap();
        note(&noted, "b:end");
        Ok(Step::Done(()))
    });
    go.send(()).unwrap();
    // `a` has handed the token over at its yield point, and `b` runs
    b_reached.recv().unwrap();
    let normal = steps(&c, Priority::Normal, "c", 1, &log);
    // raised above the normal task of `c` while its step waits for the token
    yielding.set_priority(Priority::Interactive);
    b_go.send(()).unwrap();
    yielding.wait().unwrap();
    interactive.wait().unwrap();
    normal.wait().unwrap();
    assert_eq!(seen(&log), ["a:start", "b:start", "b:end", "a:end", "c1"]);
}

#[test]
fn dropping_a_worker_from_a_step_behind_the_same_gate_does_not_wait_for_it() {
    let gate = Gate::new();
    let (a, c) = (gated("drops c", &gate), gated("dropped by a step", &gate));
    let log = Log::default();
    let held = hold(&a, &log);
    // waits for the token, which the step below holds when it drops `c`
    let queued = steps(&c, Priority::Normal, "c", 1, &log);
    let mut worker = Some(c);
    let noted = log.clone();
    let dropper = a.spawn_task(Priority::Interactive, move |_| {
        drop(worker.take());
        note(&noted, "dropped");
        Ok(Step::Done(()))
    });
    let_go(held);
    dropper.wait().unwrap();
    assert_eq!(queued.wait().unwrap(), 1);
    assert_eq!(seen(&log), ["hold", "dropped", "c1"]);
}

#[test]
fn ungated_workers_and_other_gates_do_not_wait_for_a_gate() {
    let gate = Gate::new();
    let a = gated("held", &gate);
    let free = Worker::spawn("free").unwrap();
    let elsewhere = gated("other gate", &Gate::new());
    let log = Log::default();
    let held = hold(&a, &log);
    // the token of `gate` is held, and these run all the same
    assert_eq!(free.run(|| Array::scalar(3.0f32)?.item_f32()).unwrap(), 3.0);
    assert_eq!(elsewhere.run(|| Array::scalar(4.0f32)?.item_f32()).unwrap(), 4.0);
    let_go(held);
}

#[test]
fn a_step_cannot_wait_for_a_task_of_another_worker_behind_the_same_gate() {
    let gate = Gate::new();
    let a = gated("waits", &gate);
    let b = Arc::new(gated("waited for", &gate));
    let free = Arc::new(Worker::spawn("ungated").unwrap());
    let (other, ungated) = (b.clone(), free.clone());
    let task = a.spawn_task(Priority::Normal, move |_| {
        let refused = other.run(|| Ok(1)).unwrap_err();
        let fine = ungated.run(|| Ok(2))?;
        Ok(Step::Done((refused.message().to_string(), fine)))
    });
    let (refused, fine) = task.wait().unwrap();
    assert!(refused.contains("same gate"), "{refused}");
    assert_eq!(fine, 2);
    // the job that was refused a wait still runs
    assert_eq!(b.run(|| Ok(5)).unwrap(), 5);
}

#[test]
fn a_panic_in_a_step_does_not_keep_the_gate() {
    let gate = Gate::new();
    let (a, b) = (gated("panics", &gate), gated("goes on", &gate));
    let panicking = a.spawn_task(Priority::Interactive, |_| -> mlx_rt::Result<Step<()>> { panic!("gave up") });
    assert!(panicking.wait().unwrap_err().message().contains("gave up"));
    assert_eq!(b.run(|| Ok(7)).unwrap(), 7);
    assert_eq!(a.run(|| Ok(8)).unwrap(), 8);
}

#[test]
fn dropping_a_worker_while_it_holds_or_waits_for_the_gate_lets_the_others_go_on() {
    let gate = Gate::new();
    let log = Log::default();
    let (a, b) = (gated("dropped holding", &gate), gated("waits for it", &gate));
    let held = hold(&a, &log);
    let after = steps(&a, Priority::Normal, "a", 2, &log);
    let waiting = steps(&b, Priority::Normal, "b", 2, &log);
    let (release, holding) = held;
    // the drop waits for the worker's tasks; the step that holds lets go from another thread
    let letting_go = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        release.send(()).unwrap();
    });
    drop(a);
    letting_go.join().unwrap();
    holding.wait().unwrap();
    assert_eq!((after.wait().unwrap(), waiting.wait().unwrap()), (2, 2));

    // and a worker dropped while it waits for the token
    let c = gated("dropped waiting", &gate);
    let held = hold(&b, &log);
    let queued = steps(&c, Priority::Background, "c", 1, &log);
    let dropping = thread::spawn(move || drop(c));
    thread::sleep(Duration::from_millis(20));
    let_go(held);
    dropping.join().unwrap();
    assert_eq!(queued.wait().unwrap(), 1);
    assert_eq!(b.run(|| Ok(9)).unwrap(), 9);
}

/// A small generator of repeatable numbers (xorshift).
struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

#[test]
fn many_workers_behind_one_gate_never_run_two_steps_at_once_and_all_end() {
    const WORKERS: usize = 4;
    const TASKS: usize = 40;
    let gate = Gate::new();
    let workers: Vec<Arc<Worker>> = (0..WORKERS).map(|i| Arc::new(gated(&format!("stress {i}"), &gate))).collect();
    // how many workers run code of a step right now, and how often that was more than one
    let running = Arc::new(AtomicUsize::new(0));
    let overlaps = Arc::new(AtomicUsize::new(0));
    let stop_dropping = Arc::new(AtomicBool::new(false));
    let mut random = Random(0x2545_f491_4f6c_dd1d);
    let mut tasks = Vec::new();
    for index in 0..WORKERS * TASKS {
        let worker = &workers[random.below(WORKERS as u64) as usize];
        let priority = [Priority::Interactive, Priority::Normal, Priority::Background][random.below(3) as usize];
        let (count, yields) = (1 + random.below(4) as usize, random.below(2) == 0);
        let (running, overlaps) = (running.clone(), overlaps.clone());
        let mut done = 0;
        let task = worker.spawn_task(priority, move |cx| {
            let enter = || {
                if running.fetch_add(1, Ordering::SeqCst) != 0 {
                    overlaps.fetch_add(1, Ordering::SeqCst);
                }
            };
            enter();
            let sum = Array::from_f32(&[1.0, 2.0, 3.0], &[3])?.sum(None, false)?;
            if yields {
                // nothing of this step runs while it waits at the yield point
                running.fetch_sub(1, Ordering::SeqCst);
                let outcome = cx.yield_point(&[&sum]);
                enter();
                if let Err(error) = outcome {
                    running.fetch_sub(1, Ordering::SeqCst);
                    return Err(error);
                }
            }
            let value = sum.item_f32();
            running.fetch_sub(1, Ordering::SeqCst);
            done += 1;
            assert_eq!(value?, 6.0);
            Ok(if done == count { Step::Done(index) } else { Step::More })
        });
        // a few are cancelled, whenever that falls
        if random.below(10) == 0 {
            task.cancel();
        }
        tasks.push(task);
    }
    // another thread queues more meanwhile and drops its handles to them without waiting
    let more = {
        let workers = workers.clone();
        let stop = stop_dropping.clone();
        thread::spawn(move || {
            let mut queued = 0;
            while !stop.load(Ordering::SeqCst) && queued < 200 {
                let worker = &workers[queued % WORKERS];
                drop(worker.spawn_task(Priority::Normal, |_| Array::scalar(1.0f32)?.item_f32().map(Step::Done)));
                queued += 1;
            }
            queued
        })
    };
    let mut ended = 0;
    for task in tasks {
        match task.wait() {
            Ok(_) => ended += 1,
            Err(error) => assert!(error.is_cancelled(), "{error}"),
        }
    }
    stop_dropping.store(true, Ordering::SeqCst);
    assert!(more.join().unwrap() > 0);
    // the workers end with their tasks, whatever holds the token then
    drop(workers);
    assert_eq!(overlaps.load(Ordering::SeqCst), 0, "two workers ran steps at the same time");
    assert!(ended > WORKERS * TASKS / 2, "only {ended} tasks ended");
}

/// A task raised while its worker waits for the token asks for it at its new priority.
#[test]
fn a_task_raised_while_its_worker_waits_for_the_gate_goes_first() {
    let gate = Gate::new();
    let (a, b, c) = (gated("raise a", &gate), gated("raise b", &gate), gated("raise c", &gate));
    let log = Log::default();
    let held = hold(&a, &log);
    let normal = steps(&b, Priority::Normal, "b", 1, &log);
    let background = steps(&c, Priority::Background, "c", 1, &log);
    background.set_priority(Priority::Interactive);
    let_go(held);
    normal.wait().unwrap();
    background.wait().unwrap();
    assert_eq!(seen(&log), ["hold", "c1", "b1"]);
}

/// Values dropped on a worker that waits for the token go at once, not when it next has it.
#[test]
fn a_worker_waiting_for_the_gate_drops_values_meanwhile() {
    struct Noted(Sender<()>);
    impl Drop for Noted {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }
    let gate = Gate::new();
    let (a, b) = (gated("drops, holds", &gate), gated("drops, waits", &gate));
    let (dropped, was_dropped): (Sender<()>, Receiver<()>) = channel();
    let value = b.own(move || Ok(Noted(dropped))).unwrap();
    let log = Log::default();
    let held = hold(&a, &log);
    let queued = steps(&b, Priority::Normal, "b", 1, &log);
    drop(value);
    was_dropped.recv_timeout(Duration::from_secs(60)).expect("the value was not dropped while its worker waited");
    let_go(held);
    queued.wait().unwrap();
}
