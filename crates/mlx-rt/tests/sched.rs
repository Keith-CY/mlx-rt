//! The order in which a worker runs the steps of its tasks, cancellation, failures inside a step,
//! and the prefill helper. Nothing here depends on timing: a test that needs the worker busy while
//! it queues tasks holds it inside a step until it lets go.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};
use std::time::Duration;

use mlx_rt::{Array, ChunkSize, Chunker, Dtype, Owned, Prefill, Priority, Step, Task, Worker};

/// The steps in the order they ran, by name.
type Log = Arc<Mutex<Vec<String>>>;

fn seen(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

/// Keeps the worker inside a step until the returned sender is used or dropped, so that what is
/// queued meanwhile waits.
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

/// Lets the worker go and waits for the step that held it.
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
        log.lock().unwrap().push(format!("{name}{done}"));
        Ok(if done == count { Step::Done(done) } else { Step::More })
    })
}

#[test]
fn the_most_urgent_task_runs_first() {
    let worker = Worker::spawn("priorities").unwrap();
    let log = Log::default();
    let held = hold(&worker);
    let background = steps(&worker, Priority::Background, "b", 2, &log);
    let normal = steps(&worker, Priority::Normal, "n", 2, &log);
    let interactive = steps(&worker, Priority::Interactive, "i", 2, &log);
    let_go(held);
    assert_eq!(background.wait().unwrap(), 2);
    assert_eq!(normal.wait().unwrap(), 2);
    assert_eq!(interactive.wait().unwrap(), 2);
    assert_eq!(seen(&log), ["i1", "i2", "n1", "n2", "b1", "b2"]);
}

#[test]
fn a_task_that_arrives_during_a_step_runs_before_the_next_step_of_a_lower_one() {
    let worker = Worker::spawn("arrives").unwrap();
    let log = Log::default();
    let (inside, is_inside) = channel::<()>();
    let (go, wait_for_go) = channel::<()>();
    let noted = log.clone();
    let mut step = 0;
    let background = worker.spawn_task(Priority::Background, move |_| {
        step += 1;
        noted.lock().unwrap().push(format!("b{step}"));
        if step == 1 {
            inside.send(()).unwrap();
            wait_for_go.recv().unwrap();
        }
        Ok(if step == 3 { Step::Done(step) } else { Step::More })
    });
    is_inside.recv().unwrap();
    // during the background task's first step: a normal task and an interactive one
    let normal = steps(&worker, Priority::Normal, "n", 1, &log);
    let interactive = steps(&worker, Priority::Interactive, "i", 2, &log);
    go.send(()).unwrap();
    assert_eq!(background.wait().unwrap(), 3);
    normal.wait().unwrap();
    interactive.wait().unwrap();
    assert_eq!(seen(&log), ["b1", "i1", "i2", "n1", "b2", "b3"]);
}

#[test]
fn tasks_of_one_priority_take_turns_in_the_order_they_came() {
    let worker = Worker::spawn("turns").unwrap();
    let log = Log::default();
    let held = hold(&worker);
    let a = steps(&worker, Priority::Normal, "a", 3, &log);
    // a job is a task of one step at the normal priority
    let noted = log.clone();
    let job = worker.submit(move || {
        noted.lock().unwrap().push(String::from("job"));
        Ok(7)
    });
    let b = steps(&worker, Priority::Normal, "b", 2, &log);
    let_go(held);
    assert_eq!(job.wait().unwrap(), 7);
    assert_eq!((a.wait().unwrap(), b.wait().unwrap()), (3, 2));
    assert_eq!(seen(&log), ["a1", "job", "b1", "a2", "b2", "a3"]);
}

#[test]
fn a_task_raised_while_it_waits_goes_to_the_back_of_its_new_line() {
    let worker = Worker::spawn("raised").unwrap();
    let log = Log::default();
    let held = hold(&worker);
    let normal = steps(&worker, Priority::Normal, "n", 1, &log);
    let interactive = steps(&worker, Priority::Interactive, "i", 1, &log);
    let background = steps(&worker, Priority::Background, "b", 1, &log);
    background.set_priority(Priority::Interactive);
    assert_eq!(background.priority(), Priority::Interactive);
    // the same priority again keeps its place
    interactive.set_priority(Priority::Interactive);
    let_go(held);
    for task in [normal, interactive, background] {
        task.wait().unwrap();
    }
    assert_eq!(seen(&log), ["i1", "b1", "n1"]);
}

#[test]
fn a_task_lowered_during_its_step_lets_the_others_go_first() {
    let worker = Worker::spawn("lowered").unwrap();
    let log = Log::default();
    let (inside, is_inside) = channel::<()>();
    let (go, wait_for_go) = channel::<()>();
    let noted = log.clone();
    let mut step = 0;
    let lowered = worker.spawn_task(Priority::Interactive, move |cx| {
        step += 1;
        noted.lock().unwrap().push(format!("x{step}:{:?}", cx.priority()));
        if step == 1 {
            inside.send(()).unwrap();
            wait_for_go.recv().unwrap();
        }
        Ok(if step == 3 { Step::Done(()) } else { Step::More })
    });
    is_inside.recv().unwrap();
    let normal = steps(&worker, Priority::Normal, "n", 2, &log);
    lowered.set_priority(Priority::Background);
    go.send(()).unwrap();
    let control = lowered.control();
    lowered.wait().unwrap();
    normal.wait().unwrap();
    assert_eq!(seen(&log), ["x1:Interactive", "n1", "n2", "x2:Background", "x3:Background"]);
    assert_eq!(control.steps(), 3);
    assert_eq!(control.priority(), Priority::Background);
}

#[test]
fn a_task_cancelled_while_it_waits_runs_no_step() {
    let worker = Worker::spawn("cancel-waiting").unwrap();
    let log = Log::default();
    let held = hold(&worker);
    let cancelled = steps(&worker, Priority::Normal, "c", 5, &log);
    let other = steps(&worker, Priority::Background, "o", 1, &log);
    cancelled.cancel();
    // the result is there at once, without the worker
    let control = cancelled.control();
    let error = cancelled.wait().unwrap_err();
    assert!(error.is_cancelled(), "{error}");
    let_go(held);
    other.wait().unwrap();
    assert_eq!(seen(&log), ["o1"]);
    assert_eq!(control.steps(), 0);
    // cancelling what has ended changes nothing
    control.cancel();
    control.set_priority(Priority::Interactive);
    assert_eq!(control.priority(), Priority::Normal);
}

/// Notes the thread it is dropped on.
struct Noted {
    dropped_on: Arc<Mutex<Option<ThreadId>>>,
    array: Array,
}

impl Drop for Noted {
    fn drop(&mut self) {
        *self.dropped_on.lock().unwrap() = Some(thread::current().id());
    }
}

#[test]
fn a_task_cancelled_during_a_step_runs_no_further_step_and_lets_go_of_its_values() {
    let worker = Worker::spawn("cancel-running").unwrap();
    let worker_thread = worker.run(|| Ok(thread::current().id())).unwrap();
    let (inside, is_inside) = channel::<()>();
    let (go, wait_for_go) = channel::<()>();
    let dropped_on = Arc::new(Mutex::new(None));
    let note = dropped_on.clone();
    // something the closure holds, to see the closure go
    let token = Arc::new(());
    let held = token.clone();
    let seen_cancelled = Arc::new(AtomicUsize::new(0));
    let counted = seen_cancelled.clone();
    let mut kept: Option<Owned<Noted>> = None;
    let mut step = 0;
    let task = worker.spawn_task(Priority::Normal, move |cx| {
        let _ = &held;
        step += 1;
        if kept.is_none() {
            // made at the first step and kept by the task alone
            let array = Array::from_f32(&[1.0, 2.0], &[2])?;
            kept = Some(cx.own(Noted { dropped_on: note.clone(), array }));
        }
        if let Some(kept) = &kept {
            cx.with(kept, |noted| noted.array.eval())?;
        }
        if step == 2 {
            inside.send(()).unwrap();
            wait_for_go.recv().unwrap();
            if cx.cancelled() {
                counted.fetch_add(1, Ordering::SeqCst);
            }
        }
        Ok(if step == 10 { Step::Done(step) } else { Step::More })
    });
    is_inside.recv().unwrap();
    task.cancel();
    let control = task.control();
    go.send(()).unwrap();
    let error = task.wait().unwrap_err();
    assert!(error.is_cancelled(), "{error}");
    assert_eq!(control.steps(), 2);
    assert_eq!(seen_cancelled.load(Ordering::SeqCst), 1, "the running step saw the cancellation");
    // the closure is gone once `wait` has returned
    assert_eq!(Arc::strong_count(&token), 1);
    // and the value it kept goes on the worker, before the next step
    worker.run(|| Ok(())).unwrap();
    assert_eq!(*dropped_on.lock().unwrap(), Some(worker_thread));
}

#[test]
fn an_error_or_a_panic_in_a_step_ends_that_task_only() {
    let worker = Worker::spawn("failures").unwrap();
    let value = worker.own(|| Ok(Vec::<usize>::new())).unwrap();

    let state = value.clone();
    let mut step = 0;
    let failing = worker.spawn_task(Priority::Normal, move |cx| {
        step += 1;
        cx.with(&state, |list| {
            list.push(step);
            Ok(())
        })?;
        match step {
            2 => Err(mlx_rt::Error::new("the second step failed")),
            _ => Ok(Step::<()>::More),
        }
    });
    let error = failing.wait().unwrap_err();
    assert_eq!(error.message(), "the second step failed");
    assert!(!error.is_cancelled());

    let state = value.clone();
    let mut step = 0;
    let panicking = worker.spawn_task(Priority::Background, move |cx| {
        step += 1;
        cx.with(&state, |list| -> mlx_rt::Result<Step<()>> {
            list.push(10 + step);
            if step == 3 {
                panic!("step {step} gave up");
            }
            Ok(Step::More)
        })
    });
    let error = panicking.wait().unwrap_err();
    assert!(error.message().contains("step 3 gave up"), "{error}");
    assert!(error.message().contains("failures"), "the worker's name is missing from: {error}");

    // the value is there as the steps left it, and the worker carries on
    let list = worker.run_with(&value, |list| Ok(list.clone())).unwrap();
    assert_eq!(list, [1, 2, 11, 12, 13]);
    assert_eq!(worker.run(|| Array::scalar(2.0f32)?.item_f32()).unwrap(), 2.0);
}

#[test]
fn two_tasks_take_turns_on_one_value() {
    let worker = Worker::spawn("one model").unwrap();
    // a stand-in for a model: both tasks read it at every step
    let model = worker.own(|| Array::from_f32(&[1.0, 2.0, 3.0], &[3])).unwrap();
    let log = Log::default();
    let held = hold(&worker);
    let tasks: Vec<Task<f32>> = ["p", "q"]
        .into_iter()
        .map(|name| {
            let (model, log) = (model.clone(), log.clone());
            let mut total = 0.0;
            let mut step = 0;
            worker.spawn_task(Priority::Normal, move |cx| {
                step += 1;
                total += cx.with(&model, |weights| weights.sum(None, false)?.item_f32())?;
                log.lock().unwrap().push(format!("{name}{step}"));
                Ok(if step == 3 { Step::Done(total) } else { Step::More })
            })
        })
        .collect();
    // the caller's handle can go: the tasks hold their own
    drop(model);
    let_go(held);
    for task in tasks {
        assert_eq!(task.wait().unwrap(), 18.0);
    }
    assert_eq!(seen(&log), ["p1", "q1", "p2", "q2", "p3", "q3"]);
}

#[test]
fn a_value_of_another_worker_or_named_twice_is_an_error() {
    let one = Worker::spawn("one").unwrap();
    let other = Worker::spawn("other").unwrap();
    let here = one.own(|| Ok(1usize)).unwrap();
    let elsewhere = other.own(|| Ok(2usize)).unwrap();
    let task = one.spawn_task(Priority::Interactive, move |cx| {
        let missing = cx.with(&elsewhere, |value| Ok(*value)).unwrap_err();
        let twice = cx.with2(&here, &here, |a, b| Ok(*a + *b)).unwrap_err();
        Ok(Step::Done((missing.message().to_string(), twice.message().to_string())))
    });
    let (missing, twice) = task.wait().unwrap();
    assert!(missing.contains("not on this worker"), "{missing}");
    assert!(twice.contains("twice"), "{twice}");
}

#[test]
fn waiting_for_a_task_inside_a_step_of_the_same_worker_is_an_error() {
    let worker = Arc::new(Worker::spawn("nested tasks").unwrap());
    let inner = worker.clone();
    let mut queued = None;
    let outer = worker.spawn_task(Priority::Normal, move |_| {
        // queueing from inside a step is fine; an interactive task runs before this one's next step
        if queued.is_none() {
            queued = Some(inner.spawn_task(Priority::Interactive, |_| Ok(Step::Done(5))));
            return Ok(Step::More);
        }
        let task = queued.take().unwrap();
        let control = task.control();
        let error = task.wait().unwrap_err();
        Ok(Step::Done((error.message().to_string(), control.steps())))
    });
    let (error, steps) = outer.wait().unwrap();
    assert!(error.contains("same worker"), "{error}");
    assert_eq!(steps, 1);
}

#[test]
fn dropping_the_worker_lets_the_tasks_end() {
    let worker = Worker::spawn("drops").unwrap();
    let log = Log::default();
    let held = hold(&worker);
    let names = ["a", "b", "c", "d"];
    let tasks: Vec<Task<usize>> =
        names.into_iter().map(|name| steps(&worker, Priority::Background, name, 3, &log)).collect();
    let (release, holding) = held;
    // the drop waits for the worker; it can let go from another thread only
    let letting_go = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        release.send(()).unwrap();
    });
    drop(worker);
    letting_go.join().unwrap();
    holding.wait().unwrap();
    for task in tasks {
        assert_eq!(task.wait().unwrap(), 3);
    }
    assert_eq!(seen(&log).len(), 12);
}

#[test]
fn a_chunk_size_that_cannot_be_is_an_error_and_a_fixed_one_stays() {
    let mut chunker = Chunker::new(ChunkSize::Fixed(25)).unwrap();
    chunker.took(25, Duration::from_secs(10));
    assert_eq!(chunker.size(), 25);
    for size in [ChunkSize::Fixed(0), ChunkSize::Target { step: Duration::from_millis(100), min: 0, max: 64 }] {
        assert!(Chunker::new(size).is_err());
    }
    assert!(Chunker::new(ChunkSize::Target { step: Duration::from_millis(100), min: 128, max: 64 }).is_err());
    assert!(Chunker::new(ChunkSize::Target { step: Duration::ZERO, min: 16, max: 64 }).is_err());
}

#[test]
fn a_time_target_settles_on_the_size_that_takes_that_long() {
    // a made-up machine: 20 ms for any chunk, plus 1 ms per token
    let time = |tokens: usize| Duration::from_millis(20 + tokens as u64);
    let target = ChunkSize::Target { step: Duration::from_millis(300), min: 32, max: 1024 };
    let mut chunker = Chunker::new(target).unwrap();
    let mut sizes = Vec::new();
    for _ in 0..12 {
        let size = chunker.size();
        sizes.push(size);
        chunker.took(size, time(size));
    }
    // from 32 at most doubling, then within one unit of the 280 tokens that take 300 ms
    assert_eq!(sizes[..4], [32, 64, 128, 256]);
    assert!(sizes.iter().all(|size| size % 32 == 0), "{sizes:?}");
    assert!(sizes[4..].iter().all(|&size| (256..=320).contains(&size)), "{sizes:?}");

    // a fast machine reaches the largest size and stays there; a slow one the smallest
    let mut fast = Chunker::new(target).unwrap();
    let mut slow = Chunker::new(target).unwrap();
    for _ in 0..10 {
        fast.took(fast.size(), Duration::from_millis(1));
        slow.took(slow.size(), Duration::from_secs(5));
    }
    assert_eq!((fast.size(), slow.size()), (1024, 32));
    // one slow chunk halves the size at most
    fast.took(1024, Duration::from_secs(60));
    assert_eq!(fast.size(), 512);
}

#[test]
fn a_chunk_cut_short_within_the_target_leaves_the_size() {
    // a made-up machine: 40 ms for any chunk, plus half a millisecond per token
    let time = |tokens: usize| Duration::from_micros(40_000 + 500 * tokens as u64);
    let target = ChunkSize::Target { step: Duration::from_millis(300), min: 128, max: 2048 };
    let mut chunker = Chunker::new(target).unwrap();
    for _ in 0..6 {
        let size = chunker.size();
        chunker.took(size, time(size));
    }
    let settled = chunker.size();
    assert_eq!(settled, 512);
    // the ends of prompts, and chunks that end where something else says: read within the target
    for short in [1, 20, 32, 128, 384] {
        chunker.took(short, time(short));
        assert_eq!(chunker.size(), settled, "after a chunk of {short}");
    }
    // a short chunk that took longer than the target still shortens the next: at its rate
    // 192 tokens take the target, a unit and a half, and at least half of what it read
    chunker.took(384, Duration::from_millis(600));
    assert_eq!(chunker.size(), 256);
    // and a chunk of the size asked for moves it either way, as before
    chunker.took(256, Duration::from_millis(100));
    assert_eq!(chunker.size(), 512);
}

/// A stand-in for a model and its cache: a weight, and the weighted sum of every token read.
/// Small whole numbers, so every order of adding gives the same sum.
fn weighted(weight: &Array, ids: &[i32]) -> mlx_rt::Result<Array> {
    let ids = Array::from_i32(ids, &[ids.len() as i32])?.astype(Dtype::Float32)?;
    ids.mul(weight)?.sum(None, false)
}

/// Spawns a prefill of `tokens` into a new sum and notes the length of every chunk, the last
/// included. Returns the sum.
fn prefill(worker: &Worker, priority: Priority, size: ChunkSize, tokens: Vec<i32>, chunks: &Log) -> Task<f32> {
    let model = worker.own(|| Array::scalar(3.0f32)).unwrap();
    let cache = worker.own(|| Array::scalar(0.0f32)).unwrap();
    let (noted, last) = (chunks.clone(), chunks.clone());
    Prefill::new(tokens).chunks(size).priority(priority).spawn(
        worker,
        &model,
        &cache,
        move |weight, sum, ids| {
            noted.lock().unwrap().push(format!("chunk{}", ids.len()));
            *sum = sum.add(&weighted(weight, ids)?)?;
            Ok(vec![sum.clone()])
        },
        move |weight, sum, ids| {
            last.lock().unwrap().push(format!("last{}", ids.len()));
            sum.add(&weighted(weight, ids)?)?.item_f32()
        },
    )
}

#[test]
fn a_prefill_reads_every_token_once_in_the_chunks_asked_for() {
    let worker = Worker::spawn("prefill").unwrap();
    let tokens: Vec<i32> = (1..=100).collect();
    let all = 3.0 * 5050.0;
    for (size, expected) in [
        (ChunkSize::Fixed(32), vec!["chunk32", "chunk32", "chunk32", "last4"]),
        (ChunkSize::Fixed(25), vec!["chunk25", "chunk25", "chunk25", "last25"]),
        (ChunkSize::Fixed(100), vec!["last100"]),
        (ChunkSize::Fixed(1000), vec!["last100"]),
    ] {
        let chunks = Log::default();
        let sum = prefill(&worker, Priority::Normal, size, tokens.clone(), &chunks).wait().unwrap();
        assert_eq!(sum, all);
        assert_eq!(seen(&chunks), expected);
    }

    // a time target: the sizes come from the clock, the sum does not
    let chunks = Log::default();
    let target = ChunkSize::Target { step: Duration::from_millis(50), min: 8, max: 32 };
    let sum = prefill(&worker, Priority::Background, target, tokens.clone(), &chunks).wait().unwrap();
    assert_eq!(sum, all);
    let sizes: Vec<usize> =
        seen(&chunks).iter().map(|chunk| chunk.trim_start_matches(char::is_alphabetic).parse().unwrap()).collect();
    assert_eq!(sizes.iter().sum::<usize>(), 100, "{sizes:?}");
    assert_eq!(seen(&chunks)[0], "chunk8");

    // no tokens, and a chunk size that cannot be
    let none = prefill(&worker, Priority::Normal, ChunkSize::Fixed(8), Vec::new(), &Log::default()).wait();
    assert!(none.unwrap_err().message().contains("no tokens"));
    let invalid = prefill(&worker, Priority::Normal, ChunkSize::Fixed(0), tokens, &Log::default()).wait();
    assert!(invalid.is_err());
}

#[test]
fn an_interactive_task_gets_in_between_two_chunks_and_a_cancelled_prefill_stops() {
    let worker = Worker::spawn("prefill and a request").unwrap();
    let log = Log::default();
    let (inside, is_inside) = channel::<usize>();
    let (go, wait_for_go) = channel::<()>();
    let model = worker.own(|| Array::scalar(1.0f32)).unwrap();
    let cache = worker.own(|| Array::scalar(0.0f32)).unwrap();
    let noted = log.clone();
    let mut chunk = 0usize;
    let background = Prefill::new((0..64).collect::<Vec<i32>>())
        .chunks(ChunkSize::Fixed(8))
        .priority(Priority::Background)
        .clear_cache(false)
        .spawn(
            &worker,
            &model,
            &cache,
            move |weight, sum, ids| {
                chunk += 1;
                noted.lock().unwrap().push(format!("chunk{chunk}"));
                // the second and the third chunk wait for the test
                if chunk == 2 || chunk == 3 {
                    inside.send(chunk).unwrap();
                    wait_for_go.recv().unwrap();
                }
                *sum = sum.add(&weighted(weight, ids)?)?;
                Ok(vec![sum.clone()])
            },
            |_, sum, _| sum.item_f32(),
        );
    let control = background.control();
    assert_eq!(is_inside.recv().unwrap(), 2);
    let request = steps(&worker, Priority::Interactive, "request", 1, &log);
    go.send(()).unwrap();
    request.wait().unwrap();
    // the request ran between the second chunk and the third; the prefill is called off in the third
    assert_eq!(is_inside.recv().unwrap(), 3);
    background.cancel();
    go.send(()).unwrap();
    let error = background.wait().unwrap_err();
    assert!(error.is_cancelled(), "{error}");
    assert_eq!(seen(&log), ["chunk1", "chunk2", "request1", "chunk3"]);
    assert_eq!(control.steps(), 3);
}

/// Reads `prompts` prompts of `length` tokens after a first piece of 384 read in other steps,
/// in the chunks `chunker` asks for, each timed by `per_token` (of its size and the middle of
/// its positions, in ms), the last chunk of each prompt cut short; of each chunk, the size asked
/// for and the tokens read.
fn read_alone(
    chunker: &mut Chunker,
    per_token: impl Fn(usize, f64) -> f64,
    prompts: usize,
    length: usize,
) -> Vec<(usize, usize)> {
    let mut sizes = Vec::new();
    for _ in 0..prompts {
        let mut at = 384;
        while at < length {
            let size = chunker.size();
            let tokens = size.min(length - at);
            let ms = per_token(size, at as f64 + tokens as f64 / 2.0) * tokens as f64;
            chunker.took_at(at, tokens, Duration::from_secs_f64(ms / 1e3));
            sizes.push((size, tokens));
            at += tokens;
        }
    }
    sizes
}

#[test]
fn fastest_sizes_that_cannot_be_are_errors_and_one_size_stays() {
    for size in [ChunkSize::Fastest { min: 0, max: 64 }, ChunkSize::Fastest { min: 128, max: 64 }] {
        assert!(Chunker::new(size).is_err());
    }
    let mut chunker = Chunker::new(ChunkSize::Fastest { min: 512, max: 512 }).unwrap();
    let sizes = read_alone(&mut chunker, |_, _| 1.0, 4, 4096);
    assert!(sizes.iter().all(|&(asked, _)| asked == 512), "{sizes:?}");
}

#[test]
fn the_sizes_are_tried_up_and_down_and_the_fastest_is_read() {
    // a made-up machine: 1 ms a token in chunks of 512, 0.9 in 1024, 0.95 in 2048, and the
    // attention's 0.02 ms more for every thousand tokens before
    let machine = |size: usize, at: f64| {
        let base = match size {
            512 => 1.0,
            1024 => 0.9,
            _ => 0.95,
        };
        base + 0.02 * at / 1000.0
    };
    let mut chunker = Chunker::new(ChunkSize::Fastest { min: 512, max: 2048 }).unwrap();
    let sizes = read_alone(&mut chunker, machine, 40, 4096 + 384);
    // the chunks of the size asked for: those cut short by the ends of the prompts say nothing
    let full: Vec<usize> = sizes.iter().filter(|(asked, tokens)| asked == tokens).map(|&(asked, _)| asked).collect();
    assert_eq!(full[..6], [512, 1024, 2048, 2048, 1024, 512], "{sizes:?}");
    // then 1024, but for one chunk of another size after every 32: the one tried longest ago
    let others: Vec<(usize, usize)> = full.iter().copied().enumerate().skip(6).filter(|&(_, s)| s != 1024).collect();
    assert!(full.len() > 128, "{}", full.len());
    assert_eq!(others[..4], [(32, 2048), (64, 512), (96, 2048), (128, 512)], "{full:?}");
    assert!(others.iter().all(|&(i, _)| i % 32 == 0), "{others:?}");
}

#[test]
fn a_size_tried_further_into_its_prompts_is_compared_at_the_same_position() {
    // 0.9 ms a token in chunks of 2048 and 1 in the others, and attention that costs 0.2 ms
    // more for every thousand tokens before: the chunks of 2048 read far into a long prompt
    let machine = |size: usize, at: f64| if size == 2048 { 0.9 } else { 1.0 } + 0.2 * at / 1000.0;
    let mut chunker = Chunker::new(ChunkSize::Fastest { min: 512, max: 2048 }).unwrap();
    for (at, size) in [(0, 512), (8000, 1024), (16000, 2048), (24000, 2048), (12000, 1024), (4000, 512)] {
        assert_eq!(chunker.size(), size);
        let ms = machine(size, at as f64 + size as f64 / 2.0) * size as f64;
        chunker.took_at(at, size, Duration::from_secs_f64(ms / 1e3));
    }
    // per token the chunks of 2048 took the longest, and are the fastest at the same position
    assert_eq!(chunker.size(), 2048);
}

#[test]
fn one_slow_chunk_leaves_the_size_and_a_size_slower_for_good_is_left() {
    let mut chunker = Chunker::new(ChunkSize::Fastest { min: 512, max: 2048 }).unwrap();
    let machine = |size: usize, _: f64| if size == 1024 { 0.9 } else { 1.0 };
    read_alone(&mut chunker, machine, 3, 4096 + 384);
    assert_eq!(chunker.size(), 1024);
    // a chunk read during a passing load
    chunker.took_at(384, 1024, Duration::from_secs(3));
    assert_eq!(chunker.size(), 1024);
    // the chunks of 1024 slower from now on, for as many as a size counts with
    for _ in 0..8 {
        if chunker.size() == 1024 {
            chunker.took_at(384, 1024, Duration::from_secs_f64(1.2 * 1024.0 / 1e3));
        } else {
            let size = chunker.size();
            chunker.took_at(384, size, Duration::from_secs_f64(size as f64 / 1e3));
        }
    }
    assert_ne!(chunker.size(), 1024);
}
