//! Yield points: which tasks a step lets in at one, what the steps let in may borrow, and
//! cancellation and failures there. Nothing depends on timing: a step that yields first waits for
//! the test, which queues tasks meanwhile, so they are waiting when the step reaches its yield
//! point.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use mlx_rt::{Array, ChunkSize, Dtype, Error, Prefill, Priority, Step, Task, Worker};

/// The steps in the order they ran, by name.
type Log = Arc<Mutex<Vec<String>>>;

fn note(log: &Log, text: impl Into<String>) {
    log.lock().unwrap().push(text.into());
}

fn seen(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

/// The step's end of a pause: it tells the test that it is there, and waits for it.
struct Pause {
    there: Sender<()>,
    go: Receiver<()>,
}

impl Pause {
    fn wait(&self) {
        self.there.send(()).unwrap();
        self.go.recv().unwrap();
    }
}

/// The test's end of a pause.
struct Hold {
    there: Receiver<()>,
    go: Sender<()>,
}

impl Hold {
    fn reached(&self) {
        self.there.recv().unwrap();
    }

    fn go(&self) {
        self.go.send(()).unwrap();
    }
}

fn pause() -> (Pause, Hold) {
    let (there, reached) = channel();
    let (go, wait_for_go) = channel();
    (Pause { there, go: wait_for_go }, Hold { there: reached, go })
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
fn a_yield_point_lets_in_every_more_urgent_task_and_nothing_else() {
    let worker = Worker::spawn("who is let in").unwrap();
    let log = Log::default();
    let (pause, hold) = pause();
    let noted = log.clone();
    let yielding = worker.spawn_task(Priority::Background, move |cx| {
        note(&noted, "b:start");
        pause.wait();
        cx.yield_point(&[])?;
        let first = cx.yielded();
        note(&noted, "b:after the first");
        // nobody is waiting any more
        cx.yield_point(&[])?;
        note(&noted, "b:after the second");
        Ok(Step::Done((first, cx.yielded())))
    });
    hold.reached();
    let same = steps(&worker, Priority::Background, "same", 1, &log);
    let normal = steps(&worker, Priority::Normal, "n", 2, &log);
    let interactive = steps(&worker, Priority::Interactive, "i", 1, &log);
    hold.go();
    let (first, second) = yielding.wait().unwrap();
    for task in [same, normal, interactive] {
        task.wait().unwrap();
    }
    assert_eq!(seen(&log), ["b:start", "i1", "n1", "n2", "b:after the first", "b:after the second", "same1"]);
    assert!(first > Duration::ZERO);
    assert_eq!(second, first);
}

#[test]
fn steps_let_in_nest_by_priority_and_no_deeper() {
    let worker = Worker::spawn("nested yield points").unwrap();
    let log = Log::default();
    let (outer_pause, outer) = pause();
    let (inner_pause, inner) = pause();
    let noted = log.clone();
    let background = worker.spawn_task(Priority::Background, move |cx| {
        note(&noted, "b:start");
        outer_pause.wait();
        cx.yield_point(&[])?;
        note(&noted, "b:end");
        Ok(Step::Done(()))
    });
    outer.reached();
    let noted = log.clone();
    let normal = worker.spawn_task(Priority::Normal, move |cx| {
        note(&noted, "n:start");
        inner_pause.wait();
        cx.yield_point(&[])?;
        note(&noted, "n:end");
        Ok(Step::Done(()))
    });
    outer.go();
    // the normal task's step runs inside the background task's yield point now
    inner.reached();
    let noted = log.clone();
    let interactive = worker.spawn_task(Priority::Interactive, move |cx| {
        note(&noted, "i:start");
        // nothing can be more urgent: this lets in nothing, not even the other interactive task
        cx.yield_point(&[])?;
        note(&noted, "i:end");
        Ok(Step::Done(()))
    });
    let other = steps(&worker, Priority::Interactive, "j", 1, &log);
    inner.go();
    for task in [background, normal, interactive] {
        task.wait().unwrap();
    }
    other.wait().unwrap();
    assert_eq!(seen(&log), ["b:start", "n:start", "i:start", "i:end", "j1", "n:end", "b:end"]);
}

#[test]
fn a_yield_point_with_nobody_more_urgent_waiting_lets_nothing_in() {
    let worker = Worker::spawn("nobody waiting").unwrap();
    let log = Log::default();
    let (pause, hold) = pause();
    let noted = log.clone();
    let normal = worker.spawn_task(Priority::Normal, move |cx| {
        pause.wait();
        let mut sum = Array::scalar(0.0f32)?;
        for layer in 0..100 {
            sum = sum.add(&Array::scalar(layer as f32)?)?;
            cx.yield_point(&[&sum])?;
        }
        note(&noted, "n");
        Ok(Step::Done((sum.item_f32()?, cx.yielded())))
    });
    hold.reached();
    let same = steps(&worker, Priority::Normal, "same", 1, &log);
    let lower = steps(&worker, Priority::Background, "lower", 1, &log);
    hold.go();
    assert_eq!(normal.wait().unwrap(), (4950.0, Duration::ZERO));
    same.wait().unwrap();
    lower.wait().unwrap();
    assert_eq!(seen(&log), ["n", "same1", "lower1"]);
}

#[test]
fn a_step_let_in_reads_what_the_yielding_step_reads_and_waits_for_the_rest() {
    let worker = Worker::spawn("lent values").unwrap();
    let model = worker.own(|| Ok(vec![1.0f32, 2.0, 3.0])).unwrap();
    let cache = worker.own(|| Ok(Vec::<f32>::new())).unwrap();
    let log = Log::default();
    let (pause, hold) = pause();
    let (noted, m, c) = (log.clone(), model.clone(), cache.clone());
    let yielding = worker.spawn_task(Priority::Background, move |cx| {
        let model = cx.borrow(&m)?;
        let mut cache = cx.borrow_mut(&c)?;
        // borrowing again what this step holds is an error of its own, which does not wait
        let twice = cx.borrow(&c).unwrap_err();
        note(&noted, "outer:start");
        pause.wait();
        cx.yield_point(&[])?;
        cache.push(model.iter().sum());
        note(&noted, "outer:end");
        Ok(Step::Done((twice.is_lent(), twice.message().to_string())))
    });
    hold.reached();

    // reads the model, which the step that yielded reads too: runs at the yield point
    let (noted, m) = (log.clone(), model.clone());
    let reader = worker.spawn_task(Priority::Interactive, move |cx| {
        let model = cx.borrow(&m)?;
        note(&noted, format!("reader:{}", model.iter().sum::<f32>()));
        Ok(Step::Done(()))
    });
    // looks at the error itself and does something else
    let (noted, c) = (log.clone(), cache.clone());
    let swallows = worker.spawn_task(Priority::Interactive, move |cx| {
        let text = match cx.borrow_mut(&c) {
            Ok(_) => String::from("swallows:had it"),
            Err(error) => format!("swallows:{}", error.is_lent()),
        };
        note(&noted, text);
        Ok(Step::Done(()))
    });
    // uses the cache, which the step that yielded changes: called at the yield point, and again
    // after the step
    let (noted, c) = (log.clone(), cache.clone());
    let user_calls = Arc::new(AtomicUsize::new(0));
    let calls = user_calls.clone();
    let user = worker.spawn_task(Priority::Interactive, move |cx| {
        calls.fetch_add(1, Ordering::SeqCst);
        cx.with(&c, |cache| {
            note(&noted, format!("cache:{cache:?}"));
            Ok(())
        })?;
        Ok(Step::Done(()))
    });
    // changes the model; of the same priority as the task set aside, and behind it, so it is not
    // let in before it: after the step
    let (noted, m) = (log.clone(), model.clone());
    let writer = worker.spawn_task(Priority::Interactive, move |cx| {
        let mut model = cx.borrow_mut(&m)?;
        model.push(4.0);
        note(&noted, "writer");
        Ok(Step::Done(()))
    });
    let user_control = user.control();
    hold.go();

    let (lent, message) = yielding.wait().unwrap();
    assert!(!lent && message.contains("by this step already"), "{message}");
    for task in [reader, swallows, user, writer] {
        task.wait().unwrap();
    }
    assert_eq!(
        seen(&log),
        ["outer:start", "reader:6", "swallows:true", "outer:end", "cache:[6.0]", "writer"],
        "the reader and the one that looked at the error at the yield point, the other two after the step"
    );
    assert_eq!((user_calls.load(Ordering::SeqCst), user_control.steps()), (2, 1));
    assert_eq!(worker.run_with(&model, |model| Ok(model.clone())).unwrap(), [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn nothing_less_urgent_than_a_task_set_aside_is_let_in_before_it() {
    let worker = Worker::spawn("set aside first").unwrap();
    let cache = worker.own(|| Ok(0u32)).unwrap();
    let log = Log::default();
    let (pause, hold) = pause();
    let (noted, c) = (log.clone(), cache.clone());
    let yielding = worker.spawn_task(Priority::Background, move |cx| {
        let mut cache = cx.borrow_mut(&c)?;
        pause.wait();
        cx.yield_point(&[])?;
        *cache += 1;
        note(&noted, "outer:end");
        Ok(Step::Done(()))
    });
    hold.reached();
    let (noted, c) = (log.clone(), cache.clone());
    let waiting = worker.spawn_task(Priority::Interactive, move |cx| {
        let cache = cx.borrow(&c)?;
        note(&noted, format!("interactive:{}", *cache));
        Ok(Step::Done(()))
    });
    // more urgent than the step that yields, less than the task set aside: it waits for that one
    let normal = steps(&worker, Priority::Normal, "n", 1, &log);
    hold.go();
    yielding.wait().unwrap();
    waiting.wait().unwrap();
    normal.wait().unwrap();
    assert_eq!(seen(&log), ["outer:end", "interactive:1", "n1"]);
}

#[test]
fn the_error_of_a_lent_value_says_what_happened() {
    let worker = Worker::spawn("lent, the message").unwrap();
    let value = worker.own(|| Ok(1u32)).unwrap();
    let (pause, hold) = pause();
    let v = value.clone();
    let yielding = worker.spawn_task(Priority::Background, move |cx| {
        let _value = cx.borrow_mut(&v)?;
        pause.wait();
        cx.yield_point(&[])?;
        Ok(Step::Done(()))
    });
    hold.reached();
    let v = value.clone();
    let asking = worker.spawn_task(Priority::Interactive, move |cx| {
        let error: Error = cx.borrow(&v).map(|_| ()).unwrap_err();
        Ok(Step::Done((error.is_lent(), error.is_cancelled(), error.message().to_string())))
    });
    hold.go();
    yielding.wait().unwrap();
    let (lent, cancelled, message) = asking.wait().unwrap();
    assert!(lent && !cancelled);
    assert!(message.contains("u32") && message.contains("yield point"), "{message}");
}

#[test]
fn a_task_cancelled_during_its_step_stops_at_the_next_yield_point() {
    let worker = Worker::spawn("cancelled at a yield point").unwrap();
    let value = worker.own(|| Ok(Vec::<usize>::new())).unwrap();
    let (pause, hold) = pause();
    let log = Log::default();
    let (noted, state) = (log.clone(), value.clone());
    let task = worker.spawn_task(Priority::Normal, move |cx| {
        let mut layers = cx.borrow_mut(&state)?;
        for layer in 0..10 {
            if layer == 3 {
                pause.wait();
            }
            cx.yield_point(&[])?;
            layers.push(layer);
            note(&noted, format!("layer{layer}"));
        }
        Ok(Step::Done(()))
    });
    hold.reached();
    task.cancel();
    let control = task.control();
    hold.go();
    let error = task.wait().unwrap_err();
    assert!(error.is_cancelled(), "{error}");
    assert_eq!(seen(&log), ["layer0", "layer1", "layer2"]);
    assert_eq!(control.steps(), 1);
    // the value is back on the worker, as the step left it
    assert_eq!(worker.run_with(&value, |layers| Ok(layers.clone())).unwrap(), [0, 1, 2]);
}

#[test]
fn an_error_or_a_panic_in_a_step_let_in_ends_that_task_only() {
    let worker = Worker::spawn("failures let in").unwrap();
    let model = worker.own(|| Ok(10usize)).unwrap();
    let (pause, hold) = pause();
    let m = model.clone();
    let yielding = worker.spawn_task(Priority::Background, move |cx| {
        let model = cx.borrow(&m)?;
        pause.wait();
        cx.yield_point(&[])?;
        Ok(Step::Done(*model + 1))
    });
    hold.reached();
    let m = model.clone();
    let panicking = worker.spawn_task(Priority::Interactive, move |cx| -> mlx_rt::Result<Step<()>> {
        let _model = cx.borrow(&m)?;
        panic!("the step let in gave up")
    });
    let failure = Error::new("the step let in failed");
    let failing = worker.spawn_task(Priority::Normal, move |_| -> mlx_rt::Result<Step<()>> { Err(failure.clone()) });
    let m = model.clone();
    let fine = worker.spawn_task(Priority::Interactive, move |cx| Ok(Step::Done(*cx.borrow(&m)? * 2)));
    hold.go();
    assert_eq!(yielding.wait().unwrap(), 11);
    let error = panicking.wait().unwrap_err();
    assert!(error.message().contains("gave up"), "{error}");
    assert_eq!(failing.wait().unwrap_err().message(), "the step let in failed");
    assert_eq!(fine.wait().unwrap(), 20);
    // the borrow of the step that panicked ended with it: the value can be changed again
    let changed = worker.run_with(&model, |model| {
        *model += 1;
        Ok(*model)
    });
    assert_eq!(changed.unwrap(), 11);
}

#[test]
fn jobs_let_in_that_need_a_lent_value_run_once_after_the_step() {
    let worker = Worker::spawn("jobs and lent values").unwrap();
    let value = worker.own(|| Ok(1usize)).unwrap();
    let other = worker.own(|| Ok(100usize)).unwrap();
    let log = Log::default();
    let (pause, hold) = pause();
    let (noted, v) = (log.clone(), value.clone());
    let yielding = worker.spawn_task(Priority::Background, move |cx| {
        let mut value = cx.borrow_mut(&v)?;
        pause.wait();
        cx.yield_point(&[])?;
        *value *= 10;
        note(&noted, "step");
        Ok(Step::Done(()))
    });
    hold.reached();
    // needs nothing the step holds: runs at the yield point
    let noted = log.clone();
    let free = worker.submit_with(&other, move |other| {
        note(&noted, "free");
        Ok(*other)
    });
    // needs the value: set aside until the step has returned
    let noted = log.clone();
    let job = worker.submit_with(&value, move |value| {
        note(&noted, "job");
        Ok(*value + 1)
    });
    // behind the job in its line: not let in before it
    let noted = log.clone();
    let pair = worker.submit_with2(&other, &value, move |other, value| {
        note(&noted, "pair");
        Ok(*other + *value)
    });
    hold.go();
    yielding.wait().unwrap();
    assert_eq!(job.wait().unwrap(), 11);
    assert_eq!(pair.wait().unwrap(), 110);
    assert_eq!(free.wait().unwrap(), 100);
    assert_eq!(seen(&log), ["free", "step", "job", "pair"]);
}

/// A stand-in for a layer of a model: adds the weighted tokens to the stream.
fn layer(weight: &Array, ids: &[i32], stream: &Array) -> mlx_rt::Result<Array> {
    let ids = Array::from_i32(ids, &[ids.len() as i32])?.astype(Dtype::Float32)?;
    stream.add(&ids.mul(weight)?.sum(None, false)?)
}

#[test]
fn a_prefill_with_yield_points_lets_a_request_in_within_a_chunk() {
    let worker = Worker::spawn("prefill with yield points").unwrap();
    let model = worker.own(|| Array::scalar(2.0f32)).unwrap();
    let cache = worker.own(|| Array::scalar(0.0f32)).unwrap();
    let log = Log::default();
    let (pause, hold) = pause();
    let noted = log.clone();
    let mut chunk = 0;
    let prefill = Prefill::new((1..=64).collect::<Vec<i32>>())
        .chunks(ChunkSize::Fixed(16))
        .priority(Priority::Background)
        .spawn_yielding(
            &worker,
            &model,
            &cache,
            move |weight, sum, ids, cx| {
                chunk += 1;
                if chunk == 2 {
                    pause.wait();
                }
                let first = layer(weight, ids, sum)?;
                note(&noted, format!("{chunk}a"));
                cx.yield_point(&[&first])?;
                *sum = layer(weight, ids, &first)?;
                note(&noted, format!("{chunk}b"));
                Ok(vec![sum.clone()])
            },
            |weight, sum, ids, _| layer(weight, ids, &layer(weight, ids, sum)?)?.item_f32(),
        );
    hold.reached();
    let (noted, m) = (log.clone(), model.clone());
    let request = worker.spawn_task(Priority::Interactive, move |cx| {
        // the prefill reads the model: a request can read it as well
        let weight = cx.borrow(&m)?.item_f32()?;
        note(&noted, "request");
        Ok(Step::Done(weight))
    });
    hold.go();
    assert_eq!(request.wait().unwrap(), 2.0);
    // two layers, each adding the tokens 1 to 64 weighted by 2
    assert_eq!(prefill.wait().unwrap(), 2.0 * 2.0 * 2080.0);
    // chunk 2 had its first layer built and evaluated when the request came in
    assert_eq!(seen(&log), ["1a", "1b", "2a", "request", "2b", "3a", "3b"]);
}
