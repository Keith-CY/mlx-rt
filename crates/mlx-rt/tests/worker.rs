use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};
use std::time::Duration;

use mlx_rt::{eval_all, Array, Owned, Ticket, Worker};

/// A stand-in for what an engine keeps on the worker: arrays, and so not `Send`.
struct Model {
    weight: Array,
    steps: usize,
}

fn model() -> mlx_rt::Result<Model> {
    Ok(Model { weight: Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?, steps: 0 })
}

/// softmax(a · b) for two 3×3 matrices, the same lines for the worker and for the calling thread.
fn forward(seed: f32) -> mlx_rt::Result<Vec<f32>> {
    let a: Vec<f32> = (0..9).map(|i| seed + i as f32 * 0.25).collect();
    let b: Vec<f32> = (0..9).map(|i| 1.0 - i as f32 * 0.125).collect();
    let a = Array::from_f32(&a, &[3, 3])?;
    let b = Array::from_f32(&b, &[3, 3])?;
    a.matmul(&b)?.softmax(-1)?.to_vec_f32()
}

/// The two 4×4 inputs of job `job` of thread `thread`: small whole numbers, different for each
/// job, so the product is exact in float32.
fn inputs(thread: usize, job: usize) -> (Vec<f32>, Vec<f32>) {
    let a = (0..16).map(|i| ((thread * 1000 + job + i) % 17) as f32).collect();
    let b = (0..16).map(|i| ((thread + 3 * job + 2 * i) % 13) as f32).collect();
    (a, b)
}

fn product_by_hand(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; 16];
    for row in 0..4 {
        for column in 0..4 {
            out[row * 4 + column] = (0..4).map(|k| a[row * 4 + k] * b[k * 4 + column]).sum();
        }
    }
    out
}

fn product_on_the_gpu(a: Vec<f32>, b: Vec<f32>) -> mlx_rt::Result<Vec<f32>> {
    Array::from_f32(&a, &[4, 4])?.matmul(&Array::from_f32(&b, &[4, 4])?)?.to_vec_f32()
}

#[test]
fn the_handles_cross_threads_whatever_they_point_to() {
    fn crosses_threads<T: Send + Sync>() {}
    fn can_be_sent<T: Send>() {}
    crosses_threads::<Worker>();
    crosses_threads::<Owned<Model>>();
    crosses_threads::<Owned<Array>>();
    can_be_sent::<Ticket<Vec<f32>>>();
}

#[test]
fn arrays_made_in_one_job_are_used_in_a_later_one() {
    let worker = Worker::spawn("model").unwrap();
    let state = worker.own(model).unwrap();

    let first = worker.run_with(&state, |m| m.weight.to_vec_f32()).unwrap();
    assert_eq!(first, vec![1.0, 2.0, 3.0, 4.0]);

    // a job replaces an array in the state, as a decode step replaces the KV cache
    worker
        .run_with(&state, |m| {
            m.weight = m.weight.add(&m.weight)?;
            m.weight.eval()?;
            m.steps += 1;
            Ok(())
        })
        .unwrap();
    let (values, steps) = worker.run_with(&state, |m| Ok((m.weight.to_vec_f32()?, m.steps))).unwrap();
    assert_eq!(values, vec![2.0, 4.0, 6.0, 8.0]);
    assert_eq!(steps, 1);

    // the handle is what moves to another thread; the arrays stay where they are
    let from_elsewhere = thread::scope(|scope| {
        scope.spawn(|| worker.run_with(&state, |m| m.weight.sum(None, false)?.item_f32()).unwrap()).join().unwrap()
    });
    assert_eq!(from_elsewhere, 20.0);
}

#[test]
fn a_job_uses_two_values_at_once() {
    let worker = Worker::spawn("two values").unwrap();
    let model = worker.own(model).unwrap();
    let cache = worker.own(|| Ok(Vec::<Array>::new())).unwrap();

    for _ in 0..3 {
        worker
            .run_with2(&model, &cache, |model, cache| {
                let next = match cache.last() {
                    Some(last) => last.matmul(&model.weight)?,
                    None => model.weight.clone(),
                };
                cache.push(next);
                let kept: Vec<&Array> = cache.iter().collect();
                eval_all(&kept)
            })
            .unwrap();
    }
    let last = worker.run_with(&cache, |cache| cache[2].to_vec_f32()).unwrap();
    // [[1, 2], [3, 4]] cubed
    assert_eq!(last, vec![37.0, 54.0, 81.0, 118.0]);

    let twice = worker.run_with2(&cache, &cache, |_, _| Ok(()));
    assert!(twice.unwrap_err().message().contains("twice"));
    // a panic leaves both values where they were
    let panicked = worker.run_with2(&model, &cache, |_, cache| -> mlx_rt::Result<()> {
        cache.truncate(1);
        panic!("in the middle of a step")
    });
    assert!(panicked.unwrap_err().message().contains("in the middle of a step"));
    let lengths = worker.run_with2(&model, &cache, |model, cache| Ok((model.weight.len(), cache.len()))).unwrap();
    assert_eq!(lengths, (4, 1));
}

#[test]
fn a_handle_means_nothing_to_another_worker() {
    let one = Worker::spawn("one").unwrap();
    let other = Worker::spawn("other").unwrap();
    let state = one.own(model).unwrap();
    let err = other.run_with(&state, |m| Ok(m.steps)).unwrap_err();
    assert!(err.message().contains("not on this worker"), "{err}");
    assert_eq!(one.run_with(&state, |m| Ok(m.steps)).unwrap(), 0);
}

#[test]
fn the_worker_computes_what_the_calling_thread_computes() {
    let worker = Worker::spawn("parity").unwrap();
    for seed in [0.0, 0.5, -1.5] {
        let there = worker.run(move || forward(seed)).unwrap();
        let here = forward(seed).unwrap();
        assert_eq!(there, here);
        assert_eq!(there.len(), 9);
    }
}

#[test]
fn many_threads_submit_at_once_and_each_gets_its_own_result() {
    const THREADS: usize = 8;
    const JOBS: usize = 200;
    let worker = Worker::spawn("shared").unwrap();
    let checked = AtomicUsize::new(0);

    thread::scope(|scope| {
        for thread in 0..THREADS {
            let (worker, checked) = (&worker, &checked);
            scope.spawn(move || {
                let mut waiting = Vec::new();
                for job in 0..JOBS {
                    let (a, b) = inputs(thread, job);
                    let expected = product_by_hand(&a, &b);
                    if job % 2 == 0 {
                        // wait for it here
                        assert_eq!(worker.run(move || product_on_the_gpu(a, b)).unwrap(), expected);
                        checked.fetch_add(1, Ordering::Relaxed);
                    } else {
                        // or leave it queued and collect later
                        waiting.push((worker.submit(move || product_on_the_gpu(a, b)), expected));
                    }
                }
                for (ticket, expected) in waiting {
                    assert_eq!(ticket.wait().unwrap(), expected);
                    checked.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    let checked = checked.load(Ordering::Relaxed);
    println!("{THREADS} threads, {JOBS} jobs each: {checked} results checked");
    assert_eq!(checked, THREADS * JOBS);
}

#[test]
fn jobs_run_in_the_order_submitted() {
    let worker = Worker::spawn("order").unwrap();
    let seen = worker.own(|| Ok(Vec::<usize>::new())).unwrap();
    let tickets: Vec<Ticket<usize>> = (0..500)
        .map(|n| {
            worker.submit_with(&seen, move |seen| {
                seen.push(n);
                Ok(seen.len())
            })
        })
        .collect();
    for (n, ticket) in tickets.into_iter().enumerate() {
        assert_eq!(ticket.wait().unwrap(), n + 1);
    }
    let seen = worker.run_with(&seen, |seen| Ok(seen.clone())).unwrap();
    assert_eq!(seen, (0..500).collect::<Vec<_>>());
}

#[test]
fn a_panicking_job_is_an_error_and_the_worker_carries_on() {
    let worker = Worker::spawn("panics").unwrap();
    let state = worker.own(model).unwrap();

    let err = worker.run(|| -> mlx_rt::Result<()> { panic!("the job gave up") }).unwrap_err();
    assert!(err.message().contains("the job gave up"), "{err}");
    assert!(err.message().contains("panics"), "the worker's name is missing from: {err}");

    // a formatted message, and a panic while the state is borrowed
    let err = worker
        .run_with(&state, |m| -> mlx_rt::Result<()> {
            m.steps = 7;
            panic!("step {} failed", m.steps)
        })
        .unwrap_err();
    assert!(err.message().contains("step 7 failed"), "{err}");

    // a queued job behind a panicking one still runs
    let doomed = worker.submit(|| -> mlx_rt::Result<()> { panic!("again") });
    let after = worker.submit(|| forward(0.5));
    assert!(doomed.wait().is_err());
    assert_eq!(after.wait().unwrap(), forward(0.5).unwrap());

    // the state is still there, as the job left it
    let (steps, values) = worker.run_with(&state, |m| Ok((m.steps, m.weight.to_vec_f32()?))).unwrap();
    assert_eq!(steps, 7);
    assert_eq!(values, vec![1.0, 2.0, 3.0, 4.0]);
}

/// Adding arrays of `left` and `right` elements, which do not broadcast.
fn mismatch(left: usize, right: usize) -> mlx_rt::Result<Vec<f32>> {
    let a = Array::from_f32(&vec![1.0; left], &[left as i32])?;
    let b = Array::from_f32(&vec![1.0; right], &[right as i32])?;
    a.add(&b)?.to_vec_f32()
}

#[test]
fn a_failed_mlx_call_arrives_with_the_message_of_the_worker_thread() {
    let worker = Worker::spawn("fails").unwrap();
    let there = worker.run(|| mismatch(3, 2)).unwrap_err();
    assert!(there.message().contains("[broadcast_shapes]"), "{there}");

    // the message is the one MLX gives for these shapes, not for a failure on this thread
    let here = mismatch(3, 2).unwrap_err();
    let other = mismatch(7, 5).unwrap_err();
    assert_eq!(there.message(), here.message());
    assert_ne!(there.message(), other.message());

    // a failure here while the worker fails too: each thread gets its own
    for _ in 0..50 {
        let ticket = worker.submit(|| mismatch(3, 2));
        assert_eq!(mismatch(7, 5).unwrap_err(), other);
        assert_eq!(ticket.wait().unwrap_err(), there);
    }

    // a failure inside a job with state, and the worker still works
    let state = worker.own(model).unwrap();
    let failed = worker.run_with(&state, |m| m.weight.reshape(&[3])?.to_vec_f32()).unwrap_err();
    assert!(!failed.message().is_empty());
    assert_ne!(failed.message(), there.message());
    assert_eq!(worker.run(|| mismatch(2, 2)).unwrap(), vec![2.0, 2.0]);

    // making a value can fail as well, and then there is no handle
    let none = worker.own(|| mismatch(3, 2));
    assert_eq!(none.unwrap_err(), there);
}

/// Notes the thread it is dropped on.
struct Leaves {
    dropped_on: Arc<Mutex<Option<ThreadId>>>,
    _array: Array,
}

impl Drop for Leaves {
    fn drop(&mut self) {
        *self.dropped_on.lock().unwrap() = Some(thread::current().id());
    }
}

#[test]
fn dropping_a_handle_drops_the_value_on_the_worker_thread() {
    let worker = Worker::spawn("drops").unwrap();
    let worker_thread = worker.run(|| Ok(thread::current().id())).unwrap();
    assert_ne!(worker_thread, thread::current().id());

    let dropped_on = Arc::new(Mutex::new(None));
    let note = dropped_on.clone();
    let state = worker.own(move || Ok(Leaves { dropped_on: note, _array: Array::from_f32(&[1.0], &[1])? })).unwrap();
    assert_eq!(*dropped_on.lock().unwrap(), None);

    drop(state);
    // the drop is queued like a job; one more job after it and it has happened
    worker.run(|| Ok(())).unwrap();
    assert_eq!(*dropped_on.lock().unwrap(), Some(worker_thread));
}

#[test]
fn dropping_the_worker_runs_what_is_queued_and_drops_what_it_holds() {
    let worker = Worker::spawn("stops").unwrap();
    let worker_thread = worker.run(|| Ok(thread::current().id())).unwrap();
    let dropped_on = Arc::new(Mutex::new(None));
    let note = dropped_on.clone();
    let state = worker.own(move || Ok(Leaves { dropped_on: note, _array: Array::from_f32(&[1.0], &[1])? })).unwrap();

    let ran = Arc::new(AtomicUsize::new(0));
    let tickets: Vec<Ticket<f32>> = (0..50)
        .map(|n| {
            let ran = ran.clone();
            worker.submit(move || {
                thread::sleep(Duration::from_millis(1));
                ran.fetch_add(1, Ordering::Relaxed);
                Array::scalar(n as f32)?.add(&Array::scalar(1.0f32)?)?.item_f32()
            })
        })
        .collect();
    drop(worker);

    assert_eq!(ran.load(Ordering::Relaxed), 50);
    for (n, ticket) in tickets.into_iter().enumerate() {
        assert_eq!(ticket.wait().unwrap(), n as f32 + 1.0);
    }
    // the value went with the thread, on that thread; its handle is now only a number
    assert_eq!(*dropped_on.lock().unwrap(), Some(worker_thread));
    drop(state);
}

#[test]
fn waiting_inside_a_job_for_the_same_worker_is_an_error_not_a_hang() {
    let worker = Arc::new(Worker::spawn("nested").unwrap());
    let inner = worker.clone();
    let err = worker.run(move || inner.run(|| Ok(1))).unwrap_err();
    assert!(err.message().contains("same worker"), "{err}");

    // submitting from inside is fine as long as the job does not wait
    let inner = worker.clone();
    let ticket = worker.run(move || Ok(inner.submit(|| Ok(2)))).unwrap();
    assert_eq!(ticket.wait().unwrap(), 2);

    // and a job may wait for another worker
    let other = Worker::spawn("other").unwrap();
    assert_eq!(worker.run(move || other.run(|| forward(0.0))).unwrap(), forward(0.0).unwrap());
}

#[test]
fn a_job_reports_a_failure_of_its_own() {
    let worker = Worker::spawn("own-errors").unwrap();
    // not an MLX call that failed: the job itself says what is wrong
    let failed = worker.run(|| -> mlx_rt::Result<()> { Err(mlx_rt::Error::new("no weight named lm_head")) });
    assert_eq!(failed.unwrap_err().message(), "no weight named lm_head");
    let none = worker.own(|| -> mlx_rt::Result<Model> { Err(mlx_rt::Error::new(String::from("not a model"))) });
    assert_eq!(none.unwrap_err().to_string(), "not a model");
    assert_eq!(worker.run(|| forward(1.0)).unwrap().len(), 9);
}
