//! Core AI models on MLX arrays (`mlx_rt::coreai`, `mlx_rt::neural`).
//!
//! The model is tools/make_coreai_model.py's tiny.aimodel, whose path is in
//! MLX_RT_COREAI_TEST_MODEL (CI makes it in a step before the tests). Its function `main` is
//! tools/make_coreml_model.py's tiny model; `accumulate` adds a state. Without that variable, or on
//! a system without Core AI, the tests that need them print that they were skipped and pass. The
//! `neural` tests also take the Core ML model from MLX_RT_COREML_TEST_MODEL.
//!
//! The tests run on the CPU (`ComputeUnits::CpuOnly`), which every Mac with macOS 27 has; the
//! ordered path with the GPU or the Neural Engine preferred runs where Core AI can, and says what it
//! got where it cannot. What the GPU and the Neural Engine do is in the tests whose names start with
//! `ane_`, ignored unless asked for, on a Mac with macOS 27, a GPU and a Neural Engine:
//!
//! ```sh
//! python3 -m venv ca && ca/bin/pip install coreai-core==1.0.0 numpy==2.5.5
//! ca/bin/python tools/make_coreai_model.py target/coreai
//! MLX_RT_COREAI_TEST_MODEL=target/coreai/tiny.aimodel \
//!     cargo test -p mlx-rt --features coreai --test coreai -- --ignored ane_ --nocapture
//! ```
//!
//! The tests that make the bridge act as on an older system do so on their own thread only, so the
//! tests may run in parallel.
#![cfg(feature = "coreai")]

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use mlx_rt::coreai::{self, ComputeUnits, Copied, Function, Model, Prediction, Report, State};
use mlx_rt::{neural, Array, Cx, Dtype, Priority, Result, Step, Worker};

fn model_path() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("MLX_RT_COREAI_TEST_MODEL")?);
    assert!(path.exists(), "MLX_RT_COREAI_TEST_MODEL is {}, which does not exist", path.display());
    Some(path)
}

/// Function `name` of the test model loaded for `units`, or a skip of the test.
macro_rules! function {
    ($units:expr, $name:expr) => {
        match model_path() {
            Some(path) if coreai::is_available() => Model::load(&path, $units).unwrap().function($name).unwrap(),
            Some(_) => {
                eprintln!("skipped: Core AI is not available on this system");
                return;
            }
            None => {
                eprintln!("skipped: MLX_RT_COREAI_TEST_MODEL is not set");
                return;
            }
        }
    };
}

const G: [f32; 4] = [0.5, 1.0, -1.0, 2.0];

/// The values of input x, exact in Float16.
fn x_values() -> Vec<f32> {
    (0..256).map(|k| ((13 * k) % 23 - 11) as f32 / 16.0).collect()
}

/// y and s as tools/make_coreai_model.py defines them, computed here in f64.
fn reference(x: &[f32], g: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let weight = |o: usize, i: usize| (((7 * o + 3 * i) % 17) as f64 - 8.0) / 64.0;
    let bias = |o: usize| (((5 * o) % 11) as f64 - 5.0) / 16.0;
    let mut y = vec![0.0f32; 256];
    let mut s = vec![0.0f32; 4];
    for row in 0..4 {
        let mut sum = 0.0;
        for o in 0..64 {
            let mut v = bias(o);
            for i in 0..64 {
                v += x[row * 64 + i] as f64 * weight(o, i);
            }
            let v = v.max(0.0);
            y[row * 64 + o] = v as f32;
            sum += v;
        }
        s[row] = (sum * g[row] as f64) as f32;
    }
    (y, s)
}

/// Float16 is good to about three decimal digits, and the model adds up in Float16.
fn assert_close(name: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    assert_eq!(got.len(), want.len(), "{name}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= atol + rtol * w.abs(), "{name}[{k}]: {g} where {w} was expected");
    }
}

/// What an inference gave, read on the worker.
struct Seen {
    y: Vec<f32>,
    s: Vec<f32>,
    report: Report,
}

fn read(outputs: &mut coreai::Outputs) -> Result<Seen> {
    let y = outputs.take("y")?;
    let s = outputs.take("s")?;
    assert_eq!(y.dtype(), Some(Dtype::Float16));
    assert_eq!(y.shape(), [1, 4, 64]);
    assert_eq!(s.shape(), [1, 4]);
    Ok(Seen { y: y.astype(Dtype::Float32)?.to_vec_f32()?, s: s.to_vec_f32()?, report: outputs.report().clone() })
}

fn check_values(seen: &Seen, g: &[f32]) {
    let (y, s) = reference(&x_values(), g);
    assert_close("y", &seen.y, &y, 0.02, 5e-3);
    assert_close("s", &seen.s, &s, 0.25, 1e-2);
}

/// x as Float16 and g as Float32, as the model takes them.
fn inputs() -> Result<(Array, Array)> {
    let x = Array::from_f32(&x_values(), &[1, 4, 64])?.astype(Dtype::Float16)?;
    let g = Array::from_f32(&G, &[1, 4])?;
    Ok((x, g))
}

/// Runs `body` once as a task on a new worker, and drops the worker: which waits until Core AI has
/// let go of everything it was given.
fn on_worker<T: Send + 'static>(body: impl FnOnce(&mut Cx<'_>) -> Result<T> + Send + 'static) -> T {
    let worker = Worker::spawn("coreai").unwrap();
    let mut body = Some(body);
    let task = worker.spawn_task(Priority::Normal, move |cx| Ok(Step::Done(body.take().unwrap()(cx)?)));
    let value = task.wait().unwrap();
    drop(worker);
    value
}

fn predict_now(function: Function, make: fn() -> Result<(Array, Array)>) -> Seen {
    on_worker(move |cx| {
        let (x, g) = make()?;
        let mut outputs = function.predict_now(cx, &[("x", &x), ("g", &g)], &[])?;
        read(&mut outputs)
    })
}

#[test]
fn availability_and_units_are_reported() {
    println!("Core AI available: {}", coreai::is_available());
    if !coreai::is_available() {
        assert!(coreai::units().is_err());
        return;
    }
    let units = coreai::units().unwrap();
    println!("Core AI units: {units:?}");
    assert!(units.cpu, "{units:?}");
}

#[test]
fn acting_as_an_older_system_reports_core_ai_unavailable() {
    coreai::act_unavailable(true);
    let available = coreai::is_available();
    let units = coreai::units();
    let loaded = Model::load("/nonexistent.aimodel", ComputeUnits::CpuOnly);
    coreai::act_unavailable(false);
    assert!(!available);
    assert!(units.unwrap_err().message().contains("not available"));
    assert!(loaded.unwrap_err().message().contains("not available"));
}

#[test]
fn the_model_lists_its_functions_and_values() {
    let main = function!(ComputeUnits::CpuOnly, "main");
    assert_eq!(main.model().functions(), ["accumulate", "main"]);
    let names = |values: &[coreai::Value]| values.iter().map(|v| v.name.clone()).collect::<Vec<_>>();
    assert_eq!(names(main.inputs()), ["g", "x"]);
    assert_eq!(names(main.outputs()), ["s", "y"]);
    assert!(main.states().is_empty());
    assert_eq!(main.inputs()[1].dtype, Dtype::Float16);
    assert_eq!(main.inputs()[1].shape, [1, 4, 64]);
    assert_eq!(main.outputs()[0].dtype, Dtype::Float32);
    assert_eq!(main.outputs()[0].shape, [1, 4]);
    let accumulate = main.model().function("accumulate").unwrap();
    assert_eq!(names(accumulate.states()), ["acc"]);
    assert_eq!(accumulate.states()[0].shape, [1, 4]);
    // the preferred layouts Core AI reports (open question 6)
    for value in main.inputs().iter().chain(main.outputs()).chain(accumulate.states()) {
        println!(
            "{}: shape {:?}, preferred strides {:?}, row-major preferred: {}",
            value.name,
            value.shape,
            value.preferred_strides,
            value.prefers_row_major()
        );
    }
    let error = main.model().function("nothing").unwrap_err();
    assert!(error.message().contains("no function"), "{error}");
}

#[test]
fn an_inference_copies_nothing_when_types_and_layouts_match() {
    let main = function!(ComputeUnits::CpuOnly, "main");
    let seen = predict_now(main, inputs);
    println!("{:#?}", seen.report);
    check_values(&seen, &G);
    // the outputs were written into the arrays given as views (open question 1, outputs)
    assert_eq!(seen.report.copies(), 0, "{:#?}", seen.report);
}

#[test]
fn a_float32_input_is_converted_and_reported() {
    let main = function!(ComputeUnits::CpuOnly, "main");
    let seen = predict_now(main, || {
        let (_, g) = inputs()?;
        Ok((Array::from_f32(&x_values(), &[1, 4, 64])?, g))
    });
    check_values(&seen, &G);
    assert_eq!(seen.report.input("x").unwrap().copied, Copied::Converted);
    assert_eq!(seen.report.input("g").unwrap().copied, Copied::No);
}

#[test]
fn a_view_is_made_contiguous_and_reported() {
    let main = function!(ComputeUnits::CpuOnly, "main");
    let seen = predict_now(main, || {
        let (x, _) = inputs()?;
        let g = Array::from_f32(&[2.0], &[1, 1])?.broadcast_to(&[1, 4])?;
        Ok((x, g))
    });
    check_values(&seen, &[2.0; 4]);
    assert_eq!(seen.report.input("g").unwrap().copied, Copied::Contiguous);
    assert_eq!(seen.report.input("x").unwrap().copied, Copied::No);
}

#[test]
fn a_state_is_read_and_written_in_place() {
    let accumulate = function!(ComputeUnits::CpuOnly, "accumulate");
    let (values, report) = on_worker(move |cx| {
        let start = Array::ones(&[1, 4], Dtype::Float32)?;
        let acc = accumulate.state_from(cx, "acc", &start)?;
        let (x, g) = inputs()?;
        let mut seen = Vec::new();
        let mut report = None;
        for _ in 0..2 {
            let outputs = accumulate.predict_now(cx, &[("x", &x), ("g", &g)], &[&acc])?;
            report = Some(outputs.report().clone());
            seen.push(acc.array(cx)?.to_vec_f32()?);
        }
        // the array the state was made from is unchanged
        seen.push(start.to_vec_f32()?);
        Ok((seen, report.unwrap()))
    });
    println!("{report:#?}");
    assert_eq!(report.state("acc").unwrap().copied, Copied::No);
    let (_, s) = reference(&x_values(), &G);
    let after = |n: f32| s.iter().map(|v| 1.0 + n * v).collect::<Vec<_>>();
    assert_close("acc after one", &values[0], &after(1.0), 0.25, 1e-2);
    assert_close("acc after two", &values[1], &after(2.0), 0.5, 1e-2);
    assert_eq!(values[2], [1.0; 4]);
}

#[test]
fn a_state_in_use_is_not_given_again_or_read() {
    let accumulate = function!(ComputeUnits::CpuOnly, "accumulate");
    let errors = on_worker(move |cx| {
        let acc = accumulate.state(cx, "acc")?;
        let (x, g) = inputs()?;
        let running = accumulate.predict(cx, &[("x", &x), ("g", &g)], &[&acc])?;
        let again = accumulate.predict(cx, &[("x", &x), ("g", &g)], &[&acc]).map(drop);
        let read = acc.array(cx).map(drop);
        let wait = running.wait();
        while !wait.is_woken() {
            thread::sleep(Duration::from_millis(1));
        }
        drop(running.finish(cx)?);
        // free again once the inference has let go of it
        let mut free = acc.array(cx).is_ok();
        for _ in 0..1000 {
            if free {
                break;
            }
            thread::sleep(Duration::from_millis(1));
            free = acc.array(cx).is_ok();
        }
        Ok((again.err().map(|e| e.message().to_string()), read.err().map(|e| e.message().to_string()), free))
    });
    // an inference that ended before the second call was made would let it through
    if let Some(again) = &errors.0 {
        assert!(again.contains("in use"), "{again}");
    }
    if let Some(read) = &errors.1 {
        assert!(read.contains("in use"), "{read}");
    }
    assert!(errors.2, "the state stayed in use");
}

#[test]
fn values_that_do_not_fit_are_errors() {
    let accumulate = function!(ComputeUnits::CpuOnly, "accumulate");
    let errors = on_worker(move |cx| {
        let (x, g) = inputs()?;
        let acc = accumulate.state(cx, "acc")?;
        let wrong = Array::zeros(&[1, 4, 32], Dtype::Float16)?;
        let messages = [
            accumulate.predict_now(cx, &[("x", &x)], &[&acc]).unwrap_err(),
            accumulate.predict_now(cx, &[("x", &x), ("g", &g), ("z", &g)], &[&acc]).unwrap_err(),
            accumulate.predict_now(cx, &[("x", &wrong), ("g", &g)], &[&acc]).unwrap_err(),
            accumulate.predict_now(cx, &[("x", &x), ("x", &x), ("g", &g)], &[&acc]).unwrap_err(),
            accumulate.predict_now(cx, &[("x", &x), ("g", &g)], &[]).unwrap_err(),
            accumulate.state(cx, "nothing").map(drop).unwrap_err(),
        ];
        Ok(messages.map(|e| e.message().to_string()))
    });
    for (error, part) in errors.iter().zip(["not given", "no input", "shape", "twice", "not given", "no state"]) {
        assert!(error.contains(part), "{error:?} does not say {part:?}");
    }
}

#[test]
fn a_task_waits_for_an_inference_and_reads_it_in_its_next_step() {
    let main = function!(ComputeUnits::CpuOnly, "main");
    let worker = Worker::spawn("coreai wait").unwrap();
    let steps = Arc::new(Mutex::new(Vec::new()));
    let mut pending: Option<Prediction> = None;
    let log = steps.clone();
    let task = worker.spawn_task(Priority::Interactive, move |cx| {
        if let Some(prediction) = pending.take() {
            log.lock().unwrap().push(format!("read, ended {}", prediction.is_done()));
            let mut outputs = prediction.finish(cx)?;
            return Ok(Step::Done(read(&mut outputs)?));
        }
        let (x, g) = inputs()?;
        let prediction = main.predict(cx, &[("x", &x), ("g", &g)], &[])?;
        log.lock().unwrap().push("started".to_string());
        let wait = prediction.wait();
        pending = Some(prediction);
        Ok(Step::Wait(wait))
    });
    let seen = task.wait().unwrap();
    check_values(&seen, &G);
    assert_eq!(seen.report.copies(), 0, "{:#?}", seen.report);
    assert_eq!(*steps.lock().unwrap(), ["started", "read, ended true"]);
    drop(worker);
}

#[test]
fn other_tasks_run_while_an_inference_is_awaited() {
    let main = function!(ComputeUnits::CpuOnly, "main");
    let worker = Worker::spawn("coreai beside").unwrap();
    let (started, has_started) = channel::<()>();
    let (go, gone) = channel::<()>();
    let mut pending: Option<Prediction> = None;
    let predicting = worker.spawn_task(Priority::Interactive, move |cx| {
        if let Some(prediction) = pending.take() {
            let mut outputs = prediction.finish(cx)?;
            return Ok(Step::Done(read(&mut outputs)?));
        }
        let (x, g) = inputs()?;
        let prediction = main.predict(cx, &[("x", &x), ("g", &g)], &[])?;
        let wait = prediction.wait();
        pending = Some(prediction);
        started.send(()).unwrap();
        Ok(Step::Wait(wait))
    });
    has_started.recv().unwrap();
    let background = worker.spawn_task(Priority::Background, move |_| {
        let _ = go.send(());
        Ok(Step::Done(()))
    });
    background.wait().unwrap();
    gone.recv().unwrap();
    check_values(&predicting.wait().unwrap(), &G);
}

#[test]
fn a_task_cancelled_while_its_inference_runs_ends_and_lets_go_of_what_it_gave() {
    let accumulate = function!(ComputeUnits::CpuOnly, "accumulate");
    let worker = Worker::spawn("coreai cancel").unwrap();
    let (started, has_started) = channel::<()>();
    let (go, gone) = channel::<()>();
    let steps = Arc::new(AtomicUsize::new(0));
    let counted = steps.clone();
    let mut pending: Option<(Prediction, State)> = None;
    let task = worker.spawn_task(Priority::Normal, move |cx| {
        counted.fetch_add(1, Ordering::SeqCst);
        if pending.is_some() {
            return Ok(Step::Done(()));
        }
        let (x, g) = inputs()?;
        let acc = accumulate.state(cx, "acc")?;
        let prediction = accumulate.predict(cx, &[("x", &x), ("g", &g)], &[&acc])?;
        let wait = prediction.wait();
        pending = Some((prediction, acc));
        started.send(()).unwrap();
        gone.recv().unwrap();
        Ok(Step::Wait(wait))
    });
    has_started.recv().unwrap();
    let (release, held) = {
        let (release, released) = channel::<()>();
        let (in_step, is_in_step) = channel::<()>();
        let held = worker.spawn_task(Priority::Interactive, move |_| {
            let _ = in_step.send(());
            let _ = released.recv();
            Ok(Step::Done(()))
        });
        go.send(()).unwrap();
        is_in_step.recv().unwrap();
        (release, held)
    };
    task.cancel();
    release.send(()).unwrap();
    held.wait().unwrap();
    let error = task.wait().unwrap_err();
    assert!(error.is_cancelled(), "{error}");
    assert_eq!(steps.load(Ordering::SeqCst), 1);
    // returns once Core AI has let go of what it was given, which was pinned on the worker
    drop(worker);
}

/// Open question 4: what cancelling the Swift task that runs an inference does to it.
#[test]
fn cancelling_the_swift_task_ends_the_inference_one_way_or_the_other() {
    let main = function!(ComputeUnits::CpuOnly, "main");
    let outcome = on_worker(move |cx| {
        let (x, g) = inputs()?;
        let prediction = main.predict(cx, &[("x", &x), ("g", &g)], &[])?;
        prediction.cancel_task();
        let wait = prediction.wait();
        while !wait.is_woken() {
            thread::sleep(Duration::from_millis(1));
        }
        Ok(match prediction.finish(cx) {
            Ok(mut outputs) => Ok(read(&mut outputs)?),
            Err(error) => Err(error.message().to_string()),
        })
    });
    match outcome {
        Ok(seen) => {
            println!("cancelling the Swift task: the inference ran to its end");
            check_values(&seen, &G);
        }
        Err(error) => {
            println!("cancelling the Swift task: {error}");
            assert!(error.to_lowercase().contains("cancel"), "{error}");
        }
    }
}

/// Open question 5: one function from two workers at once, with states of their own.
#[test]
fn one_function_runs_from_two_workers_with_states_of_their_own() {
    let accumulate = function!(ComputeUnits::CpuOnly, "accumulate");
    const ROUNDS: usize = 20;
    let workers = [Worker::spawn("coreai one").unwrap(), Worker::spawn("coreai two").unwrap()];
    let tasks = workers
        .iter()
        .map(|worker| {
            let accumulate = accumulate.clone();
            let mut state: Option<State> = None;
            let mut pending: Option<Prediction> = None;
            let mut rounds = 0;
            worker.spawn_task(Priority::Normal, move |cx| {
                if let Some(prediction) = pending.take() {
                    read(&mut prediction.finish(cx)?)?;
                    rounds += 1;
                    if rounds == ROUNDS {
                        return Ok(Step::Done(state.as_ref().unwrap().array(cx)?.to_vec_f32()?));
                    }
                }
                if state.is_none() {
                    state = Some(accumulate.state(cx, "acc")?);
                }
                let (x, g) = inputs()?;
                let prediction = accumulate.predict(cx, &[("x", &x), ("g", &g)], &[state.as_ref().unwrap()])?;
                let wait = prediction.wait();
                pending = Some(prediction);
                Ok(Step::Wait(wait))
            })
        })
        .collect::<Vec<_>>();
    let (_, s) = reference(&x_values(), &G);
    let want = s.iter().map(|v| ROUNDS as f32 * v).collect::<Vec<_>>();
    for task in tasks {
        assert_close("acc", &task.wait().unwrap(), &want, 2.0, 2e-2);
    }
}

const PREFERRED: [ComputeUnits; 2] = [ComputeUnits::PreferGpu, ComputeUnits::PreferNeuralEngine];

/// Three inferences of `accumulate` in a row through the ordered path, each after MLX work on the
/// GPU that makes its input `x` (`heavy`: a long one), with the state carried between them: the
/// last outputs and the state.
fn ordered_rounds(accumulate: Function, heavy: bool) -> Result<(Seen, Vec<f32>)> {
    let worker = Worker::spawn("coreai ordered").unwrap();
    let mut state: Option<State> = None;
    let mut pending: Option<Prediction> = None;
    let mut rounds = 0;
    let task = worker.spawn_task(Priority::Interactive, move |cx| {
        if let Some(prediction) = pending.take() {
            let seen = read(&mut prediction.finish(cx)?)?;
            rounds += 1;
            if rounds == 3 {
                return Ok(Step::Done((seen, state.as_ref().unwrap().array(cx)?.to_vec_f32()?)));
            }
        }
        if state.is_none() {
            state = Some(accumulate.state(cx, "acc")?);
        }
        // MLX work on the GPU before, which the inference must come after
        let (x, g) = inputs()?;
        let zero = if heavy {
            // about 0.5 TFLOP of matrix products, whose sum times zero is zero
            let a = Array::ones(&[4096, 4096], Dtype::Float32)?;
            let mut h = a.clone();
            for _ in 0..4 {
                h = h.matmul(&a)?.mul_scalar(1.0 / 4096.0)?;
            }
            h.sum(None, false)?.mul_scalar(0.0)?
        } else {
            Array::scalar(0.0f32)?
        };
        let x = x.add(&zero.astype(Dtype::Float16)?)?;
        let prediction = accumulate.predict_ordered(cx, &[("x", &x), ("g", &g)], &[state.as_ref().unwrap()])?;
        let wait = prediction.wait();
        pending = Some(prediction);
        Ok(Step::Wait(wait))
    });
    task.wait()
}

/// The ordered path with the GPU or the Neural Engine preferred, the inference encoded on the
/// worker's queue. Where Core AI does not report the unit preferred (in CI's virtual machine), a
/// failure is printed rather than required not to happen.
#[test]
fn the_ordered_path_runs_or_says_why() {
    let Some(path) = model_path() else {
        eprintln!("skipped: MLX_RT_COREAI_TEST_MODEL is not set");
        return;
    };
    if !coreai::is_available() {
        eprintln!("skipped: Core AI is not available on this system");
        return;
    }
    let units = coreai::units().unwrap();
    for preferred in PREFERRED {
        let outcome = Model::load(&path, preferred)
            .and_then(|model| model.function("accumulate"))
            .and_then(|accumulate| ordered_rounds(accumulate, false));
        match outcome {
            Ok((seen, acc)) => {
                println!("ordered path, {preferred:?} ({units:?}): {:#?}", seen.report);
                check_values(&seen, &G);
                assert_eq!(seen.report.copies(), 0, "{:#?}", seen.report);
                let (_, s) = reference(&x_values(), &G);
                assert_close("acc", &acc, &s.iter().map(|v| 3.0 * v).collect::<Vec<_>>(), 0.75, 2e-2);
            }
            Err(error) => {
                println!("ordered path, {preferred:?} ({units:?}): {error}");
                let reported = match preferred {
                    ComputeUnits::PreferGpu => units.gpu,
                    _ => units.neural_engine,
                };
                assert!(!reported, "Core AI reports the unit, and the ordered path with {preferred:?} failed: {error}");
            }
        }
    }
}

#[test]
fn a_model_preferring_a_unit_runs_only_through_the_ordered_path() {
    let Some(path) = model_path() else {
        eprintln!("skipped: MLX_RT_COREAI_TEST_MODEL is not set");
        return;
    };
    if !coreai::is_available() {
        eprintln!("skipped: Core AI is not available on this system");
        return;
    }
    assert!(!ComputeUnits::CpuOnly.is_ordered_only());
    for preferred in PREFERRED {
        assert!(preferred.is_ordered_only());
        let loaded = Model::load(&path, preferred).and_then(|m| m.function("main"));
        let Ok(main) = loaded else {
            println!("loading with {preferred:?}: {}", loaded.unwrap_err());
            continue;
        };
        let errors = on_worker(move |cx| {
            let (x, g) = inputs()?;
            let now = main.predict_now(cx, &[("x", &x), ("g", &g)], &[]).err().unwrap().message().to_string();
            let started = main.predict(cx, &[("x", &x), ("g", &g)], &[]).err().unwrap().message().to_string();
            Ok([now, started])
        });
        for error in errors {
            assert!(error.contains("predict_ordered"), "{error}");
        }
    }
}

fn neural_files() -> Option<neural::Files> {
    let core_ml = PathBuf::from(std::env::var_os("MLX_RT_COREML_TEST_MODEL")?);
    Some(neural::Files { core_ai: model_path(), core_ml: Some(core_ml), function: None })
}

fn neural_inference(model: neural::Model) -> (Vec<f32>, usize) {
    on_worker(move |cx| {
        let (x, g) = inputs()?;
        let prediction = model.predict(cx, &[("x", &x), ("g", &g)])?;
        let wait = prediction.wait();
        while !wait.is_woken() {
            thread::sleep(Duration::from_millis(1));
        }
        let mut outputs = prediction.finish(cx)?;
        let copies = outputs.copies();
        Ok((outputs.take("s")?.to_vec_f32()?, copies))
    })
}

#[test]
fn a_neural_model_uses_core_ai_where_it_is_and_core_ml_elsewhere() {
    let Some(files) = neural_files() else {
        eprintln!("skipped: MLX_RT_COREAI_TEST_MODEL or MLX_RT_COREML_TEST_MODEL is not set");
        return;
    };
    let (_, s) = reference(&x_values(), &G);
    let model = neural::Model::load(&files, neural::Units::Cpu).unwrap();
    let want = if coreai::is_available() { neural::Backend::CoreAi } else { neural::Backend::CoreMl };
    assert_eq!(model.backend(), want);
    assert_eq!(model.inputs(), ["g", "x"]);
    let (got, copies) = neural_inference(model);
    assert_close("s", &got, &s, 0.25, 1e-2);
    assert_eq!(copies, 0);

    coreai::act_unavailable(true);
    let older = neural::Model::load(&files, neural::Units::Cpu);
    coreai::act_unavailable(false);
    let older = older.unwrap();
    assert_eq!(older.backend(), neural::Backend::CoreMl);
    let (got, _) = neural_inference(older);
    assert_close("s", &got, &s, 0.25, 1e-2);

    // Core ML has no GPU mode that keeps to the worker's order: the CPU, and said so
    coreai::act_unavailable(true);
    let gpu = neural::Model::load(&files, neural::Units::Gpu);
    coreai::act_unavailable(false);
    let gpu = gpu.unwrap();
    assert_eq!((gpu.backend(), gpu.units()), (neural::Backend::CoreMl, neural::Units::Cpu));
    let (got, _) = neural_inference(gpu);
    assert_close("s", &got, &s, 0.25, 1e-2);

    let only_core_ai = neural::Files { core_ml: None, ..files };
    coreai::act_unavailable(true);
    let none = neural::Model::load(&only_core_ai, neural::Units::Cpu);
    coreai::act_unavailable(false);
    assert!(none.unwrap_err().message().contains("not available"));
}

#[test]
#[ignore = "needs a Neural Engine and macOS 27: run with --ignored ane_ on Apple silicon outside a virtual machine"]
fn ane_core_ai_reports_the_neural_engine_and_the_gpu() {
    let units = coreai::units().unwrap();
    println!("Core AI units: {units:?}");
    assert!(units.neural_engine && units.gpu, "{units:?}");
}

#[test]
#[ignore = "needs a Neural Engine and macOS 27: run with --ignored ane_ on Apple silicon outside a virtual machine"]
fn ane_the_gpu_preferred_agrees_with_the_reference_after_long_gpu_work() {
    let accumulate = function!(ComputeUnits::PreferGpu, "accumulate");
    let (seen, acc) = ordered_rounds(accumulate, true).unwrap();
    println!("{:#?}", seen.report);
    check_values(&seen, &G);
    assert_eq!(seen.report.copies(), 0);
    let (_, s) = reference(&x_values(), &G);
    assert_close("acc", &acc, &s.iter().map(|v| 3.0 * v).collect::<Vec<_>>(), 0.75, 2e-2);
}

/// Core AI does not wait for the work on the queue before the Neural Engine reads its inputs, so
/// the inference reads `x` written by a long GPU computation only because the library completes
/// MLX's work first.
#[test]
#[ignore = "needs a Neural Engine and macOS 27: run with --ignored ane_ on Apple silicon outside a virtual machine"]
fn ane_the_neural_engine_preferred_reads_inputs_after_long_gpu_work() {
    let accumulate = function!(ComputeUnits::PreferNeuralEngine, "accumulate");
    let (seen, acc) = ordered_rounds(accumulate, true).unwrap();
    println!("{:#?}", seen.report);
    check_values(&seen, &G);
    assert_eq!(seen.report.copies(), 0);
    let (_, s) = reference(&x_values(), &G);
    assert_close("acc", &acc, &s.iter().map(|v| 3.0 * v).collect::<Vec<_>>(), 0.75, 2e-2);
}

/// With the GPU preferred, the call that encodes returns without waiting for the GPU; with the
/// Neural Engine preferred, it returns once the inference has run. Printed, not asserted: the
/// times depend on the machine and on what else runs on it.
#[test]
#[ignore = "needs a Neural Engine and macOS 27: run with --ignored ane_ on Apple silicon outside a virtual machine"]
fn ane_how_long_encoding_blocks_the_worker() {
    for preferred in PREFERRED {
        let main = function!(preferred, "main");
        let times = on_worker(move |cx| {
            let (x, g) = inputs()?;
            let mut times = Vec::new();
            for _ in 0..20 {
                let start = std::time::Instant::now();
                let prediction = main.predict_ordered(cx, &[("x", &x), ("g", &g)], &[])?;
                times.push(start.elapsed().as_secs_f64() * 1e3);
                let wait = prediction.wait();
                while !wait.is_woken() {
                    thread::sleep(Duration::from_micros(100));
                }
                prediction.finish(cx)?;
            }
            Ok(times)
        });
        let mut sorted = times[1..].to_vec();
        sorted.sort_by(f64::total_cmp);
        println!("{preferred:?}: predict_ordered returned in {:.3} ms (median of 19)", sorted[sorted.len() / 2]);
    }
}

#[test]
#[ignore = "needs a Neural Engine and macOS 27: run with --ignored ane_ on Apple silicon outside a virtual machine"]
fn ane_a_neural_model_on_the_neural_engine_agrees() {
    let Some(files) = neural_files() else {
        panic!("MLX_RT_COREAI_TEST_MODEL and MLX_RT_COREML_TEST_MODEL must be set");
    };
    let (_, s) = reference(&x_values(), &G);
    for units in [neural::Units::Gpu, neural::Units::NeuralEngine] {
        let model = neural::Model::load(&files, units).unwrap();
        println!("{model:?}");
        assert_eq!((model.backend(), model.units()), (neural::Backend::CoreAi, units));
        let (got, copies) = neural_inference(model);
        println!("copies: {copies}");
        assert_eq!(copies, 0);
        assert_close("s", &got, &s, 0.25, 1e-2);
    }
}
