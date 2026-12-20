//! Core ML models on MLX arrays (`mlx_rt::coreml`).
//!
//! The model is tools/make_coreml_model.py's tiny.mlpackage, whose path is in
//! MLX_RT_COREML_TEST_MODEL (CI makes it in a step before the tests). Without that variable the
//! tests that need it print that they were skipped and pass. The tests of loading a function by
//! name take functions.mlpackage, which the same tool writes beside it.
//!
//! These run on any Mac: with `ComputeUnits::CpuAndNeuralEngine` and no Neural Engine, Core ML runs
//! on the CPU. What the Neural Engine itself does is in the tests whose names start with `ane_`,
//! which are ignored unless asked for, on a Mac that has one:
//!
//! ```sh
//! python -m venv cm && cm/bin/pip install coremltools==8.3.0 numpy==1.26.4
//! cm/bin/python tools/make_coreml_model.py target/coreml
//! MLX_RT_COREML_TEST_MODEL=target/coreml/tiny.mlpackage \
//!     cargo test -p mlx-rt --test coreml -- --ignored ane_ --nocapture
//! ```
#![cfg(feature = "coreml")]

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use mlx_rt::coreml::{self, Backing, ComputeUnits, Copied, Model, Options, Prediction, Report};
use mlx_rt::{Array, Cx, Dtype, Priority, Result, Step, Worker};

fn model_path() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("MLX_RT_COREML_TEST_MODEL")?);
    assert!(path.exists(), "MLX_RT_COREML_TEST_MODEL is {}, which does not exist", path.display());
    Some(path)
}

/// The test model loaded for `units`, or a skip of the test.
macro_rules! model {
    ($units:expr) => {
        match model_path() {
            Some(path) => Model::load(&path, $units).unwrap(),
            None => {
                eprintln!("skipped: MLX_RT_COREML_TEST_MODEL is not set");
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

/// y and s as tools/make_coreml_model.py defines them, computed here in f64.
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

/// Float16 is good to about three decimal digits, and Core ML may add up in Float16.
fn assert_close(name: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    assert_eq!(got.len(), want.len(), "{name}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= atol + rtol * w.abs(), "{name}[{k}]: {g} where {w} was expected");
    }
}

/// What a prediction gave, read on the worker.
struct Seen {
    y: Vec<f32>,
    s: Vec<f32>,
    report: Report,
}

fn read(outputs: &mut coreml::Outputs) -> Result<Seen> {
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

/// Runs `body` once as a task on a new worker, and drops the worker. What Core ML still holds of
/// the inputs it was given outlives the worker.
fn on_worker<T: Send + 'static>(body: impl FnOnce(&mut Cx<'_>) -> Result<T> + Send + 'static) -> T {
    let worker = Worker::spawn("coreml").unwrap();
    let mut body = Some(body);
    let task = worker.spawn_task(Priority::Normal, move |cx| Ok(Step::Done(body.take().unwrap()(cx)?)));
    let value = task.wait().unwrap();
    drop(worker);
    value
}

fn predict_now(model: Model, options: Options, make: fn() -> Result<(Array, Array)>) -> Seen {
    on_worker(move |cx| {
        let (x, g) = make()?;
        let mut outputs = model.predict_now_with(cx, &[("x", &x), ("g", &g)], &options)?;
        read(&mut outputs)
    })
}

#[test]
fn devices_are_reported() {
    let devices = coreml::devices().unwrap();
    println!("Core ML devices: {devices:?}");
    assert!(devices.cpu, "{devices:?}");
    assert_eq!(devices.neural_engine, devices.neural_engine_cores > 0, "{devices:?}");
}

#[test]
fn the_model_lists_its_inputs_and_outputs() {
    let model = model!(ComputeUnits::CpuOnly);
    let names = |features: &[coreml::Feature]| features.iter().map(|f| f.name.clone()).collect::<Vec<_>>();
    assert_eq!(names(model.inputs()), ["g", "x"]);
    assert_eq!(names(model.outputs()), ["s", "y"]);
    assert_eq!(model.inputs()[1], coreml::Feature { name: "x".into(), dtype: Dtype::Float16, shape: vec![1, 4, 64] });
    assert_eq!(model.outputs()[0], coreml::Feature { name: "s".into(), dtype: Dtype::Float32, shape: vec![1, 4] });
    assert_eq!(model.units(), ComputeUnits::CpuOnly);
}

#[test]
fn a_prediction_copies_nothing_when_types_and_layouts_match() {
    let model = model!(ComputeUnits::CpuOnly);
    let seen = predict_now(model, Options::new(), inputs);
    check_values(&seen, &G);
    assert_eq!(seen.report.copies(), 0, "{:#?}", seen.report);
    // memory of this library: page-aligned
    assert!(seen.report.outputs.iter().all(|h| h.page_aligned), "{:#?}", seen.report);
}

#[test]
fn the_neural_engine_mode_runs_and_agrees() {
    // on a machine without a Neural Engine, Core ML runs this on the CPU
    let model = model!(ComputeUnits::CpuAndNeuralEngine);
    let seen = predict_now(model, Options::new(), inputs);
    println!("{:#?}", seen.report);
    check_values(&seen, &G);
}

#[test]
fn a_float32_input_is_converted_and_reported() {
    let model = model!(ComputeUnits::CpuOnly);
    let seen = predict_now(model, Options::new(), || {
        let (_, g) = inputs()?;
        Ok((Array::from_f32(&x_values(), &[1, 4, 64])?, g))
    });
    check_values(&seen, &G);
    assert_eq!(seen.report.input("x").unwrap().copied, Copied::Converted);
    assert_eq!(seen.report.input("g").unwrap().copied, Copied::No);
    assert_eq!(seen.report.copies(), 1, "{:#?}", seen.report);
}

#[test]
fn a_view_is_made_contiguous_and_reported() {
    let model = model!(ComputeUnits::CpuOnly);
    let seen = predict_now(model, Options::new(), || {
        let (x, _) = inputs()?;
        // a broadcast: one value read four times
        let g = Array::from_f32(&[2.0], &[1, 1])?.broadcast_to(&[1, 4])?;
        Ok((x, g))
    });
    check_values(&seen, &[2.0; 4]);
    assert_eq!(seen.report.input("g").unwrap().copied, Copied::Contiguous);
    assert_eq!(seen.report.input("x").unwrap().copied, Copied::No);
}

#[test]
fn an_output_left_to_core_ml_is_copied_once_and_reported() {
    let model = model!(ComputeUnits::CpuOnly);
    let seen = predict_now(model, Options::new().backing("y", Backing::CoreMl), inputs);
    check_values(&seen, &G);
    assert_eq!(seen.report.output("y").unwrap().copied, Copied::CoreMlAllocated);
    assert_eq!(seen.report.output("s").unwrap().copied, Copied::No);
}

#[test]
fn memory_that_metal_refuses_is_copied_and_reported() {
    let model = model!(ComputeUnits::CpuOnly);
    let seen = predict_now(model, Options::new().backing("y", Backing::Misaligned), inputs);
    check_values(&seen, &G);
    let y = seen.report.output("y").unwrap();
    assert_eq!(y.copied, Copied::Refused, "{:#?}", seen.report);
    assert!(!y.page_aligned);
}

/// Predictions with one model on workers that do not outlive it, each dropped while the model is
/// kept: Core ML holds on to the inputs of a model's latest prediction from its second on, until
/// the next or until the model goes. Dropping such a worker used to wait for that, which with the
/// model still alive in the same thread was forever (#17).
fn one_model_on_short_lived_workers(units: ComputeUnits, model: Model) {
    for round in 0..4 {
        let worker = Worker::spawn("coreml short-lived").unwrap();
        let (clone, options) = (model.clone(), Options::new());
        let task = worker.spawn_task(Priority::Normal, move |cx| {
            let (x, g) = inputs()?;
            let mut outputs = clone.predict_now_with(cx, &[("x", &x), ("g", &g)], &options)?;
            Ok(Step::Done(read(&mut outputs)?))
        });
        check_values(&task.wait().unwrap(), &G);
        let (ended, has_ended) = channel::<()>();
        let dropper = thread::spawn(move || {
            drop(worker);
            let _ = ended.send(());
        });
        if has_ended.recv_timeout(Duration::from_secs(60)).is_err() {
            panic!("{units:?}: dropping the worker of prediction {round} did not return while the model lives");
        }
        dropper.join().unwrap();
    }
    // the model predicts on: what Core ML held of the last worker's inputs goes now
    let seen = predict_now(model.clone(), Options::new(), inputs);
    check_values(&seen, &G);
    drop(model);
}

#[test]
fn a_worker_is_dropped_while_its_model_lives_on() {
    let model = model!(ComputeUnits::CpuOnly);
    one_model_on_short_lived_workers(ComputeUnits::CpuOnly, model);
}

#[test]
fn outputs_outlive_the_model() {
    let model = model!(ComputeUnits::CpuOnly);
    let mut model = Some(model);
    let seen = on_worker(move |cx| {
        let model = model.take().unwrap();
        let (x, g) = inputs()?;
        let mut outputs = model.predict_now(cx, &[("x", &x), ("g", &g)])?;
        drop(model);
        drop((x, g));
        // the outputs' memory is the arrays' now
        let y = outputs.take("y")?.add(&Array::scalar(0.0f32)?)?;
        let s = outputs.take("s")?;
        drop(outputs);
        Ok(Seen { y: y.to_vec_f32()?, s: s.to_vec_f32()?, report: Report::default() })
    });
    check_values(&seen, &G);
}

#[test]
fn inputs_that_do_not_fit_are_errors() {
    let model = model!(ComputeUnits::CpuOnly);
    let errors = on_worker(move |cx| {
        let (x, g) = inputs()?;
        let wrong = Array::zeros(&[1, 4, 32], Dtype::Float16)?;
        let messages = [
            model.predict_now(cx, &[("x", &x)]).unwrap_err(),
            model.predict_now(cx, &[("x", &x), ("g", &g), ("z", &g)]).unwrap_err(),
            model.predict_now(cx, &[("x", &wrong), ("g", &g)]).unwrap_err(),
            model.predict_now(cx, &[("x", &x), ("x", &x), ("g", &g)]).unwrap_err(),
            model
                .predict_now_with(cx, &[("x", &x), ("g", &g)], &Options::new().backing("w", Backing::Host))
                .unwrap_err(),
        ];
        Ok(messages.map(|e| e.message().to_string()))
    });
    for (error, part) in errors.iter().zip(["not given", "no input", "shape", "twice", "no output"]) {
        assert!(error.contains(part), "{error:?} does not say {part:?}");
    }
}

#[test]
fn a_task_waits_for_a_prediction_and_reads_it_in_its_next_step() {
    let model = model!(ComputeUnits::CpuOnly);
    let worker = Worker::spawn("coreml wait").unwrap();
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
        let prediction = model.predict(cx, &[("x", &x), ("g", &g)])?;
        log.lock().unwrap().push("started".to_string());
        let wait = prediction.wait();
        pending = Some(prediction);
        Ok(Step::Wait(wait))
    });
    let seen = task.wait().unwrap();
    check_values(&seen, &G);
    assert_eq!(seen.report.copies(), 0, "{:#?}", seen.report);
    // woken only once Core ML had ended it
    assert_eq!(*steps.lock().unwrap(), ["started", "read, ended true"]);
    drop(worker);
}

#[test]
fn other_tasks_run_while_a_prediction_is_awaited() {
    let model = model!(ComputeUnits::CpuOnly);
    let worker = Worker::spawn("coreml beside").unwrap();
    let (started, has_started) = channel::<()>();
    let (go, gone) = channel::<()>();
    let mut pending: Option<Prediction> = None;
    let predicting = worker.spawn_task(Priority::Interactive, move |cx| {
        if let Some(prediction) = pending.take() {
            let mut outputs = prediction.finish(cx)?;
            return Ok(Step::Done(read(&mut outputs)?));
        }
        let (x, g) = inputs()?;
        let prediction = model.predict(cx, &[("x", &x), ("g", &g)])?;
        let wait = prediction.wait();
        pending = Some(prediction);
        started.send(()).unwrap();
        Ok(Step::Wait(wait))
    });
    has_started.recv().unwrap();
    // a task of the lowest priority: it runs although the interactive task has not ended, which
    // the order of priorities would not allow if that task were not waiting
    let background = worker.spawn_task(Priority::Background, move |_| {
        let _ = go.send(());
        Ok(Step::Done(()))
    });
    background.wait().unwrap();
    gone.recv().unwrap();
    check_values(&predicting.wait().unwrap(), &G);
}

#[test]
fn a_task_cancelled_while_its_prediction_runs_ends_and_lets_go_of_its_inputs() {
    let model = model!(ComputeUnits::CpuOnly);
    let worker = Worker::spawn("coreml cancel").unwrap();
    let (started, has_started) = channel::<()>();
    let (go, gone) = channel::<()>();
    let steps = Arc::new(AtomicUsize::new(0));
    let counted = steps.clone();
    let mut pending: Option<Prediction> = None;
    let task = worker.spawn_task(Priority::Normal, move |cx| {
        counted.fetch_add(1, Ordering::SeqCst);
        if pending.is_some() {
            return Ok(Step::Done(()));
        }
        let (x, g) = inputs()?;
        let prediction = model.predict(cx, &[("x", &x), ("g", &g)])?;
        let wait = prediction.wait();
        pending = Some(prediction);
        started.send(()).unwrap();
        // returns once a more urgent task is queued, which then keeps the worker busy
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
    // the task waits for Core ML, or has been woken and waits behind the held step: either way
    // it has no next step
    task.cancel();
    release.send(()).unwrap();
    held.wait().unwrap();
    let error = task.wait().unwrap_err();
    assert!(error.is_cancelled(), "{error}");
    assert_eq!(steps.load(Ordering::SeqCst), 1);
    // returns whether or not Core ML has let go of the inputs yet
    drop(worker);
}

#[test]
fn a_finish_before_the_end_is_an_error_or_the_outputs() {
    let model = model!(ComputeUnits::CpuOnly);
    let result = on_worker(move |cx| {
        let (x, g) = inputs()?;
        let prediction = model.predict(cx, &[("x", &x), ("g", &g)])?;
        let wait = prediction.wait();
        let ended = prediction.is_done();
        match prediction.finish(cx) {
            Ok(mut outputs) => Ok((ended, Some(read(&mut outputs)?), None)),
            Err(error) => {
                // wait for the end before the worker goes, as a task would
                while !wait.is_woken() {
                    thread::sleep(Duration::from_millis(1));
                }
                Ok((ended, None, Some(error.message().to_string())))
            }
        }
    });
    match result {
        (_, Some(seen), None) => check_values(&seen, &G),
        (false, None, Some(error)) => assert!(error.contains("not ended"), "{error}"),
        (ended, _, error) => panic!("ended {ended}, error {error:?}"),
    }
}

/// tools/make_coreml_model.py's functions.mlpackage, which it writes beside the test model.
fn functions_path() -> Option<PathBuf> {
    let path = model_path()?.with_file_name("functions.mlpackage");
    assert!(path.exists(), "{} does not exist: make the test models again", path.display());
    Some(path)
}

/// Function `$name` of the model with two functions, or a skip of the test: without the test
/// models, and before macOS 15, where a model's functions cannot be loaded by name.
macro_rules! function {
    ($name:expr) => {
        match functions_path().map(|path| Model::load_function(&path, $name, ComputeUnits::CpuOnly)) {
            Some(Ok(model)) => model,
            Some(Err(error)) if error.message().contains("need macOS 15") => {
                eprintln!("skipped: {error}");
                return;
            }
            Some(Err(error)) => panic!("{error}"),
            None => {
                eprintln!("skipped: MLX_RT_COREML_TEST_MODEL is not set");
                return;
            }
        }
    };
}

/// One prediction of a model with one input and one output, both read as Float32.
fn one_to_one(
    model: Model,
    input: &'static str,
    output: &'static str,
    values: Vec<f32>,
    shape: &'static [i32],
) -> Vec<f32> {
    on_worker(move |cx| {
        let dtype = model.inputs()[0].dtype;
        let array = Array::from_f32(&values, shape)?.astype(dtype)?;
        let mut outputs = model.predict_now(cx, &[(input, &array)])?;
        let got = outputs.take(output)?;
        assert_eq!(got.dtype(), Some(dtype));
        assert_eq!(got.shape(), shape);
        got.astype(Dtype::Float32)?.to_vec_f32()
    })
}

#[test]
fn each_function_of_a_model_has_its_own_inputs_and_outputs() {
    let scale = function!("scale");
    let shift = function!("shift");
    assert_eq!(scale.inputs(), [coreml::Feature { name: "x".into(), dtype: Dtype::Float16, shape: vec![1, 4, 64] }]);
    assert_eq!(scale.outputs(), [coreml::Feature { name: "y".into(), dtype: Dtype::Float16, shape: vec![1, 4, 64] }]);
    assert_eq!(shift.inputs(), [coreml::Feature { name: "a".into(), dtype: Dtype::Float32, shape: vec![1, 8] }]);
    assert_eq!(shift.outputs(), [coreml::Feature { name: "b".into(), dtype: Dtype::Float32, shape: vec![1, 8] }]);

    // both stay loaded and each computes its own function, whichever was loaded last
    let x = x_values();
    let a: Vec<f32> = (0..8).map(|k| k as f32 - 3.5).collect();
    let doubled: Vec<f32> = x.iter().map(|v| 2.0 * v).collect();
    let shifted: Vec<f32> = a.iter().map(|v| v + 1.0).collect();
    assert_eq!(one_to_one(shift.clone(), "a", "b", a.clone(), &[1, 8]), shifted);
    assert_eq!(one_to_one(scale.clone(), "x", "y", x.clone(), &[1, 4, 64]), doubled);
    assert_eq!(one_to_one(shift, "a", "b", a, &[1, 8]), shifted);

    // an input of the other function is not one of this function's
    let error = on_worker(move |cx| {
        let a = Array::zeros(&[1, 8], Dtype::Float32)?;
        Ok(scale.predict_now(cx, &[("a", &a)]).map(|_| ()).unwrap_err().to_string())
    });
    assert!(error.contains('a'), "{error}");
}

#[test]
fn load_gives_the_default_function_of_a_model_with_several() {
    let by_name = function!("scale");
    let default = Model::load(functions_path().unwrap(), ComputeUnits::CpuOnly).unwrap();
    assert_eq!(default.inputs(), by_name.inputs());
    assert_eq!(default.outputs(), by_name.outputs());
    let x = x_values();
    let doubled: Vec<f32> = x.iter().map(|v| 2.0 * v).collect();
    assert_eq!(one_to_one(default, "x", "y", x, &[1, 4, 64]), doubled);
}

#[test]
fn a_function_the_model_does_not_have_is_an_error() {
    let Some(path) = functions_path() else {
        eprintln!("skipped: MLX_RT_COREML_TEST_MODEL is not set");
        return;
    };
    for units in [ComputeUnits::CpuOnly, ComputeUnits::CpuAndNeuralEngine] {
        let error = Model::load_function(&path, "absent", units).map(|_| ()).unwrap_err().to_string();
        assert!(error.contains("function absent of"), "{error}");
    }
    // a name with a zero byte never reaches Core ML
    let error = Model::load_function(&path, "sca\0le", ComputeUnits::CpuOnly).map(|_| ()).unwrap_err().to_string();
    assert!(error.contains("zero byte"), "{error}");
    // and a model with one function has no function of another name
    let error = Model::load_function(model_path().unwrap(), "scale", ComputeUnits::CpuOnly).map(|_| ()).unwrap_err();
    assert!(error.message().contains("function scale of"), "{error}");
}

#[test]
#[ignore = "needs a Neural Engine: run with --ignored ane_ on Apple silicon outside a virtual machine"]
fn ane_the_neural_engine_is_there() {
    let devices = coreml::devices().unwrap();
    println!("Core ML devices: {devices:?}");
    assert!(devices.neural_engine && devices.neural_engine_cores > 0, "{devices:?}");
}

#[test]
#[ignore = "needs a Neural Engine: run with --ignored ane_ on Apple silicon outside a virtual machine"]
fn ane_predictions_on_the_neural_engine_agree_with_the_reference() {
    // one model across predictions on short-lived workers: from its second prediction on, Core ML
    // keeps the inputs of the latest one while the model lives, and the workers end all the same
    let model = model!(ComputeUnits::CpuAndNeuralEngine);
    for options in [Options::new(), Options::new().backing("y", Backing::CoreMl)] {
        let seen = predict_now(model.clone(), options.clone(), inputs);
        println!("{options:?}: {:#?}", seen.report);
        check_values(&seen, &G);
    }
    one_model_on_short_lived_workers(ComputeUnits::CpuAndNeuralEngine, model.clone());
    let mut pending: Option<Prediction> = None;
    let worker = Worker::spawn("ane").unwrap();
    let task = worker.spawn_task(Priority::Interactive, move |cx| {
        if let Some(prediction) = pending.take() {
            return Ok(Step::Done(read(&mut prediction.finish(cx)?)?));
        }
        let (x, g) = inputs()?;
        let prediction = model.predict(cx, &[("x", &x), ("g", &g)])?;
        let wait = prediction.wait();
        pending = Some(prediction);
        Ok(Step::Wait(wait))
    });
    let seen = task.wait().unwrap();
    println!("asynchronous: {:#?}", seen.report);
    check_values(&seen, &G);
}
