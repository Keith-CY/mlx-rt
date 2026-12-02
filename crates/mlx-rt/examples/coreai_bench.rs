//! Measurements for `mlx_rt::coreai`, beside the same model through `mlx_rt::coreml`: what loading
//! and the first inference cost, the steady state, and what an inference on the Neural Engine
//! does to MLX's GPU work beside it.
//!
//! Not run in CI, whose virtual machine has no Neural Engine (and whose Core AI reports the CPU
//! alone); the results belong to a machine and a day. On an Apple-silicon Mac with macOS 27 that
//! is doing nothing else:
//!
//! ```sh
//! python3 -m venv ca && ca/bin/pip install coreai-core==1.0.0 numpy==2.5.5
//! ca/bin/python tools/make_coreai_model.py target/coreai --encoder
//! python3 -m venv cm && cm/bin/pip install coremltools==8.3.0 numpy==1.26.4
//! cm/bin/python tools/make_coreml_model.py target/coreml --encoder
//! cargo build --release -p mlx-rt --features coreai --example coreai_bench
//! B=target/release/examples/coreai_bench
//! M="--aimodel target/coreai/encoder.aimodel --mlpackage target/coreml/encoder.mlpackage"
//! $B load    $M  > coreai.jsonl
//! $B predict $M >> coreai.jsonl
//! $B beside  $M >> coreai.jsonl
//! ```
//!
//! Every line is a JSON record. Times are in milliseconds: medians, with the 95th percentile where
//! there are enough samples. "Paths" are `coreai_cpu` (Core AI, CPU only, `run`), `coreai_gpu` and
//! `coreai_ne` (Core AI, the GPU or the Neural Engine preferred, encoded on the worker's queue),
//! `coreml_cpu` and `coreml_cpu_and_ne`.
//!
//! - `load`: Core AI's first load of a model at a path it has not seen (the `.aimodel` is copied to
//!   a new directory each time; Core AI specializes and caches), and a load of a path it has; the
//!   same for Core ML (compiled once ahead).
//! - `predict`: the first inference after a load and the steady state, for each path, with the
//!   report of what was copied, and how long the call that starts an inference blocks the worker
//!   (`predict_call`).
//! - `beside`: a decode-like step on the GPU (a chain of matrix-vector products over about 1 GB of
//!   Float16 weights) alone, then with the encoder running in a loop through `Step::Wait`, at the
//!   decode's priority, on the decode's worker and on a worker of its own (`"worker"`), for each
//!   path; and the encoder's own time alone and beside the decode. On the decode's worker an
//!   inference is read at the step after the decode step it ran beside, so the encoder's time
//!   there is the decode's.
//!
//! Besides the numbers, a trace in Instruments (the Core AI instrument and Metal System Trace)
//! during `predict` shows the copies inside Core AI and which queue its GPU work goes to: the open
//! questions of docs/design.md, milestone 7.
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use mlx_rt::{coreai, coreml, random, Array, Dtype, Priority, Result, Step, Task, Worker};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    AiCpu,
    AiGpu,
    AiNe,
    MlCpu,
    MlCpuAndNe,
}

const PATHS: [Route; 5] = [Route::AiCpu, Route::AiGpu, Route::AiNe, Route::MlCpu, Route::MlCpuAndNe];

impl Route {
    fn name(self) -> &'static str {
        match self {
            Route::AiCpu => "coreai_cpu",
            Route::AiGpu => "coreai_gpu",
            Route::AiNe => "coreai_ne",
            Route::MlCpu => "coreml_cpu",
            Route::MlCpuAndNe => "coreml_cpu_and_ne",
        }
    }
}

struct Files {
    aimodel: PathBuf,
    mlmodelc: PathBuf,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let what = args.first().map(String::as_str).unwrap_or("");
    let arg = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
    let reps = arg("--reps").and_then(|r| r.parse().ok()).unwrap_or(30usize);
    let units = coreai::units().map(|u| format!("{u:?}")).unwrap_or_else(|e| e.message().to_string());
    let devices = coreml::devices().map(|d| format!("{d:?}")).unwrap_or_default();
    println!(
        "{{\"record\":\"settings\",\"what\":\"{what}\",\"reps\":{reps},\"coreai_units\":\"{units}\",\"coreml_devices\":\"{devices}\"}}"
    );
    let (Some(aimodel), Some(mlpackage)) = (arg("--aimodel"), arg("--mlpackage")) else {
        eprintln!("usage: coreai_bench load | predict | beside --aimodel <encoder.aimodel> --mlpackage <encoder.mlpackage> [--reps N]");
        std::process::exit(2);
    };
    let result = compiled(Path::new(&mlpackage)).and_then(|mlmodelc| {
        let files = Files { aimodel: PathBuf::from(aimodel), mlmodelc };
        match what {
            "load" => load(&files, reps.min(10)),
            "predict" => predict(&files, reps),
            "beside" => beside(&files, reps),
            _ => Err(mlx_rt::Error::new(format!("unknown measurement {what:?}"))),
        }
    });
    if let Err(error) = result {
        eprintln!("coreai_bench: {error}");
        std::process::exit(1);
    }
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

fn stats(mut samples: Vec<f64>) -> (f64, f64) {
    samples.sort_by(f64::total_cmp);
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
    (at(0.5), at(0.95))
}

fn record(name: &str, fields: &str, samples: Vec<f64>) {
    let n = samples.len();
    if n == 0 {
        return;
    }
    let (median, p95) = stats(samples);
    println!("{{\"record\":\"{name}\",{fields},\"n\":{n},\"median_ms\":{median:.4},\"p95_ms\":{p95:.4}}}");
}

fn scratch(tag: &str) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("coreai_bench-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| mlx_rt::Error::new(e.to_string()))?;
    Ok(dir)
}

/// The Core ML model compiled once, so that loads measure loading.
fn compiled(mlpackage: &Path) -> Result<PathBuf> {
    let path = scratch("coreml")?.join("model.mlmodelc");
    coreml::compile(mlpackage, &path)?;
    Ok(path)
}

fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    let status = std::process::Command::new("cp").arg("-R").arg(from).arg(to).status();
    match status {
        Ok(status) if status.success() => Ok(()),
        _ => Err(mlx_rt::Error::new(format!("copying {} failed", from.display()))),
    }
}

/// A model loaded for one path: a Core AI function or a Core ML model.
#[derive(Clone)]
enum Loaded {
    CoreAi(coreai::Function),
    CoreMl(coreml::Model),
}

fn load_path(files: &Files, path: Route, at: Option<&Path>) -> Result<Loaded> {
    Ok(match path {
        Route::AiCpu | Route::AiGpu | Route::AiNe => {
            let units = match path {
                Route::AiGpu => coreai::ComputeUnits::PreferGpu,
                Route::AiNe => coreai::ComputeUnits::PreferNeuralEngine,
                _ => coreai::ComputeUnits::CpuOnly,
            };
            Loaded::CoreAi(coreai::Model::load(at.unwrap_or(&files.aimodel), units)?.function("main")?)
        }
        Route::MlCpu | Route::MlCpuAndNe => {
            let units = if path == Route::MlCpu {
                coreml::ComputeUnits::CpuOnly
            } else {
                coreml::ComputeUnits::CpuAndNeuralEngine
            };
            Loaded::CoreMl(coreml::Model::load(at.unwrap_or(&files.mlmodelc), units)?)
        }
    })
}

fn load(files: &Files, reps: usize) -> Result<()> {
    let dir = scratch("load")?;
    for path in PATHS {
        let fields = format!("\"path\":\"{}\"", path.name());
        let source = match path {
            Route::AiCpu | Route::AiGpu | Route::AiNe => &files.aimodel,
            _ => &files.mlmodelc,
        };
        let extension = source.extension().and_then(|e| e.to_str()).unwrap_or("model");
        let mut fresh = Vec::new();
        for n in 0..reps {
            let copy = dir.join(format!("fresh-{}-{n}.{extension}", path.name()));
            copy_dir(source, &copy)?;
            let start = Instant::now();
            drop(load_path(files, path, Some(&copy))?);
            fresh.push(ms(start));
            let _ = std::fs::remove_dir_all(&copy);
        }
        record("load_new_path", &fields, fresh);
        let mut cached = Vec::new();
        for _ in 0..reps {
            let start = Instant::now();
            drop(load_path(files, path, None)?);
            cached.push(ms(start));
        }
        record("load_cached", &fields, cached);
    }
    Ok(())
}

fn input_shape(loaded: &Loaded) -> Result<(String, Vec<i32>)> {
    Ok(match loaded {
        Loaded::CoreAi(f) => (f.inputs()[0].name.clone(), f.inputs()[0].fixed_shape()?),
        Loaded::CoreMl(m) => (m.inputs()[0].name.clone(), m.inputs()[0].shape.clone()),
    })
}

fn output_name(loaded: &Loaded) -> String {
    match loaded {
        Loaded::CoreAi(f) => f.outputs()[0].name.clone(),
        Loaded::CoreMl(m) => m.outputs()[0].name.clone(),
    }
}

/// The encoder's input, Float16.
fn features(loaded: &Loaded) -> Result<(String, Array)> {
    let (name, shape) = input_shape(loaded)?;
    let x = random::normal(&shape, Dtype::Float32, 0.0, 1.0, None)?.astype(Dtype::Float16)?;
    x.eval()?;
    Ok((name, x))
}

/// An inference running outside the worker.
enum Running {
    CoreAi(coreai::Prediction),
    CoreMl(coreml::Prediction),
}

impl Running {
    fn wait(&self) -> mlx_rt::Wait {
        match self {
            Running::CoreAi(p) => p.wait(),
            Running::CoreMl(p) => p.wait(),
        }
    }

    /// The first output, and the report as text.
    fn finish(self, cx: &mut mlx_rt::Cx<'_>, output: &str) -> Result<(Array, String)> {
        match self {
            Running::CoreAi(p) => {
                let mut outputs = p.finish(cx)?;
                Ok((outputs.take(output)?, format!("{:?}", outputs.report())))
            }
            Running::CoreMl(p) => {
                let mut outputs = p.finish(cx)?;
                Ok((outputs.take(output)?, format!("{:?}", outputs.report())))
            }
        }
    }
}

fn start(loaded: &Loaded, cx: &mut mlx_rt::Cx<'_>, name: &str, x: &Array) -> Result<Running> {
    Ok(match loaded {
        Loaded::CoreAi(f) if f.model().units().is_ordered_only() => {
            Running::CoreAi(f.predict_ordered(cx, &[(name, x)], &[])?)
        }
        Loaded::CoreAi(f) => Running::CoreAi(f.predict(cx, &[(name, x)], &[])?),
        Loaded::CoreMl(m) => Running::CoreMl(m.predict(cx, &[(name, x)])?),
    })
}

/// Runs the encoder `reps + 1` times in a row through `Step::Wait`, on its own: the first time and
/// the steady state.
fn predict(files: &Files, reps: usize) -> Result<()> {
    let worker = Worker::spawn("coreai_bench")?;
    for path in PATHS {
        let loaded = match load_path(files, path, None) {
            Ok(loaded) => loaded,
            Err(error) => {
                println!(
                    "{{\"record\":\"skipped\",\"path\":\"{}\",\"error\":\"{}\"}}",
                    path.name(),
                    error.message().replace('"', "'")
                );
                continue;
            }
        };
        let task = encoder_task(&worker, loaded, Arc::new(AtomicBool::new(false)), reps + 1, true)?;
        let (samples, report, starts) = task.wait()?;
        let fields = format!("\"path\":\"{}\"", path.name());
        record(
            "predict_first",
            &format!("{fields},\"report\":\"{}\"", report.replace('"', "'")),
            samples[..1].to_vec(),
        );
        record("predict_steady", &fields, samples[1..].to_vec());
        record("predict_call", &fields, starts[1..].to_vec());
    }
    Ok(())
}

/// The time of each inference, the first report, and how long each call that started one took.
type EncoderRun = (Vec<f64>, String, Vec<f64>);

/// The encoder in a loop on `worker`, each inference awaited with `Step::Wait`, until `stop` or
/// `limit` inferences: the time of each, the first report, and how long the call that starts each
/// one blocked the worker.
fn encoder_task(
    worker: &Worker,
    loaded: Loaded,
    stop: Arc<AtomicBool>,
    limit: usize,
    first_report: bool,
) -> Result<Task<EncoderRun>> {
    let output = output_name(&loaded);
    let mut pending: Option<(Running, Instant)> = None;
    let mut x = None;
    let mut samples = Vec::new();
    let mut starts = Vec::new();
    let mut report = String::new();
    // the decode's priority: a task of a lower one starts no step while the decode has steps to
    // run, so it would start one inference and read it only after the decode had ended
    Ok(worker.spawn_task(Priority::Interactive, move |cx| {
        if let Some((running, start)) = pending.take() {
            let (y, text) = running.finish(cx, &output)?;
            y.eval()?;
            samples.push(ms(start));
            if first_report && report.is_empty() {
                report = text;
            }
            if stop.load(Ordering::SeqCst) || samples.len() >= limit {
                return Ok(Step::Done((
                    std::mem::take(&mut samples),
                    std::mem::take(&mut report),
                    std::mem::take(&mut starts),
                )));
            }
        }
        if x.is_none() {
            x = Some(cx.own(features(&loaded)?));
        }
        let (name, input) = cx.with(x.as_ref().unwrap(), |(n, x)| Ok((n.clone(), x.clone())))?;
        let start = Instant::now();
        let running = self::start(&loaded, cx, &name, &input)?;
        starts.push(ms(start));
        let wait = running.wait();
        pending = Some((running, start));
        Ok(Step::Wait(wait))
    }))
}

/// A step shaped like a decode step: a chain of matrix-vector products over `weights`.
fn decode_step(weights: &[Array], x: &Array) -> Result<Array> {
    let mut h = x.clone();
    for w in weights {
        h = h.matmul(w)?.tanh()?;
    }
    h.eval()?;
    Ok(h)
}

fn beside(files: &Files, reps: usize) -> Result<()> {
    let worker = Worker::spawn("coreai_bench")?;
    let other = Worker::spawn("coreai_bench encoder")?;
    // 32 layers of 4096 x 4096 Float16: 1 GB read per step
    let weights = worker.own(|| {
        let weights = (0..32)
            .map(|_| random::normal(&[4096, 4096], Dtype::Float16, 0.0, 0.02, None))
            .collect::<Result<Vec<_>>>()?;
        mlx_rt::eval_all(&weights.iter().collect::<Vec<_>>())?;
        Ok(weights)
    })?;
    let decode = |fields: &str| -> Result<()> {
        let weights = weights.clone();
        let mut samples = Vec::new();
        let mut n = 0;
        let task = worker.spawn_task(Priority::Interactive, move |cx| {
            let start = Instant::now();
            cx.with(&weights, |w| {
                let x = Array::ones(&[1, 4096], Dtype::Float16)?;
                decode_step(w, &x).map(drop)
            })?;
            samples.push(ms(start));
            n += 1;
            Ok(if n < reps { Step::More } else { Step::Done(std::mem::take(&mut samples)) })
        });
        record("decode_step", fields, task.wait()?);
        Ok(())
    };
    decode("\"beside\":\"nothing\"")?;
    for path in PATHS {
        let loaded = match load_path(files, path, None) {
            Ok(loaded) => loaded,
            Err(_) => continue,
        };
        let (alone, _, _) =
            encoder_task(&worker, loaded.clone(), Arc::new(AtomicBool::new(false)), reps, false)?.wait()?;
        record("encoder", &format!("\"path\":\"{}\",\"beside\":\"nothing\"", path.name()), alone);
        for (on, place) in [(&worker, "same"), (&other, "other")] {
            let stop = Arc::new(AtomicBool::new(false));
            let running = encoder_task(on, loaded.clone(), stop.clone(), usize::MAX, false)?;
            decode(&format!("\"beside\":\"{}\",\"worker\":\"{place}\"", path.name()))?;
            stop.store(true, Ordering::SeqCst);
            let (with, _, _) = running.wait()?;
            let fields = format!("\"path\":\"{}\",\"beside\":\"decode\",\"worker\":\"{place}\"", path.name());
            record("encoder", &fields, with);
        }
    }
    Ok(())
}
