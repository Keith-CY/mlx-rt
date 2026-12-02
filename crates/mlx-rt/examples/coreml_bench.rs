//! Measurements for `mlx_rt::coreml`: what handing memory over saves, what loading and the first
//! prediction cost, and what a model on the Neural Engine does to MLX's GPU work beside it.
//!
//! Not run in CI, whose machine has no Neural Engine; the results belong to a machine and a day.
//! On an Apple-silicon Mac that is doing nothing else:
//!
//! ```sh
//! python -m venv cm && cm/bin/pip install coremltools==8.3.0 numpy==1.26.4
//! cm/bin/python tools/make_coreml_model.py target/coreml --encoder
//! cargo build --release -p mlx-rt --example coreml_bench
//! B=target/release/examples/coreml_bench
//! $B wrap                                            > coreml.jsonl
//! $B load    --model target/coreml/encoder.mlpackage >> coreml.jsonl
//! $B predict --model target/coreml/encoder.mlpackage >> coreml.jsonl
//! $B beside  --model target/coreml/encoder.mlpackage >> coreml.jsonl
//! ```
//!
//! Every line is a JSON record. Times are in milliseconds: medians, with the 95th percentile where
//! there are enough samples.
//!
//! - `wrap`: for 1, 4, 16, 64 and 256 MB, a CPU `memcpy`, a conversion on the GPU (Float32 to
//!   Float16, what a converted input costs), MLX taking page-aligned memory without a copy, and
//!   MLX copying memory that is not page-aligned. The difference is what the hand-over saves.
//! - `load`: a load from a path Core ML has not seen (the model is copied to a new directory each
//!   time, since Core ML caches its specialization by path) and from one it has, for each compute
//!   unit.
//! - `predict`: the first prediction after a load and the steady state, for each compute unit,
//!   with outputs in memory of this library or left to Core ML, and with a Float16 input read in
//!   place or a Float32 input converted first.
//! - `beside`: a decode-like step on the GPU (a chain of matrix-vector products over about 1 GB of
//!   Float16 weights, memory-bound as a decode step is) alone, then with the encoder predicting in
//!   a loop at the same priority, on the CPU and Neural Engine, on the same worker through
//!   `Step::Wait` and on a worker of its own; and the encoder's own time alone and beside the
//!   decode (on the same worker that is the time until the worker reads the prediction).
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use mlx_rt::coreml::{Backing, ComputeUnits, Model, Options, Prediction};
use mlx_rt::{page_size, random, Array, Dtype, Priority, Result, Step, Task, Worker};

const UNITS: [ComputeUnits; 2] = [ComputeUnits::CpuOnly, ComputeUnits::CpuAndNeuralEngine];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let what = args.first().map(String::as_str).unwrap_or("");
    let model = args.windows(2).find(|w| w[0] == "--model").map(|w| PathBuf::from(&w[1]));
    let reps = args.windows(2).find(|w| w[0] == "--reps").and_then(|w| w[1].parse().ok()).unwrap_or(30usize);
    let devices = mlx_rt::coreml::devices().expect("devices");
    println!("{{\"record\":\"settings\",\"what\":\"{what}\",\"reps\":{reps},\"devices\":\"{devices:?}\"}}");
    let result = match (what, model) {
        ("wrap", _) => wrap(reps),
        ("load", Some(model)) => load(&model, reps.min(10)),
        ("predict", Some(model)) => predict(&model, reps),
        ("beside", Some(model)) => beside(&model, reps),
        _ => {
            eprintln!("usage: coreml_bench wrap | load | predict | beside --model <encoder.mlpackage> [--reps N]");
            std::process::exit(2);
        }
    };
    if let Err(error) = result {
        eprintln!("coreml_bench: {error}");
        std::process::exit(1);
    }
}

/// Milliseconds since `start`.
fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

/// The median and the 95th percentile of `samples`.
fn stats(mut samples: Vec<f64>) -> (f64, f64) {
    samples.sort_by(f64::total_cmp);
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
    (at(0.5), at(0.95))
}

fn record(name: &str, fields: &str, samples: Vec<f64>) {
    let n = samples.len();
    let (median, p95) = stats(samples);
    println!("{{\"record\":\"{name}\",{fields},\"n\":{n},\"median_ms\":{median:.4},\"p95_ms\":{p95:.4}}}");
}

/// Page-aligned memory of whole pages, freed on drop.
struct Pages {
    base: *mut u8,
    layout: std::alloc::Layout,
}

unsafe impl Send for Pages {}

impl Pages {
    fn new(bytes: usize) -> Pages {
        let size = bytes.div_ceil(page_size()) * page_size() + page_size();
        let layout = std::alloc::Layout::from_size_align(size, page_size()).unwrap();
        let base = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!base.is_null(), "allocating {size} bytes");
        Pages { base, layout }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.base, self.layout) };
    }
}

fn wrap(reps: usize) -> Result<()> {
    for mb in [1usize, 4, 16, 64, 256] {
        let bytes = mb << 20;
        let floats = (bytes / 4) as i32;
        let fields = format!("\"mb\":{mb}");
        let source = Pages::new(bytes);
        let target = Pages::new(bytes);
        let mut samples = Vec::new();
        for _ in 0..reps {
            let start = Instant::now();
            unsafe { std::ptr::copy_nonoverlapping(source.base, target.base, bytes) };
            samples.push(ms(start));
        }
        record("memcpy", &fields, samples);

        let x = random::uniform(&[floats], Dtype::Float32, -1.0, 1.0, None)?;
        x.eval()?;
        let mut samples = Vec::new();
        for _ in 0..reps {
            let start = Instant::now();
            x.astype(Dtype::Float16)?.eval()?;
            samples.push(ms(start));
        }
        record("gpu_convert_f32_to_f16", &fields, samples);

        for (name, offset) in [("wrap_page_aligned", 0usize), ("wrap_off_page", 64)] {
            let mut samples = Vec::new();
            let mut copied = false;
            for _ in 0..reps {
                let pages = Pages::new(bytes);
                let data = unsafe { pages.base.add(offset) };
                let start = Instant::now();
                let (array, was_copied) =
                    unsafe { Array::from_external(data, bytes, &[floats], Dtype::Float32, move || drop(pages))? };
                array.eval()?;
                samples.push(ms(start));
                copied = was_copied;
            }
            record(name, &format!("{fields},\"copied\":{copied}"), samples);
        }
    }
    Ok(())
}

fn units_name(units: ComputeUnits) -> &'static str {
    match units {
        ComputeUnits::CpuOnly => "cpu",
        ComputeUnits::CpuAndNeuralEngine => "cpu_and_ne",
    }
}

/// The model compiled once into a temporary directory, so that loads measure loading.
fn compiled(model: &Path, tag: &str) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("coreml_bench-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| mlx_rt::Error::new(e.to_string()))?;
    let path = dir.join("model.mlmodelc");
    mlx_rt::coreml::compile(model, &path)?;
    Ok(path)
}

fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    let status = std::process::Command::new("cp").arg("-R").arg(from).arg(to).status();
    match status {
        Ok(status) if status.success() => Ok(()),
        _ => Err(mlx_rt::Error::new(format!("copying {} failed", from.display()))),
    }
}

fn load(model: &Path, reps: usize) -> Result<()> {
    let start = Instant::now();
    let path = compiled(model, "load")?;
    record("compile", "\"units\":\"none\"", vec![ms(start)]);
    for units in UNITS {
        let fields = format!("\"units\":\"{}\"", units_name(units));
        let mut fresh = Vec::new();
        for n in 0..reps {
            let copy = path.with_file_name(format!("fresh-{}-{n}.mlmodelc", units_name(units)));
            copy_dir(&path, &copy)?;
            let start = Instant::now();
            drop(Model::load(&copy, units)?);
            fresh.push(ms(start));
            let _ = std::fs::remove_dir_all(&copy);
        }
        record("load_new_path", &fields, fresh);
        let mut cached = Vec::new();
        for _ in 0..reps {
            let start = Instant::now();
            drop(Model::load(&path, units)?);
            cached.push(ms(start));
        }
        record("load_cached", &fields, cached);
    }
    Ok(())
}

/// The encoder's input, Float16 or Float32.
fn features(model: &Model, dtype: Dtype) -> Result<Array> {
    let feature = &model.inputs()[0];
    let x = random::normal(&feature.shape, Dtype::Float32, 0.0, 1.0, None)?.astype(dtype)?;
    x.eval()?;
    Ok(x)
}

fn predict(model: &Path, reps: usize) -> Result<()> {
    let path = compiled(model, "predict")?;
    let worker = Worker::spawn("coreml_bench")?;
    for units in UNITS {
        for (backing, input) in
            [(Backing::Host, Dtype::Float16), (Backing::CoreMl, Dtype::Float16), (Backing::Host, Dtype::Float32)]
        {
            let loaded = Model::load(&path, units)?;
            let fields =
                format!("\"units\":\"{}\",\"backing\":\"{backing:?}\",\"input\":\"{input:?}\"", units_name(units));
            let task = worker.spawn_task(Priority::Normal, move |cx| {
                let x = features(&loaded, input)?;
                let name = loaded.inputs()[0].name.clone();
                let mut options = Options::new();
                for output in loaded.outputs() {
                    options = options.backing(&output.name, backing);
                }
                let mut first = (0.0, String::new());
                let mut samples = Vec::new();
                for n in 0..=reps {
                    let start = Instant::now();
                    let mut outputs = loaded.predict_now_with(cx, &[(&name, &x)], &options)?;
                    for output in loaded.outputs() {
                        outputs.take(&output.name)?.eval()?;
                    }
                    if n == 0 {
                        // a string inside the JSON record
                        first = (ms(start), format!("{:?}", outputs.report()).replace('"', "'"));
                    } else {
                        samples.push(ms(start));
                    }
                }
                Ok(Step::Done((first, samples)))
            });
            let ((first, report), steady) = task.wait()?;
            record("predict_first", &format!("{fields},\"report\":\"{report}\""), vec![first]);
            record("predict_steady", &fields, steady);
        }
    }
    Ok(())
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

fn beside(model: &Path, reps: usize) -> Result<()> {
    let path = compiled(model, "beside")?;
    let worker = Worker::spawn("coreml_bench")?;
    let other = Worker::spawn("coreml_bench encoder")?;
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
    let encoder = |on: &Worker, units: ComputeUnits, stop: Arc<AtomicBool>, limit: usize| -> Result<Task<Vec<f64>>> {
        let loaded = Model::load(&path, units)?;
        let mut pending: Option<(Prediction, Instant)> = None;
        let mut x = None;
        let mut samples = Vec::new();
        // the decode's priority: a task of a lower one starts no step while the decode has steps to
        // run, so it would start one prediction and read it only after the decode had ended
        Ok(on.spawn_task(Priority::Interactive, move |cx| {
            if let Some((prediction, start)) = pending.take() {
                let mut outputs = prediction.finish(cx)?;
                outputs.take(&loaded.outputs()[0].name)?.eval()?;
                samples.push(ms(start));
                if stop.load(Ordering::SeqCst) || samples.len() >= limit {
                    return Ok(Step::Done(std::mem::take(&mut samples)));
                }
            }
            if x.is_none() {
                x = Some(cx.own(features(&loaded, Dtype::Float16)?));
            }
            let name = loaded.inputs()[0].name.clone();
            let input = cx.with(x.as_ref().unwrap(), |x| Ok(x.clone()))?;
            let start = Instant::now();
            let prediction = loaded.predict(cx, &[(&name, &input)])?;
            let wait = prediction.wait();
            pending = Some((prediction, start));
            Ok(Step::Wait(wait))
        }))
    };
    decode("\"beside\":\"nothing\"")?;
    for units in UNITS {
        let alone = encoder(&worker, units, Arc::new(AtomicBool::new(false)), reps)?.wait()?;
        record("encoder", &format!("\"units\":\"{}\",\"beside\":\"nothing\"", units_name(units)), alone);
        // on the decode's worker, a prediction is read at the step after the decode step it ran
        // beside, so the encoder's time is the decode's; on a worker of its own, it is the encoder's
        for (on, place) in [(&worker, "same"), (&other, "other")] {
            let stop = Arc::new(AtomicBool::new(false));
            let running = encoder(on, units, stop.clone(), usize::MAX)?;
            decode(&format!("\"beside\":\"{}\",\"worker\":\"{place}\"", units_name(units)))?;
            stop.store(true, Ordering::SeqCst);
            let fields = format!("\"units\":\"{}\",\"beside\":\"decode\",\"worker\":\"{place}\"", units_name(units));
            record("encoder", &fields, running.wait()?);
        }
    }
    Ok(())
}
