# Guide: Core ML models for the Neural Engine as data-only packages

`mlx_rt::coreml` runs a Core ML model from a worker's step on MLX arrays (the module's documentation, and
milestone 6 in [design.md](design.md)). This guide is about what an engine puts around that: preparing a model
for the Neural Engine, shipping it apart from the engine as a directory of data, checking that directory before
use, running it beside a language model on the GPU, comparing its answers with the MLX path, and going back to
MLX when anything is wrong. mlx-rt defines no package format and has no code that reads one: the manifest and
the checks below are an example to adapt. The Rust shown here was compiled and run against the library, with a
test model too small to reach the Neural Engine; it is not part of the crate.

## When it is worth it

The Neural Engine suits the parts of a pipeline that run one fixed graph on inputs of a known size: an encoder
that turns a sequence into one vector, an audio encoder over a window of frames, a vision tower over a fixed
number of patches, a small head beside a larger model. It does not suit autoregressive decoding with a cache
that grows: the bridge takes multi-arrays of fixed shape, without flexible shapes or Core ML's state
(`MLState`), so a decode loop would pass its whole cache in and out, at a fixed size, at every step.

What it buys is the GPU. While Core ML works, the step that started the prediction waits outside the worker's
lines (`Step::Wait`) and the worker runs other tasks' steps: the language model keeps decoding. In this
repository's first measurements (one M6 with 32 GB; an encoder-shaped stack of 12 blocks on Float16 [1, 512, 1,
128]) a prediction took 0.80 ms on the Neural Engine against 2.41 ms on the CPU.

What it costs:

- **The first load.** Core ML specializes a model for the device the first time it is loaded with a
  configuration, and keeps the result by path. For that encoder (50 MB of weights) that took 431 ms for the
  Neural Engine, against 8.9 ms from a path loaded before. Larger models take longer, and each function of a
  model is specialized apart.
- **Fixed shapes.** Every input size served this way is a bucket exported ahead of time; a larger input goes to
  MLX.
- **Memory bandwidth.** The Neural Engine reads its weights from the same memory as the GPU. In the same
  measurements, the encoder predicting in a loop on a worker of its own made a decode step about 55% longer; one
  prediction per decode step, on the decode's worker, cost it 8 to 10%.
- **A second implementation.** The Core ML graph and the MLX model compute the same function from the same
  weights, and only a test says that they still do.

A model that is too small, or partly Float32, may not reach the Neural Engine at all: the five operations of
this repository's test model run on the CPU under either setting. `swift tools/coreml_compute_plan.swift
<model>` prints where Core ML plans to run each operation. Without a Neural Engine (in a virtual machine, for
instance) Core ML runs everything on the CPU and does not say so; `coreml::devices()` says whether there is one.

## Preparing the model

**What goes in the graph.** Keep in MLX what the Neural Engine gains nothing from: tokenization, the lookup in
the vocabulary's table, anything that depends on the input's true length. The graph takes the embedded sequence,
already padded, with its masks. Both paths then read the same table from the same checkpoint.

**Fixed shapes, one function per size.** Convert the encoder once per size bucket and save the conversions as
the functions of one model: with coremltools, `MultiFunctionDescriptor.add_function` for each conversion and
then `save_multifunction` (`save_functions` in `tools/make_coreml_model.py` is a complete example). Weights the
functions share are stored once: for the model this guide's code ran against, the package with two functions is
the size of either part. A model with several functions needs macOS 15, to make and to load: before it
`Model::load_function` is an error, one of the reasons to fall back. Choose the buckets from the sizes the
engine sees: a bucket costs its full size whatever the input's length, and each costs a first load.

**Element types.** The bridge takes Float16, Float32, Float64 and Int32. An input is read in place only if the
MLX array has the input's element type, so declare the model's inputs and outputs as Float16, which the Neural
Engine computes in, and make the arrays Float16 in MLX. A Float32 array given to a Float16 input is converted
once, on the GPU, and reported (`Copied::Converted`).

**Compiled or not.** `Model::load` takes a compiled model (`.mlmodelc`), or a `.mlpackage` that it compiles
first into a temporary directory. Ship the compiled form, made where the package is built (`coreml::compile`):
the files the manifest lists are then the files Core ML reads.

**The first load.** Compiling ahead does not remove the specialization for the device, which happens on the
machine that runs the model and is kept by the system, by path:

- Load from a path that is the same at every start. A copy in a new temporary directory is a first load every
  time.
- Load every function once off the request path, when the package is installed or in the background at start,
  one at a time, smallest bucket first; `Model::load` needs no worker. Until a bucket is loaded, its requests go
  to MLX.
- The cache is the system's: expect to pay the first load again after a system update.

## A package of data only

A package is a directory: a manifest (`manifest.json`), the compiled model with one function per bucket
(`encoder.mlmodelc/`), and a file of the numbers the adapter needs that are not in the model (`adapter.json`).

Nothing in it is executable, and the engine loads no code from it. The code that reads the manifest, builds the
inputs and calls Core ML (the adapter) is compiled into the engine and released with it. What changes without a
new engine is data: a better conversion, other buckets, other parameters. A new input or a new algorithm is a
change to the adapter, and so a release of the engine. A compiled Core ML model is data too, interpreted by the
system's framework; the risk left is a flaw in that framework's parser, which is why only files that pass the
checks below reach it.

```json
{
  "format": 1,
  "package": "text-encoder-ne",
  "revision": "3",
  "reader": { "id": "text-encoder", "contract": 2 },
  "pairs_with": {
    "checkpoint": "example-embedder",
    "digests": { "model.safetensors": "sha256:5d0c…", "tokenizer.json": "sha256:a41f…" }
  },
  "compiled_model": "encoder.mlmodelc",
  "element_type": "float16",
  "buckets": [
    { "function": "len_8", "length": 8, "x": [1, 8, 64], "mask": [1, 8, 1], "pooled": [1, 64] },
    { "function": "len_16", "length": 16, "x": [1, 16, 64], "mask": [1, 16, 1], "pooled": [1, 64] }
  ],
  "contents": {
    "adapter.json": { "size": 13, "digest": "sha256:0b7e…" },
    "encoder.mlmodelc/analytics/coremldata.bin": { "size": 243, "digest": "sha256:61d8…" },
    "encoder.mlmodelc/coremldata.bin": { "size": 269, "digest": "sha256:c05a…" },
    "encoder.mlmodelc/model.mil": { "size": 3703, "digest": "sha256:93c2…" },
    "encoder.mlmodelc/weights/weight.bin": { "size": 8512, "digest": "sha256:e7a9…" }
  }
}
```

- `format`: the version of this file's layout. An engine refuses a version it does not know.
- `reader`: which adapter of the engine reads the package, and the version of the contract between the two: the
  names, shapes and meaning of the inputs and outputs. The adapter lists the versions it accepts.
- `pairs_with`: the checkpoint the model was converted from. The graph holds its weights and the vocabulary's
  table is read from it at run time, so the two must match.
- `buckets`: each function, the size it was exported for, and the shapes of its inputs and outputs.
- `contents`: every file of the directory except the manifest, with its size and digest. The tool that builds
  the package writes it; nobody writes it by hand.

## Verifying before use

Each step makes the next one safe to do. If one fails, the package is not used, the reason is recorded, and the
engine serves with MLX.

1. **Pin the manifest.** The engine is told the digest of `manifest.json` by something it already trusts: a
   configuration inside the signed application, or an argument from the process that started it. It reads the
   manifest with a size limit and compares digests; nothing in the manifest is believed before that.
2. **Check what the manifest says of itself.** The format, the adapter and its contract version are ones this
   engine knows, the adapter is the one the task needs, and the revision is not on a list of revoked ones (a way
   to turn a bad package off without releasing the engine).
3. **Check the pairing.** The checkpoint in use is the one in `pairs_with`. Hashing gigabytes of weights at
   every start is slow: compare with digests recorded when the checkpoint was downloaded, or hash its small
   files.
4. **Check every file.** The files in the directory are exactly the manifest's list, none missing and none
   extra, by size and then by digest.
5. **Check the numbers.** Everything the adapter reads from the package that becomes an array size, a range or
   an index is an integer within bounds the adapter sets. Strings, fractions and values out of range are
   refused, not truncated.
6. Only then give the model's path to Core ML, and check what it loaded (below).

Step 4 follows, with the paths handled so that nothing outside the directory is read. No listed path is ever
opened: the directory is walked and what is found is looked up in the list, so a listed path with `..` in it, or
an absolute one, matches nothing and the package is refused. The walk follows no link: a symbolic link or a
special file anywhere in the directory is a refusal, whatever it points at. The later snippets share this one's
imports.

```rust
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use mlx_rt::coreml::{self, ComputeUnits, Feature, Model, Prediction};
use mlx_rt::{Array, Dtype, Error, Priority, Result, Step, Task, Worker};

/// A file as the manifest lists it.
pub struct Listed {
    pub size: u64,
    pub digest: String,
}

/// Checks the files under `root` against the manifest's list, which is keyed by the path below `root`.
/// The manifest itself, `manifest` at the top, is not listed. `digest` reads a file in pieces.
pub fn verify(
    root: &Path,
    manifest: &str,
    listed: &BTreeMap<String, Listed>,
    digest: impl Fn(&Path) -> std::io::Result<String>,
) -> std::result::Result<(), String> {
    // what is there, without following a link: directories and regular files only
    let mut found = Vec::new();
    let mut directories = vec![PathBuf::new()];
    while let Some(directory) = directories.pop() {
        for entry in fs::read_dir(root.join(&directory)).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = directory.join(entry.file_name());
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            if kind.is_dir() {
                directories.push(path);
            } else if !kind.is_file() {
                return Err(format!("{}: a link or a special file", path.display()));
            } else if path != Path::new(manifest) {
                found.push(path.to_str().ok_or("a file name that is not UTF-8")?.to_string());
            }
        }
    }
    // the same files, each of the listed size and then of the listed digest
    if found.len() != listed.len() {
        return Err(format!("{} files where the manifest lists {}", found.len(), listed.len()));
    }
    for path in &found {
        let entry = listed.get(path).ok_or_else(|| format!("{path}: not in the manifest"))?;
        let size = fs::symlink_metadata(root.join(path)).map_err(|e| e.to_string())?.len();
        if size != entry.size {
            return Err(format!("{path}: {size} bytes where the manifest lists {}", entry.size));
        }
        if digest(&root.join(path)).map_err(|e| e.to_string())? != entry.digest {
            return Err(format!("{path}: not the file the manifest lists"));
        }
    }
    Ok(())
}
```

**Verify a copy the engine keeps.** Between the check and Core ML's reading of the files there is a gap, and the
directory a package was installed into may be writable by other programs. Copy the package into a directory of
the engine's own, named after the manifest's digest, make the copy read-only, and verify and load that copy at
every start (on APFS a clone takes no space). The path is then the same at every start, which keeps the system's
specialization. Write the copy under a temporary name and rename it when complete; delete a copy that fails
verification. This protects against a package that is not the one published: a damaged download, a directory
changed by another program, an older revision left in place. It does not stop a malicious program of the same
user from replacing files between the check and the load; this layer does not address that.

## Running it

**Load each bucket and check what Core ML loaded.** The manifest says what a function should take;
`Model::inputs` and `Model::outputs` say what it does take. Compare them at load, so that a package that does
not fit the adapter is refused there and not in a request. A `Model` is `Send`, `Sync` and `Clone`: load it once
and use it from the steps of any worker's tasks.

```rust
/// One size bucket: a function of the model, loaded, and the length it was exported for.
pub struct Bucket {
    pub length: i32,
    pub model: Model,
}

/// Loads a bucket and checks that it is what the adapter was written for.
pub fn load_bucket(compiled: &Path, function: &str, length: i32, width: i32) -> Result<Bucket> {
    let model = Model::load_function(compiled, function, ComputeUnits::CpuAndNeuralEngine)?;
    // inputs and outputs are listed by name, in byte order
    let inputs = [
        Feature { name: "mask".into(), dtype: Dtype::Float16, shape: vec![1, length, 1] },
        Feature { name: "x".into(), dtype: Dtype::Float16, shape: vec![1, length, width] },
    ];
    let outputs = [Feature { name: "pooled".into(), dtype: Dtype::Float16, shape: vec![1, width] }];
    if model.inputs() != inputs || model.outputs() != outputs {
        return Err(Error::new(format!("{function} takes {:?} and gives {:?}", model.inputs(), model.outputs())));
    }
    Ok(Bucket { length, model })
}
```

**Choose the bucket, pad and mask.** The smallest bucket that holds the input; none means MLX. The padding must
not change the answer, which is the graph's business as much as the adapter's: here a mask of ones and zeros
takes the padded positions out of a mean. An encoder with attention takes an additive mask instead: use a large
negative number that Float16 holds (its largest finite value is 65504), not infinity. Below, both arrays are
Float16 by the graph that makes them, so the hand-over converts nothing: the prediction evaluates them on the
worker and Core ML reads their memory.

```rust
/// The smallest bucket that holds `length` positions, if any does.
pub fn bucket_for(buckets: &[Bucket], length: i32) -> Option<&Bucket> {
    buckets.iter().filter(|bucket| bucket.length >= length).min_by_key(|bucket| bucket.length)
}

/// `x`, [1, n, width], padded with zeros to `length` positions, and the mask of the real ones.
pub fn padded(x: &Array, length: i32) -> Result<(Array, Array)> {
    let n = x.shape()[1];
    let x = x.astype(Dtype::Float16)?.pad(&[(0, 0), (0, length - n), (0, 0)], &Array::scalar(0.0f32)?)?;
    let real: Vec<f32> = (0..length).map(|k| if k < n { 1.0 } else { 0.0 }).collect();
    let mask = Array::from_f32(&real, &[1, length, 1])?.astype(Dtype::Float16)?;
    Ok((x, mask))
}
```

**Predict, wait, read.** `Model::predict` starts the prediction and returns; the step returns `Step::Wait`, the
worker runs other tasks' steps, and the task's next step reads the outputs. The task below also holds the whole
fallback: with no bucket, a prediction that does not start, or one that fails, the same input is computed by
`mlx`, the engine's MLX implementation of the encoder. An engine also records the error it falls back from.

```rust
/// Which path computed an answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Served {
    NeuralEngine,
    Mlx,
}

pub struct Pooled {
    pub values: Vec<f32>,
    pub served: Served,
    pub copies: usize,
}

/// Encodes `values`, row-major of `shape` [1, n, width], on `worker`: on the Neural Engine if a bucket
/// holds them and the prediction succeeds, with `mlx` otherwise.
pub fn encode(
    worker: &Worker,
    buckets: Arc<[Bucket]>,
    values: Vec<f32>,
    shape: [i32; 3],
    mlx: impl Fn(&Array) -> Result<Array> + Send + 'static,
) -> Task<Pooled> {
    let mut pending: Option<Prediction> = None;
    worker.spawn_task(Priority::Interactive, move |cx| {
        let x = Array::from_f32(&values, &shape)?;
        let on_mlx = |x: &Array| -> Result<Step<Pooled>> {
            let values = mlx(x)?.astype(Dtype::Float32)?.to_vec_f32()?;
            Ok(Step::Done(Pooled { values, served: Served::Mlx, copies: 0 }))
        };
        // the second step: Core ML has ended the prediction
        if let Some(prediction) = pending.take() {
            let Ok(mut outputs) = prediction.finish(cx) else { return on_mlx(&x) };
            let copies = outputs.report().copies();
            let values = outputs.take("pooled")?.astype(Dtype::Float32)?.to_vec_f32()?;
            return Ok(Step::Done(Pooled { values, served: Served::NeuralEngine, copies }));
        }
        // the first step: hand the inputs over, then wait outside the worker's lines
        let Some(bucket) = bucket_for(&buckets, shape[1]) else { return on_mlx(&x) };
        let (input, mask) = padded(&x, bucket.length)?;
        let Ok(prediction) = bucket.model.predict(cx, &[("x", &input), ("mask", &mask)]) else { return on_mlx(&x) };
        let wait = prediction.wait();
        pending = Some(prediction);
        Ok(Step::Wait(wait))
    })
}
```

**The copy report.** `Outputs::report` says, for every input and output, whether its values were copied at the
boundary and why (`Copied::Converted`, `Contiguous`, `CoreMlAllocated`, `Refused`). With Float16 arrays laid out
row-major, nothing is copied on either side. Assert `copies() == 0` in the tests and count it in production: an
input that became a view (a transpose, a slice with a step) is made contiguous first, and nothing else says so.
No copy at the boundary is not a promise about what Core ML does inside a prediction; see the module's
documentation.

**`predict` or `predict_now`.** `predict_now` runs the prediction inside the step. The worker runs nothing else
meanwhile, and behind a gate it holds the token, so no other worker behind that gate gives the GPU work either.
Use it where that does not matter: a warm-up, a test, a worker with nothing else to do. On the request path, use
`predict`.

**Order with GPU work.** Each worker has its own thread and Metal command queue. Workers made with the same
`Gate` pass a token between them, and only its holder runs a step, by priority across all of them. A task that
waits for a prediction is in none of its worker's lines, so its worker does not ask for the token for it.
(`Worker::spawn_with("encoders", WorkerOptions::new().gate(&gate))`, with the same `Gate` for the language
model's worker.)

Which worker the encoder's task runs on decides how the two share the machine. On a worker of its own, the
Neural Engine runs at its own speed and takes the memory bandwidth it needs; on the decode's worker, its steps
take turns with the decode's (see the costs above). Nothing in the library limits the predictions in flight: an
engine that sends many at once limits them itself.

**Several inputs.** A function has one fixed shape, batch dimension included, and Core ML's batch predictions
are not used (output backings are ignored there). Three ways remain:

- One prediction per input, several in flight: asynchronous predictions of one `Model` may run at the same time,
  and each task waits for its own.
- A function exported with a fixed number of rows, the unused rows padded and masked like unused positions.
- Several short inputs in one long bucket, where the architecture allows it: an attention mask that keeps every
  segment to itself, positions that restart at each segment, and a pooling that reads one segment per output.

A model keeps the inputs of its latest prediction until its next one or until it goes: one prediction's inputs
stay in memory for each loaded function.

## Checking the answers

The Neural Engine computes in Float16, and the conversion may have rewritten the graph. Compare the two paths on
the same inputs, and keep the comparison as a test.

Float16 holds about three decimal digits, so single values differ in the third or fourth digit and exact
equality is the wrong test. For the encoder-shaped stack measured in this repository, the Neural Engine's output
was within a relative L2 error of 0.27% of a Float64 computation from the same weights; a deeper model
accumulates more. For an embedding, compare directions, by the cosine between the two paths' vectors.

Set the floor from what the model measures when the conversion is known to be right, a little below the lowest
value seen, and do not lower it to make a new conversion pass. Cover every bucket, the shortest input, an input
that fills its bucket and one that is one position short or one over: padding and masking go wrong at the edges.
Where there is a measure of what the vectors are for (the ranks of a retrieval set, for instance), run it on
both paths as well. Run the comparison when a package is built, too, and do not publish one that fails it.

The test needs a Neural Engine, which a hosted CI runner may not have: there Core ML runs the same model on the
CPU, and the test would pass without saying anything about the Neural Engine. This repository names such tests
`ane_` and marks them ignored, to be run on a Mac that has one (`cargo test -- --ignored ane_`); the same works
for an engine. Assert in the test that the answer came from the Neural Engine path, so that a fallback does not
pass for agreement. In the test below, `test_buckets`, `test_input` and `mlx_encoder` are the engine's own: the
verified package's buckets, loaded; an input of `n` positions; and the MLX path.

```rust
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| *p as f64 * *q as f64).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// The floor for this guide's test model; an engine sets its own from its measurements.
const FLOOR: f64 = 0.9999;

#[test]
#[ignore = "needs a Neural Engine: run with --ignored ane_ on Apple silicon outside a virtual machine"]
fn ane_the_package_agrees_with_the_mlx_path() {
    assert!(coreml::devices().unwrap().neural_engine);
    let (buckets, width) = test_buckets();
    let worker = Worker::spawn("agreement").unwrap();
    for n in [1, 7, 8, 9, 15, 16] {
        let (values, shape) = (test_input(n, width), [1, n, width]);
        let ane = encode(&worker, buckets.clone(), values.clone(), shape, mlx_encoder).wait().unwrap();
        let mlx = encode(&worker, Arc::from(Vec::new()), values, shape, mlx_encoder).wait().unwrap();
        assert_eq!((ane.served, mlx.served), (Served::NeuralEngine, Served::Mlx));
        assert_eq!(ane.copies, 0);
        let similarity = cosine(&ane.values, &mlx.values);
        assert!(similarity > FLOOR, "{n} positions: cosine {similarity}");
    }
}
```

## Falling back

The MLX path is always there, and every reason not to use the package ends in it:

| What happened | Noticed | What the engine does |
|---|---|---|
| No package, or none for this checkpoint | At start | MLX |
| The manifest is not the pinned one, a file differs, the pairing or the contract does not match | At start, in the checks | MLX; delete the engine's copy |
| The system is too old (`load_function` needs macOS 15), or has no Neural Engine (`coreml::devices`) | At start | MLX |
| A function fails to load, or is not loaded yet | At load; per request | MLX for that bucket's requests |
| The input is larger than the largest bucket | Per request | MLX for that request |
| A prediction fails | Per request, in `finish` | MLX for that request; count it |

- **A fallback is not an error.** An input that fits no bucket, or a bucket still loading, is the design
  working. Only a failed prediction counts against the package; after several in a short time, stop using it.
- **Say which path served.** Every answer carries the path that computed it (`Served` above; in a server, a
  field of the response or of the log line), and the engine's status says whether a package is in use and, if
  not, why. Otherwise a package that never loads looks like one that works.
- **Evaluate by path.** A measurement of the Neural Engine path counts only the answers that path served, and
  fails if there were none.

## Core AI on macOS 27

With the `coreai` cargo feature, `mlx_rt::coreai` runs Core AI models (`.aimodel`, `.aimodelc`) on MLX arrays,
and `mlx_rt::neural` runs one model through Core AI where the system has it and through Core ML elsewhere. The
modules' documentation and milestone 7 in [design.md](design.md) have the rules and the measurements. For a
package, this changes:

- **Formats.** Neither framework converts the other's files, so a package that serves both carries the model
  twice and its manifest lists both. `neural::Model::load` takes the two paths, and `Model::backend` says which
  one loaded.
- **Functions.** `neural::Files::function` names the Core AI function. Through Core ML, a `neural::Model` loads
  the model's default function, so size buckets as functions of one Core ML model are loaded with
  `coreml::Model::load_function`, as above.
- **Hand-over.** Core AI takes views of the arrays' own Metal buffers, so nothing needs to be page-aligned.
  Shapes are still fixed in this version of the bridge.
- **Order.** With the Neural Engine preferred, an inference is encoded on the worker's own queue after MLX's
  work on it has completed, and encoding blocks the worker while the inference runs: that worker gives the GPU
  no work meanwhile.
