//! Core ML models whose inputs and outputs are MLX arrays, to run part of a model on the Neural
//! Engine beside MLX's GPU work.
//!
//! The bridge is in the runtime layer, in Objective-C++ against Core ML, behind C functions of this
//! library (`runtime/mlx/rt/coreml.h`); this module is the safe side of them. It is there with the
//! `coreml` cargo feature, which is on by default and links the Core ML, CoreVideo and IOSurface
//! frameworks; `default-features = false` leaves all of it out. It needs macOS 14.
//!
//! # What is copied
//!
//! A prediction reports, for every input and output, whether its values were copied on the way
//! and why ([`Report`], [`Copied`]):
//!
//! - **Inputs** are read by Core ML in place, from the memory of the MLX array, when the array is
//!   of the input's element type and laid out row-major without gaps. Otherwise MLX first makes an
//!   array that is, on the worker's GPU stream: a conversion such as Float32 to Float16
//!   ([`Copied::Converted`]) or a view made contiguous ([`Copied::Contiguous`]), one copy each. The
//!   array is evaluated first, on the worker; MLX does not reuse its memory until Core ML has let
//!   go of it.
//! - **Outputs** are written by Core ML into memory of this library, page-aligned and a whole
//!   number of pages, which it is given as the output's backing; MLX then takes that memory as the
//!   array's own without a copy. Core ML may ignore a backing; whether it used it is checked as its
//!   documentation says, by the identity of the object it returns, and if it did not, its result is
//!   copied once ([`Copied::CoreMlAllocated`]). If Metal would not take the memory, MLX copies it
//!   ([`Copied::Refused`]).
//!
//! No copy on the host does not mean that the Neural Engine reads those bytes in place: Core ML may
//! still convert an input to Float16 or lay it out for the engine, inside the prediction, and no
//! API says when it does. Apple documents IOSurface-backed Float16 buffers as the way to avoid
//! that; this version does not make them yet.
//!
//! # Compute units
//!
//! Only [`ComputeUnits::CpuOnly`] and [`ComputeUnits::CpuAndNeuralEngine`]. Core ML's modes that
//! include the GPU would have it submit Metal work of its own, beside the worker's and outside the
//! order its scheduler and a [`Gate`](crate::Gate) keep; they are left out until that work can be
//! ordered too. Without a Neural Engine (in a virtual machine, for instance), Core ML runs a model
//! loaded for the CPU and the Neural Engine on the CPU, and does not say so: [`devices`] tells what
//! it can use.
//!
//! # Threads
//!
//! A [`Model`] is `Send` and `Sync`. A prediction is set up and read on a [`Worker`](crate::Worker),
//! in a step, because it reads and makes that worker's arrays: no MLX array leaves the worker, Core
//! ML gets memory and gives memory back. [`Model::predict_now`] runs the prediction in the step and
//! blocks the worker meanwhile. [`Model::predict`] starts it and returns a [`Prediction`], whose
//! [`wait`](Prediction::wait) the step returns as [`Step::Wait`](crate::Step::Wait): other tasks'
//! steps run while Core ML works, and the task's next step reads the outputs.
//!
//! ```no_run
//! use mlx_rt::coreml::{ComputeUnits, Model, Prediction};
//! use mlx_rt::{Array, Dtype, Priority, Step, Worker};
//!
//! let worker = Worker::spawn("model").unwrap();
//! let encoder = Model::load("encoder.mlmodelc", ComputeUnits::CpuAndNeuralEngine).unwrap();
//! let mut pending: Option<Prediction> = None;
//! let task = worker.spawn_task(Priority::Interactive, move |cx| {
//!     if let Some(prediction) = pending.take() {
//!         let mut outputs = prediction.finish(cx)?;
//!         let hidden = outputs.take("hidden")?;
//!         // GPU work on the encoder's output, on this worker
//!         return Ok(Step::Done(hidden.sum(Some(-1), false)?.astype(Dtype::Float32)?.to_vec_f32()?));
//!     }
//!     let features = Array::zeros(&[1, 80, 1, 3000], Dtype::Float16)?;
//!     let prediction = encoder.predict(cx, &[("features", &features)])?;
//!     let wait = prediction.wait();
//!     pending = Some(prediction);
//!     // other tasks' steps run until Core ML has ended
//!     Ok(Step::Wait(wait))
//! });
//! let sums = task.wait().unwrap();
//! ```
use std::ffi::{c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use mlx_rt_sys as sys;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{c_string, check, install_handler, Error, Result};
use crate::wait::{Wait, Waker};
use crate::worker::{Cx, Owned};

/// Which processors Core ML may use for a model (`MLComputeUnits`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeUnits {
    /// The CPU only (`.cpuOnly`).
    CpuOnly,
    /// The CPU and the Neural Engine (`.cpuAndNeuralEngine`). Core ML decides which operation runs
    /// where; without a Neural Engine, everything runs on the CPU.
    CpuAndNeuralEngine,
}

impl ComputeUnits {
    fn raw(self) -> sys::mlx_rt_coreml_units {
        match self {
            ComputeUnits::CpuOnly => sys::mlx_rt_coreml_units::MLX_RT_COREML_CPU_ONLY,
            ComputeUnits::CpuAndNeuralEngine => sys::mlx_rt_coreml_units::MLX_RT_COREML_CPU_AND_NEURAL_ENGINE,
        }
    }
}

/// What Core ML can use in this process (`MLModel.availableComputeDevices`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Devices {
    pub cpu: bool,
    pub gpu: bool,
    pub neural_engine: bool,
    /// The Neural Engine's cores, 0 without one
    pub neural_engine_cores: u32,
}

/// The compute devices Core ML reports for this process.
pub fn devices() -> Result<Devices> {
    install_handler();
    let mut raw = sys::mlx_rt_coreml_devices { cpu: false, gpu: false, neural_engine: false, neural_engine_cores: 0 };
    check(unsafe { sys::mlx_rt_coreml_available_devices(&mut raw) })?;
    Ok(Devices {
        cpu: raw.cpu,
        gpu: raw.gpu,
        neural_engine: raw.neural_engine,
        neural_engine_cores: raw.neural_engine_cores.max(0) as u32,
    })
}

/// Compiles a model (`.mlpackage` or `.mlmodel`) for this machine into `destination`, a path
/// ending in `.mlmodelc` that does not exist yet. [`Model::load`] then loads it without compiling.
pub fn compile(source: impl AsRef<Path>, destination: impl AsRef<Path>) -> Result<()> {
    install_handler();
    let source = path_text(source.as_ref())?;
    let destination = path_text(destination.as_ref())?;
    check(unsafe { sys::mlx_rt_coreml_compile(source.as_ptr(), destination.as_ptr()) })
}

fn path_text(path: &Path) -> Result<std::ffi::CString> {
    let text = path.to_str().ok_or_else(|| Error::new(format!("{} is not valid UTF-8", path.display())))?;
    c_string(text)
}

/// An input or output of a model: a multi-array of fixed shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Feature {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<i32>,
}

/// The runtime layer's model, let go of when the last [`Model`] clone and the last prediction are
/// gone.
struct RawModel(sys::mlx_rt_coreml_model);

// The runtime layer's model may be used from any thread: what it changes after loading is guarded
// there (synchronous predictions are serialized, asynchronous ones are thread-safe in Core ML).
unsafe impl Send for RawModel {}
unsafe impl Sync for RawModel {}

impl Drop for RawModel {
    fn drop(&mut self) {
        unsafe { sys::mlx_rt_coreml_model_free(self.0) };
    }
}

/// A Core ML model whose inputs and outputs are multi-arrays of fixed shape.
///
/// `Send`, `Sync` and `Clone` (a clone is another handle to the same loaded model): load it once,
/// off the request path, and use it from the steps of any worker's tasks.
#[derive(Clone)]
pub struct Model {
    raw: Arc<RawModel>,
    units: ComputeUnits,
    inputs: Arc<[Feature]>,
    outputs: Arc<[Feature]>,
}

/// Where Core ML writes an output.
// the hidden variant is for tests, not a marker of more variants to come
#[allow(clippy::manual_non_exhaustive)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backing {
    /// Page-aligned memory of this library, which MLX takes without a copy. The default.
    Host,
    /// Memory Core ML allocates itself, copied once into memory MLX takes
    /// ([`Copied::CoreMlAllocated`]). For comparison with [`Backing::Host`].
    CoreMl,
    /// Memory that starts 64 bytes past a page boundary, which Metal does not take without a copy.
    /// For tests of the copy that is reported then.
    #[doc(hidden)]
    Misaligned,
}

impl Backing {
    fn raw(self) -> sys::mlx_rt_coreml_backing {
        use sys::mlx_rt_coreml_backing::*;
        match self {
            Backing::Host => MLX_RT_COREML_BACKING_HOST,
            Backing::CoreMl => MLX_RT_COREML_BACKING_NONE,
            Backing::Misaligned => MLX_RT_COREML_BACKING_MISALIGNED,
        }
    }
}

/// Choices for one prediction beyond its inputs.
#[derive(Debug, Clone, Default)]
pub struct Options {
    backings: Vec<(String, Backing)>,
}

impl Options {
    pub fn new() -> Options {
        Options::default()
    }

    /// Where Core ML writes output `name`; [`Backing::Host`] if not said.
    pub fn backing(mut self, name: &str, backing: Backing) -> Options {
        self.backings.retain(|(given, _)| given != name);
        self.backings.push((name.to_string(), backing));
        self
    }
}

/// What was copied when an input or output was handed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Copied {
    /// Nothing: the other side used the memory as it was.
    No,
    /// MLX converted the array to the element type of the input (Float32 to Float16, for
    /// instance): one copy, on the GPU.
    Converted,
    /// The array was a view (a transpose, a strided slice, a broadcast) and MLX made it contiguous:
    /// one copy, on the GPU.
    Contiguous,
    /// Core ML did not use the memory it was given and used memory of its own; the values were
    /// copied once, on the CPU.
    CoreMlAllocated,
    /// MLX could not take the memory without a copy (Metal refused it, as it does memory that does
    /// not start on a page boundary) and copied it into memory of its own.
    Refused,
}

impl Copied {
    fn from_raw(raw: sys::mlx_rt_copied) -> Copied {
        use sys::mlx_rt_copied::*;
        match raw {
            MLX_RT_COPIED_NO => Copied::No,
            MLX_RT_COPIED_CONVERTED => Copied::Converted,
            MLX_RT_COPIED_CONTIGUOUS => Copied::Contiguous,
            MLX_RT_COPIED_COREML_ALLOCATED => Copied::CoreMlAllocated,
            MLX_RT_COPIED_REFUSED => Copied::Refused,
        }
    }
}

/// How one input or output was handed over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Handover {
    /// The feature's name
    pub name: String,
    pub copied: Copied,
    /// Whether the memory the receiving side got starts on a page boundary: what Core ML
    /// recommends for its inputs, and what Metal needs to take memory without a copy
    pub page_aligned: bool,
}

/// What a prediction copied, input by input and output by output, in the model's order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Report {
    pub inputs: Vec<Handover>,
    pub outputs: Vec<Handover>,
}

impl Report {
    /// How input `name` was handed over.
    pub fn input(&self, name: &str) -> Option<&Handover> {
        self.inputs.iter().find(|h| h.name == name)
    }

    /// How output `name` was handed over.
    pub fn output(&self, name: &str) -> Option<&Handover> {
        self.outputs.iter().find(|h| h.name == name)
    }

    /// How many inputs and outputs were copied.
    pub fn copies(&self) -> usize {
        self.inputs.iter().chain(&self.outputs).filter(|h| h.copied != Copied::No).count()
    }
}

/// The runtime layer's prediction.
pub(crate) struct RawPrediction(pub(crate) sys::mlx_rt_coreml_prediction);

// Set up, started and read by one thread at a time; what Core ML's completion writes is guarded in
// the runtime layer. It holds no MLX object.
unsafe impl Send for RawPrediction {}

impl Drop for RawPrediction {
    fn drop(&mut self) {
        unsafe { sys::mlx_rt_coreml_prediction_free(self.0) };
    }
}

/// Lets go of an input's pin: called by the runtime layer once Core ML has let go of the array's
/// memory, on whatever thread. The array is then dropped on its worker, or here if the worker has
/// ended meanwhile.
unsafe extern "C" fn release_pin(pin: *mut c_void) {
    let pin = Box::from_raw(pin.cast::<Owned<Array>>());
    let _ = catch_unwind(AssertUnwindSafe(move || drop(pin)));
}

/// Wakes the task waiting on a prediction: called by the runtime layer once Core ML has ended it,
/// on a thread of Core ML's.
unsafe extern "C" fn wake(payload: *mut c_void) {
    let waker = Box::from_raw(payload.cast::<Waker>());
    let _ = catch_unwind(AssertUnwindSafe(move || waker.wake()));
}

fn feature(get: impl FnOnce(*mut sys::mlx_rt_coreml_feature) -> i32) -> Result<Feature> {
    let mut raw = sys::mlx_rt_coreml_feature {
        name: ptr::null(),
        dtype: sys::mlx_dtype::MLX_FLOAT32,
        dim: 0,
        shape: ptr::null(),
    };
    check(get(&mut raw))?;
    let name = unsafe { CStr::from_ptr(raw.name) }.to_string_lossy().into_owned();
    let shape = if raw.dim > 0 && !raw.shape.is_null() {
        unsafe { std::slice::from_raw_parts(raw.shape, raw.dim as usize) }.to_vec()
    } else {
        Vec::new()
    };
    let dtype = Dtype::from_raw(raw.dtype).ok_or_else(|| Error::new(format!("{name} has an unknown element type")))?;
    Ok(Feature { name, dtype, shape })
}

fn handover(name: &str, raw: sys::mlx_rt_handover) -> Handover {
    Handover { name: name.to_string(), copied: Copied::from_raw(raw.copied), page_aligned: raw.page_aligned }
}

fn no_handover() -> sys::mlx_rt_handover {
    sys::mlx_rt_handover { copied: sys::mlx_rt_copied::MLX_RT_COPIED_NO, page_aligned: false }
}

impl Model {
    /// Loads a model: a compiled model (`.mlmodelc`), or a `.mlpackage` or `.mlmodel`, which is
    /// compiled first into a temporary directory that goes with the model ([`compile`] does that
    /// once, ahead of time).
    ///
    /// Every input and output must be a multi-array of fixed shape whose element type is Float16,
    /// Float32, Float64 or Int32. Core ML specializes a model for the device the first time it is
    /// loaded with a configuration and caches that by path: such a first load can take seconds.
    pub fn load(path: impl AsRef<Path>, units: ComputeUnits) -> Result<Model> {
        Model::load_raw(path.as_ref(), None, units)
    }

    /// Loads one function of a model that has several, as [`Model::load`] loads the default one:
    /// [`inputs`](Model::inputs) and [`outputs`](Model::outputs) are that function's, and so is
    /// every prediction. A name the model does not have is an error. Needs macOS 15; before it
    /// this is an error.
    ///
    /// Each function is a model of its own to Core ML, specialized and cached apart: loading two
    /// functions of one path gives two models, which share nothing here.
    pub fn load_function(path: impl AsRef<Path>, function: &str, units: ComputeUnits) -> Result<Model> {
        Model::load_raw(path.as_ref(), Some(function), units)
    }

    fn load_raw(path: &Path, function: Option<&str>, units: ComputeUnits) -> Result<Model> {
        install_handler();
        let path = path_text(path)?;
        let function = function.map(c_string).transpose()?;
        let name = function.as_ref().map_or(ptr::null(), |name| name.as_ptr());
        let mut raw = sys::mlx_rt_coreml_model { ctx: ptr::null_mut() };
        check(unsafe { sys::mlx_rt_coreml_model_load_function(&mut raw, path.as_ptr(), units.raw(), name) })?;
        let raw = Arc::new(RawModel(raw));
        let model = raw.0;
        let inputs = (0..unsafe { sys::mlx_rt_coreml_model_inputs(model) })
            .map(|i| feature(|res| unsafe { sys::mlx_rt_coreml_model_input(res, model, i) }))
            .collect::<Result<Vec<_>>>()?;
        let outputs = (0..unsafe { sys::mlx_rt_coreml_model_outputs(model) })
            .map(|i| feature(|res| unsafe { sys::mlx_rt_coreml_model_output(res, model, i) }))
            .collect::<Result<Vec<_>>>()?;
        Ok(Model { raw, units, inputs: inputs.into(), outputs: outputs.into() })
    }

    pub fn units(&self) -> ComputeUnits {
        self.units
    }

    /// The inputs, by name in byte order.
    pub fn inputs(&self) -> &[Feature] {
        &self.inputs
    }

    /// The outputs, by name in byte order.
    pub fn outputs(&self) -> &[Feature] {
        &self.outputs
    }

    /// Runs a prediction in this step and waits for it: the worker runs nothing else meanwhile, so
    /// the GPU gets no new work from it for the prediction's whole length. [`Model::predict`] does
    /// not block.
    ///
    /// `inputs` names an array for every input of the model. Each is evaluated, converted or made
    /// contiguous if it has to be, and read by Core ML in place; see the [module](self) for what is
    /// copied and [`Outputs::report`] for what was.
    pub fn predict_now(&self, cx: &mut Cx<'_>, inputs: &[(&str, &Array)]) -> Result<Outputs> {
        self.predict_now_with(cx, inputs, &Options::new())
    }

    /// [`Model::predict_now`] with [`Options`].
    pub fn predict_now_with(&self, cx: &mut Cx<'_>, inputs: &[(&str, &Array)], options: &Options) -> Result<Outputs> {
        Ok(self.predict_now_raw(cx, inputs, options)?.1)
    }

    pub(crate) fn predict_now_raw(
        &self,
        cx: &mut Cx<'_>,
        inputs: &[(&str, &Array)],
        options: &Options,
    ) -> Result<(RawPrediction, Outputs)> {
        let (raw, report) = self.set_up(cx, inputs, options)?;
        check(unsafe { sys::mlx_rt_coreml_prediction_run(raw.0) })?;
        let outputs = self.outputs_of(&raw, report)?;
        Ok((raw, outputs))
    }

    /// Starts a prediction and returns: the step returns [`Step::Wait`](crate::Step::Wait) with
    /// [`Prediction::wait`], other tasks' steps run while Core ML works, and the task's next step
    /// reads the outputs with [`Prediction::finish`]. The inputs are handed over as by
    /// [`Model::predict_now`].
    pub fn predict(&self, cx: &mut Cx<'_>, inputs: &[(&str, &Array)]) -> Result<Prediction> {
        self.predict_with(cx, inputs, &Options::new())
    }

    /// [`Model::predict`] with [`Options`].
    pub fn predict_with(&self, cx: &mut Cx<'_>, inputs: &[(&str, &Array)], options: &Options) -> Result<Prediction> {
        let (raw, report) = self.set_up(cx, inputs, options)?;
        let (wait, waker) = Wait::new();
        let payload = Box::into_raw(Box::new(waker));
        // the runtime layer calls `wake` exactly once, also when starting fails
        check(unsafe { sys::mlx_rt_coreml_prediction_start(raw.0, Some(wake), payload.cast()) })?;
        Ok(Prediction { raw, model: self.clone(), wait, inputs: report })
    }

    /// A prediction with its inputs given and its backings chosen, and how the inputs were handed
    /// over.
    fn set_up(
        &self,
        cx: &mut Cx<'_>,
        inputs: &[(&str, &Array)],
        options: &Options,
    ) -> Result<(RawPrediction, Vec<Handover>)> {
        for (name, _) in inputs {
            if !self.inputs.iter().any(|f| f.name == *name) {
                return Err(Error::new(format!("the model has no input {name:?}")));
            }
        }
        let mut raw = sys::mlx_rt_coreml_prediction { ctx: ptr::null_mut() };
        check(unsafe { sys::mlx_rt_coreml_prediction_new(&mut raw, self.raw.0) })?;
        let raw = RawPrediction(raw);
        let mut report = Vec::with_capacity(self.inputs.len());
        for (index, feature) in self.inputs.iter().enumerate() {
            let mut given = inputs.iter().filter(|(name, _)| *name == feature.name);
            let array = match (given.next(), given.next()) {
                (Some((_, array)), None) => *array,
                (None, _) => return Err(Error::new(format!("input {:?} was not given", feature.name))),
                (Some(_), Some(_)) => return Err(Error::new(format!("input {:?} was given twice", feature.name))),
            };
            let mut ready = Array::empty();
            let mut prepared = sys::mlx_rt_copied::MLX_RT_COPIED_NO;
            check(unsafe {
                sys::mlx_rt_coreml_prepare_input(&mut ready.raw, &mut prepared, self.raw.0, index, array.raw)
            })?;
            // kept on the worker until Core ML lets go of the memory
            let pin = Box::into_raw(Box::new(cx.pin(ready.clone())));
            let mut given = no_handover();
            // the runtime layer calls `release_pin` exactly once, also when this fails
            check(unsafe {
                sys::mlx_rt_coreml_prediction_set_input(
                    &mut given,
                    raw.0,
                    index,
                    ready.raw,
                    pin.cast(),
                    Some(release_pin),
                )
            })?;
            let mut handed = handover(&feature.name, given);
            if prepared != sys::mlx_rt_copied::MLX_RT_COPIED_NO {
                handed.copied = Copied::from_raw(prepared);
            }
            report.push(handed);
        }
        for (name, backing) in &options.backings {
            let index = self
                .outputs
                .iter()
                .position(|f| f.name == *name)
                .ok_or_else(|| Error::new(format!("the model has no output {name:?}")))?;
            check(unsafe { sys::mlx_rt_coreml_prediction_set_backing(raw.0, index, backing.raw()) })?;
        }
        Ok((raw, report))
    }

    /// The outputs of an ended prediction, as arrays of the calling thread.
    fn outputs_of(&self, raw: &RawPrediction, inputs: Vec<Handover>) -> Result<Outputs> {
        let mut arrays = Vec::with_capacity(self.outputs.len());
        let mut report = Vec::with_capacity(self.outputs.len());
        for (index, feature) in self.outputs.iter().enumerate() {
            let mut array = Array::empty();
            let mut given = no_handover();
            check(unsafe { sys::mlx_rt_coreml_prediction_output(&mut array.raw, &mut given, raw.0, index) })?;
            arrays.push((feature.name.clone(), Some(array)));
            report.push(handover(&feature.name, given));
        }
        Ok(Outputs { arrays, report: Report { inputs, outputs: report } })
    }
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("units", &self.units)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .finish()
    }
}

/// A prediction that Core ML runs outside the worker ([`Model::predict`]).
///
/// `Send`: a task keeps it in its closure between the step that started it and the step that
/// reads it. Dropping it before it has ended, as cancelling the task does, lets Core ML run it to
/// its end, since Core ML cannot stop a prediction; what it was given is let go of then.
pub struct Prediction {
    raw: RawPrediction,
    model: Model,
    wait: Wait,
    inputs: Vec<Handover>,
}

impl Prediction {
    /// What the step that started the prediction returns, as [`Step::Wait`](crate::Step::Wait):
    /// woken when Core ML has ended the prediction, successfully or not.
    pub fn wait(&self) -> Wait {
        self.wait.clone()
    }

    /// True once Core ML has ended the prediction, successfully or not.
    pub fn is_done(&self) -> bool {
        unsafe { sys::mlx_rt_coreml_prediction_done(self.raw.0) }
    }

    /// The outputs, as arrays of this worker, once the prediction has ended; Core ML's error if it
    /// failed. An error if it has not ended yet.
    pub fn finish(self, _cx: &mut Cx<'_>) -> Result<Outputs> {
        if !self.is_done() {
            return Err(Error::new("the prediction has not ended; return Step::Wait(prediction.wait()) first"));
        }
        self.model.outputs_of(&self.raw, self.inputs)
    }
}

impl std::fmt::Debug for Prediction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Prediction({})", if self.is_done() { "ended" } else { "running" })
    }
}

/// The outputs of a prediction, as arrays of the worker, with the [`Report`] of what was copied.
pub struct Outputs {
    arrays: Vec<(String, Option<Array>)>,
    report: Report,
}

impl Outputs {
    /// Output `name`, taken out. An error if the model has no such output or it was taken already.
    pub fn take(&mut self, name: &str) -> Result<Array> {
        let slot = self
            .arrays
            .iter_mut()
            .find(|(given, _)| given == name)
            .ok_or_else(|| Error::new(format!("the model has no output {name:?}")))?;
        slot.1.take().ok_or_else(|| Error::new(format!("output {name:?} was taken already")))
    }

    /// Output `name`, if the model has it and it has not been taken.
    pub fn get(&self, name: &str) -> Option<&Array> {
        self.arrays.iter().find(|(given, _)| given == name).and_then(|(_, array)| array.as_ref())
    }

    /// What was copied, input by input and output by output.
    pub fn report(&self) -> &Report {
        &self.report
    }
}

impl std::fmt::Debug for Outputs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Outputs").field("arrays", &self.arrays).field("report", &self.report).finish()
    }
}

#[cfg(test)]
mod tests {
    //! What the public API cannot show: that memory was handed over in place, by address.
    use std::path::PathBuf;

    use super::*;
    use crate::{Priority, Step, Worker};

    /// The test model of tools/make_coreml_model.py, if it was made (see tests/coreml.rs).
    fn model_path() -> Option<PathBuf> {
        let path = PathBuf::from(std::env::var_os("MLX_RT_COREML_TEST_MODEL")?);
        assert!(path.exists(), "MLX_RT_COREML_TEST_MODEL is {}, which does not exist", path.display());
        Some(path)
    }

    fn address(array: &Array) -> usize {
        unsafe { sys::mlx_array_data_uint8(array.raw) as usize }
    }

    #[test]
    fn inputs_are_read_and_outputs_taken_in_place() {
        let Some(path) = model_path() else {
            eprintln!("skipped: MLX_RT_COREML_TEST_MODEL is not set");
            return;
        };
        let model = Model::load(&path, ComputeUnits::CpuOnly).unwrap();
        let worker = Worker::spawn("in place").unwrap();
        let task = worker.spawn_task(Priority::Normal, move |cx| {
            let x = Array::ones(&[1, 4, 64], Dtype::Float16)?;
            let g = Array::ones(&[1, 4], Dtype::Float32)?;
            x.eval()?;
            g.eval()?;
            let (raw, outputs) = model.predict_now_raw(cx, &[("x", &x), ("g", &g)], &Options::new())?;
            let report = outputs.report().clone();
            let inputs = [address(&g), address(&x)];
            let read = [0, 1].map(|i| unsafe { sys::_mlx_rt_coreml_prediction_input_data(raw.0, i) } as usize);
            let backings = [0, 1].map(|i| unsafe { sys::_mlx_rt_coreml_prediction_backing(raw.0, i) } as usize);
            let taken = [address(outputs.get("s").unwrap()), address(outputs.get("y").unwrap())];
            Ok(Step::Done((report, inputs, read, backings, taken)))
        });
        let (report, inputs, read, backings, taken) = task.wait().unwrap();
        assert_eq!(report.copies(), 0, "{report:#?}");
        // Core ML's multi-arrays over the inputs read MLX's memory
        assert_eq!(read, inputs);
        // the outputs are the memory Core ML was given, taken by MLX as it was
        assert!(backings.iter().all(|&b| b != 0 && b % 16384 == 0), "{backings:x?}");
        assert_eq!(taken, backings);
    }
}
