//! Core AI models whose inputs, outputs and states are MLX arrays: the framework Apple introduced
//! with macOS 27 for neural networks on the CPU, GPU and Neural Engine, beside Core ML
//! ([`coreml`](crate::coreml)), which stays for older systems and other kinds of models.
//!
//! The bridge is in the runtime layer, in Swift (`runtime/src/coreai.swift`, since Core AI has no
//! C or Objective-C interface), behind C functions of this library (`runtime/mlx/rt/coreai.h`);
//! this module is the safe side of them. It is the `coreai` cargo feature, off by default, because
//! it needs the macOS 27 SDK (Xcode 27) to build. A program built with it still runs on macOS 14
//! and later: Core AI is linked weakly, and [`is_available`] says whether this system has it.
//! [`neural::Model`](crate::neural::Model) picks Core AI where it is and Core ML elsewhere.
//!
//! The bridge brings Swift's runtime with it, which a program finds in `/usr/lib/swift`: link it
//! for macOS 14 (`MACOSX_DEPLOYMENT_TARGET=14.0`; Rust's default is older, for which the linker
//! names Swift's libraries through the run path) with `/usr/lib/swift` on its run path
//! (`-C link-arg=-Wl,-rpath,/usr/lib/swift`). This workspace does both in `.cargo/config.toml`.
//!
//! # What is copied
//!
//! MLX allocates its arrays in Metal buffers in shared storage, which Core AI takes as views
//! (`NDArray.RawView` and `MutableRawView` over an `MTLBuffer`), so nothing has to be page-aligned
//! or wrapped:
//!
//! - **Inputs** are read in place when the array is of the input's element type and laid out
//!   row-major without gaps; otherwise MLX first makes one that is, on the worker's GPU stream
//!   ([`Copied::Converted`], [`Copied::Contiguous`]). The array is evaluated first: MLX's buffers
//!   have untracked hazards, so Core AI must not read them before MLX's writes have completed.
//! - **Outputs** are written by Core AI into arrays made for them beforehand from MLX's allocator,
//!   given as output views. If Core AI returns an output in memory of its own anyway, it is copied
//!   into the array once ([`Copied::CoreAiAllocated`]).
//! - **States** ([`State`]) are MLX arrays that Core AI reads and writes in place, inference after
//!   inference: a KV cache that both sides use.
//!
//! The report ([`Report`]) also says whether each value's layout is the one Core AI prefers
//! (`NDArrayDescriptor.preferredStrides`): if not, Core AI may change the layout inside the
//! inference, which no API reports. Nothing reports whether Core AI copies a view internally.
//!
//! # Compute units
//!
//! Three choices ([`ComputeUnits`]), each with the one way of running that copies nothing:
//!
//! - [`ComputeUnits::CpuOnly`]: [`Function::predict`] or [`Function::predict_now`]
//!   (`InferenceFunction.run`), which reads and writes the arrays' buffers in place.
//! - [`ComputeUnits::PreferGpu`]: [`Function::predict_ordered`] only. The inference is encoded on
//!   the worker's own Metal command queue (`ComputeStream(commandQueue:)`), in the step, which
//!   holds the [`Gate`](crate::Gate) if the worker has one: every command buffer of Core AI's goes
//!   to that queue, in order after MLX's work and before the work after it, and encoding returns
//!   without waiting for the GPU.
//! - [`ComputeUnits::PreferNeuralEngine`]: [`Function::predict_ordered`] only, the same way. Core
//!   AI does not wait for the GPU work already on the queue when it runs on the Neural Engine, so
//!   MLX's work on the worker's stream is completed before the inference is handed over (which
//!   [`Function::predict_ordered`] always does), and encoding blocks the worker while the inference
//!   runs.
//!
//! With a preferred unit, Core AI falls back to the other units for operations the preferred one
//! cannot run. `run` with a preferred unit would copy every value, and its GPU work would go to a
//! queue of Core AI's own, outside the order the worker's scheduler and a gate keep, so
//! [`Function::predict`] and [`Function::predict_now`] refuse such models. Core AI's default choice
//! (every unit, chosen by Core AI) is not offered: it puts its GPU work on a queue of its own even
//! when given the worker's, blocks the worker until it has run, and may choose the slower unit.
//!
//! # Threads
//!
//! A [`Model`] and its [`Function`]s are `Send`, `Sync` and `Clone`. An inference is set up and
//! read on a [`Worker`](crate::Worker), in a step, as with Core ML: [`Function::predict_now`] runs
//! it in the step and blocks the worker meanwhile; [`Function::predict`] starts it and returns a
//! [`Prediction`] whose [`wait`](Prediction::wait) the step returns as
//! [`Step::Wait`](crate::Step::Wait), and the task's next step reads the outputs.
//!
//! ```no_run
//! use mlx_rt::coreai::{ComputeUnits, Model, Prediction};
//! use mlx_rt::{Array, Dtype, Priority, Step, Worker};
//!
//! assert!(mlx_rt::coreai::is_available());
//! let worker = Worker::spawn("model").unwrap();
//! let model = Model::load("encoder.aimodel", ComputeUnits::CpuOnly).unwrap();
//! let encoder = model.function("main").unwrap();
//! let mut pending: Option<Prediction> = None;
//! let task = worker.spawn_task(Priority::Interactive, move |cx| {
//!     if let Some(prediction) = pending.take() {
//!         let mut outputs = prediction.finish(cx)?;
//!         let hidden = outputs.take("hidden")?;
//!         return Ok(Step::Done(hidden.sum(Some(-1), false)?.astype(Dtype::Float32)?.to_vec_f32()?));
//!     }
//!     let features = Array::zeros(&[1, 512, 1, 128], Dtype::Float16)?;
//!     let prediction = encoder.predict(cx, &[("features", &features)], &[])?;
//!     let wait = prediction.wait();
//!     pending = Some(prediction);
//!     Ok(Step::Wait(wait))
//! });
//! let sums = task.wait().unwrap();
//! ```
use std::ffi::{c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use mlx_rt_sys as sys;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{c_string, check, install_handler, Error, Result};
use crate::wait::{Wait, Waker};
use crate::worker::{Cx, Owned};

/// True on macOS 27 or later, where Core AI is; false before, where [`Model::load`] fails.
pub fn is_available() -> bool {
    unsafe { sys::mlx_rt_coreai_available() }
}

/// For tests: makes the bridge act, on the calling thread only, as on a system without Core AI
/// (`true`), or as the system is.
#[doc(hidden)]
pub fn act_unavailable(unavailable: bool) {
    unsafe { sys::_mlx_rt_coreai_act_unavailable(unavailable) }
}

/// The compute units Core AI reports on this machine (`ComputeUnitKind.availableKinds`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitKinds {
    pub cpu: bool,
    pub gpu: bool,
    pub neural_engine: bool,
}

/// The compute units Core AI reports; an error where Core AI is not available.
pub fn units() -> Result<UnitKinds> {
    install_handler();
    let mut raw = sys::mlx_rt_coreai_unit_kinds { cpu: false, gpu: false, neural_engine: false };
    check(unsafe { sys::mlx_rt_coreai_available_units(&mut raw) })?;
    Ok(UnitKinds { cpu: raw.cpu, gpu: raw.gpu, neural_engine: raw.neural_engine })
}

/// Which processors Core AI may use for a model (`SpecializationOptions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeUnits {
    /// The CPU only (`.cpuOnly`). Run with [`Function::predict`] or [`Function::predict_now`].
    CpuOnly,
    /// The GPU preferred, the other units for what it cannot run
    /// (`preferredComputeUnitKind: .gpu`). Run only through [`Function::predict_ordered`], which
    /// puts its GPU work on the worker's queue.
    PreferGpu,
    /// The Neural Engine preferred, the other units for what it cannot run
    /// (`preferredComputeUnitKind: .neuralEngine`). Run only through
    /// [`Function::predict_ordered`], which completes MLX's work before handing the inference over.
    PreferNeuralEngine,
}

impl ComputeUnits {
    fn raw(self) -> sys::mlx_rt_coreai_units {
        match self {
            ComputeUnits::CpuOnly => sys::mlx_rt_coreai_units::MLX_RT_COREAI_CPU_ONLY,
            ComputeUnits::PreferGpu => sys::mlx_rt_coreai_units::MLX_RT_COREAI_PREFER_GPU,
            ComputeUnits::PreferNeuralEngine => sys::mlx_rt_coreai_units::MLX_RT_COREAI_PREFER_NEURAL_ENGINE,
        }
    }

    /// Whether a model loaded with these units runs only through [`Function::predict_ordered`].
    pub fn is_ordered_only(self) -> bool {
        self != ComputeUnits::CpuOnly
    }
}

/// An input, output or state of a function: an array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Value {
    pub name: String,
    pub dtype: Dtype,
    /// The sizes, `-1` for a dynamic one
    pub shape: Vec<i64>,
    /// The strides, in elements, that avoid a layout change inside Core AI, if the descriptor
    /// gives them
    pub preferred_strides: Option<Vec<i64>>,
}

impl Value {
    /// True if the shape has a dynamic size.
    pub fn is_dynamic(&self) -> bool {
        self.shape.iter().any(|&size| size < 0)
    }

    /// The fixed shape, as MLX takes it; an error for a dynamic one.
    pub fn fixed_shape(&self) -> Result<Vec<i32>> {
        if self.is_dynamic() {
            return Err(Error::new(format!(
                "{} has a dynamic shape {:?}; only fixed shapes are handled in this version",
                self.name, self.shape
            )));
        }
        Ok(self.shape.iter().map(|&size| size as i32).collect())
    }

    /// True if the preferred strides are row-major (or none are given): an array of this library
    /// is then in the layout Core AI prefers.
    pub fn prefers_row_major(&self) -> bool {
        let Some(strides) = &self.preferred_strides else {
            return true;
        };
        let mut expected = 1i64;
        for (size, stride) in self.shape.iter().zip(strides).rev() {
            if *size != 1 && *stride != expected {
                return false;
            }
            expected *= (*size).max(1);
        }
        true
    }
}

struct RawModel(sys::mlx_rt_coreai_model);

// The bridge's model may be used from any thread: Core AI's `AIModel` is `Sendable`.
unsafe impl Send for RawModel {}
unsafe impl Sync for RawModel {}

impl Drop for RawModel {
    fn drop(&mut self) {
        unsafe { sys::mlx_rt_coreai_model_free(self.0) };
    }
}

/// A Core AI model (`AIModel`): one or more named functions.
///
/// `Send`, `Sync` and `Clone`. Load it once, off the request path: the first load of a model
/// specializes it for this machine, which Core AI caches.
#[derive(Clone)]
pub struct Model {
    raw: Arc<RawModel>,
    units: ComputeUnits,
    functions: Arc<[String]>,
}

fn path_text(path: &Path) -> Result<std::ffi::CString> {
    let text = path.to_str().ok_or_else(|| Error::new(format!("{} is not valid UTF-8", path.display())))?;
    c_string(text)
}

impl Model {
    /// Loads a model: an `.aimodel`, specialized for this machine (Core AI caches the result), or
    /// an `.aimodelc` compiled ahead of time with `xcrun coreai-build compile`. An error where
    /// Core AI is not available.
    pub fn load(path: impl AsRef<Path>, units: ComputeUnits) -> Result<Model> {
        install_handler();
        let path = path_text(path.as_ref())?;
        let mut raw = sys::mlx_rt_coreai_model { ctx: ptr::null_mut() };
        check(unsafe { sys::mlx_rt_coreai_model_load(&mut raw, path.as_ptr(), units.raw(), ptr::null()) })?;
        let raw = Arc::new(RawModel(raw));
        let count = unsafe { sys::mlx_rt_coreai_model_functions(raw.0) };
        let functions = (0..count)
            .filter_map(|i| {
                let name = unsafe { sys::mlx_rt_coreai_model_function_name(raw.0, i) };
                (!name.is_null()).then(|| unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned())
            })
            .collect::<Vec<_>>();
        Ok(Model { raw, units, functions: functions.into() })
    }

    pub fn units(&self) -> ComputeUnits {
        self.units
    }

    /// The names of the model's functions, in byte order.
    pub fn functions(&self) -> &[String] {
        &self.functions
    }

    /// Function `name` of the model (`AIModel.loadFunction(named:)`).
    pub fn function(&self, name: &str) -> Result<Function> {
        install_handler();
        let text = c_string(name)?;
        let mut raw = sys::mlx_rt_coreai_function { ctx: ptr::null_mut() };
        check(unsafe { sys::mlx_rt_coreai_function_load(&mut raw, self.raw.0, text.as_ptr()) })?;
        let raw = Arc::new(RawFunction(raw));
        let list = |kind: sys::mlx_rt_coreai_kind| -> Result<Vec<Value>> {
            let count = unsafe { sys::mlx_rt_coreai_function_count(raw.0, kind) };
            (0..count).map(|i| value(raw.0, kind, i)).collect()
        };
        use sys::mlx_rt_coreai_kind::*;
        Ok(Function {
            raw: raw.clone(),
            model: self.clone(),
            name: name.to_string(),
            inputs: list(MLX_RT_COREAI_INPUT)?.into(),
            outputs: list(MLX_RT_COREAI_OUTPUT)?.into(),
            states: list(MLX_RT_COREAI_STATE)?.into(),
        })
    }
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model").field("units", &self.units).field("functions", &self.functions).finish()
    }
}

fn value(function: sys::mlx_rt_coreai_function, kind: sys::mlx_rt_coreai_kind, index: usize) -> Result<Value> {
    let mut raw = sys::mlx_rt_coreai_value {
        name: ptr::null(),
        dtype: sys::mlx_dtype::MLX_FLOAT32,
        dim: 0,
        shape: ptr::null(),
        preferred_strides: ptr::null(),
    };
    check(unsafe { sys::mlx_rt_coreai_function_value(&mut raw, function, kind, index) })?;
    let name = unsafe { CStr::from_ptr(raw.name) }.to_string_lossy().into_owned();
    let dim = raw.dim.max(0) as usize;
    let read = |values: *const i64| {
        if dim == 0 || values.is_null() {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(values, dim) }.to_vec()
        }
    };
    let shape = read(raw.shape);
    let preferred_strides = (!raw.preferred_strides.is_null()).then(|| read(raw.preferred_strides));
    let dtype = Dtype::from_raw(raw.dtype).ok_or_else(|| Error::new(format!("{name} has an unknown element type")))?;
    Ok(Value { name, dtype, shape, preferred_strides })
}

struct RawFunction(sys::mlx_rt_coreai_function);

// Core AI's `InferenceFunction` is `Sendable` and may run from several tasks at once.
unsafe impl Send for RawFunction {}
unsafe impl Sync for RawFunction {}

impl Drop for RawFunction {
    fn drop(&mut self) {
        unsafe { sys::mlx_rt_coreai_function_free(self.0) };
    }
}

/// A function of a model (`InferenceFunction`): named inputs, outputs and states.
///
/// `Send`, `Sync` and `Clone`; it keeps its model.
#[derive(Clone)]
pub struct Function {
    raw: Arc<RawFunction>,
    model: Model,
    name: String,
    inputs: Arc<[Value]>,
    outputs: Arc<[Value]>,
    states: Arc<[Value]>,
}

/// A state of a function: an MLX array that inferences read and write in place, such as a KV
/// cache. Made by [`Function::state`] (zeros) or [`Function::state_from`] (a copy of an array).
///
/// `Send` and `Sync`, not `Clone`: one inference at a time may have it. While an inference has it,
/// [`State::array`] is an error. The array it returns shares the state's memory, so what is built
/// from it must be evaluated before the state is given to the next inference.
pub struct State {
    name: String,
    array: Owned<Array>,
    busy: Arc<AtomicBool>,
}

impl State {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The state's values: an array that shares the state's memory. An error while an inference
    /// has the state.
    pub fn array(&self, cx: &Cx<'_>) -> Result<Array> {
        if self.busy.load(Ordering::Acquire) {
            return Err(Error::new(format!("state {:?} is in use by an inference that has not ended", self.name)));
        }
        Ok(cx.borrow(&self.array)?.clone())
    }
}

impl std::fmt::Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "State({:?})", self.name)
    }
}

/// What was copied when an input or output was handed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Copied {
    /// Nothing: Core AI was given a view over the array's own memory.
    No,
    /// MLX converted the array to the element type of the input: one copy, on the GPU.
    Converted,
    /// The array was a view (a transpose, a strided slice, a broadcast) and MLX made it
    /// contiguous: one copy, on the GPU.
    Contiguous,
    /// Core AI returned the output in memory of its own rather than in the view it was given; the
    /// values were copied once, on the CPU.
    CoreAiAllocated,
}

/// How one value was handed over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Handover {
    /// The value's name
    pub name: String,
    pub copied: Copied,
    /// Whether the array's layout (row-major) is the one Core AI prefers for the value
    pub preferred_layout: bool,
}

/// What an inference copied, value by value, in the function's order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Report {
    pub inputs: Vec<Handover>,
    pub outputs: Vec<Handover>,
    pub states: Vec<Handover>,
}

impl Report {
    pub fn input(&self, name: &str) -> Option<&Handover> {
        self.inputs.iter().find(|h| h.name == name)
    }

    pub fn output(&self, name: &str) -> Option<&Handover> {
        self.outputs.iter().find(|h| h.name == name)
    }

    pub fn state(&self, name: &str) -> Option<&Handover> {
        self.states.iter().find(|h| h.name == name)
    }

    /// How many values were copied.
    pub fn copies(&self) -> usize {
        self.inputs.iter().chain(&self.outputs).chain(&self.states).filter(|h| h.copied != Copied::No).count()
    }
}

pub(crate) struct RawPrediction(pub(crate) sys::mlx_rt_coreai_prediction);

// Set up, started and read by one thread at a time; what the Swift task writes is guarded in the
// bridge. It holds no MLX object.
unsafe impl Send for RawPrediction {}

impl Drop for RawPrediction {
    fn drop(&mut self) {
        unsafe { sys::mlx_rt_coreai_prediction_free(self.0) };
    }
}

/// The hold on an array given to Core AI: the array, kept on its worker, and for a state the flag
/// that says an inference has it.
struct Pin {
    _array: Owned<Array>,
    busy: Option<Arc<AtomicBool>>,
}

impl Drop for Pin {
    fn drop(&mut self) {
        if let Some(busy) = &self.busy {
            busy.store(false, Ordering::Release);
        }
    }
}

/// Lets go of a pin: called by the bridge once Core AI has let go of the memory, on whatever
/// thread. The array is then dropped on its worker, or here if the worker has ended meanwhile, and a
/// state is free again.
unsafe extern "C" fn release_pin(pin: *mut c_void) {
    let pin = Box::from_raw(pin.cast::<Pin>());
    let _ = catch_unwind(AssertUnwindSafe(move || drop(pin)));
}

/// Wakes the task waiting on an inference: called by the bridge once it has ended.
unsafe extern "C" fn wake(payload: *mut c_void) {
    let waker = Box::from_raw(payload.cast::<Waker>());
    let _ = catch_unwind(AssertUnwindSafe(move || waker.wake()));
}

/// The end of an inference that a thread blocks on ([`Function::predict_now`]).
type Ended = (Mutex<bool>, Condvar);

unsafe extern "C" fn signal(payload: *mut c_void) {
    let ended = Arc::from_raw(payload.cast::<Ended>().cast_const());
    let _ = catch_unwind(AssertUnwindSafe(|| {
        *ended.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        ended.1.notify_all();
    }));
}

/// How an inference is run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum How {
    /// `InferenceFunction.run` in a Swift task
    Run,
    /// `InferenceFunction.encode` on the worker's command queue
    Ordered,
}

impl Function {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The inputs, by name in byte order.
    pub fn inputs(&self) -> &[Value] {
        &self.inputs
    }

    /// The outputs, by name in byte order.
    pub fn outputs(&self) -> &[Value] {
        &self.outputs
    }

    /// The states, by name in byte order.
    pub fn states(&self) -> &[Value] {
        &self.states
    }

    fn state_value(&self, name: &str) -> Result<&Value> {
        self.states
            .iter()
            .find(|v| v.name == name)
            .ok_or_else(|| Error::new(format!("the function has no state {name:?}")))
    }

    /// State `name` of this function, zeros, made on this worker.
    pub fn state(&self, cx: &mut Cx<'_>, name: &str) -> Result<State> {
        let value = self.state_value(name)?;
        let zeros = Array::zeros(&value.fixed_shape()?, value.dtype)?;
        Ok(State { name: name.to_string(), array: cx.own(unshared(&zeros)?), busy: Arc::new(AtomicBool::new(false)) })
    }

    /// State `name` of this function with the values of `array` (of its shape), copied into memory
    /// of the state's own.
    pub fn state_from(&self, cx: &mut Cx<'_>, name: &str, array: &Array) -> Result<State> {
        let value = self.state_value(name)?;
        let shape = value.fixed_shape()?;
        if array.shape() != shape {
            return Err(Error::new(format!("state {name:?} has shape {shape:?}, the array {:?}", array.shape())));
        }
        let fresh = unshared(&array.astype(value.dtype)?)?;
        Ok(State { name: name.to_string(), array: cx.own(fresh), busy: Arc::new(AtomicBool::new(false)) })
    }

    /// Runs an inference in this step and waits for it: the worker runs nothing else meanwhile. For
    /// a [`ComputeUnits::CpuOnly`] model; [`Function::predict`] does not block.
    ///
    /// `inputs` names an array for every input; `states` gives every state of the function, which
    /// the inference reads and writes in place. Each input is evaluated, converted or made
    /// contiguous if it has to be, and read by Core AI in place.
    pub fn predict_now(&self, cx: &mut Cx<'_>, inputs: &[(&str, &Array)], states: &[&State]) -> Result<Outputs> {
        self.require(How::Run)?;
        let set = self.set_up(cx, inputs, states)?;
        let ended: Arc<Ended> = Arc::new((Mutex::new(false), Condvar::new()));
        let payload = Arc::into_raw(ended.clone());
        // the bridge calls `signal` exactly once, also when starting fails
        let started =
            check(unsafe { sys::mlx_rt_coreai_prediction_start(set.raw.0, Some(signal), payload as *mut c_void) });
        let mut done = ended.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = ended.1.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        drop(done);
        started.and_then(|_| set.finish(cx))
    }

    /// Starts an inference and returns: the step returns [`Step::Wait`](crate::Step::Wait) with
    /// [`Prediction::wait`], other tasks' steps run while Core AI works (in a Swift task, on the
    /// CPU), and the task's next step reads the outputs with [`Prediction::finish`]. For a
    /// [`ComputeUnits::CpuOnly`] model.
    pub fn predict(&self, cx: &mut Cx<'_>, inputs: &[(&str, &Array)], states: &[&State]) -> Result<Prediction> {
        self.start(cx, inputs, states, How::Run)
    }

    /// Encodes an inference on the worker's own Metal command queue and returns a [`Prediction`]
    /// to wait for, as [`Function::predict`]. For a [`ComputeUnits::PreferGpu`] or
    /// [`ComputeUnits::PreferNeuralEngine`] model (a `CpuOnly` one runs this way too): Core AI's
    /// work is encoded on the queue MLX's work on this worker goes to
    /// (`ComputeStream(commandQueue:)`), in this step, which holds the [`Gate`](crate::Gate) if the
    /// worker has one, with every value given over its Metal buffer, which no unit copies. MLX's
    /// work encoded so far is committed and waited for first: MLX's buffers have untracked hazards,
    /// and on the Neural Engine Core AI does not wait for the work already on the queue. With the
    /// GPU preferred this returns as soon as the work is encoded; with the Neural Engine preferred
    /// it returns once the inference has run (about a millisecond for a small encoder).
    pub fn predict_ordered(&self, cx: &mut Cx<'_>, inputs: &[(&str, &Array)], states: &[&State]) -> Result<Prediction> {
        self.start(cx, inputs, states, How::Ordered)
    }

    fn require(&self, how: How) -> Result<()> {
        match (how, self.model.units) {
            (How::Run, units) if units.is_ordered_only() => Err(Error::new(format!(
                "a model loaded with ComputeUnits::{units:?} runs only through Function::predict_ordered, which encodes it on the worker's queue without copies"
            ))),
            _ => Ok(()),
        }
    }

    fn start(&self, cx: &mut Cx<'_>, inputs: &[(&str, &Array)], states: &[&State], how: How) -> Result<Prediction> {
        self.require(how)?;
        let set = self.set_up(cx, inputs, states)?;
        let (wait, waker) = Wait::new();
        let payload = Box::into_raw(Box::new(waker)).cast::<c_void>();
        // the bridge calls `wake` exactly once, also when starting fails
        match how {
            How::Run => check(unsafe { sys::mlx_rt_coreai_prediction_start(set.raw.0, Some(wake), payload) })?,
            How::Ordered => {
                let mut queue = ptr::null_mut();
                if let Err(error) = check(unsafe { sys::mlx_rt_gpu_queue(&mut queue) }) {
                    // not started: wake as the bridge would have
                    unsafe { wake(payload) };
                    return Err(error);
                }
                check(unsafe { sys::mlx_rt_coreai_prediction_encode(set.raw.0, queue, Some(wake), payload) })?
            }
        }
        Ok(Prediction { set: Some(set), wait })
    }

    /// An inference with every value given, and how the inputs and states were handed over.
    fn set_up(&self, cx: &mut Cx<'_>, inputs: &[(&str, &Array)], states: &[&State]) -> Result<SetUp> {
        use sys::mlx_rt_coreai_kind::*;
        for (name, _) in inputs {
            if !self.inputs.iter().any(|v| v.name == *name) {
                return Err(Error::new(format!("the function has no input {name:?}")));
            }
        }
        for state in states {
            if !self.states.iter().any(|v| v.name == state.name) {
                return Err(Error::new(format!("the function has no state {:?}", state.name)));
            }
        }
        let mut raw = sys::mlx_rt_coreai_prediction { ctx: ptr::null_mut() };
        check(unsafe { sys::mlx_rt_coreai_prediction_new(&mut raw, self.raw.0) })?;
        let raw = RawPrediction(raw);
        let mut report = Report::default();
        for (index, value) in self.inputs.iter().enumerate() {
            let mut given = inputs.iter().filter(|(name, _)| *name == value.name);
            let array = match (given.next(), given.next()) {
                (Some((_, array)), None) => *array,
                (None, _) => return Err(Error::new(format!("input {:?} was not given", value.name))),
                (Some(_), Some(_)) => return Err(Error::new(format!("input {:?} was given twice", value.name))),
            };
            let shape = value.fixed_shape()?;
            let mut ready = Array::empty();
            let mut prepared = sys::mlx_rt_copied::MLX_RT_COPIED_NO;
            check(unsafe {
                sys::mlx_rt_array_prepare(
                    &mut ready.raw,
                    &mut prepared,
                    array.raw,
                    value.dtype.raw(),
                    shape.as_ptr(),
                    shape.len() as i32,
                )
            })
            .map_err(|e| Error::new(format!("input {:?}: {}", value.name, e.message())))?;
            give(cx, &raw, MLX_RT_COREAI_INPUT, index, &ready, &shape, None)?;
            report.inputs.push(Handover {
                name: value.name.clone(),
                copied: match prepared {
                    sys::mlx_rt_copied::MLX_RT_COPIED_CONVERTED => Copied::Converted,
                    sys::mlx_rt_copied::MLX_RT_COPIED_CONTIGUOUS => Copied::Contiguous,
                    _ => Copied::No,
                },
                preferred_layout: value.prefers_row_major(),
            });
        }
        let mut outputs = Vec::with_capacity(self.outputs.len());
        for (index, value) in self.outputs.iter().enumerate() {
            let shape = value.fixed_shape()?;
            let array = unwritten(&shape, value.dtype)?;
            give(cx, &raw, MLX_RT_COREAI_OUTPUT, index, &array, &shape, None)?;
            outputs.push(cx.own(array));
        }
        for (index, value) in self.states.iter().enumerate() {
            let mut given = states.iter().filter(|s| s.name == value.name);
            let state = match (given.next(), given.next()) {
                (Some(state), None) => *state,
                (None, _) => return Err(Error::new(format!("state {:?} was not given", value.name))),
                (Some(_), Some(_)) => return Err(Error::new(format!("state {:?} was given twice", value.name))),
            };
            let shape = value.fixed_shape()?;
            let array = cx.borrow(&state.array)?.clone();
            if state.busy.swap(true, Ordering::AcqRel) {
                return Err(Error::new(format!("state {:?} is in use by an inference that has not ended", value.name)));
            }
            // the state is free again when the bridge lets go of the pin
            give(cx, &raw, MLX_RT_COREAI_STATE, index, &array, &shape, Some(state.busy.clone()))?;
            report.states.push(Handover {
                name: value.name.clone(),
                copied: Copied::No,
                preferred_layout: value.prefers_row_major(),
            });
        }
        Ok(SetUp { raw, function: self.clone(), outputs, report })
    }
}

impl std::fmt::Debug for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Function")
            .field("name", &self.name)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("states", &self.states)
            .finish()
    }
}

/// A new array of `shape` in memory of MLX's allocator that no other array shares, not written.
fn unwritten(shape: &[i32], dtype: Dtype) -> Result<Array> {
    let mut array = Array::empty();
    check(unsafe { sys::mlx_rt_array_new_unwritten(&mut array.raw, shape.as_ptr(), shape.len() as i32, dtype.raw()) })?;
    Ok(array)
}

/// A copy of `array`, evaluated, row-major, in a buffer that no other array shares.
fn unshared(array: &Array) -> Result<Array> {
    let mut copy = Array::empty();
    check(unsafe { sys::mlx_rt_array_new_unshared(&mut copy.raw, array.raw) })?;
    Ok(copy)
}

/// Gives `array` (evaluated, contiguous, of the value's type and shape) to the inference as value
/// `index` of `kind`, pinned on the worker until Core AI lets go of it.
fn give(
    cx: &mut Cx<'_>,
    raw: &RawPrediction,
    kind: sys::mlx_rt_coreai_kind,
    index: usize,
    array: &Array,
    shape: &[i32],
    busy: Option<Arc<AtomicBool>>,
) -> Result<()> {
    let pin = Box::into_raw(Box::new(Pin { _array: cx.pin(array.clone()), busy }));
    let mut buffer = ptr::null_mut();
    let mut offset = 0usize;
    if let Err(error) = check(unsafe { sys::mlx_rt_array_metal_buffer(&mut buffer, &mut offset, array.raw) }) {
        unsafe { release_pin(pin.cast()) };
        return Err(error);
    }
    // the bridge calls `release_pin` exactly once, also when this fails
    check(unsafe {
        sys::mlx_rt_coreai_prediction_set(
            raw.0,
            kind,
            index,
            buffer,
            offset,
            shape.as_ptr(),
            shape.len() as i32,
            pin.cast(),
            Some(release_pin),
        )
    })
}

/// An inference with everything given: what the outputs are read from once it has ended.
struct SetUp {
    raw: RawPrediction,
    function: Function,
    outputs: Vec<Owned<Array>>,
    report: Report,
}

impl SetUp {
    fn is_done(&self) -> bool {
        unsafe { sys::mlx_rt_coreai_prediction_done(self.raw.0) }
    }

    fn finish(self, cx: &mut Cx<'_>) -> Result<Outputs> {
        let count = self.function.outputs.len();
        let mut copied = vec![false; count];
        check(unsafe { sys::mlx_rt_coreai_prediction_finish(self.raw.0, copied.as_mut_ptr(), count) })?;
        let mut report = self.report;
        let mut arrays = Vec::with_capacity(count);
        for ((value, owned), copied) in self.function.outputs.iter().zip(&self.outputs).zip(copied) {
            arrays.push((value.name.clone(), Some(cx.borrow(owned)?.clone())));
            report.outputs.push(Handover {
                name: value.name.clone(),
                copied: if copied { Copied::CoreAiAllocated } else { Copied::No },
                preferred_layout: value.prefers_row_major(),
            });
        }
        Ok(Outputs { arrays, report })
    }
}

/// An inference that Core AI runs outside the worker ([`Function::predict`],
/// [`Function::predict_ordered`]).
///
/// `Send`: a task keeps it in its closure between the step that started it and the step that
/// reads it. Dropping it before it has ended, as cancelling the task does, lets the inference run
/// to its end; what it was given is let go of then, and its states are free again.
pub struct Prediction {
    set: Option<SetUp>,
    wait: Wait,
}

impl Prediction {
    /// What the step that started the inference returns, as [`Step::Wait`](crate::Step::Wait):
    /// woken when it has ended, successfully or not.
    pub fn wait(&self) -> Wait {
        self.wait.clone()
    }

    /// True once the inference has ended, successfully or not.
    pub fn is_done(&self) -> bool {
        self.set.as_ref().is_some_and(SetUp::is_done)
    }

    /// The outputs, as arrays of this worker, once the inference has ended; Core AI's error if it
    /// failed. An error if it has not ended yet.
    pub fn finish(mut self, cx: &mut Cx<'_>) -> Result<Outputs> {
        if !self.is_done() {
            return Err(Error::new("the inference has not ended; return Step::Wait(prediction.wait()) first"));
        }
        self.set.take().expect("a prediction is finished once").finish(cx)
    }

    /// For tests: cancels the Swift task that runs the inference.
    #[doc(hidden)]
    pub fn cancel_task(&self) {
        if let Some(set) = &self.set {
            unsafe { sys::_mlx_rt_coreai_prediction_cancel_task(set.raw.0) }
        }
    }
}

impl std::fmt::Debug for Prediction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Prediction({})", if self.is_done() { "ended" } else { "running" })
    }
}

/// The outputs of an inference, as arrays of the worker, with the [`Report`] of what was copied.
pub struct Outputs {
    arrays: Vec<(String, Option<Array>)>,
    report: Report,
}

impl Outputs {
    /// Output `name`, taken out. An error if the function has no such output or it was taken
    /// already.
    pub fn take(&mut self, name: &str) -> Result<Array> {
        let slot = self
            .arrays
            .iter_mut()
            .find(|(given, _)| given == name)
            .ok_or_else(|| Error::new(format!("the function has no output {name:?}")))?;
        slot.1.take().ok_or_else(|| Error::new(format!("output {name:?} was taken already")))
    }

    /// Output `name`, if the function has it and it has not been taken.
    pub fn get(&self, name: &str) -> Option<&Array> {
        self.arrays.iter().find(|(given, _)| given == name).and_then(|(_, array)| array.as_ref())
    }

    /// What was copied, value by value.
    pub fn report(&self) -> &Report {
        &self.report
    }
}

impl std::fmt::Debug for Outputs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Outputs").field("arrays", &self.arrays).field("report", &self.report).finish()
    }
}
