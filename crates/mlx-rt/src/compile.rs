//! Compiled functions: a chain of operations traced once and run as a fused graph afterwards.
//!
//! A function over arrays normally costs one graph node, and on the GPU one kernel, per operation,
//! every time it is called. [`Compiled`] has MLX record what the function does the first time it
//! sees inputs of a given shape and element type, simplify that recording, fuse its element-wise
//! runs into single kernels, and replay it for every later call. For the small helpers a model
//! calls in every layer of every step, an activation or a gate, this is where the time goes.
//!
//! This is `mx.compile` of the Python API (`mlx_compile` in mlx-c), with a Rust closure as the
//! function.
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::panic::{catch_unwind, AssertUnwindSafe};

use mlx_rt_sys as sys;

use crate::array::{Array, Stream};
use crate::error::{check, install_handler, Error, Result};
use crate::io::ArrayMap;
use crate::shape::ArrayList;
use crate::worker::panic_text;

/// The closure as it is handed to MLX: behind one thin pointer.
pub(crate) type Function = Box<dyn Fn(&[Array]) -> Result<Vec<Array>>>;

thread_local! {
    /// Why the function of the call under way failed. MLX only learns that it did; the call that
    /// started the trace picks the reason up here.
    pub(crate) static FAILURE: RefCell<Option<Error>> = const { RefCell::new(None) };
}

/// A function from arrays to arrays that MLX traces once per kind of input and replays afterwards.
///
/// ```
/// use mlx_rt::{Array, Compiled};
///
/// // x * sigmoid(x), as one kernel
/// let silu = Compiled::new(|inputs| Ok(vec![inputs[0].mul(&inputs[0].sigmoid()?)?])).unwrap();
/// let x = Array::from_f32(&[-1.0, 0.0, 2.0], &[3]).unwrap();
/// let y = silu.call(&[&x]).unwrap();
/// assert_eq!(y.len(), 1);
/// assert_eq!(y[0].shape(), vec![3]);
/// ```
///
/// # What the function may do
///
/// The function does not run on every call. It runs when [`Compiled::call`] meets a combination of
/// input shapes and element types it has not seen (with [`Compiled::shapeless`]: of ranks and
/// element types), and what it is given then are placeholders, not values. So:
///
/// - It must be a function of its inputs alone. What it reads from elsewhere, a captured number or
///   a counter, is fixed into the recording as it was during the trace.
/// - An array it captures rather than takes as an input becomes a constant of the recording. That
///   suits weights that never change; it is wrong for anything that does.
/// - A position it reads or writes at is fixed into the recording when it is a number. A step
///   that moves along a buffer, a cache that grows by one position per call, takes the position as
///   an input array and uses [`Array::slice_dynamic`] and [`Array::slice_update_dynamic`]: one
///   recording then serves every position.
/// - It cannot read values: [`Array::eval`], [`Array::item`] or [`Array::to_vec`] on an input, or
///   on anything computed from one, is an error. Shapes and element types can be read; under
///   [`Compiled::shapeless`] the shapes are those of the first call.
/// - An array it stores somewhere outside itself during a trace is a placeholder without a value,
///   and using it later is an error.
///
/// # Failures
///
/// An error the function returns comes back from [`Compiled::call`] as it is. A panic inside the
/// function is caught there and comes back as an error too: it does not unwind into MLX. Neither
/// leaves a recording behind; the next call traces again.
///
/// # Threads
///
/// MLX keeps the recordings per thread, so a `Compiled` belongs to the thread it was made on, like
/// an [`Array`]: it is neither `Send` nor `Sync`. In an engine it is part of what a
/// [`Worker`](crate::Worker) owns, a field of the model behind an [`Owned`](crate::Owned) handle.
/// The closure itself does not have to be `Send` for the same reason: it is created, called and
/// dropped on that one thread.
///
/// ```compile_fail
/// use mlx_rt::{Compiled, Worker};
///
/// let worker = Worker::spawn("example").unwrap();
/// let double = Compiled::new(|inputs| Ok(vec![inputs[0].add(&inputs[0])?])).unwrap();
/// worker.run(move || double.call(&[]).map(|_| ())).unwrap();
/// ```
///
/// `Clone` gives another handle to the same function and the same recordings. The closure, and
/// what it captured, is dropped with the last handle.
///
/// Setting `MLX_DISABLE_COMPILE` in the environment makes every call run the function directly,
/// which is how to find out whether a wrong result comes from the function or from the fusing.
pub struct Compiled {
    raw: sys::mlx_closure,
    /// The recordings are in a table of the thread that made them
    _not_send: PhantomData<*const ()>,
}

impl Compiled {
    /// Compiles `function`, with one recording for every combination of input shapes and element
    /// types it is called with.
    pub fn new<F>(function: F) -> Result<Compiled>
    where
        F: Fn(&[Array]) -> Result<Vec<Array>> + 'static,
    {
        Compiled::build(Box::new(function), false)
    }

    /// Compiles `function` with one recording for all input shapes of the same ranks and element
    /// types. A model calls its helpers with a prompt of every length; without this each length
    /// is traced and kept.
    ///
    /// The function must then not depend on the sizes it sees during the trace: an operation that
    /// is given a size taken from an input's shape, a `reshape` for one, has that number fixed in
    /// the recording and is wrong for the next shape. Element-wise chains are safe.
    pub fn shapeless<F>(function: F) -> Result<Compiled>
    where
        F: Fn(&[Array]) -> Result<Vec<Array>> + 'static,
    {
        Compiled::build(Box::new(function), true)
    }

    fn build(function: Function, shapeless: bool) -> Result<Compiled> {
        install_handler();
        // MLX files a recording under the thread's default stream, which exists from the first
        // operation on. A function first called before any operation would be filed under "none
        // yet" and traced a second time on its next call; asking for the stream creates it.
        drop(Stream::default_gpu());
        let plain = Closure::of(function)?;
        let mut compiled = Closure(unsafe { sys::mlx_closure_new() });
        check(unsafe { sys::mlx_compile(&mut compiled.0, plain.0, shapeless) })?;
        let compiled = ManuallyDrop::new(compiled);
        Ok(Compiled { raw: compiled.0, _not_send: PhantomData })
    }

    /// Calls the function. The first call with inputs of a new kind traces it; see the type's
    /// description for what that means. The result is lazy like that of any operation.
    pub fn call(&self, inputs: &[&Array]) -> Result<Vec<Array>> {
        let list = ArrayList::of(inputs);
        let mut out = ArrayList::empty();
        FAILURE.with(|slot| slot.borrow_mut().take());
        let status = unsafe { sys::mlx_closure_apply(&mut out.raw, self.raw, list.raw) };
        if let Err(said) = check(status) {
            // what the function itself reported, if it was the function that failed
            return Err(FAILURE.with(|slot| slot.borrow_mut().take()).unwrap_or(said));
        }
        out.arrays()
    }
}

impl Clone for Compiled {
    /// Another handle to the same compiled function.
    fn clone(&self) -> Self {
        let mut raw = unsafe { sys::mlx_closure_new() };
        // setting a fresh handle from a live one cannot fail
        unsafe { sys::mlx_closure_set(&mut raw, self.raw) };
        Compiled { raw, _not_send: PhantomData }
    }
}

impl Drop for Compiled {
    fn drop(&mut self) {
        unsafe { sys::mlx_closure_free(self.raw) };
    }
}

impl std::fmt::Debug for Compiled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Compiled")
    }
}

/// An mlx-c closure handle, freed on drop.
pub(crate) struct Closure(pub(crate) sys::mlx_closure);

impl Closure {
    /// The function as a closure of mlx-c's, which MLX calls to trace it.
    pub(crate) fn of(function: Function) -> Result<Closure> {
        let payload = Box::into_raw(Box::new(function));
        // from here on MLX owns the payload: it calls `release` when the last copy of the closure
        // goes, also when a call that was given the closure fails
        let plain =
            Closure(unsafe { sys::mlx_closure_new_func_payload(Some(trampoline), payload.cast(), Some(release)) });
        if plain.0.ctx.is_null() {
            check(1)?;
            return Err(Error::new("MLX returned no closure"));
        }
        Ok(plain)
    }
}

impl Drop for Closure {
    fn drop(&mut self) {
        unsafe { sys::mlx_closure_free(self.0) };
    }
}

/// What MLX calls to trace the function. `input` stays mlx-c's; `res` is an empty list to fill.
/// Returns non-zero on failure, with the reason left in [`FAILURE`]. Nothing unwinds out of here.
unsafe extern "C" fn trampoline(
    res: *mut sys::mlx_vector_array,
    input: sys::mlx_vector_array,
    payload: *mut c_void,
) -> i32 {
    traced(res, || {
        let function = &*(payload as *const Function);
        // mlx-c frees its list after the call; the arrays taken out of it are references of ours
        let inputs = ManuallyDrop::new(ArrayList { raw: input }).arrays()?;
        function(&inputs)
    })
}

/// Runs the function of a trace and puts its results into `res`: 0, or non-zero with the reason
/// left in [`FAILURE`], a panic included.
unsafe fn traced(res: *mut sys::mlx_vector_array, function: impl FnOnce() -> Result<Vec<Array>>) -> i32 {
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
        let outputs = function()?;
        let handles: Vec<sys::mlx_array> = outputs.iter().map(|array| array.raw).collect();
        check(sys::mlx_vector_array_set_data(res, handles.as_ptr(), handles.len()))
    }));
    let failure = match outcome {
        Ok(Ok(())) => return 0,
        Ok(Err(error)) => error,
        Err(panic) => {
            let error = Error::new(format!("a compiled function panicked: {}", panic_text(panic.as_ref())));
            // a payload whose own drop panics is not let out either
            let _ = catch_unwind(AssertUnwindSafe(move || drop(panic)));
            error
        }
    };
    FAILURE.with(|slot| *slot.borrow_mut() = Some(failure));
    1
}

/// What MLX calls when the last copy of the closure is gone.
unsafe extern "C" fn release(payload: *mut c_void) {
    let function = Box::from_raw(payload as *mut Function);
    // what the closure captured may panic in its drop; that stays on this side too
    let _ = catch_unwind(AssertUnwindSafe(move || drop(function)));
}

/// A function of positional and named inputs, as it is handed to MLX.
pub(crate) type NamedFunction = Box<dyn Fn(&[Array], &HashMap<String, Array>) -> Result<Vec<Array>>>;

/// An mlx-c closure with keyword arguments, freed on drop.
pub(crate) struct NamedClosure(pub(crate) sys::mlx_closure_kwargs);

impl NamedClosure {
    pub(crate) fn of(function: NamedFunction) -> Result<NamedClosure> {
        let payload = Box::into_raw(Box::new(function));
        // MLX owns the payload from here on, as in `Closure::of`
        let raw = unsafe {
            sys::mlx_closure_kwargs_new_func_payload(Some(named_trampoline), payload.cast(), Some(named_release))
        };
        let closure = NamedClosure(raw);
        if closure.0.ctx.is_null() {
            check(1)?;
            return Err(Error::new("MLX returned no closure"));
        }
        Ok(closure)
    }
}

impl Drop for NamedClosure {
    fn drop(&mut self) {
        unsafe { sys::mlx_closure_kwargs_free(self.0) };
    }
}

/// [`trampoline`] for a function with named inputs. The list and the map stay mlx-c's.
unsafe extern "C" fn named_trampoline(
    res: *mut sys::mlx_vector_array,
    input: sys::mlx_vector_array,
    named: sys::mlx_map_string_to_array,
    payload: *mut c_void,
) -> i32 {
    traced(res, || {
        let function = &*(payload as *const NamedFunction);
        let inputs = ManuallyDrop::new(ArrayList { raw: input }).arrays()?;
        let named = ManuallyDrop::new(ArrayMap { raw: named }).entries()?;
        function(&inputs, &named)
    })
}

unsafe extern "C" fn named_release(payload: *mut c_void) {
    let function = Box::from_raw(payload as *mut NamedFunction);
    let _ = catch_unwind(AssertUnwindSafe(move || drop(function)));
}
