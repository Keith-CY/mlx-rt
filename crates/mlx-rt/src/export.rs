//! Functions as files: a computation traced once and saved with its constants, to be loaded and
//! called without the code that built it. This is `mx.export_function` and `mx.import_function`
//! of the Python API, and the files are the same (`.mlxfn`): a function exported from Python,
//! a model's forward pass with its weights for instance, is loaded and called here, and the
//! other way round.
//!
//! A file holds the graphs of the traces made at export, one per kind of input (shapes and
//! element types; ranks and element types for a shapeless export), and the arrays the function
//! captured. MLX reads only files of its own version of the format.
//!
//! [`export_function`] writes a file of one trace, and [`export_function_with`] one of a function
//! with named inputs, Python's keyword arguments. [`Exporter`] is `mx.exporter`: it adds traces
//! to one file call by call, so that one file serves several kinds of input.
use std::cell::Cell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::path::Path;

use mlx_rt_sys as sys;

use crate::array::Array;
use crate::compile::{Closure, NamedClosure, FAILURE};
use crate::error::{check, install_handler, Error, Result};
use crate::io::{c_path, ArrayMap};
use crate::shape::ArrayList;

/// A function loaded from a file that `mx.export_function` (or [`export_function`]) wrote.
///
/// It belongs to the thread that loaded it, like the arrays it holds: its operations run on that
/// thread's streams, on the device each was exported on (the GPU for a function exported there,
/// inside [`on_cpu`](crate::on_cpu) too).
pub struct ImportedFunction {
    raw: sys::mlx_imported_function,
    /// It holds arrays, which belong to the thread that made them
    _not_send: PhantomData<*const ()>,
}

impl ImportedFunction {
    /// Loads the function of the file at `path`. A file that is missing, not an exported
    /// function, or from a version of MLX whose format this one does not read is an error.
    pub fn load(path: impl AsRef<Path>) -> Result<ImportedFunction> {
        install_handler();
        let file = c_path(path.as_ref())?;
        let raw = unsafe { sys::mlx_imported_function_new(file.as_ptr()) };
        if raw.ctx.is_null() {
            check(1)?;
            return Err(Error::new("MLX returned no function"));
        }
        Ok(ImportedFunction { raw, _not_send: PhantomData })
    }

    /// Calls the function with positional inputs. They have to be of a kind the function was
    /// exported for: the same number, element types and shapes (ranks, for a shapeless export)
    /// as one of its traces; anything else is an error. The results are lazy like those of any
    /// operation.
    pub fn call(&self, inputs: &[&Array]) -> Result<Vec<Array>> {
        let list = ArrayList::of(inputs);
        let mut out = ArrayList::empty();
        check(unsafe { sys::mlx_imported_function_apply(&mut out.raw, self.raw, list.raw) })?;
        out.arrays()
    }

    /// Calls a function that was exported with keyword arguments (`mx.export_function(file, f,
    /// x, scale=s)`): the positional inputs, then the named ones in any order.
    pub fn call_with(&self, inputs: &[&Array], named: &[(&str, &Array)]) -> Result<Vec<Array>> {
        let list = ArrayList::of(inputs);
        let map = ArrayMap::of(named)?;
        let mut out = ArrayList::empty();
        check(unsafe { sys::mlx_imported_function_apply_kwargs(&mut out.raw, self.raw, list.raw, map.raw) })?;
        out.arrays()
    }
}

impl Drop for ImportedFunction {
    fn drop(&mut self) {
        unsafe { sys::mlx_imported_function_free(self.raw) };
    }
}

impl std::fmt::Debug for ImportedFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ImportedFunction")
    }
}

/// Traces `function` with `inputs` and writes the trace to the file at `path`, for
/// [`ImportedFunction::load`] or Python's `mx.import_function`.
///
/// The function is called once, with placeholders for the inputs, and what holds for a
/// [`Compiled`](crate::Compiled) function holds for it: it cannot read values, and the arrays it
/// captures are written into the file as constants (a model's weights, if it captures them).
/// With `shapeless`, the file's function takes inputs of any shape with the ranks and element
/// types of `inputs`, and must not depend on the sizes it saw.
pub fn export_function<F>(path: impl AsRef<Path>, function: F, inputs: &[&Array], shapeless: bool) -> Result<()>
where
    F: Fn(&[Array]) -> Result<Vec<Array>> + 'static,
{
    install_handler();
    let file = c_path(path.as_ref())?;
    let closure = Closure::of(Box::new(function))?;
    let list = ArrayList::of(inputs);
    tracing(|| unsafe { sys::mlx_export_function(file.as_ptr(), closure.0, list.raw, shapeless) })
}

/// Runs a call of mlx-c's that traces a function of ours, and gives what the function itself
/// reported if it was the function that failed.
fn tracing(call: impl FnOnce() -> i32) -> Result<()> {
    FAILURE.with(|slot| slot.borrow_mut().take());
    match check(call()) {
        Ok(()) => Ok(()),
        Err(said) => Err(FAILURE.with(|slot| slot.borrow_mut().take()).unwrap_or(said)),
    }
}

/// [`export_function`] for a function with named inputs: `mx.export_function(file, f, *inputs,
/// **named)`. The function is given the positional inputs and the named ones by name; the file's
/// function is called the same way, with [`ImportedFunction::call_with`] here or with keyword
/// arguments in Python.
///
/// A named input is an input like the others, not a constant: the caller of the file's function
/// gives its value, of the element type and shape (rank, for a shapeless export) it had here.
/// Which inputs are named is part of what the file was exported for: an input exported by name
/// has to be given by that name. (The other way round MLX is lenient: it takes the last
/// positional inputs of a trace under any names, in the order of the names. Nothing here relies
/// on that.)
///
/// ```no_run
/// use mlx_rt::{export_function_with, Array, ImportedFunction};
///
/// let x = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
/// let scale = Array::scalar(0.5f32).unwrap();
/// export_function_with(
///     "scaled.mlxfn",
///     |inputs, named| Ok(vec![inputs[0].mul(&named["scale"])?]),
///     &[&x],
///     &[("scale", &scale)],
///     false,
/// )
/// .unwrap();
/// let scaled = ImportedFunction::load("scaled.mlxfn").unwrap();
/// let half = scaled.call_with(&[&x], &[("scale", &scale)]).unwrap();
/// ```
pub fn export_function_with<F>(
    path: impl AsRef<Path>,
    function: F,
    inputs: &[&Array],
    named: &[(&str, &Array)],
    shapeless: bool,
) -> Result<()>
where
    F: Fn(&[Array], &HashMap<String, Array>) -> Result<Vec<Array>> + 'static,
{
    install_handler();
    let file = c_path(path.as_ref())?;
    let closure = NamedClosure::of(Box::new(function))?;
    let (list, map) = (ArrayList::of(inputs), ArrayMap::of(named)?);
    tracing(|| unsafe { sys::mlx_export_function_kwargs(file.as_ptr(), closure.0, list.raw, map.raw, shapeless) })
}

/// A file of exported traces that is added to call by call: `mx.exporter` of the Python API.
///
/// Where [`export_function`] writes a file of one trace, an exporter traces its function once for
/// every kind of input it is shown, and the file's function then takes each of those kinds: a
/// layer exported for a batch of one and for a batch of eight, or with and without an optional
/// input.
///
/// ```no_run
/// use mlx_rt::{Array, Dtype, Exporter, ImportedFunction};
///
/// let exporter = Exporter::new("double.mlxfn", |inputs| Ok(vec![inputs[0].add(&inputs[0])?]), false).unwrap();
/// exporter.trace(&[&Array::zeros(&[1, 4], Dtype::Float32).unwrap()]).unwrap();
/// exporter.trace(&[&Array::zeros(&[8, 4], Dtype::Float32).unwrap()]).unwrap();
/// drop(exporter);
/// let double = ImportedFunction::load("double.mlxfn").unwrap();
/// ```
///
/// # The file
///
/// Making the exporter creates the file, or empties the one that is there, before any trace:
/// unlike [`save_safetensors`](crate::save_safetensors), nothing is kept of an existing file
/// should the export fail. After every [`Exporter::trace`] that returned `Ok` the file is whole
/// and holds the traces so far; without one it is a function that takes no input of any kind.
/// The file is closed when the exporter is dropped. An array the function captures is written
/// once, however many traces use it. It is written as its values only if it has them: one that
/// is not evaluated yet goes into the file as the operations that would compute it, and one
/// that is still to be read from a file (a weight just loaded) cannot be written at all, which
/// fails the trace. Evaluate what the function captures before the first trace.
///
/// # Traces
///
/// What the function may do during a trace is what it may do in [`export_function`] and in a
/// [`Compiled`](crate::Compiled) function. Two traces have to differ in what tells them apart
/// when the file's function is called: the number of inputs, the names of the named ones, the
/// element types, and the shapes (the ranks, for a shapeless export). Tracing the same kind
/// twice is an error that leaves the exporter and the file as they were.
///
/// MLX compares a new trace with the ones before it input by input, the named ones after the
/// positional ones in the order of their names, and requires only that the names of the earlier
/// trace are among the new one's. So a trace with named inputs is refused as a repetition after
/// a positional trace of as many inputs of the same types and shapes; made in the other order,
/// both are in the file and each call finds its own.
///
/// # A trace that fails
///
/// When the function returns an error or panics during a trace, or the file cannot be written,
/// the trace fails with that error and the exporter is finished: every later trace is an error.
/// MLX keeps a record of the trace it had begun, and comparing a later trace with that record
/// reads memory that is not there (a crash, in the Python MLX of the same version), so this
/// library does not let it come to that. A trace whose function failed wrote nothing: the file
/// holds the traces before it. A trace that failed while it was being written (an operation MLX
/// has no file form for, a full disk) leaves a file that is not a function any more.
///
/// # Threads
///
/// An exporter holds its function and the arrays that function captured, so it belongs to the
/// thread that made it, like a [`Compiled`](crate::Compiled) function.
pub struct Exporter {
    raw: sys::mlx_function_exporter,
    /// Whether the function takes named inputs
    named: bool,
    /// Whether a trace failed after MLX had begun to record it
    failed: Cell<bool>,
    _not_send: PhantomData<*const ()>,
}

impl Exporter {
    /// An exporter of `function` to the file at `path`, which is created or emptied here. With
    /// `shapeless`, each trace serves every shape of its ranks and element types, as in
    /// [`export_function`].
    pub fn new<F>(path: impl AsRef<Path>, function: F, shapeless: bool) -> Result<Exporter>
    where
        F: Fn(&[Array]) -> Result<Vec<Array>> + 'static,
    {
        install_handler();
        let file = c_path(path.as_ref())?;
        let closure = Closure::of(Box::new(function))?;
        let raw = unsafe { sys::mlx_function_exporter_new(file.as_ptr(), closure.0, shapeless) };
        Exporter::made(raw, false)
    }

    /// [`Exporter::new`] for a function with named inputs, as [`export_function_with`] takes it.
    /// Its traces are made with [`Exporter::trace_with`]; a trace may name other inputs than the
    /// one before it, and the function is given the ones of the trace under way.
    pub fn with_named<F>(path: impl AsRef<Path>, function: F, shapeless: bool) -> Result<Exporter>
    where
        F: Fn(&[Array], &HashMap<String, Array>) -> Result<Vec<Array>> + 'static,
    {
        install_handler();
        let file = c_path(path.as_ref())?;
        let closure = NamedClosure::of(Box::new(function))?;
        // mlx-c makes an exporter from a function of positional inputs only
        let raw = unsafe { sys::mlx_rt_function_exporter_new_kwargs(file.as_ptr(), closure.0, shapeless) };
        Exporter::made(raw, true)
    }

    fn made(raw: sys::mlx_function_exporter, named: bool) -> Result<Exporter> {
        if raw.ctx.is_null() {
            check(1)?;
            return Err(Error::new("MLX returned no exporter"));
        }
        Ok(Exporter { raw, named, failed: Cell::new(false), _not_send: PhantomData })
    }

    /// Traces the function with `inputs` and adds the trace to the file.
    pub fn trace(&self, inputs: &[&Array]) -> Result<()> {
        let list = ArrayList::of(inputs);
        self.add(|| unsafe { sys::mlx_function_exporter_apply(self.raw, list.raw) })
    }

    /// Traces the function with positional and named inputs and adds the trace to the file. An
    /// exporter made with [`Exporter::new`] has a function that takes no named input, and
    /// naming one for it is an error.
    pub fn trace_with(&self, inputs: &[&Array], named: &[(&str, &Array)]) -> Result<()> {
        if !self.named && !named.is_empty() {
            return Err(Error::new(
                "this exporter's function takes no named inputs: make the exporter with Exporter::with_named",
            ));
        }
        let (list, map) = (ArrayList::of(inputs), ArrayMap::of(named)?);
        self.add(|| unsafe { sys::mlx_function_exporter_apply_kwargs(self.raw, list.raw, map.raw) })
    }

    /// Runs one trace, unless an earlier one failed, and remembers it if this one does.
    fn add(&self, trace: impl FnOnce() -> i32) -> Result<()> {
        if self.failed.get() {
            return Err(Error::new(
                "an earlier trace of this exporter failed, and MLX cannot add to it after that: \
                 the file holds the traces before the one that failed",
            ));
        }
        let outcome = tracing(trace);
        // MLX refuses a repetition before it records anything; after any other failure its
        // record of the trace it had begun is not safe to compare a later trace with
        if outcome.as_ref().is_err_and(|error| !error.message().contains(REPEATED)) {
            self.failed.set(true);
        }
        outcome
    }
}

/// What MLX says of a trace of a kind the exporter already has.
const REPEATED: &str = "twice with the same signature";

impl Drop for Exporter {
    fn drop(&mut self) {
        unsafe { sys::mlx_function_exporter_free(self.raw) };
    }
}

impl std::fmt::Debug for Exporter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Exporter")
    }
}
