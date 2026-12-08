//! Functions as files: a computation traced once and saved with its constants, to be loaded and
//! called without the code that built it. This is `mx.export_function` and `mx.import_function`
//! of the Python API, and the files are the same (`.mlxfn`): a function exported from Python,
//! a model's forward pass with its weights for instance, is loaded and called here, and the
//! other way round.
//!
//! A file holds the graphs of the traces made at export, one per kind of input (shapes and
//! element types; ranks and element types for a shapeless export), and the arrays the function
//! captured. MLX reads only files of its own version of the format.
use std::marker::PhantomData;
use std::path::Path;

use mlx_rt_sys as sys;

use crate::array::Array;
use crate::compile::{Closure, FAILURE};
use crate::error::{c_string, check, install_handler, Error, Result};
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
        let map = ArrayMap::new();
        for (name, array) in named {
            let name = c_string(name)?;
            check(unsafe { sys::mlx_map_string_to_array_insert(map.raw, name.as_ptr(), array.raw) })?;
        }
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
    FAILURE.with(|slot| slot.borrow_mut().take());
    let status = unsafe { sys::mlx_export_function(file.as_ptr(), closure.0, list.raw, shapeless) };
    match check(status) {
        Ok(()) => Ok(()),
        // what the function itself reported, if it was the function that failed
        Err(said) => Err(FAILURE.with(|slot| slot.borrow_mut().take()).unwrap_or(said)),
    }
}
