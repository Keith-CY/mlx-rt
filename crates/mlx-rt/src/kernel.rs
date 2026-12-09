//! Custom Metal kernels: a kernel body in Metal Shading Language, run on arrays like any other
//! operation. This is `mx.fast.metal_kernel` of the Python API and `MLXFast.metalKernel` of the
//! Swift one (`mlx_fast_metal_kernel_*` in mlx-c).
use std::collections::HashSet;
use std::ffi::CString;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use mlx_rt_sys as sys;

use crate::array::{Array, Stream};
use crate::dtype::Dtype;
use crate::error::{c_string, check, install_handler, Error, Result};
use crate::shape::ArrayList;

/// What a kernel is made of: its body and the names it refers to.
///
/// MLX writes the kernel's signature from these: an input named `x` is a `const device T* x` (a
/// `const constant T*` if it has fewer than 8 elements, a `const constant T&` if it has no
/// dimension), with `T` the input's element type; an output named `y` is a `device T* y`, or
/// `device atomic<T>* y` with [`KernelSource::atomic_outputs`]. If the body mentions `x_shape`,
/// `x_strides` or `x_ndim`, those come in as arguments too. Metal's thread attributes
/// (`thread_position_in_grid`, `threads_per_threadgroup`, `thread_index_in_simdgroup`, ...) are
/// arguments as soon as the body mentions them. Template arguments ([`Launch::template`]) make the
/// kernel a template. The body is what goes between the braces.
#[derive(Debug, Clone, Copy)]
pub struct KernelSource<'a> {
    /// Letters, digits and underscores. MLX names each compiled instantiation after it.
    pub name: &'a str,
    pub inputs: &'a [&'a str],
    /// At least one.
    pub outputs: &'a [&'a str],
    /// The body of the kernel function.
    pub source: &'a str,
    /// What goes before the function: helper functions, `#include`s of MLX's own Metal headers.
    /// MLX's `utils.h` is always included (it has `elem_to_loc` for strided inputs).
    pub header: &'a str,
    /// Whether inputs that are not row-contiguous (a transpose, a broadcast, a strided slice) are
    /// copied into row-contiguous arrays before the call. On by default. Off, the body reads
    /// through `x_shape` and `x_strides`, with `elem_to_loc` for instance.
    pub row_contiguous: bool,
    /// Whether the outputs are arrays of Metal atomics, for kernels in which several threads add
    /// to the same element. Usually with [`Launch::init_value`], since MLX does not otherwise fill
    /// the outputs.
    pub atomic_outputs: bool,
}

impl<'a> KernelSource<'a> {
    /// A kernel without a header, with row-contiguous inputs and plain outputs.
    pub fn new(name: &'a str, inputs: &'a [&'a str], outputs: &'a [&'a str], source: &'a str) -> KernelSource<'a> {
        KernelSource { name, inputs, outputs, source, header: "", row_contiguous: true, atomic_outputs: false }
    }
}

/// A template argument of a kernel: the body sees it as a compile-time constant or type of that
/// name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TemplateArg {
    Int(i32),
    Bool(bool),
    /// An element type, as the Metal type MLX uses for it (`float`, `half`, `bfloat16_t`, ...)
    Dtype(Dtype),
}

/// How one call of a kernel is run.
///
/// The grid is counted in threads, not in threadgroups. MLX dispatches it with Metal's
/// `dispatchThreads`, which takes the size of the whole grid, while `dispatchThreadgroups`, which
/// many Metal examples use, takes the number of threadgroups. A kernel that should run one thread
/// per element of an array of 1024 elements, in threadgroups of 256, has `grid: [1024, 1, 1]` and
/// `threadgroup: [256, 1, 1]`, not `grid: [4, 1, 1]`. A grid that is not a multiple of the
/// threadgroup gets a smaller threadgroup at its edge; the body may not need to check bounds then,
/// but it cannot assume full threadgroups.
#[derive(Debug, Clone, Copy)]
pub struct Launch<'a> {
    /// Threads along each axis of the grid, each at least 1.
    pub grid: [i32; 3],
    /// Threads along each axis of a threadgroup, each at least 1. Their product is limited by the
    /// kernel's pipeline (1024 at most on current GPUs, fewer for a kernel that uses many
    /// registers); a larger one is an error when the kernel runs.
    pub threadgroup: [i32; 3],
    /// The shape and element type of each output, in the order of [`KernelSource::outputs`].
    pub outputs: &'a [(&'a [i32], Dtype)],
    /// Template arguments, by name, in the order of the template's parameters.
    pub template: &'a [(&'a str, TemplateArg)],
    /// A value every element of the outputs is set to before the kernel runs. Without it the
    /// outputs' memory is not written before the kernel runs, and what the kernel does not write
    /// is undefined.
    pub init_value: Option<f32>,
}

impl Default for Launch<'_> {
    /// One thread, no outputs, no template arguments: a base to fill with `..Default::default()`.
    fn default() -> Self {
        Launch { grid: [1, 1, 1], threadgroup: [1, 1, 1], outputs: &[], template: &[], init_value: None }
    }
}

/// A custom Metal kernel, built once and called like an operation.
///
/// ```
/// use mlx_rt::fast::{KernelSource, Launch, MetalKernel};
/// use mlx_rt::{Array, Dtype};
///
/// let kernel = MetalKernel::new(&KernelSource::new(
///     "times_two",
///     &["x"],
///     &["y"],
///     "uint i = thread_position_in_grid.x; y[i] = 2 * x[i];",
/// ))
/// .unwrap();
/// let x = Array::from_f32(&[1.0, 2.0, 3.0], &[3]).unwrap();
/// // one thread per element: the grid counts threads, not threadgroups
/// let launch = Launch { grid: [3, 1, 1], threadgroup: [32, 1, 1], outputs: &[(&[3], Dtype::Float32)], ..Default::default() };
/// let y = kernel.call(&[&x], &launch).unwrap();
/// assert_eq!(y[0].to_vec_f32().unwrap(), [2.0, 4.0, 6.0]);
/// ```
///
/// # When it compiles, and what fails where
///
/// MLX writes the kernel's full source from the inputs it is given (their element types, and
/// whether each is a scalar, a small array or a large one), the outputs' element types and the
/// template arguments, and compiles each such instantiation the first time it runs, once per
/// process. A kernel that does not compile is therefore an error of the evaluation that first runs
/// it ([`Array::eval`], [`eval_all`](crate::eval_all)), with the Metal compiler's message, not of
/// [`MetalKernel::call`]. So is a threadgroup larger than the kernel allows. What `call` checks
/// itself: the number of inputs and of outputs, the grid and threadgroup sizes, and the names.
///
/// What a first run costs depends on whether the machine has seen the source before: Metal keeps
/// what it compiles on disk, for the user, so a kernel that took tens of milliseconds in the
/// first process takes about one in the next (measured in `examples/kernel_cache_bench.rs`; see
/// milestone 10 of `docs/design.md` for what is found again by whom).
///
/// [`MetalKernel::compilations`] counts the instantiations this kernel has asked for, so that an
/// engine can tell a kernel that is compiled again at every step, because a template argument
/// follows the sequence length for instance. Two kernels of the same name and body share MLX's
/// compiled libraries; each counts its own.
///
/// # Threads
///
/// `Send` and `Sync`: the kernel holds strings and MLX's function object, which captures its
/// configuration by value and guards its cache of generated sources with a lock. A model builds
/// its kernels once, in a field or a `OnceLock`, and calls them from whatever worker it runs on.
/// The outputs are arrays of the calling thread, like those of any operation.
///
/// Inside a [`Compiled`](crate::Compiled) function a kernel is one more operation of the recording.
pub struct MetalKernel {
    raw: sys::mlx_fast_metal_kernel,
    name: String,
    inputs: usize,
    outputs: usize,
    /// The instantiations asked for so far, as MLX names them
    seen: Mutex<HashSet<String>>,
    compilations: AtomicUsize,
}

// SAFETY: see "Threads" above. The C++ object is a `std::function` whose call operator is const and
// whose closure captures its configuration by value, with a `shared_ptr` to a cache of generated
// sources that takes a mutex on every access (vendor/mlx/mlx/backend/common/custom_kernel.cpp).
// Compiled libraries are cached by the Metal device, also under a lock. Nothing here is tied to the
// thread that made it.
unsafe impl Send for MetalKernel {}
unsafe impl Sync for MetalKernel {}

/// Whether `name` can stand in Metal source as an identifier, or as part of one.
fn identifier(what: &str, name: &str) -> Result<()> {
    let fine = !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    match fine && !name.as_bytes()[0].is_ascii_digit() {
        true => Ok(()),
        false => Err(Error::new(format!("metal kernel: {what} {name:?} is not a Metal identifier"))),
    }
}

/// mlx-c's list of strings, freed on drop.
struct Strings(sys::mlx_vector_string);

impl Strings {
    fn of(names: &[&str]) -> Result<Strings> {
        let owned = names.iter().map(|name| c_string(name)).collect::<Result<Vec<CString>>>()?;
        let mut pointers: Vec<*const std::ffi::c_char> = owned.iter().map(|name| name.as_ptr()).collect();
        Ok(Strings(unsafe { sys::mlx_vector_string_new_data(pointers.as_mut_ptr(), pointers.len()) }))
    }
}

impl Drop for Strings {
    fn drop(&mut self) {
        unsafe { sys::mlx_vector_string_free(self.0) };
    }
}

/// mlx-c's launch configuration, freed on drop.
struct Config(sys::mlx_fast_metal_kernel_config);

impl Drop for Config {
    fn drop(&mut self) {
        unsafe { sys::mlx_fast_metal_kernel_config_free(self.0) };
    }
}

impl MetalKernel {
    /// Builds the kernel. Nothing is compiled yet.
    pub fn new(source: &KernelSource<'_>) -> Result<MetalKernel> {
        install_handler();
        identifier("name", source.name)?;
        for name in source.inputs.iter().chain(source.outputs) {
            identifier("argument", name)?;
        }
        if source.outputs.is_empty() {
            return Err(Error::new(format!("metal kernel {}: no outputs", source.name)));
        }
        let names = source.inputs.iter().chain(source.outputs);
        let mut unique = HashSet::new();
        if let Some(twice) = names.clone().find(|name| !unique.insert(**name)) {
            return Err(Error::new(format!("metal kernel {}: {twice:?} is named twice", source.name)));
        }
        let (name, body, header) = (c_string(source.name)?, c_string(source.source)?, c_string(source.header)?);
        let (inputs, outputs) = (Strings::of(source.inputs)?, Strings::of(source.outputs)?);
        let raw = unsafe {
            sys::mlx_fast_metal_kernel_new(
                name.as_ptr(),
                inputs.0,
                outputs.0,
                body.as_ptr(),
                header.as_ptr(),
                source.row_contiguous,
                source.atomic_outputs,
            )
        };
        if raw.ctx.is_null() {
            check(1)?;
            return Err(Error::new("MLX returned no kernel"));
        }
        Ok(MetalKernel {
            raw,
            name: source.name.to_string(),
            inputs: source.inputs.len(),
            outputs: source.outputs.len(),
            seen: Mutex::new(HashSet::new()),
            compilations: AtomicUsize::new(0),
        })
    }

    /// The kernel's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Runs the kernel on `inputs`, given in the order of [`KernelSource::inputs`], and returns its
    /// outputs, lazily like any operation. A number is passed as a zero-dimensional array
    /// ([`Array::scalar`]).
    pub fn call(&self, inputs: &[&Array], launch: &Launch<'_>) -> Result<Vec<Array>> {
        let name = &self.name;
        if inputs.len() != self.inputs {
            return Err(Error::new(format!(
                "metal kernel {name}: {} inputs given, {} named",
                inputs.len(),
                self.inputs
            )));
        }
        if launch.outputs.len() != self.outputs {
            return Err(Error::new(format!(
                "metal kernel {name}: {} output shapes given, {} outputs named",
                launch.outputs.len(),
                self.outputs
            )));
        }
        if launch.grid.iter().chain(&launch.threadgroup).any(|&n| n < 1) {
            return Err(Error::new(format!(
                "metal kernel {name}: grid {:?} and threadgroup {:?} need every size at least 1",
                launch.grid, launch.threadgroup
            )));
        }
        for (shape, _) in launch.outputs {
            if shape.iter().any(|&d| d < 0) {
                return Err(Error::new(format!("metal kernel {name}: output shape {shape:?}")));
            }
        }
        for (arg, _) in launch.template {
            identifier("template argument", arg)?;
        }
        let instantiation = self.instantiation(inputs, launch)?;

        let config = Config(unsafe { sys::mlx_fast_metal_kernel_config_new() });
        if config.0.ctx.is_null() {
            check(1)?;
        }
        let [gx, gy, gz] = launch.grid;
        let [tx, ty, tz] = launch.threadgroup;
        check(unsafe { sys::mlx_fast_metal_kernel_config_set_grid(config.0, gx, gy, gz) })?;
        check(unsafe { sys::mlx_fast_metal_kernel_config_set_thread_group(config.0, tx, ty, tz) })?;
        for (shape, dtype) in launch.outputs {
            check(unsafe {
                sys::mlx_fast_metal_kernel_config_add_output_arg(config.0, shape.as_ptr(), shape.len(), dtype.raw())
            })?;
        }
        for (arg, value) in launch.template {
            let arg = c_string(arg)?;
            check(unsafe {
                match *value {
                    TemplateArg::Int(v) => {
                        sys::mlx_fast_metal_kernel_config_add_template_arg_int(config.0, arg.as_ptr(), v)
                    }
                    TemplateArg::Bool(v) => {
                        sys::mlx_fast_metal_kernel_config_add_template_arg_bool(config.0, arg.as_ptr(), v)
                    }
                    TemplateArg::Dtype(v) => {
                        sys::mlx_fast_metal_kernel_config_add_template_arg_dtype(config.0, arg.as_ptr(), v.raw())
                    }
                }
            })?;
        }
        if let Some(value) = launch.init_value {
            check(unsafe { sys::mlx_fast_metal_kernel_config_set_init_value(config.0, value) })?;
        }

        let list = ArrayList::of(inputs);
        let mut out = ArrayList::empty();
        let stream = Stream::default_gpu();
        check(unsafe { sys::mlx_fast_metal_kernel_apply(&mut out.raw, self.raw, list.raw, config.0, stream.raw) })?;
        let outputs = out.arrays()?;
        // counted once MLX has accepted the call
        if self.seen.lock().unwrap_or_else(PoisonError::into_inner).insert(instantiation) {
            self.compilations.fetch_add(1, Ordering::Relaxed);
        }
        Ok(outputs)
    }

    /// How many distinct instantiations of this kernel have been asked for: combinations of
    /// template arguments, input element types and kinds (scalar, fewer than 8 elements, more), and
    /// output element types. MLX compiles each once per process, the first time it runs. A number
    /// that keeps growing while a model runs means a kernel compiled again and again.
    pub fn compilations(&self) -> usize {
        self.compilations.load(Ordering::Relaxed)
    }

    /// The name MLX gives this instantiation of the kernel, as in `metal_kernel` of
    /// vendor/mlx/mlx/backend/common/custom_kernel.cpp: what it generates and compiles source by.
    fn instantiation(&self, inputs: &[&Array], launch: &Launch<'_>) -> Result<String> {
        let mut key = String::new();
        for (_, value) in launch.template {
            match value {
                TemplateArg::Int(v) => key += &format!("_{v}"),
                TemplateArg::Bool(v) => key += if *v { "_t" } else { "_f" },
                TemplateArg::Dtype(v) => key += &format!("_{v:?}"),
            }
        }
        for input in inputs {
            let dtype = input.dtype().ok_or_else(|| {
                Error::new(format!("metal kernel {}: an input of an element type that is not listed", self.name))
            })?;
            let kind = match (input.ndim(), input.len()) {
                (0, _) => "s",
                (_, n) if n < 8 => "c",
                _ => "",
            };
            key += &format!("_{dtype:?}{kind}");
        }
        for (_, dtype) in launch.outputs {
            key += &format!("_{dtype:?}");
        }
        Ok(key)
    }
}

impl Drop for MetalKernel {
    fn drop(&mut self) {
        unsafe { sys::mlx_fast_metal_kernel_free(self.raw) };
    }
}

impl std::fmt::Debug for MetalKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalKernel")
            .field("name", &self.name)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("compilations", &self.compilations())
            .finish()
    }
}
