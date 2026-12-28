//! MLX's shader library: where it comes from.
//!
//! MLX's kernels that are not templated are in a shader library, `mlx.metallib`, which MLX loads
//! the first time it uses the GPU. With the `embed-metallib` feature (on by default) its bytes
//! are inside the program and are given to MLX from memory, so the program needs no file beside
//! it and can be copied alone. Without the feature MLX looks for the file: beside the executable,
//! in a `Resources` directory beside it, then at the path where the build of this library left
//! it, which is right only on the machine that built it.
//!
//! The templated kernels are compiled from sources inside MLX's static library the first time
//! each is used (MLX's `MLX_METAL_JIT`, on in this build), so they need no file either.
//!
//! Also here: what the GPU is ([`device_info`]), the macOS the MLX in this program was built for
//! ([`built_for`]), how much MLX puts in one command buffer ([`command_buffer_limits`]), and
//! recording the GPU's work for Xcode's Metal debugger ([`start_capture`], [`stop_capture`]).
use std::ffi::{c_char, CStr};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use mlx_rt_sys as sys;

use crate::error::{check, install_handler, Result};

/// Gives MLX the embedded bytes, once, before anything else of MLX runs; called with the error
/// handler's installation, which every entry point of this crate goes through.
#[cfg(feature = "embed-metallib")]
pub(crate) fn register_embedded() {
    let bytes = sys::MLX_METALLIB;
    // only stores the pointer: no error to report here, and the bytes are static
    unsafe { sys::mlx_rt_metal_set_library_data(bytes.as_ptr().cast(), bytes.len()) };
}

/// The macOS the MLX in this program was built for, such as `"14.0"` or `"26.2"`: the build's
/// `MACOSX_DEPLOYMENT_TARGET` when MLX was built from source (14.0 when that was unset or
/// earlier), or what the prebuilt core in use was built for.
///
/// MLX has its kernels for the neural accelerators of the GPU (Apple M5 and later) only when
/// built for 26.2 or later: a program on such a chip that reports an earlier version here reads
/// prompts two to three times slower than it could (`docs/build.md`).
pub fn built_for() -> &'static str {
    sys::CORE_MACOS_TARGET
}

/// The size in bytes of the shader library inside this program: 0 without the `embed-metallib`
/// feature.
pub fn embedded_size() -> usize {
    #[cfg(feature = "embed-metallib")]
    {
        sys::MLX_METALLIB.len()
    }
    #[cfg(not(feature = "embed-metallib"))]
    {
        0
    }
}

/// Where MLX loaded its shader library from: `"data"` for the bytes inside the program,
/// otherwise the path of the file. `None` until MLX has loaded it, at its first use of the GPU.
pub fn library_origin() -> Result<Option<String>> {
    install_handler();
    unsafe {
        let mut text = sys::mlx_string_new();
        let status = sys::mlx_rt_metal_library_origin(&mut text);
        let origin = if status == 0 {
            let data = sys::mlx_string_data(text);
            Some(if data.is_null() { String::new() } else { CStr::from_ptr(data).to_string_lossy().into_owned() })
        } else {
            None
        };
        sys::mlx_string_free(text);
        check(status)?;
        Ok(origin.filter(|o| !o.is_empty()))
    }
}

/// What MLX knows about the GPU and the memory it shares with the system: `mx.device_info()` of
/// the Python API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// The GPU's name, such as `Apple M3 Ultra`
    pub name: String,
    /// The GPU's architecture as Metal names it, such as `applegpu_g15s`
    pub architecture: String,
    /// The machine's memory in bytes
    pub memory_size: u64,
    /// The largest buffer Metal allocates, in bytes: the largest array
    pub max_buffer_length: u64,
    /// How many bytes the system recommends a process keep on the GPU at most; see
    /// [`memory::recommended_working_set`](crate::memory::recommended_working_set)
    pub max_recommended_working_set_size: u64,
    /// How many buffers a process may hold at once
    pub resource_limit: u64,
}

/// What MLX knows about the GPU. The values do not change while the program runs.
pub fn device_info() -> Result<DeviceInfo> {
    /// Frees mlx-c's table of device properties on every way out.
    struct Info(sys::mlx_device_info);
    impl Drop for Info {
        fn drop(&mut self) {
            unsafe { sys::mlx_device_info_free(self.0) };
        }
    }
    install_handler();
    let mut info = Info(unsafe { sys::mlx_device_info_new() });
    let gpu = unsafe { sys::mlx_device_new_type(sys::mlx_device_type::MLX_GPU, 0) };
    let status = unsafe { sys::mlx_device_info_get(&mut info.0, gpu) };
    unsafe { sys::mlx_device_free(gpu) };
    check(status)?;
    let text = |key: &CStr| -> Result<String> {
        let mut value: *const c_char = std::ptr::null();
        check(unsafe { sys::mlx_device_info_get_string(&mut value, info.0, key.as_ptr()) })?;
        // the text is the table's, which outlives this copy
        Ok(if value.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(value) }.to_string_lossy().into_owned()
        })
    };
    let size = |key: &CStr| -> Result<u64> {
        let mut value = 0usize;
        check(unsafe { sys::mlx_device_info_get_size(&mut value, info.0, key.as_ptr()) })?;
        Ok(value as u64)
    };
    Ok(DeviceInfo {
        name: text(c"device_name")?,
        architecture: text(c"architecture")?,
        memory_size: size(c"memory_size")?,
        max_buffer_length: size(c"max_buffer_length")?,
        max_recommended_working_set_size: size(c"max_recommended_working_set_size")?,
        resource_limit: size(c"resource_limit")?,
    })
}

/// How much MLX puts in one command buffer before it commits it and starts the next: whichever
/// of the two it passes first.
///
/// MLX's own values depend on the GPU's class: 50 operations and 50 MiB on a Max or an Ultra, 40
/// and 40 on the others of a Mac. Each input of an operation is counted once in a buffer, at its
/// whole size, the arrays that live on too (weights, a cache of keys and values): a layer that
/// reads a pool of keys larger than the limit ends a buffer on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandBufferLimits {
    /// Operations
    pub ops: u32,
    /// MiB of inputs
    pub megabytes: u32,
}

/// The limits MLX fills its command buffers to now: those of [`set_command_buffer_limits`],
/// otherwise the environment's `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER`, otherwise
/// MLX's for the GPU ([`CommandBufferLimits`]).
pub fn command_buffer_limits() -> Result<CommandBufferLimits> {
    install_handler();
    let (mut ops, mut megabytes) = (0, 0);
    check(unsafe { sys::mlx_rt_metal_command_buffer_limits(&mut ops, &mut megabytes) })?;
    Ok(CommandBufferLimits { ops: ops.max(0) as u32, megabytes: megabytes.max(0) as u32 })
}

/// Sets the limits of MLX's command buffers for the whole process, over the environment, for the
/// buffers it fills from then on, on every thread. A limit of 0 is left as it is; values above
/// `i32::MAX` are taken as that.
///
/// Fewer, larger buffers spare the GPU the time it takes at each buffer's end; a buffer's inputs
/// are kept until it has run, so larger ones can hold memory longer. The batcher can raise the
/// megabytes for its steps that only decode
/// ([`BatcherOptions::decode_buffer_megabytes`](crate::serve::BatcherOptions::decode_buffer_megabytes)).
pub fn set_command_buffer_limits(limits: CommandBufferLimits) -> Result<()> {
    install_handler();
    let clamp = |v: u32| v.min(i32::MAX as u32) as i32;
    check(unsafe { sys::mlx_rt_metal_set_command_buffer_limits(clamp(limits.ops), clamp(limits.megabytes)) })
}

/// Starts recording the GPU's work into a trace document at `path`, for Xcode's Metal debugger:
/// every command buffer MLX commits from now until [`stop_capture`], with its kernels, buffers
/// and timings. A debugging aid, as `mx.metal.start_capture` in Python.
///
/// Metal records only in a process started with `MTL_CAPTURE_ENABLED=1` in its environment, into
/// a path that ends in `.gputrace` and does not exist yet; anything else is an error with
/// Metal's reason. One capture at a time.
pub fn start_capture(path: impl AsRef<Path>) -> Result<()> {
    install_handler();
    let path = path.as_ref();
    let file = std::ffi::CString::new(path.as_os_str().as_bytes())
        .map_err(|_| crate::Error::new(format!("{} has a zero byte in it", path.display())))?;
    check(unsafe { sys::mlx_metal_start_capture(file.as_ptr()) })
}

/// Ends the recording [`start_capture`] started and writes the trace document. Without one it
/// does nothing.
pub fn stop_capture() -> Result<()> {
    install_handler();
    check(unsafe { sys::mlx_metal_stop_capture() })
}
