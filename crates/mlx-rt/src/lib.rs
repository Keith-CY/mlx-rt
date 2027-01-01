//! MLX for people who build inference engines.
//!
//! The foundations the rest stands on:
//!
//! - [`Array`]: a handle whose GPU memory is released when the value is dropped. `Clone` shares the
//!   same data and only counts a reference.
//! - Errors as values: MLX reports failures through a C++ exception that mlx-c turns into a callback.
//!   The callback installed here records the message for the calling thread, and every operation
//!   returns [`Result`]; nothing aborts the process.
//! - One thread: MLX keeps its stream and encoder state per thread and an array must be used on the
//!   thread that built it, so [`Array`] is neither `Send` nor `Sync`.
//!
//! On top of them, the array operations: element types and conversion, shapes and indexing,
//! element-wise arithmetic, comparisons and reductions. Operations are methods that return
//! [`Result`]. There are no `+` or `*` operators on arrays: an operator has to return an array, and
//! a shape or type mismatch would then have to panic or be hidden.
//!
//! And what a language model's forward pass needs beyond those: [`fast`] has MLX's fused
//! attention, normalizations, rotary position encoding and gated delta rule, and custom Metal kernels
//! ([`fast::MetalKernel`]); [`quantized_matmul`] multiplies by
//! packed weights; [`load_safetensors`] reads weights; [`random`] draws samples.
//!
//! And what an engine is built around: a [`Worker`] is the thread that owns a model's arrays and
//! runs the work other threads hand it, with [`Owned`] handles to what stays there between steps;
//! [`eval_all`] and [`async_eval`] run a step's computation and [`synchronize`] waits for the GPU;
//! [`Compiled`] traces a function once and runs it as fused kernels afterwards; [`memory`] has the
//! allocator's counters and limits.
//!
//! And the scheduling of that work: a [`Task`] runs on a worker one step at a time, and between
//! two steps the worker picks the next by [`Priority`], so that a request someone waits for gets
//! in between the steps of one that can wait. A long step can let it in earlier, at a yield point
//! ([`Cx::yield_point`]) between two layers of a forward pass. [`Prefill`] reads a long prompt as
//! such a task, in chunks of a size or of a duration ([`ChunkSize`]), with yield points or without.
//! Workers behind one [`Gate`] keep that order among all their tasks, so that several workers can
//! share the GPU. A task that waits for work outside the worker, such as the Neural Engine, returns
//! [`Step::Wait`] and lets other tasks run until a [`Waker`] puts it back in its line. The [`Worker`]
//! documentation says what the order promises and what it does not.
//!
//! And for the Neural Engine: [`coreml`] runs Core ML models whose inputs and outputs are MLX
//! arrays, handed over without a copy where the conditions allow and with a report of what was
//! copied where they do not, from a worker's steps, blocking or with [`Step::Wait`]. It is the
//! `coreml` cargo feature, on by default. [`Array::from_external`] wraps memory MLX does not own
//! and says whether MLX copied it. With the `coreai` feature (off by default; it needs the macOS
//! 27 SDK), `coreai` does the same for Core AI models from macOS 27, whose inputs, outputs and
//! states are views over MLX's own Metal buffers, and `neural` runs one model through Core AI
//! where the system has it and Core ML elsewhere.
//!
//! MLX's CPU backend is the `cpu` feature, on by default. Every operation of this library runs on
//! the GPU unless a program asks for the CPU: [`on_cpu`] has the operations of a closure built on
//! the calling thread's CPU stream (float64 arithmetic, which MLX computes only there, or a
//! step's small host-side work), and [`linalg`] has the decompositions MLX computes only on the
//! CPU (`svd`, `qr`, `eigh`, `inv`, `solve` and the rest of `mx.linalg`). A program that does
//! neither can leave the backend out and is about 10 MB smaller. Without it: [`on_cpu`] and
//! those decompositions are errors that say so; [`load_safetensors`] and the other readers still
//! work (MLX reads a file on a CPU stream without a kernel; the library makes one such stream
//! per thread, and the arrays are to be evaluated on the thread that read them, as with the
//! backend); and the Core ML bridge's conversion of an input to float64 (an input declared
//! Float64 given as another type, or a float64 array that is not row-contiguous) is an error
//! instead of a copy.
//!
//! And for loading a model: [`Params`] is a checkpoint's arrays as a tree that a model's loader
//! takes from, with an account at the end of what was left; [`Linear`] and [`Embedding`] read a
//! layer plain or quantized, whichever the checkpoint has, packed as its [`QuantizationConfig`]
//! says; [`Parameters`] lists the arrays a model holds, with their names.
//!
//! And for models of more families: [`moe`] has what a mixture-of-experts layer needs
//! ([`gather_mm`] and [`gather_qmm`] underneath), and [`fast::MetalKernel`] runs a kernel of one's
//! own.
//!
//! For a table too large to hold in memory of which a model reads a few rows at a time:
//! [`StoredArrays`] and [`RowTable`] read chosen rows of an array, plain or quantized, from its
//! safetensors file.
//!
//! For serving many sequences of a model at once: [`serve`] has a KV cache in blocks shared
//! between sequences with a common prefix, and attention that reads it.
//!
//! For many fine-tunes of one model at the memory of one: [`lora`] keeps low-rank adapters (LoRA,
//! DoRA) beside the weights, and every row of a batch uses its own, or none.
//!
//! For vision and audio encoders: the convolutions ([`conv2d`], [`conv3d`], [`conv_general`] and
//! the transposed ones), [`nn`] for activations, normalizations, pooling and upsampling as
//! functions, and [`fft`] for the Fourier transforms of an audio front end, [`fft::stft`] among
//! them.
//!
//! And around the forward pass: [`F16`], [`Bf16`] and [`Complex`] are the host types of float16,
//! bfloat16 and complex64 arrays; [`load_npy`] and [`load_npz`] read NumPy's files, and they and
//! [`load_safetensors_bytes`] read from memory; [`save_npy`], [`save_npz`] and
//! [`save_safetensors`] write them, to memory too ([`save_npy_bytes`], [`save_npz_bytes`],
//! [`save_safetensors_bytes`]); [`ImportedFunction`] loads a function exported from Python MLX
//! (`mx.export_function`), [`export_function`] writes one, and [`Exporter`] one that takes
//! several kinds of input, by name too ([`export_function_with`]).
//!
//! And the rest of what a model written with NumPy's vocabulary reaches for: writes at positions
//! that are arrays ([`Array::slice_update_dynamic`], with which a compiled step appends to its
//! cache without being traced again per position) or masks ([`Array::masked_scatter`]), the
//! element-wise functions, creation ([`Array::eye`], [`Array::linspace`], [`meshgrid`]), scans
//! and searches ([`Array::cumprod`], [`Array::median`], [`Array::searchsorted`],
//! [`Array::unique`]), products ([`tensordot`], [`addmm`], [`qqmm`] for quantized activations,
//! [`block_masked_mm`], [`Array::hadamard_transform`]) and the draws of [`random`]. Each is MLX's
//! own operation, bound.
mod array;
mod compile;
#[cfg(feature = "coreai")]
pub mod coreai;
#[cfg(feature = "coreml")]
pub mod coreml;
pub mod cpu;
mod create;
mod dtype;
mod error;
mod eval;
mod export;
mod external;
pub mod fast;
pub mod fft;
mod gate;
mod io;
mod kernel;
mod layers;
mod layout;
pub mod linalg;
pub mod lora;
mod mapped;
pub mod memory;
pub mod metal;
pub mod moe;
#[cfg(feature = "coreai")]
pub mod neural;
pub mod nn;
mod ops;
mod params;
mod prefill;
mod quant;
pub mod random;
mod rotation;
pub mod serve;
mod shape;
mod table;
pub mod trellis;
mod wait;
mod worker;

pub use array::Array;
pub use compile::Compiled;
pub use cpu::on_cpu;
pub use create::{meshgrid, Indexing};
pub use dtype::{Bf16, Complex, Dtype, Element, F16};
pub use error::{Error, Result};
pub use eval::{async_eval, eval_all, synchronize};
pub use export::{export_function, export_function_with, Exporter, ImportedFunction};
pub use external::page_size;
pub use gate::Gate;
pub use io::{
    load_npy, load_npy_bytes, load_npz, load_npz_bytes, load_safetensors, load_safetensors_bytes, save_npy,
    save_npy_bytes, save_npz, save_npz_bytes, save_npz_compressed, save_npz_compressed_bytes, save_safetensors,
    save_safetensors_bytes, version, weights_fingerprint,
};
pub use layers::{observe_inputs, Embedding, InputObserver, Linear};
pub use layout::{
    safetensors_dir_bytes, safetensors_dir_layout, safetensors_headers, safetensors_layout, LayoutError, LayoutFault,
    SafetensorsEntry, SafetensorsFile,
};
pub use mapped::{
    MappedBringing, MappedPool, MappedReadWith, MappedReading, MappedReads, MappedRows, MappedSlots, MappedUse,
    MappedWatch, Placed,
};
pub use ops::{
    addmm, block_masked_mm, conv1d, conv2d, conv3d, conv_general, conv_transpose1d, conv_transpose2d, conv_transpose3d,
    einsum, gather_mm, inner, kron, outer, segmented_mm, tensordot, tensordot_axes, vecdot, where_, ConvOptions,
    Unique,
};
pub use params::{Parameters, Params, QuantizationConfig};
pub use prefill::{ChunkSize, Chunker, Prefill};
pub use quant::{
    dequantize, gather_qmm, gather_qmm_scaled, gather_qqmm, pack_ternary, qqmm, quantize, quantized_matmul,
    Quantization, TernaryPacking,
};
pub use rotation::Rotation;
pub use shape::{broadcast_arrays, concatenate, stack, Pad};
pub use table::{CacheUse, Prefetch, RowTable, Rows, StoredArrays};
pub use wait::{Wait, Waker};
pub use worker::{
    Cx, Owned, Priority, Ref, RefMut, Step, Task, TaskControl, TaskMemory, Ticket, Worker, WorkerOptions,
};
