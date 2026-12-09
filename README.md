# mlx-rt

MLX for people who build inference engines, in Rust.

[MLX](https://github.com/ml-explore/mlx) does the computing. This project puts three things on top of it:

- **A pinned core.** MLX and [mlx-c](https://github.com/ml-explore/mlx-c) are vendored at fixed commits
  (`vendor/`) and built together, so a given version of this library is one known version of MLX.
- **A Rust API with deterministic lifetimes.** An array's memory is released when its handle is dropped;
  failures come back as `Result`, never as a process exit.
- **A scheduling runtime for Metal and the Neural Engine** (started). How GPU work from several models and
  requests is queued and yields, and how data moves between MLX and Core ML, belongs in the library rather
  than in every engine built on it. There now: a worker runs its work as tasks of steps by priority
  (interactive, normal, background), with cancellation, and reads a long prompt as such a task in chunks of
  a size or of a duration, so that a request someone waits for gets in between them, or, with yield points
  between the layers of the forward pass, between two layers. Several workers behind one gate share the GPU
  by the same rules. Core ML models run from a worker's steps on MLX arrays, for the Neural Engine, with
  inputs and outputs handed over without a copy where the conditions allow, and a task waits for a
  prediction while the worker's other tasks use the GPU.

Status: early. What is there: the build of the pinned core, raw bindings (`mlx-rt-sys`), and the safe API
(`mlx-rt`) up to what a language model's forward pass needs: arrays, error handling, the operations, weight
loading, compiled functions (`mx.compile`), a worker thread that owns a model's arrays and takes jobs
from other threads, and helpers for loading a model from a checkpoint: its arrays as a tree, and linear
and embedding layers that read plain or quantized weights as the checkpoint has them. An example outside the library, `examples/qwen35`, runs a real model with it and is
checked against mlx-lm. The scheduling runtime has its first parts: priorities between the steps of tasks on
a worker, cancellation, chunked prefill, yield points inside a step, and a gate between workers (`Task`,
`Priority`, `Prefill`, `Cx::yield_point`, `Gate`; what the order promises and what it does not is in the
documentation of `Worker` and `Gate`), and the first part of the runtime layer: C and Objective-C++
functions next to mlx-c's for Core ML models whose inputs and outputs are MLX arrays (`mlx_rt::coreml`,
`Step::Wait`). See [docs/design.md](docs/design.md) for where it is going.

Not affiliated with Apple or the MLX project. The crates are `mlx-rt` and `mlx-rt-sys`. The crate named `mlx-rs` on crates.io is a different,
existing project (oxiglade/mlx-rs).

## Build

Apple silicon, macOS 14 or later, Xcode with the Metal toolchain, CMake, Rust 1.85 or later.

```sh
git clone --recurse-submodules https://github.com/Keith-CY/mlx-rt
cd mlx-rt
cargo test
```

The first build compiles MLX from source and takes several minutes.

MLX is built for macOS 14.0 unless `MACOSX_DEPLOYMENT_TARGET` names a later version. On Apple M5
and later, build with `MACOSX_DEPLOYMENT_TARGET=26.2` (or later) and an SDK of 26.2 or later:
only then does MLX include its kernels for the GPU's neural accelerators, which read a prompt
about three times faster there. The program then starts only on macOS 26.2 or later. The
prebuilt archives are built for 14.0.

### Without a Metal toolchain: the prebuilt core

MLX, mlx-c and this library's runtime layer can come prebuilt instead: static libraries, the
shader library and the generated bindings, built by the release workflow and attached to the
GitHub release of each version as archives (about 9 MB each). Then neither the Metal toolchain nor
CMake is needed, only the Command Line Tools.

```toml
mlx-rt = { version = "0.0.1", features = ["prebuilt"] }
```

The archive is downloaded once into `$CARGO_HOME/mlx-rt-prebuilt` and checked against the SHA-256
recorded in `crates/mlx-rt-sys/prebuilt.txt`; if that fails, the build falls back to the source
build and says why in a warning. Without the feature nothing is downloaded. `MLX_RT_PREBUILT_DIR`
points the build at an unpacked archive in a local directory instead. Archives are published
only on GitHub releases; see `crates/mlx-rt-sys/prebuilt.rs`.

### One executable

MLX's shader library is inside the program (the `embed-metallib` feature, on by default) and is
given to MLX from memory, so a program built on this library needs no file beside it: the
executable can be copied alone. It links only system libraries and frameworks.

The `coreml` feature, on by default, adds `mlx_rt::coreml` and links the Core ML, CoreVideo and IOSurface
frameworks. A program without Core ML, the shader library still inside it:

```toml
mlx-rt = { version = "0.0.1", default-features = false, features = ["cpu", "embed-metallib"] }
```

The `cpu` feature, on by default, is MLX's CPU backend. Every operation of this library runs on
the GPU unless a program asks for the CPU (`on_cpu`, `linalg`), so an engine that does not can
leave it out, and its executable is about 10 MB smaller (`examples/serve` does: 11.9 MB against
22.7). Without it:

- MLX has no CPU kernels and no default CPU stream: `on_cpu` and the decompositions of
  `mlx_rt::linalg` are errors;
- the Core ML bridge cannot convert an input to float64 (a model input declared Float64 given as
  another type, or a float64 array that is not row-contiguous): an error instead of a copy;
- reading safetensors, `.npy` and `.npz` files still works: MLX reads them on a CPU stream
  without a kernel, and this library makes one per thread for it. Arrays read on one thread are
  evaluated on that thread, as with the backend: MLX's CPU streams belong to the thread that
  made them.

With the backend, `mlx_rt::on_cpu` runs the operations of a closure on the calling thread's CPU
stream instead (float64 arithmetic, a step's small host-side work), and `mlx_rt::linalg` has the
decompositions MLX computes only there (`svd`, `qr`, `eigh`, `inv`, `solve`, ...); without it
both are errors that say so. A program on the GPU alone, without Core ML:

```toml
mlx-rt = { version = "0.0.1", default-features = false, features = ["embed-metallib"] }
```

The prebuilt core of a release has the CPU backend; a build without it builds MLX from source.

### Optional features

Off by default, each for one thing a program may already use:

| Feature | Adds | Dependency |
|---|---|---|
| `half` | `half::f16` and `half::bf16` as element types, beside the library's own `F16` and `Bf16` | `half` 2 |
| `num-complex` | `num_complex::Complex<f32>` as an element type, beside the library's own `Complex` | `num-complex` 0.4 |
| `npz-deflate` | `load_npz` for archives written with compression (`np.savez_compressed`), and `save_npz_compressed` to write them | `miniz_oxide` 0.9 |

Without them the library's only dependency is `serde_json`.

## From other languages: the dynamic library

The C interface under the Rust API (all of [mlx-c](https://github.com/ml-explore/mlx-c), plus the
runtime layer's `mlx_rt_*` functions) is also packed as one dynamic library, for programs in any
language that can call C. The release workflow attaches it to each GitHub release as
`mlx-rt-dylib-<version>-mlx-<commit>-macos14.0-arm64.tar.gz`, with its SHA-256 in a file beside
it (no release has been made yet; `tools/pack_dylib.sh` builds the same package from a prebuilt
core):

```
lib/libmlxrt.<version>.dylib      MLX, mlx-c and the runtime layer in one image, shader library inside
lib/libmlxrt.dylib                a symbolic link to it
lib/pkgconfig/mlxrt.pc            pkg-config
lib/cmake/mlxrt/                  find_package(mlxrt): the target mlxrt::mlxrt
include/mlxrt.h                   the one header; mlx/c/*.h and mlx/rt/*.h under it
include/module.modulemap          the module MlxRt, for Swift
share/mlxrt/exported_symbols.txt  every symbol the library exports
```

Apple silicon, macOS 14 or later. The library links only system libraries and frameworks and
needs no file beside it: it can be copied alone. Its install name is
`@rpath/libmlxrt.<version>.dylib`, so a program linked against it says where it keeps the
library with a run path (`-Wl,-rpath,@executable_path` for one beside the executable). It is
signed ad hoc and not notarized: a copy downloaded with a browser carries the quarantine mark
(`xattr -d com.apple.quarantine`), one fetched with `curl` does not.

**What it is and is not.** The library is the C interface: arrays, the operations, weight
loading, compiled, exported and imported functions, custom Metal kernels, the Core ML bridge,
and the additions mlx-c lacks (`mlx/rt/*.h`). The serving runtime of this project is written
in Rust and is *not* in it: `Worker`, `Task`, `Gate`, the batcher, the paged cache and the disk
tier have no C functions. Nor has the Core AI bridge, which needs the macOS 27 SDK to build.
mlx-c's default error handler prints the message and exits the process: install your own with
`mlx_set_error_handler` first, as below. No binary compatibility is promised between versions:
a program is built against the headers of the version it ships. See milestone 10 in
[docs/design.md](docs/design.md) for the table of what is reachable, the symbols, and where it
was run.

C, with `PKG_CONFIG_PATH=<package>/lib/pkgconfig`:

```c
// cc demo.c $(pkg-config --cflags --libs mlxrt) -Wl,-rpath,<the directory of the dylib> -o demo
#include <stdio.h>
#include "mlxrt.h"

static void on_error(const char* message, void* data) { fprintf(stderr, "mlx: %s\n", message); }

int main(void) {
  mlx_set_error_handler(on_error, NULL, NULL);
  float values[] = {1, 2, 3, 4, 5, 6};
  int shape[] = {2, 3};
  mlx_stream gpu = mlx_default_gpu_stream_new();
  mlx_array a = mlx_array_new_data(values, shape, 2, MLX_FLOAT32);
  mlx_array at = mlx_array_new(), gram = mlx_array_new();
  if (mlx_transpose(&at, a, gpu) || mlx_matmul(&gram, a, at, gpu) || mlx_array_eval(gram)) return 1;
  const float* g = mlx_array_data_float32(gram);
  printf("%g %g %g %g\n", g[0], g[1], g[2], g[3]); // 14 32 32 77
  mlx_array_free(gram); mlx_array_free(at); mlx_array_free(a); mlx_stream_free(gpu);
  return 0;
}
```

Python, with `ctypes` of the standard library. Every handle is a struct of one pointer passed
by value, so each function is given its types before it is called:

```python
import ctypes
from ctypes import POINTER, c_float, c_int, c_void_p

lib = ctypes.CDLL("<package>/lib/libmlxrt.dylib")

class Handle(ctypes.Structure):  # mlx_array, mlx_stream, ...
    _fields_ = [("ctx", c_void_p)]

def declare(name, result, *arguments):
    function = getattr(lib, name)
    function.restype, function.argtypes = result, arguments
    return function

ErrorHandler = ctypes.CFUNCTYPE(None, ctypes.c_char_p, c_void_p)
on_error = ErrorHandler(lambda message, _: print("mlx:", message.decode()))  # keep a reference to it
declare("mlx_set_error_handler", None, ErrorHandler, c_void_p, c_void_p)(on_error, None, None)
gpu = declare("mlx_default_gpu_stream_new", Handle)()
new = declare("mlx_array_new", Handle)
new_data = declare("mlx_array_new_data", Handle, c_void_p, POINTER(c_int), c_int, c_int)
transpose = declare("mlx_transpose", c_int, POINTER(Handle), Handle, Handle)
matmul = declare("mlx_matmul", c_int, POINTER(Handle), Handle, Handle, Handle)
evaluate = declare("mlx_array_eval", c_int, Handle)
data = declare("mlx_array_data_float32", POINTER(c_float), Handle)

a = new_data((c_float * 6)(1, 2, 3, 4, 5, 6), (c_int * 2)(2, 3), 2, 10)  # 10: MLX_FLOAT32
at, gram = new(), new()
assert not (transpose(at, a, gpu) or matmul(gram, a, at, gpu) or evaluate(gram))
print(data(gram)[:4])  # [14.0, 32.0, 32.0, 77.0]
```

Swift, through the module map:

```swift
// swiftc -I <package>/include -L <package>/lib -Xlinker -rpath -Xlinker <the directory of the dylib> demo.swift
import MlxRt

mlx_set_error_handler({ message, _ in print("mlx:", String(cString: message!)) }, nil, nil)
let values: [Float] = [1, 2, 3, 4, 5, 6]
let shape: [Int32] = [2, 3]
let gpu = mlx_default_gpu_stream_new()
let a = mlx_array_new_data(values, shape, 2, MLX_FLOAT32)
var at = mlx_array_new(), gram = mlx_array_new()
guard mlx_transpose(&at, a, gpu) == 0, mlx_matmul(&gram, a, at, gpu) == 0, mlx_array_eval(gram) == 0 else { fatalError() }
print(Array(UnsafeBufferPointer(start: mlx_array_data_float32(gram), count: 4)))  // [14.0, 32.0, 32.0, 77.0]
```

With CMake: `find_package(mlxrt <version> EXACT CONFIG)` with `CMAKE_PREFIX_PATH` at the unpacked
package, then `target_link_libraries(program PRIVATE mlxrt::mlxrt)`. The same programs at full
length, with a safetensors file, a compiled function and a function exported and imported, are
the library's tests: `dylib/tests/`.

## Core ML and the Neural Engine

`mlx_rt::coreml` loads a Core ML model (`.mlmodelc`, or a `.mlpackage` compiled on load) for the CPU, or
for the CPU and the Neural Engine, and runs it from a worker's step on MLX arrays. An input is read by
Core ML in the array's own memory when the array has the input's element type and is contiguous; an
output is written by Core ML into page-aligned memory that MLX then takes as the array's memory. Where
that does not hold, one copy is made, and every prediction reports which input or output was copied and
why. `Model::predict_now` blocks the worker for the prediction; `Model::predict` lets the step return
`Step::Wait`, so that the worker's other tasks run on the GPU until Core ML has ended. Core ML's modes that
use the GPU are not offered: their work would bypass the worker's order. See the module's documentation
and milestone 6 in [docs/design.md](docs/design.md) for what is and is not copied, and for the tests that
need a Neural Engine and the measurements.

## Core AI (macOS 27)

The `coreai` feature, off by default because it needs the macOS 27 SDK (Xcode 27), adds `mlx_rt::coreai`
for Core AI models (`.aimodel`, `.aimodelc`) on MLX arrays, and `mlx_rt::neural`, which uses Core AI where
the system has it and Core ML elsewhere. A program built with it still runs on macOS 14. Inputs, outputs and
states are handed over as views of the arrays' own Metal buffers, without a copy. There are three choices of
compute units, each with one way of running:

- `CpuOnly`: `Function::predict` (a `Step::Wait`) or `predict_now`.
- `PreferGpu`: `Function::predict_ordered` only. Core AI's GPU work is encoded on the worker's own command
  queue, in order with MLX's work and inside a `Gate`.
- `PreferNeuralEngine`: `Function::predict_ordered` only. MLX's work on the worker is completed first, since
  Core AI does not wait for the queue before the Neural Engine reads its inputs.

Core AI's default choice of units is not offered: its GPU work goes to a queue of its own. See milestone 7
in [docs/design.md](docs/design.md) for the measurements behind this.

## Example: Qwen3.5

`examples/qwen35` is what an engine on this library looks like: the Qwen3.5 text model with its cache,
4-bit weights from safetensors, the Hugging Face tokenizer, and greedy generation with the model on a
`Worker` thread. It needs a local copy of `mlx-community/Qwen3.5-9B-4bit`.

```sh
export MLX_RT_QWEN35_DIR=<the model directory>
cargo run --release -p qwen35 -- --prompt "Why is the sky blue?" --max-tokens 48
# compare with what mlx-lm computed for three prompts
cargo run --release -p qwen35 -- --check examples/qwen35/reference/qwen35-9b-4bit.json
```

It is an example, not an engine: one user message per run, the chat template written out by hand for
that case with thinking switched off (no Jinja), greedy decoding only, text only.

The same package has `sched_bench`, which measures on that model what the scheduling runtime's design
depends on: how long decode steps and prefill chunks are, what shorter ones cost, and what two threads on
the GPU do to each other, without a gate and with one; and how long a request waits behind a long prompt
through the scheduler, with yield points between the layers and without. See
[docs/sched-bench.md](docs/sched-bench.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
Contributions are accepted under the same terms.

MLX and mlx-c are MIT licensed by Apple Inc.; see `vendor/`.
