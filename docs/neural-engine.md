# Core ML, the Neural Engine and Core AI

How models of Core ML and of Core AI run beside MLX's work on a worker. The decisions and the
measurements behind them are milestones 6 and 7 of [design.md](design.md).

Preparing a model for the Neural Engine, shipping it as a directory of data, checking it before use
and falling back to MLX: [the guide](guide-neural-engine-packages.md).

## Core ML and the Neural Engine

`mlx_rt::coreml` loads a Core ML model (`.mlmodelc`, or a `.mlpackage` compiled on load) for the CPU, or
for the CPU and the Neural Engine, and runs it from a worker's step on MLX arrays; a model with several
functions is loaded one function at a time, by name (`Model::load_function`, macOS 15). An input is read by
Core ML in the array's own memory when the array has the input's element type and is contiguous; an
output is written by Core ML into page-aligned memory that MLX then takes as the array's memory. Where
that does not hold, one copy is made, and every prediction reports which input or output was copied and
why. `Model::predict_now` blocks the worker for the prediction; `Model::predict` lets the step return
`Step::Wait`, so that the worker's other tasks run on the GPU until Core ML has ended. Core ML's modes that
use the GPU are not offered: their work would bypass the worker's order. See the module's documentation
and milestone 6 in [design.md](design.md) for what is and is not copied, and for the tests that
need a Neural Engine and the measurements.

It is the `coreml` cargo feature, on by default; [build.md](build.md#one-executable) has a program
without it.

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
in [design.md](design.md) for the measurements behind this.
