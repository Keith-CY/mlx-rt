//! The gated delta layers' short convolution as one kernel: for one decoding step
//! ([`conv_step`]), and for the positions of a piece of a prompt ([`conv_span`]).
//!
//! A gated delta layer convolves each channel of its projection with a filter of `kernel`
//! positions over the last `kernel` positions, then applies SiLU, and keeps the last `kernel - 1`
//! inputs for the next call. For one new position per sequence, with MLX's operations, that is a
//! concatenation of the kept inputs and the new one (a copy of each), a copy of what is kept, the
//! convolution and the activation: five kernels for a few kilobytes, and two more where the kept
//! inputs are stored in another element type. Here it is one.
//!
//! It computes what those operations compute, bit for bit: the products and their sum in float32,
//! in the order of MLX's depthwise convolution (`depthwise_conv_1d` in `conv.metal`), rounded to
//! the element type, then SiLU as MLX's compiled `Sigmoid` and `Multiply` compute it in that type
//! (`unary_ops.h` and `binary_ops.h` of MLX, MIT license, Copyright Apple Inc.). The kept inputs
//! are read as the element type of the input: a state kept in float32 holds values of that type.
use std::sync::OnceLock;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::{Array, Error, Result};

const SOURCE: &str = r#"
    const uint c = thread_position_in_grid.x;
    const uint n = thread_position_in_grid.y;
    const size_t channels = Channels;
    auto kept = state + size_t(n) * (Taps - 1) * channels + c;
    auto filter = weight + size_t(c) * Taps;
    const InT last = x[size_t(n) * channels + c];

    // depthwise_conv_1d: products in float32, summed from the oldest position
    float acc = 0.0;
    for (int i = 0; i < Taps - 1; ++i) {
        acc += static_cast<float>(static_cast<InT>(kept[i * channels])) * filter[i];
    }
    acc += static_cast<float>(last) * filter[Taps - 1];
    const InT conv = static_cast<InT>(acc);

    // silu: Sigmoid, then Multiply, in InT
    auto e = 1 / (1 + metal::precise::exp(metal::abs(conv)));
    const InT sigmoid = (conv < 0) ? e : 1 - e;
    y[size_t(n) * channels + c] = conv * sigmoid;

    auto out = state_out + size_t(n) * (Taps - 1) * channels + c;
    for (int i = 0; i < Taps - 2; ++i) {
        out[i * channels] = kept[(i + 1) * channels];
    }
    out[(Taps - 2) * channels] = static_cast<StT>(last);
"#;

fn kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL.get_or_init(|| {
        MetalKernel::new(&KernelSource::new("qwen35_conv_step", &["state", "x", "weight"], &["y", "state_out"], SOURCE))
    });
    made.as_ref().map_err(Clone::clone)
}

/// The convolution and SiLU of one new position per sequence, and what to keep for the next.
///
/// `state` `[sequences, kernel - 1, channels]` holds the last inputs, oldest first, in any
/// element type that holds values of `x`'s exactly; `x` `[sequences, 1, channels]` is the new
/// input; `weight` `[channels, kernel, 1]` the filters, in `x`'s element type. Returns
/// `silu(conv)` `[sequences, 1, channels]` in `x`'s element type, and the inputs to keep,
/// `[sequences, kernel - 1, channels]` in `state`'s.
pub fn conv_step(state: &Array, x: &Array, weight: &Array) -> Result<(Array, Array)> {
    let (s, xs, w) = (state.shape(), x.shape(), weight.shape());
    let kernel_size = w.get(1).copied().unwrap_or(0);
    if s.len() != 3 || xs.len() != 3 || w.len() != 3 || kernel_size < 2 {
        return Err(Error::new(format!("conv step: state {s:?}, input {xs:?}, filters {w:?}")));
    }
    let (sequences, channels) = (xs[0], xs[2]);
    if xs[1] != 1 || s != [sequences, kernel_size - 1, channels] || w != [channels, kernel_size, 1] {
        return Err(Error::new(format!("conv step: state {s:?}, input {xs:?}, filters {w:?}")));
    }
    let dtype = x.dtype().ok_or_else(|| Error::new("conv step: an input without an element type"))?;
    let state_type = state.dtype().ok_or_else(|| Error::new("conv step: a state without an element type"))?;
    let launch = Launch {
        grid: [channels, sequences, 1],
        threadgroup: [channels.min(256), 1, 1],
        outputs: &[(&xs, dtype), (&s, state_type)],
        template: &[
            ("InT", TemplateArg::Dtype(dtype)),
            ("StT", TemplateArg::Dtype(state_type)),
            ("Channels", TemplateArg::Int(channels)),
            ("Taps", TemplateArg::Int(kernel_size)),
        ],
        init_value: None,
    };
    let mut out = kernel()?.call(&[state, x, &weight.astype(dtype)?], &launch)?.into_iter();
    match (out.next(), out.next()) {
        (Some(y), Some(kept)) => Ok((y, kept)),
        _ => Err(Error::new("conv step: the kernel returned fewer than two arrays")),
    }
}

/// The convolution and SiLU of every position of a piece of text: a thread per `Group` channels
/// of one position, which reads its taps from the kept inputs where they are before the piece
/// and from the piece itself otherwise. The same sums in the same order as [`SOURCE`]. `STORE`
/// writes an output: to one array, or to that of the channel's part.
const SPAN: &str = r#"
    const uint first = thread_position_in_grid.x * Group;
    const int t = thread_position_in_grid.y;
    const uint n = thread_position_in_grid.z;
    const size_t channels = Channels;
    const size_t length = x_shape[1];
    const size_t position = size_t(n) * length + t;
    for (int j = 0; j < Group; ++j) {
        const size_t c = first + j;
        auto kept = state + size_t(n) * (Taps - 1) * channels + c;
        auto row = x + size_t(n) * length * channels + c;
        auto filter = weight + c * Taps;

        // depthwise_conv_1d: products in float32, summed from the oldest position
        float acc = 0.0;
        for (int i = 0; i < Taps; ++i) {
            const int at = t + i - (Taps - 1);
            const InT value =
                at < 0 ? static_cast<InT>(kept[size_t(at + Taps - 1) * channels]) : row[size_t(at) * channels];
            acc += static_cast<float>(value) * filter[i];
        }
        const InT conv = static_cast<InT>(acc);

        // silu: Sigmoid, then Multiply, in InT
        auto e = 1 / (1 + metal::precise::exp(metal::abs(conv)));
        const InT sigmoid = (conv < 0) ? e : 1 - e;
        const InT out = conv * sigmoid;
        STORE
    }
"#;

const STORE_WHOLE: &str = "y[position * channels + c] = out;";

/// The first `Keys` channels to `q`, the next `Keys` to `k`, the others to `v`.
const STORE_PARTS: &str = r#"
        if (c < Keys) {
            q[position * Keys + c] = out;
        } else if (c < 2 * Keys) {
            k[position * Keys + (c - Keys)] = out;
        } else {
            v[position * (channels - 2 * Keys) + (c - 2 * Keys)] = out;
        }
"#;

struct SpanKernels {
    whole: MetalKernel,
    parts: MetalKernel,
}

fn span_kernels() -> Result<&'static SpanKernels> {
    static KERNELS: OnceLock<std::result::Result<SpanKernels, Error>> = OnceLock::new();
    let made = KERNELS.get_or_init(|| {
        let inputs = ["state", "x", "weight"];
        Ok(SpanKernels {
            whole: MetalKernel::new(&KernelSource::new(
                "qwen35_conv_span",
                &inputs,
                &["y"],
                &SPAN.replace("STORE", STORE_WHOLE),
            ))?,
            parts: MetalKernel::new(&KernelSource::new(
                "qwen35_conv_span_parts",
                &inputs,
                &["q", "k", "v"],
                &SPAN.replace("STORE", STORE_PARTS),
            ))?,
        })
    });
    made.as_ref().map_err(Clone::clone)
}

/// What both span kernels are launched with: the sizes checked, and the kernels' constants.
/// `keys` is the width of each of the first two parts, 0 for an output in one array.
fn span_launch(
    state: &Array,
    x: &Array,
    weight: &Array,
    keys: i32,
) -> Result<(mlx_rt::Dtype, [(&'static str, TemplateArg); 6])> {
    let (s, xs, w) = (state.shape(), x.shape(), weight.shape());
    let kernel_size = w.get(1).copied().unwrap_or(0);
    let fits = s.len() == 3
        && xs.len() == 3
        && w.len() == 3
        && kernel_size >= 2
        && xs[1] >= 1
        && s == [xs[0], kernel_size - 1, xs[2]]
        && w == [xs[2], kernel_size, 1]
        && keys >= 0
        && 2 * keys < xs[2].max(1);
    if !fits {
        return Err(Error::new(format!("conv span: state {s:?}, input {xs:?}, filters {w:?}, parts of {keys}")));
    }
    let channels = xs[2];
    let dtype = x.dtype().ok_or_else(|| Error::new("conv span: an input without an element type"))?;
    let state_type = state.dtype().ok_or_else(|| Error::new("conv span: a state without an element type"))?;
    // the channels of a thread are of one part
    let group = if channels % 4 == 0 && keys % 4 == 0 { 4 } else { 1 };
    Ok((
        dtype,
        [
            ("InT", TemplateArg::Dtype(dtype)),
            ("StT", TemplateArg::Dtype(state_type)),
            ("Channels", TemplateArg::Int(channels)),
            ("Taps", TemplateArg::Int(kernel_size)),
            ("Group", TemplateArg::Int(group)),
            ("Keys", TemplateArg::Int(keys)),
        ],
    ))
}

fn span_grid(x: &Array, template: &[(&'static str, TemplateArg); 6]) -> ([i32; 3], [i32; 3]) {
    let xs = x.shape();
    let group = match template[4].1 {
        TemplateArg::Int(group) => group,
        _ => 1,
    };
    let across = xs[2] / group;
    ([across, xs[1], xs[0]], [across.min(256), 1, 1])
}

/// The convolution and SiLU of `length` new positions per sequence, in one pass over them: what
/// the kept inputs and the new ones concatenated, MLX's depthwise convolution and SiLU compute,
/// bit for bit, without the concatenated copy and with one kernel where those are three.
///
/// `state` `[sequences, kernel - 1, channels]` holds the last inputs before the new ones, oldest
/// first (zeros at the start of a text), in any element type that holds values of `x`'s exactly;
/// `x` is `[sequences, length, channels]`; `weight` `[channels, kernel, 1]`. Returns `silu(conv)`
/// in the shape and element type of `x`.
pub fn conv_span(state: &Array, x: &Array, weight: &Array) -> Result<Array> {
    let (dtype, template) = span_launch(state, x, weight, 0)?;
    let (grid, threadgroup) = span_grid(x, &template);
    let shape = x.shape();
    let launch = Launch { grid, threadgroup, outputs: &[(&shape, dtype)], template: &template, init_value: None };
    let mut out = span_kernels()?.whole.call(&[state, x, &weight.astype(dtype)?], &launch)?;
    out.pop().ok_or_else(|| Error::new("conv span: the kernel returned nothing"))
}

/// [`conv_span`] with its output in three arrays, each written where it is used: the first
/// `keys` channels (the queries), the next `keys` (the keys) and the others (the values), as
/// `[sequences, length, keys]` twice and `[sequences, length, channels - 2 * keys]`. What the one
/// array split along its channels holds, without the copies that reading a part of it by itself
/// takes.
pub fn conv_span_parts(state: &Array, x: &Array, weight: &Array, keys: i32) -> Result<[Array; 3]> {
    if keys < 1 {
        return Err(Error::new("conv span: parts of no channels"));
    }
    let (dtype, template) = span_launch(state, x, weight, keys)?;
    let (grid, threadgroup) = span_grid(x, &template);
    let xs = x.shape();
    let (narrow, wide) = ([xs[0], xs[1], keys], [xs[0], xs[1], xs[2] - 2 * keys]);
    let launch = Launch {
        grid,
        threadgroup,
        outputs: &[(&narrow, dtype), (&narrow, dtype), (&wide, dtype)],
        template: &template,
        init_value: None,
    };
    let out = span_kernels()?.parts.call(&[state, x, &weight.astype(dtype)?], &launch)?;
    out.try_into().map_err(|_| Error::new("conv span: the kernel did not return three arrays"))
}
