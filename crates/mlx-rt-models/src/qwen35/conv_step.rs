//! One decoding step of the gated delta layers' short convolution, as one kernel.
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
