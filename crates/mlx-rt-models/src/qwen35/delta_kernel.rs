//! The gated delta recurrence as mlx-lm computes it: its own Metal kernels, run through
//! [`MetalKernel`].
//!
//! Written from `mlx_lm/models/gated_delta.py` of mlx-lm 0.32.2 (MIT license, Copyright Apple Inc.,
//! <https://github.com/ml-explore/mlx-lm>). mlx-lm runs the recurrence with kernels of its own rather
//! than MLX's `fast::gated_delta_update`. The two agree up to float32 rounding, not bit for bit:
//! they sum in different orders. With the same kernels, this example computes what mlx-lm does,
//! element for element.
//!
//! Two kernels, as there:
//!
//! - the generic one: one SIMD-group of 32 threads per row of a value head's memory, each thread
//!   holding `Dk / 32` of its elements, summed across the group with `simd_sum`. Gates per head or
//!   per key feature, with or without a mask.
//! - the packed one, for a key dimension of 128 (Qwen3.5's), a value dimension that is a multiple of
//!   8, gates per head, float32 gates and memory, and no mask: four threads per row, eight rows per
//!   SIMD-group, each thread holding 32 elements, summed by an explicit butterfly. mlx-lm uses it
//!   whenever it applies.
//!
//! Where neither applies (a key dimension that is not a multiple of 32), MLX's own kernel is used,
//! as mlx-lm falls back to plain operations there.
use std::sync::OnceLock;

use mlx_rt::fast::{gated_delta_update, KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::{Array, Dtype, Error, Result};

/// Which implementation of the recurrence a model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Recurrence {
    /// mlx-lm's kernels, from this module: what the Python reference computes. The default.
    #[default]
    MlxLm,
    /// MLX's `fast::gated_delta_update`.
    Mlx,
}

impl Recurrence {
    /// The recurrence over the positions of one call; see `fast::gated_delta_update` for the shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        self,
        q: &Array,
        k: &Array,
        v: &Array,
        g: &Array,
        beta: &Array,
        state: Option<&Array>,
        mask: Option<&Array>,
    ) -> Result<(Array, Array)> {
        let key_dim = *k.shape().last().ok_or_else(|| Error::new("the keys have no dimension"))?;
        match self {
            Recurrence::MlxLm if key_dim >= 32 && key_dim % 32 == 0 => {
                gated_delta_kernel(q, k, v, g, beta, state, mask)
            }
            _ => gated_delta_update(q, k, v, g, beta, state, mask),
        }
    }
}

struct Kernels {
    plain: MetalKernel,
    masked: MetalKernel,
    vectorized: MetalKernel,
    vectorized_masked: MetalKernel,
    packed: MetalKernel,
}

/// Built once per process, shared by all layers and threads.
fn kernels() -> Result<&'static Kernels> {
    static KERNELS: OnceLock<Kernels> = OnceLock::new();
    if let Some(kernels) = KERNELS.get() {
        return Ok(kernels);
    }
    let made = Kernels {
        plain: generic(false, false)?,
        masked: generic(true, false)?,
        vectorized: generic(false, true)?,
        vectorized_masked: generic(true, true)?,
        packed: packed()?,
    };
    Ok(KERNELS.get_or_init(|| made))
}

/// `_make_gated_delta_kernel` of gated_delta.py.
fn generic(has_mask: bool, vectorized: bool) -> Result<MetalKernel> {
    let mask_source = if has_mask { "mask[b_idx * T + t]" } else { "true" };
    let (g_comment, g_setup, g_access, g_advance) = match vectorized {
        true => {
            ("// g: [B, T, Hv, Dk]", "auto g_ = g + (b_idx * T * Hv + hv_idx) * Dk;", "g_[s_idx]", "g_ += Hv * Dk;")
        }
        false => ("// g: [B, T, Hv]", "auto g_ = g + b_idx * T * Hv;", "g_[hv_idx]", "g_ += Hv;"),
    };
    let source = format!(
        r#"
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        // state_in, state_out: [B, Hv, Dv, Dk]
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {{
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }}

        {g_comment}
        {g_setup}
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {{
          if ({mask_source}) {{
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] * {g_access};
              kv_mem += state[i] * k_[s_idx];
            }}
            kv_mem = simd_sum(kv_mem);

            auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

            float out = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] + k_[s_idx] * delta;
              out += state[i] * q_[s_idx];
            }}
            out = simd_sum(out);
            if (thread_index_in_simdgroup == 0) {{
              y[dv_idx] = static_cast<InT>(out);
            }}
          }} else {{
            y[dv_idx] = static_cast<InT>(0);
          }}
          // Increment data pointers to next time step
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          {g_advance}
          beta_ += Hv;
        }}
        for (int i = 0; i < n_per_t; ++i) {{
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }}
    "#
    );
    let mut name = String::from("gated_delta_step");
    if vectorized {
        name += "_vec";
    }
    if has_mask {
        name += "_mask";
    }
    let inputs: &[&str] = match has_mask {
        true => &["q", "k", "v", "g", "beta", "state_in", "T", "mask"],
        false => &["q", "k", "v", "g", "beta", "state_in", "T"],
    };
    MetalKernel::new(&KernelSource::new(&name, inputs, &["y", "state_out"], &source))
}

/// `_make_gated_delta_packed_kernel` of gated_delta.py.
fn packed() -> Result<MetalKernel> {
    const SOURCE: &str = r#"
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        y += (b_idx * T * Hv + hv_idx) * Dv;

        // state_in, state_out: [B, Hv, Dv, Dk]
        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = static_cast<float>(i_state[i]);
        }

        // g, beta: [B, T, Hv]
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float gt = static_cast<float>(g_[hv_idx]);

          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          float kv_mem =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);

          auto delta =
              (static_cast<float>(v_[dv_idx]) - kv_mem) *
              static_cast<float>(beta_[hv_idx]);

          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(k_[e]) * delta;
              acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
          }
          float out =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          if (lane_in_row == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }

        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<StT>(state[i]);
        }
    "#;
    MetalKernel::new(&KernelSource::new(
        "gated_delta_step_packed_btree",
        &["q", "k", "v", "g", "beta", "state_in", "T"],
        &["y", "state_out"],
        SOURCE,
    ))
}

/// `gated_delta_kernel` of gated_delta.py, with a state of zeros when there is none yet.
pub fn gated_delta_kernel(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: Option<&Array>,
    mask: Option<&Array>,
) -> Result<(Array, Array)> {
    let (ks, vs) = (k.shape(), v.shape());
    if ks.len() != 4 || vs.len() != 4 {
        return Err(Error::new(format!("gated delta kernel: keys {ks:?} and values {vs:?} need four dimensions")));
    }
    let (b, t, hk, dk) = (ks[0], ks[1], ks[2], ks[3]);
    let (hv, dv) = (vs[2], vs[3]);
    let zeros;
    let state = match state {
        Some(state) => state,
        None => {
            zeros = Array::zeros(&[b, hv, dv, dk], Dtype::Float32)?;
            &zeros
        }
    };
    let input_type = q.dtype().ok_or_else(|| Error::new("gated delta kernel: queries of an unlisted type"))?;
    let state_type = state.dtype().ok_or_else(|| Error::new("gated delta kernel: a state of an unlisted type"))?;
    let kernels = kernels()?;
    let packed = mask.is_none()
        && g.ndim() == 3
        && dk == 128
        && dv % 8 == 0
        && g.dtype() == Some(Dtype::Float32)
        && state_type == Dtype::Float32;
    let (kernel, grid, threadgroup) = match (packed, g.ndim() == 4, mask.is_some()) {
        (true, _, _) => (&kernels.packed, [32, dv / 8, b * hv], [32, 2, 1]),
        (false, true, false) => (&kernels.vectorized, [32, dv, b * hv], [32, 4, 1]),
        (false, true, true) => (&kernels.vectorized_masked, [32, dv, b * hv], [32, 4, 1]),
        (false, false, false) => (&kernels.plain, [32, dv, b * hv], [32, 4, 1]),
        (false, false, true) => (&kernels.masked, [32, dv, b * hv], [32, 4, 1]),
    };
    let length = Array::scalar(t)?;
    let mut inputs = vec![q, k, v, g, beta, state, &length];
    if let Some(mask) = mask {
        inputs.push(mask);
    }
    let state_shape = state.shape();
    let outputs = [(&[b, t, hv, dv][..], input_type), (&state_shape[..], state_type)];
    let template = [
        ("InT", TemplateArg::Dtype(input_type)),
        ("StT", TemplateArg::Dtype(state_type)),
        ("Dk", TemplateArg::Int(dk)),
        ("Dv", TemplateArg::Int(dv)),
        ("Hk", TemplateArg::Int(hk)),
        ("Hv", TemplateArg::Int(hv)),
    ];
    let launch = Launch { grid, threadgroup, outputs: &outputs, template: &template, init_value: None };
    let mut out = kernel.call(&inputs, &launch)?.into_iter();
    match (out.next(), out.next()) {
        (Some(y), Some(state)) => Ok((y, state)),
        _ => Err(Error::new("the gated delta kernel returned fewer than two arrays")),
    }
}
