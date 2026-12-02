//! The operations of vision and audio encoders against the Python MLX of the pinned version: the
//! `encoders` group of tools/make_reference.py. Convolutions, pooling, upsampling, padding,
//! activations, normalizations, Fourier transforms and the rest, every mode and element type the
//! reference has; then a small ViT block and a small Whisper-style audio front end built from them.
use mlx_rt::fast::{self, Frequencies, Mask};
use mlx_rt::fft::{self, Norm};
use mlx_rt::nn;
use mlx_rt::{
    conv1d, conv2d, conv3d, conv_general, conv_transpose1d, conv_transpose2d, conv_transpose3d, version, Array,
    ConvOptions, Dtype, Pad,
};
use serde_json::Value;

mod support;

use support::{Case, Reference};

/// Sums of a few dozen products, against the CPU's: as in tests/moe.rs.
const PRODUCTS: f32 = 1e-4;

/// Element-wise results of float32 values of the order of one, a few units in the last place.
const ELEMENTWISE: f32 = 1e-6;

fn reference() -> Reference {
    Reference::load("encoders")
}

fn ints(value: &Value) -> Vec<i32> {
    value.as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect()
}

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn pair(case: &Case<'_>, param: &str) -> [i32; 2] {
    ints(&case.params[param]).try_into().unwrap()
}

fn triple(case: &Case<'_>, param: &str) -> [i32; 3] {
    ints(&case.params[param]).try_into().unwrap()
}

/// One unit in the last place of a bfloat16 at `magnitude`.
fn bf16_ulp(magnitude: f32) -> f32 {
    2f32.powi(magnitude.log2().floor() as i32 - 7)
}

#[test]
fn the_encoders_reference_was_made_with_the_pinned_core() {
    assert_eq!(reference().listing["mlx_version"].as_str().unwrap(), version().unwrap());
}

#[test]
fn convolutions_match_python() {
    let reference = reference();
    let mut seen = 0;
    for case in reference.cases("conv2d") {
        let (x, w) = (case.array("x"), case.array("weight"));
        let out =
            conv2d(x, w, pair(&case, "stride"), pair(&case, "padding"), pair(&case, "dilation"), case.int("groups"))
                .unwrap();
        case.compare("output", &out, PRODUCTS);
        seen += 1;
    }
    for case in reference.cases("conv3d") {
        let (x, w) = (case.array("x"), case.array("weight"));
        let out = conv3d(
            x,
            w,
            triple(&case, "stride"),
            triple(&case, "padding"),
            triple(&case, "dilation"),
            case.int("groups"),
        )
        .unwrap();
        case.compare("output", &out, PRODUCTS);
        seen += 1;
    }
    for case in reference.cases("conv_general") {
        let p = case.params;
        let (stride, low, high) = (ints(&p["stride"]), ints(&p["padding_low"]), ints(&p["padding_high"]));
        let (kernel, input) = (ints(&p["kernel_dilation"]), ints(&p["input_dilation"]));
        let options = ConvOptions {
            stride: &stride,
            padding_low: &low,
            padding_high: &high,
            kernel_dilation: &kernel,
            input_dilation: &input,
            groups: case.int("groups"),
            flip: case.flag("flip"),
        };
        let out = conv_general(case.array("x"), case.array("weight"), &options).unwrap();
        case.compare("output", &out, PRODUCTS);
        seen += 1;
    }
    for case in reference.cases("conv_transpose1d") {
        let out = conv_transpose1d(
            case.array("x"),
            case.array("weight"),
            case.int("stride"),
            case.int("padding"),
            case.int("dilation"),
            case.int("output_padding"),
            case.int("groups"),
        )
        .unwrap();
        case.compare("output", &out, PRODUCTS);
        seen += 1;
    }
    for case in reference.cases("conv_transpose2d") {
        let out = conv_transpose2d(
            case.array("x"),
            case.array("weight"),
            pair(&case, "stride"),
            pair(&case, "padding"),
            pair(&case, "dilation"),
            pair(&case, "output_padding"),
            case.int("groups"),
        )
        .unwrap();
        case.compare("output", &out, PRODUCTS);
        seen += 1;
    }
    for case in reference.cases("conv_transpose3d") {
        let out = conv_transpose3d(
            case.array("x"),
            case.array("weight"),
            triple(&case, "stride"),
            triple(&case, "padding"),
            triple(&case, "dilation"),
            triple(&case, "output_padding"),
            case.int("groups"),
        )
        .unwrap();
        case.compare("output", &out, PRODUCTS);
        seen += 1;
    }
    assert_eq!(seen, 7);
}

#[test]
fn a_general_convolution_with_defaults_is_the_plain_one() {
    let reference = reference();
    let case = &reference.cases("conv2d")[1];
    let (x, w) = (case.array("x"), case.array("weight"));
    let general = conv_general(
        x,
        w,
        &ConvOptions { padding_low: &[1, 1], padding_high: &[1, 1], groups: 2, ..Default::default() },
    )
    .unwrap();
    case.compare("output", &general, PRODUCTS);
}

fn pad_mode(name: &str) -> Pad {
    match name {
        "constant" => Pad::Constant,
        "edge" => Pad::Edge,
        "reflect" => Pad::Reflect,
        "symmetric" => Pad::Symmetric,
        other => panic!("no pad mode {other}"),
    }
}

#[test]
fn padding_and_views_match_python() {
    let reference = reference();
    let mut modes = Vec::new();
    for case in reference.cases("pad") {
        let widths: Vec<(i32, i32)> =
            case.params["widths"].as_array().unwrap().iter().map(|w| (ints(w)[0], ints(w)[1])).collect();
        let mode = case.params["mode"].as_str().unwrap();
        let value = Array::scalar(case.float("value")).unwrap();
        let out = case.array("x").pad_mode(&widths, &value, pad_mode(mode)).unwrap();
        case.compare("output", &out, 0.0);
        modes.push(mode.to_string());
    }
    assert_eq!(modes, ["constant", "edge", "reflect", "symmetric"]);
    for case in reference.cases("pad_symmetric") {
        let mode = pad_mode(case.params["mode"].as_str().unwrap());
        let out = case.array("x").pad_symmetric(case.int("width"), &Array::scalar(0f32).unwrap(), mode).unwrap();
        case.compare("output", &out, 0.0);
    }
    for case in reference.cases("as_strided") {
        let strides: Vec<i64> = ints(&case.params["strides"]).into_iter().map(i64::from).collect();
        let out =
            case.array("x").as_strided(&ints(&case.params["shape"]), &strides, case.int("offset") as usize).unwrap();
        case.compare("output", &out, 0.0);
    }
    for case in reference.cases("moveaxis") {
        let out = case.array("x").moveaxis(case.int("source"), case.int("destination")).unwrap();
        case.compare("output", &out, 0.0);
    }
    for case in reference.cases("flip") {
        let out = case.array("x").flip(&ints(&case.params["axes"])).unwrap();
        case.compare("output", &out, 0.0);
    }
}

#[test]
fn pad_modes_give_what_numpy_gives() {
    let x = Array::from_f32(&[1.0, 2.0, 3.0], &[3]).unwrap();
    let zero = Array::scalar(0f32).unwrap();
    let padded = |widths: (i32, i32), mode: Pad| x.pad_mode(&[widths], &zero, mode).unwrap().to_vec_f32().unwrap();
    assert_eq!(padded((2, 2), Pad::Reflect), [3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]);
    assert_eq!(padded((2, 2), Pad::Symmetric), [2.0, 1.0, 1.0, 2.0, 3.0, 3.0, 2.0]);
    assert_eq!(padded((2, 2), Pad::Edge), [1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0]);
    // wider than the axis: the mirroring goes on, as in NumPy
    assert_eq!(padded((5, 0), Pad::Reflect), [2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0]);
    assert_eq!(padded((0, 5), Pad::Symmetric), [1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 1.0, 2.0]);
}

#[test]
fn element_wise_operations_match_python() {
    let reference = reference();
    for case in reference.cases("unary") {
        let x = case.array("x");
        let out = match case.params["fn"].as_str().unwrap() {
            "sin" => x.sin(),
            "cos" => x.cos(),
            "floor" => x.floor(),
            "ceil" => x.ceil(),
            "round" => x.round(0),
            "round_1" => x.round(1),
            other => panic!("no unary {other}"),
        }
        .unwrap();
        case.compare("output", &out, ELEMENTWISE);
    }
    for case in reference.cases("logical") {
        let (a, b) = (case.array("a"), case.array("b"));
        let out = match case.params["fn"].as_str().unwrap() {
            "and" => a.logical_and(b),
            "or" => a.logical_or(b),
            "not" => a.logical_not(),
            other => panic!("no logical {other}"),
        }
        .unwrap();
        case.compare("output", &out, 0.0);
    }
    for case in reference.cases("not_equal") {
        case.compare("output", &case.array("a").ne(case.array("b")).unwrap(), 0.0);
    }
    for case in reference.cases("special") {
        let x = case.array("x");
        let out = match case.params["fn"].as_str().unwrap() {
            "isnan" => x.isnan(),
            "isinf" => x.isinf(),
            "nan_to_num" => x.nan_to_num(0.0, None, None),
            "nan_to_num_given" => x.nan_to_num(-1.0, Some(100.0), Some(-100.0)),
            other => panic!("no special {other}"),
        }
        .unwrap();
        // compared as values: the differences of infinities are not numbers
        let (got, expected) =
            (out.astype(Dtype::Float32).unwrap(), case.array("output").astype(Dtype::Float32).unwrap());
        assert_eq!(got.to_vec_f32().unwrap(), expected.to_vec_f32().unwrap(), "{}", case.name);
    }
}

#[test]
fn reductions_match_python() {
    for case in reference().cases("reduction") {
        let x = case.array("x");
        let out = match case.params["fn"].as_str().unwrap() {
            "all_1" => x.all(Some(1), false),
            "all" => x.all(None, false),
            "any_1" => x.any(Some(1), false),
            "any" => x.any(None, false),
            "argmin" => x.argmin(Some(-1), false),
            "prod" => x.prod(Some(1), false),
            "var" => x.var(Some(2), false, 1),
            "std" => x.std(None, false, 0),
            "sum_axes" => x.sum_axes(&[0, 2], false),
            "mean_axes" => x.mean_axes(&[0, 2], true),
            "max_axes" => x.max_axes(&[0, 2], false),
            "min_axes" => x.min_axes(&[0, 2], false),
            other => panic!("no reduction {other}"),
        }
        .unwrap();
        case.compare("output", &out, ELEMENTWISE);
    }
}

#[test]
fn a_precise_softmax_matches_python() {
    for case in reference().cases("softmax_precise") {
        let x = case.array("x");
        let out = x.softmax_precise(-1).unwrap();
        assert_eq!(out.dtype(), Some(Dtype::Bfloat16));
        case.compare("output", &out, 0.0);
    }
}

#[test]
fn norms_match_python() {
    for case in reference().cases("norm") {
        let x = case.array("x");
        let out = match case.params["fn"].as_str().unwrap() {
            "norm_2" => x.norm(2.0, Some(&[-1]), false),
            "norm_1" => x.norm(1.0, Some(&[-1]), false),
            "norm_inf" => x.norm(f64::INFINITY, Some(&[-1]), false),
            "l2_norm" => x.l2_norm(Some(&[0, 1]), false),
            "l2_norm_all" => x.l2_norm(None, false),
            other => panic!("no norm {other}"),
        }
        .unwrap();
        case.compare("output", &out, ELEMENTWISE);
    }
}

#[test]
fn rope_with_array_offsets_and_periods_matches_python() {
    let reference = reference();
    let cases = reference.cases("rope_dynamic");
    for case in &cases {
        let x = case.array("x");
        let frequencies = match reference.arrays.get(&format!("{}.periods", case.name)) {
            Some(periods) => Frequencies::Periods(periods),
            None => Frequencies::Base(case.float("base")),
        };
        let out =
            fast::rope_dynamic(x, 8, case.flag("traditional"), frequencies, case.float("scale"), case.array("offset"))
                .unwrap();
        case.compare("output", &out, case.tolerance());
    }
    assert_eq!(cases.len(), 3);
}

#[test]
fn rope_with_an_offset_per_sequence_turns_each_from_its_own_position() {
    let reference = reference();
    let case = &reference.cases("rope_dynamic")[0];
    let x = case.array("x");
    // the offsets are 3 and 7: each element of the batch as rope with that integer offset
    for (b, offset) in [(0, 3), (1, 7)] {
        let one = x.slice_axis(0, b, b + 1, 1).unwrap();
        let expected = fast::rope(&one, 8, false, 10000.0, 1.0, offset).unwrap();
        let got = case.array("output").slice_axis(0, b, b + 1, 1).unwrap();
        let worst = got.sub(&expected).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap();
        assert!(worst <= 1e-6, "sequence {b}: {worst}");
    }
}

#[test]
fn attention_with_sinks_matches_python() {
    let reference = reference();
    let cases = reference.cases("attention_sinks");
    for case in &cases {
        let mask = match case.params["mask"].as_str().unwrap() {
            "causal" => Mask::Causal,
            _ => Mask::None,
        };
        let out = fast::scaled_dot_product_attention_with_sinks(
            case.array("queries"),
            case.array("keys"),
            case.array("values"),
            case.float("scale"),
            mask,
            case.array("sinks"),
        )
        .unwrap();
        case.compare("output", &out, case.tolerance());
        // and the sinks change the result
        let plain = fast::scaled_dot_product_attention(
            case.array("queries"),
            case.array("keys"),
            case.array("values"),
            case.float("scale"),
            mask,
        )
        .unwrap();
        assert!(case.worst("output", &plain) > 1e-2, "{}", case.name);
    }
    assert_eq!(cases.len(), 4);
}

#[test]
fn fourier_transforms_match_python() {
    let reference = reference();
    for case in reference.cases("fft") {
        let x = case.array("x");
        let out = match case.params["fn"].as_str().unwrap() {
            "rfft" => fft::rfft(x, None, -1, Norm::Backward),
            "rfft_12" => fft::rfft(x, Some(12), -1, Norm::Backward),
            "fft" => fft::fft(x, None, -1, Norm::Backward),
            "fft_ortho" => fft::fft(x, None, -1, Norm::Ortho),
            other => panic!("no fft {other}"),
        }
        .unwrap();
        assert_eq!(out.dtype(), Some(Dtype::Complex64));
        case.compare("real", &out.real().unwrap(), 1e-5);
        case.compare("imag", &out.imag().unwrap(), 1e-5);
    }
    for case in reference.cases("fft_inverse") {
        let x = case.array("x");
        let out = match case.params["fn"].as_str().unwrap() {
            "irfft" => fft::irfft(&fft::rfft(x, None, -1, Norm::Backward).unwrap(), None, -1, Norm::Backward),
            "ifft" => fft::ifft(&fft::fft(x, None, -1, Norm::Backward).unwrap(), None, -1, Norm::Backward)
                .and_then(|y| y.real()),
            other => panic!("no inverse {other}"),
        }
        .unwrap();
        case.compare("output", &out, ELEMENTWISE);
        // and the round trip gives the signal back
        let back = out.sub(x).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap();
        assert!(back < 1e-5, "{}: {back}", case.name);
    }
}

#[test]
fn windows_match_numpy() {
    for case in reference().cases("window") {
        let (length, periodic) = (case.int("length"), case.flag("periodic"));
        let out = match case.params["fn"].as_str().unwrap() {
            "hanning" => fft::hanning(length, periodic),
            "hamming" => fft::hamming(length, periodic),
            other => panic!("no window {other}"),
        }
        .unwrap();
        case.compare("output", &out, 1e-7);
    }
}

#[test]
fn activations_match_python() {
    let reference = reference();
    let mut seen = Vec::new();
    for case in reference.cases("activation") {
        let x = case.array("x");
        let name = case.params["fn"].as_str().unwrap();
        let out = match name {
            "gelu" => nn::gelu(x),
            "gelu_approx" => nn::gelu_approx(x),
            "gelu_fast_approx" => nn::gelu_fast_approx(x),
            "silu" => nn::silu(x),
            "relu" => nn::relu(x),
            "relu_squared" => nn::relu_squared(x),
            "softplus" => nn::softplus(x),
            "glu" => nn::glu(x, -1),
            other => panic!("no activation {other}"),
        }
        .unwrap();
        let tolerance = if case.dtype == "bfloat16" { bf16_ulp(36.0) } else { 4.0 * ELEMENTWISE };
        case.compare("output", &out, tolerance);
        seen.push(format!("{name} {}", case.dtype));
    }
    assert_eq!(seen.len(), 16);
}

#[test]
fn activations_work_inside_a_compiled_function_and_on_other_threads() {
    let x = Array::from_f32(&[-2.0, -0.5, 0.0, 0.5, 2.0], &[5]).unwrap();
    let direct = nn::gelu_approx(&x).unwrap().to_vec_f32().unwrap();
    let outer = mlx_rt::Compiled::new(|inputs| Ok(vec![nn::gelu_approx(&inputs[0])?.add_scalar(1.0)?])).unwrap();
    let nested = outer.call(&[&x]).unwrap().remove(0).to_vec_f32().unwrap();
    for (d, n) in direct.iter().zip(&nested) {
        assert!((d + 1.0 - n).abs() < 1e-6);
    }
    let on_threads: Vec<Vec<f32>> = (0..3)
        .map(|_| {
            std::thread::spawn(|| {
                let x = Array::from_f32(&[-2.0, -0.5, 0.0, 0.5, 2.0], &[5]).unwrap();
                nn::gelu_approx(&x).unwrap().to_vec_f32().unwrap()
            })
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|t| t.join().unwrap())
        .collect();
    for got in on_threads {
        assert_eq!(got, direct);
    }
}

#[test]
fn normalizations_match_python() {
    let reference = reference();
    for case in reference.cases("group_norm") {
        let out = nn::group_norm(
            case.array("x"),
            case.int("groups"),
            Some(case.array("weight")),
            Some(case.array("bias")),
            case.float("eps"),
            case.flag("pytorch_compatible"),
        )
        .unwrap();
        let tolerance = if case.dtype == "bfloat16" { bf16_ulp(4.0) } else { 4.0 * ELEMENTWISE };
        case.compare("output", &out, tolerance);
    }
    for case in reference.cases("instance_norm") {
        let out =
            nn::instance_norm(case.array("x"), Some(case.array("weight")), Some(case.array("bias")), case.float("eps"))
                .unwrap();
        case.compare("output", &out, 4.0 * ELEMENTWISE);
    }
    for case in reference.cases("batch_norm") {
        let out = nn::batch_norm(
            case.array("x"),
            case.array("mean"),
            case.array("var"),
            Some(case.array("weight")),
            Some(case.array("bias")),
            case.float("eps"),
        )
        .unwrap();
        case.compare("output", &out, 4.0 * ELEMENTWISE);
    }
    for case in reference.cases("layer_norm_plain") {
        let out = fast::layer_norm(case.array("x"), None, None, case.float("eps")).unwrap();
        case.compare("output", &out, 4.0 * ELEMENTWISE);
    }
}

#[test]
fn pooling_matches_python() {
    let reference = reference();
    let cases = reference.cases("pool");
    for case in &cases {
        let p = case.params;
        let (kernel, stride, padding) = (ints(&p["kernel"]), ints(&p["stride"]), ints(&p["padding"]));
        let out = match p["kind"].as_str().unwrap() {
            "max" => nn::max_pool(case.array("x"), &kernel, &stride, &padding),
            _ => nn::avg_pool(case.array("x"), &kernel, &stride, &padding),
        }
        .unwrap();
        case.compare("output", &out, ELEMENTWISE);
    }
    assert_eq!(cases.len(), 8);
}

#[test]
fn pooling_checks_its_arguments() {
    let x = Array::zeros(&[1, 4, 4, 2], Dtype::Float32).unwrap();
    assert!(nn::max_pool(&x, &[2], &[], &[]).is_err());
    assert!(nn::max_pool(&x, &[2, 2], &[1], &[]).is_err());
    assert!(nn::avg_pool(&x, &[0, 2], &[], &[]).is_err());
    assert!(nn::avg_pool(&x, &[5, 2], &[], &[]).is_err());
    assert_eq!(nn::avg_pool(&x, &[2, 2], &[], &[]).unwrap().shape(), [1, 2, 2, 2]);
}

#[test]
fn upsampling_matches_python() {
    let reference = reference();
    let mut modes = Vec::new();
    for case in reference.cases("upsample") {
        let p = case.params;
        let (scale, corners, antialias) = (floats(&p["scale"]), case.flag("align_corners"), case.flag("antialias"));
        let mode = p["mode"].as_str().unwrap();
        let x = case.array("x");
        let out = match mode {
            "nearest" => nn::upsample_nearest(x, &scale),
            "linear" => nn::upsample_linear(x, &scale, corners, antialias),
            "cubic" => nn::upsample_cubic(x, &scale, corners, antialias),
            other => panic!("no mode {other}"),
        }
        .unwrap();
        case.compare("output", &out, 4.0 * ELEMENTWISE);
        modes.push((mode.to_string(), corners, antialias));
    }
    modes.sort();
    modes.dedup();
    assert_eq!(modes.len(), 7);
}

#[test]
fn upsampling_checks_its_arguments() {
    let x = Array::zeros(&[1, 4, 4, 2], Dtype::Float32).unwrap();
    assert!(nn::upsample_nearest(&x, &[2.0]).is_err());
    assert!(nn::upsample_linear(&x, &[2.0, 0.0], false, false).is_err());
    assert!(nn::upsample_cubic(&x, &[0.5, 0.5], true, true).is_err());
    assert_eq!(nn::upsample_cubic(&x, &[1.5, 2.0], true, false).unwrap().shape(), [1, 6, 8, 2]);
}

#[test]
fn a_vit_block_matches_python() {
    let reference = reference();
    let case = &reference.cases("vit_block")[0];
    let (dims, heads) = (case.int("dims"), case.int("heads"));
    let p = |name: &str| case.array(&format!("param_{name}"));
    let linear = |x: &Array, name: &str| -> Array {
        x.matmul(&p(name).transpose().unwrap()).unwrap().add(p(&format!("{name}_bias"))).unwrap()
    };
    let x = conv2d(case.array("image"), p("patch"), [4, 4], [0, 0], [1, 1], 1).unwrap().add(p("patch_bias")).unwrap();
    let x = x.reshape(&[1, 16, dims]).unwrap().add(p("positions")).unwrap();
    let h = fast::layer_norm(&x, Some(p("norm1")), Some(p("norm1_bias")), 1e-6).unwrap();
    let qkv = linear(&h, "qkv").split(3, -1).unwrap();
    let split = |t: &Array| t.reshape(&[1, 16, heads, dims / heads]).unwrap().transpose_axes(&[0, 2, 1, 3]).unwrap();
    let (q, k, v) = (split(&qkv[0]), split(&qkv[1]), split(&qkv[2]));
    let scale = ((dims / heads) as f32).powf(-0.5);
    let a = fast::scaled_dot_product_attention(&q, &k, &v, scale, Mask::None).unwrap();
    let a = a.transpose_axes(&[0, 2, 1, 3]).unwrap().reshape(&[1, 16, dims]).unwrap();
    let x = x.add(&linear(&a, "proj")).unwrap();
    let h = fast::layer_norm(&x, Some(p("norm2")), Some(p("norm2_bias")), 1e-6).unwrap();
    let h = nn::gelu_approx(&linear(&h, "fc1")).unwrap();
    let out = x.add(&linear(&h, "fc2")).unwrap();
    case.compare("output", &out, PRODUCTS);
}

#[test]
fn an_audio_front_end_matches_python() {
    let reference = reference();
    let case = &reference.cases("audio_front_end")[0];
    let (n_fft, hop) = (case.int("n_fft"), case.int("hop"));
    let audio = case.array("audio");
    let zero = Array::scalar(0f32).unwrap();
    let padded = audio.pad_mode(&[(n_fft / 2, n_fft / 2)], &zero, Pad::Reflect).unwrap();
    let frames = (padded.shape()[0] - n_fft) / hop + 1;
    let windows = padded
        .as_strided(&[frames, n_fft], &[hop as i64, 1], 0)
        .unwrap()
        .mul(&fft::hanning(n_fft, true).unwrap())
        .unwrap();
    let spectrum = fft::rfft(&windows, None, -1, Norm::Backward).unwrap();
    let two = Array::scalar(2f32).unwrap();
    let power =
        spectrum.real().unwrap().power(&two).unwrap().add(&spectrum.imag().unwrap().power(&two).unwrap()).unwrap();
    let floor = Array::scalar(1e-10f32).unwrap();
    let mel =
        power.matmul(case.array("filters")).unwrap().maximum(&floor).unwrap().log().unwrap().expand_dims(0).unwrap();
    case.compare("mel", &mel, PRODUCTS);
    let x = conv1d(&mel, case.array("conv1"), 1, 1, 1, 1).unwrap().add(case.array("conv1_bias")).unwrap();
    let x = nn::gelu(&x).unwrap();
    let x = conv1d(&x, case.array("conv2"), 2, 1, 1, 1).unwrap().add(case.array("conv2_bias")).unwrap();
    let out = nn::gelu(&x).unwrap();
    case.compare("output", &out, PRODUCTS);
}
