//! Fourier transforms over several axes, shifts, frequencies, MLX's windows and the short-time
//! transforms against the Python MLX of the pinned version: the `signal` group of
//! tools/make_reference.py.
use mlx_rt::fft::{self, Norm, Stft};
use mlx_rt::{version, Array, Dtype, Pad};
use serde_json::Value;

mod support;

use support::{Case, Reference};

/// Sums of up to a few hundred float32 products of values below one, on the GPU against the
/// CPU's.
const TRANSFORM: f32 = 2e-5;

fn reference() -> Reference {
    Reference::load("signal")
}

fn ints(value: &Value) -> Option<Vec<i32>> {
    value.as_array().map(|list| list.iter().map(|v| v.as_i64().unwrap() as i32).collect())
}

fn norm(case: &Case<'_>) -> Norm {
    match case.params["norm"].as_str() {
        None | Some("backward") => Norm::Backward,
        Some("ortho") => Norm::Ortho,
        Some("forward") => Norm::Forward,
        Some(other) => panic!("no norm {other}"),
    }
}

fn pair(values: Option<&[i32]>) -> Option<[i32; 2]> {
    values.map(|v| v.try_into().unwrap())
}

#[test]
fn the_signal_reference_was_made_with_the_pinned_core() {
    assert_eq!(reference().listing["mlx_version"].as_str().unwrap(), version().unwrap());
}

#[test]
fn transforms_over_several_axes_match_python() {
    let reference = reference();
    let cases = reference.cases("fftn");
    assert_eq!(cases.len(), 12);
    for case in cases {
        let x = case.array("x");
        let (n, axes, norm) = (ints(&case.params["n"]), ints(&case.params["axes"]), norm(&case));
        let (n, axes) = (n.as_deref(), axes.as_deref());
        let two = pair(axes).unwrap_or([-2, -1]);
        let out = match case.params["fn"].as_str().unwrap() {
            "fft2" => fft::fft2(x, pair(n), two, norm),
            "ifft2" => fft::ifft2(x, pair(n), two, norm),
            "rfft2" => fft::rfft2(x, pair(n), two, norm),
            "fftn" => fft::fftn(x, n, axes, norm),
            "ifftn" => fft::ifftn(x, n, axes, norm),
            "rfftn" => fft::rfftn(x, n, axes, norm),
            other => panic!("no transform {other}"),
        }
        .unwrap();
        assert_eq!(out.dtype(), Some(Dtype::Complex64));
        case.compare("real", &out.real().unwrap(), TRANSFORM);
        case.compare("imag", &out.imag().unwrap(), TRANSFORM);
    }
    let cases = reference.cases("fftn_inverse");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let x = case.array("x");
        let (n, axes) = (ints(&case.params["n"]), ints(&case.params["axes"]));
        let (n, axes) = (n.as_deref(), axes.as_deref());
        let two = pair(axes).unwrap_or([-2, -1]);
        let out = match case.params["fn"].as_str().unwrap() {
            "irfft2" => fft::irfft2(&fft::rfft2(x, None, two, Norm::Backward).unwrap(), pair(n), two, Norm::Backward),
            "irfftn" => fft::irfftn(&fft::rfftn(x, None, None, Norm::Backward).unwrap(), n, axes, Norm::Backward),
            other => panic!("no inverse {other}"),
        }
        .unwrap();
        assert_eq!(out.dtype(), Some(Dtype::Float32));
        case.compare("output", &out, TRANSFORM);
    }
}

#[test]
fn a_transform_over_two_axes_is_the_one_over_each_in_turn() {
    let reference = reference();
    let cases = reference.cases("fftn");
    let x = cases[0].array("x");
    let both = fft::fft2(x, None, [-2, -1], Norm::Backward).unwrap();
    let turns = fft::fft(&fft::fft(x, None, -1, Norm::Backward).unwrap(), None, -2, Norm::Backward).unwrap();
    for part in [Array::real, Array::imag] {
        let worst = part(&both).unwrap().sub(&part(&turns).unwrap()).unwrap().abs().unwrap();
        assert!(worst.max(None, false).unwrap().item_f32().unwrap() <= TRANSFORM);
    }
    // and the inverse gives the signal back
    let back = fft::ifft2(&both, None, [-2, -1], Norm::Backward).unwrap().real().unwrap();
    let worst = back.sub(x).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap();
    assert!(worst <= 1e-5, "{worst}");
    let back = fft::irfftn(&fft::rfftn(x, None, None, Norm::Ortho).unwrap(), None, None, Norm::Ortho).unwrap();
    let worst = back.sub(x).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap();
    assert!(worst <= 1e-5, "{worst}");
}

#[test]
fn transforms_over_several_axes_check_their_arguments() {
    let x = Array::zeros(&[4, 6], Dtype::Float32).unwrap();
    // lengths and axes that do not pair up, an axis twice, an axis the array does not have, a
    // length of nothing
    assert!(fft::fftn(&x, Some(&[4]), Some(&[0, 1]), Norm::Backward).is_err());
    assert!(fft::fftn(&x, None, Some(&[1, 1]), Norm::Backward).is_err());
    assert!(fft::fftn(&x, None, Some(&[0, 2]), Norm::Backward).is_err());
    assert!(fft::fft2(&x, None, [0, 5], Norm::Backward).is_err());
    assert!(fft::rfftn(&x, Some(&[0, 4]), Some(&[0, 1]), Norm::Backward).is_err());
    assert!(fft::fftn(&x, Some(&[2, 2, 2]), None, Norm::Backward).is_err());
    assert!(fft::fftshift(&x, Some(&[2])).is_err());
    assert!(fft::ifftshift(&x, Some(&[-3])).is_err());
    assert!(fft::fftfreq(0, 1.0).is_err());
    assert!(fft::fftfreq(8, 0.0).is_err());
    assert!(fft::rfftfreq(-1, 1.0).is_err());
    assert!(fft::rfftfreq(8, 0.0).is_err());
    // an array without axes has nothing to transform
    let scalar = Array::scalar(1.0f32).unwrap();
    assert!(fft::fftn(&scalar, None, None, Norm::Backward).is_err());
    // the error leaves the thread usable
    assert_eq!(fft::fftn(&x, None, None, Norm::Backward).unwrap().shape(), vec![4, 6]);
}

#[test]
fn shifts_and_frequencies_match_python() {
    let reference = reference();
    let cases = reference.cases("fftshift");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let x = case.array("x");
        let axes = ints(&case.params["axes"]);
        let out = match case.params["fn"].as_str().unwrap() {
            "fftshift" => fft::fftshift(x, axes.as_deref()),
            "ifftshift" => fft::ifftshift(x, axes.as_deref()),
            other => panic!("no shift {other}"),
        }
        .unwrap();
        case.compare("output", &out, 0.0);
        // one undoes the other, also along an axis of odd length
        let back = fft::ifftshift(&fft::fftshift(x, axes.as_deref()).unwrap(), axes.as_deref()).unwrap();
        assert_eq!(back.to_vec_f32().unwrap(), x.to_vec_f32().unwrap());
    }
    let cases = reference.cases("fftfreq");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let (n, d) = (case.int("n"), case.params["d"].as_f64().unwrap());
        let out = match case.params["fn"].as_str().unwrap() {
            "fftfreq" => fft::fftfreq(n, d),
            "rfftfreq" => fft::rfftfreq(n, d),
            other => panic!("no frequencies {other}"),
        }
        .unwrap();
        case.compare("output", &out, 0.0);
    }
    assert_eq!(fft::fftfreq(4, 0.25).unwrap().to_vec_f32().unwrap(), vec![0.0, 1.0, -2.0, -1.0]);
    assert_eq!(fft::rfftfreq(4, 0.25).unwrap().to_vec_f32().unwrap(), vec![0.0, 1.0, 2.0]);
}

#[test]
fn bartlett_and_blackman_windows_match_python() {
    let reference = reference();
    let cases = reference.cases("mlx_window");
    assert_eq!(cases.len(), 6);
    for case in cases {
        let (length, periodic) = (case.int("length"), case.flag("periodic"));
        let out = match case.params["fn"].as_str().unwrap() {
            "bartlett" => fft::bartlett(length, periodic),
            "blackman" => fft::blackman(length, periodic),
            other => panic!("no window {other}"),
        }
        .unwrap();
        case.compare("output", &out, 1e-6);
    }
    assert!(fft::bartlett(0, false).is_err());
    assert!(fft::blackman(-1, true).is_err());
    assert_eq!(fft::bartlett(5, false).unwrap().to_vec_f32().unwrap(), vec![0.0, 0.5, 1.0, 0.5, 0.0]);
    // a periodic window of one point is the one point of any window
    assert_eq!(fft::blackman(1, false).unwrap().to_vec_f32().unwrap(), vec![1.0]);
    assert_eq!(fft::bartlett(4, true).unwrap().to_vec_f32().unwrap(), vec![0.0, 0.5, 1.0, 0.5]);
}

/// The frames of a `stft` case, with the window the caller holds.
fn frames<'a>(case: &Case<'_>, window: Option<&'a Array>) -> Stft<'a> {
    let int = |name: &str| case.params[name].as_i64().map(|v| v as i32);
    Stft {
        n_fft: int("n_fft"),
        hop_length: int("hop_length"),
        win_length: int("win_length"),
        window,
        center: case.params["center"].as_bool().unwrap_or(true),
        pad_mode: match case.params["pad_mode"].as_str() {
            None | Some("reflect") => Pad::Reflect,
            Some("constant") => Pad::Constant,
            Some("edge") => Pad::Edge,
            Some("symmetric") => Pad::Symmetric,
            Some(other) => panic!("no pad mode {other}"),
        },
        norm: norm(case),
        onesided: case.params["onesided"].as_bool(),
    }
}

#[test]
fn short_time_transforms_match_python() {
    let reference = reference();
    let cases = reference.cases("stft");
    assert_eq!(cases.len(), 15);
    for case in cases {
        let x = case.array("x");
        let window = reference.arrays.get(&format!("{}.window", case.name));
        let frames = frames(&case, window);
        let spectrum = fft::stft(x, &frames).unwrap();
        assert_eq!(spectrum.dtype(), Some(Dtype::Complex64));
        case.compare("real", &spectrum.real().unwrap(), TRANSFORM);
        case.compare("imag", &spectrum.imag().unwrap(), TRANSFORM);
        let length = case.params["length"].as_i64().map(|v| v as i32);
        let back = fft::istft(&spectrum, &frames, length).unwrap();
        assert_eq!(back.dtype(), Some(Dtype::Float32));
        case.compare("back", &back, TRANSFORM);
    }
}

#[test]
fn the_inverse_short_time_transform_gives_the_signal_back() {
    let reference = reference();
    let cases = reference.cases("stft");
    let case = cases.iter().find(|case| case.name == "stft_hann").unwrap();
    let (x, window) = (case.array("x"), case.array("window"));
    let frames = Stft { n_fft: Some(64), hop_length: Some(16), window: Some(window), ..Stft::default() };
    let spectrum = fft::stft(x, &frames).unwrap();
    // 400 samples padded by 32 at each end, in frames of 64 every 16
    assert_eq!(spectrum.shape(), vec![33, 26]);
    let back = fft::istft(&spectrum, &frames, Some(400)).unwrap();
    let worst = back.sub(x).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap();
    assert!(worst <= 1e-5, "{worst}");
    // the inverse works the frame size out from the number of frequencies
    let guessed = Stft { n_fft: None, ..frames };
    let again = fft::istft(&spectrum, &guessed, Some(400)).unwrap();
    assert_eq!(again.to_vec_f32().unwrap(), back.to_vec_f32().unwrap());
    // without a length the padding of both ends is cut off: 25 hops
    assert_eq!(fft::istft(&spectrum, &frames, None).unwrap().shape(), vec![400]);
    // a spectrogram of a batch keeps the leading axes
    let batch = Array::zeros(&[2, 3, 200], Dtype::Float32).unwrap();
    assert_eq!(fft::stft(&batch, &frames).unwrap().shape(), vec![2, 3, 33, 13]);
}

/// The logarithm of sums of two squares of the transform's values, where they are 1 or more.
const LOG_POWER: f32 = 1e-4;

#[test]
fn the_log_power_of_a_short_time_transform_matches_python() {
    let reference = reference();
    let case = &reference.cases("log_power")[0];
    let (x, window) = (case.array("x"), case.array("window"));
    let frames = frames(case, Some(window));
    let floor = Array::scalar(case.float("floor")).unwrap();
    let chain = || -> mlx_rt::Result<Array> {
        let spectrum = fft::stft(x, &frames)?;
        let power = spectrum.real()?.square()?.add(&spectrum.imag()?.square()?)?;
        power.maximum(&floor)?.log10()
    };
    let log_power = chain().unwrap();
    // 800 samples padded by 32 at each end, in frames of 64 every 16
    assert_eq!(log_power.shape(), vec![33, 51]);
    assert_eq!(log_power.dtype(), Some(Dtype::Float32));
    case.compare("output", &log_power, LOG_POWER);
    // and on the CPU, where the reference was computed
    if mlx_rt::cpu::available() {
        let log_power = mlx_rt::on_cpu(chain).unwrap();
        case.compare("output", &log_power, 1e-6);
    }
}

#[test]
fn short_time_transforms_check_their_arguments() {
    let x = Array::zeros(&[100], Dtype::Float32).unwrap();
    let window = fft::hanning(64, true).unwrap();
    let frames = Stft { n_fft: Some(64), hop_length: Some(16), window: Some(&window), ..Stft::default() };
    assert!(fft::stft(&x, &frames).is_ok());
    // a frame of nothing, a hop of nothing, a window longer than the frame or not a vector, a
    // signal without an axis or shorter than a frame
    assert!(fft::stft(&x, &Stft { n_fft: Some(0), ..frames }).is_err());
    assert!(fft::stft(&x, &Stft { hop_length: Some(0), ..frames }).is_err());
    assert!(fft::stft(&x, &Stft { n_fft: Some(32), ..frames }).is_err());
    let square = Array::zeros(&[8, 8], Dtype::Float32).unwrap();
    assert!(fft::stft(&x, &Stft { window: Some(&square), ..frames }).is_err());
    assert!(fft::stft(&Array::scalar(1.0f32).unwrap(), &frames).is_err());
    let short = Array::zeros(&[20], Dtype::Float32).unwrap();
    assert!(fft::stft(&short, &Stft { center: false, ..frames }).is_err());
    // the default frame of 2048 samples is longer than a reflection of 100 allows or fits
    assert!(fft::stft(&short, &Stft { center: false, ..Stft::default() }).is_err());

    let spectrum = fft::stft(&x, &frames).unwrap();
    assert!(fft::istft(&spectrum, &Stft { hop_length: Some(0), ..frames }, None).is_err());
    assert!(fft::istft(&spectrum, &Stft { n_fft: Some(32), ..frames }, None).is_err());
    assert!(fft::istft(&x, &frames, None).is_err());
    // the errors leave the thread usable
    assert_eq!(fft::istft(&spectrum, &frames, Some(100)).unwrap().shape(), vec![100]);
}
