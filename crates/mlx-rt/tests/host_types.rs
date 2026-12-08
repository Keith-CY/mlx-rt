//! Half-precision, bfloat16 and complex values between the host and MLX without a conversion on
//! the way: [`F16`], [`Bf16`] and [`Complex`] as element types, checked against the `host` group
//! of tools/make_reference.py (NumPy's and MLX's own conversions) and against MLX's `astype`.
use mlx_rt::fft::{self, Norm};
use mlx_rt::{version, Array, Bf16, Complex, Dtype, F16};

mod support;

use support::Reference;

fn reference() -> Reference {
    Reference::load("host")
}

#[test]
fn the_host_reference_was_made_with_the_pinned_core() {
    assert_eq!(reference().listing["mlx_version"].as_str().unwrap(), version().unwrap());
}

#[test]
fn sixteen_bit_values_are_worth_what_python_says() {
    let reference = reference();
    let cases = reference.cases("widen");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let bits = case.array("bits").to_vec::<u16>().unwrap();
        let expected = case.array("output").to_vec_f32().unwrap();
        assert!(bits.len() > 1900, "{}", bits.len());
        for (&bits, &expected) in bits.iter().zip(&expected) {
            let got = match case.dtype {
                "float16" => F16::from_bits(bits).to_f32(),
                "bfloat16" => Bf16::from_bits(bits).to_f32(),
                other => panic!("no type {other}"),
            };
            assert_eq!(got.to_bits(), expected.to_bits(), "{} {bits:#06x}: {got} for {expected}", case.name);
        }
    }
}

#[test]
fn float32_values_round_to_sixteen_bits_as_python_rounds_them() {
    let reference = reference();
    let cases = reference.cases("narrow");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let x = case.array("x").to_vec_f32().unwrap();
        assert!(x.len() > 1500);
        // the reference's values read as the host type, without a conversion
        let expected: Vec<u16> = match case.dtype {
            "float16" => case.array("output").to_vec::<F16>().unwrap().iter().map(|v| v.to_bits()).collect(),
            "bfloat16" => case.array("output").to_vec::<Bf16>().unwrap().iter().map(|v| v.to_bits()).collect(),
            other => panic!("no type {other}"),
        };
        for (&x, &expected) in x.iter().zip(&expected) {
            let got = match case.dtype {
                "float16" => F16::from_f32(x).to_bits(),
                _ => Bf16::from_f32(x).to_bits(),
            };
            assert_eq!(got, expected, "{} {x:e} ({:#010x})", case.name, x.to_bits());
        }
    }
}

#[test]
fn every_half_precision_pattern_is_worth_what_mlx_converts_it_to() {
    let bits: Vec<u16> = (0..=u16::MAX).collect();
    let patterns = Array::from_slice(&bits, &[65536]).unwrap();
    let halves = patterns.view(Dtype::Float16).unwrap().astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    let brains = patterns.view(Dtype::Bfloat16).unwrap().astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    for (&bits, (&half, &brain)) in bits.iter().zip(halves.iter().zip(&brains)) {
        let (ours, theirs) = (F16::from_bits(bits).to_f32(), Bf16::from_bits(bits).to_f32());
        assert!(ours.to_bits() == half.to_bits() || (ours.is_nan() && half.is_nan()), "float16 {bits:#06x}");
        assert!(theirs.to_bits() == brain.to_bits() || (theirs.is_nan() && brain.is_nan()), "bfloat16 {bits:#06x}");
        // and back: every pattern that is a number is its own rounding
        if !ours.is_nan() {
            assert_eq!(F16::from_f32(ours).to_bits(), bits);
        }
        if !theirs.is_nan() {
            assert_eq!(Bf16::from_f32(theirs).to_bits(), bits);
        }
    }
    assert!(F16::from_f32(f32::NAN).to_f32().is_nan());
    assert!(Bf16::from_f32(f32::NAN).to_f32().is_nan());
}

#[test]
fn sixteen_bit_slices_go_in_and_come_back() {
    let values = [0.0f32, 1.0, -2.5, 0.333_251_95, 65504.0, f32::INFINITY, 6.103_515_6e-5, 5.960_464_5e-8];
    let halves: Vec<F16> = values.iter().map(|&v| F16::from_f32(v)).collect();
    let x = Array::from_slice(&halves, &[2, 4]).unwrap();
    assert_eq!(x.dtype(), Some(Dtype::Float16));
    let back = x.to_vec::<F16>().unwrap();
    assert_eq!(
        back.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        halves.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // MLX sees the values the host wrote
    assert_eq!(x.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(), values);
    // a view is copied before it is read
    let turned = x.transpose().unwrap().to_vec::<F16>().unwrap();
    assert_eq!(turned[1].to_f32(), 65504.0);
    assert_eq!(turned[2].to_f32(), 1.0);

    let brains: Vec<Bf16> =
        [0.0f32, 1.0, -2.5, 0.332_031_25, 1e30, f32::NEG_INFINITY].iter().map(|&v| Bf16::from_f32(v)).collect();
    let y = Array::from_slice(&brains, &[6]).unwrap();
    assert_eq!(y.dtype(), Some(Dtype::Bfloat16));
    let doubled = y.add(&y).unwrap().to_vec::<Bf16>().unwrap();
    assert_eq!(doubled[2].to_f32(), -5.0);
    assert_eq!(doubled[3].to_f32(), 0.664_062_5);
    assert_eq!(doubled[5].to_f32(), f32::NEG_INFINITY);
    // what a computation in half precision gives is read without a conversion
    let weights = Array::from_f32(&[0.1, 0.2, 0.3], &[3]).unwrap().astype(Dtype::Float16).unwrap();
    let read = weights.mul(&weights).unwrap().to_vec::<F16>().unwrap();
    let expected = weights.mul(&weights).unwrap().astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    assert_eq!(read.iter().map(|v| v.to_f32()).collect::<Vec<_>>(), expected);

    // the types do not stand in for one another
    assert!(x.to_vec::<Bf16>().is_err());
    assert!(x.to_vec::<u16>().is_err());
    assert!(y.to_vec::<F16>().is_err());
    assert!(Array::from_slice(&halves, &[3, 3]).is_err());
    // filling and single values
    let full = Array::full(&[2, 2], F16::from_f32(0.5)).unwrap();
    assert_eq!(full.dtype(), Some(Dtype::Float16));
    assert_eq!(full.sum(None, false).unwrap().item::<F16>().unwrap().to_f32(), 2.0);
    assert_eq!(Array::scalar(Bf16::from_f32(3.0)).unwrap().dtype(), Some(Dtype::Bfloat16));
}

#[test]
fn sixteen_bit_values_compare_and_print_as_numbers() {
    assert_eq!(F16::from_f32(0.0), F16::from_f32(-0.0));
    assert_ne!(F16::from_f32(0.0).to_bits(), F16::from_f32(-0.0).to_bits());
    assert_ne!(F16::from_f32(f32::NAN), F16::from_f32(f32::NAN));
    assert!(F16::from_f32(1.0) < F16::from_f32(1.5));
    assert!(Bf16::from_f32(-1.0) < Bf16::from_f32(1.0));
    assert_eq!(format!("{:?} {}", F16::from_f32(1.5), Bf16::from_f32(-0.25)), "1.5 -0.25");
    assert_eq!(f32::from(F16::from_bits(0x3c00)), 1.0);
    assert_eq!(f64::from(Bf16::from_bits(0x3f80)), 1.0);
    assert_eq!(F16::default().to_bits(), 0);
    // rounding: halfway goes to the even neighbour, and past the largest value to infinity
    assert_eq!(F16::from_f32(1.0 + 1.0 / 2048.0).to_bits(), 0x3c00);
    assert_eq!(F16::from_f32(1.0 + 3.0 / 2048.0).to_bits(), 0x3c02);
    assert_eq!(F16::from_f32(65519.0).to_bits(), 0x7bff);
    assert_eq!(F16::from_f32(65520.0).to_bits(), 0x7c00);
    assert_eq!(Bf16::from_f32(1.0 + 1.0 / 256.0).to_bits(), 0x3f80);
    assert_eq!(Bf16::from_f32(1.0 + 3.0 / 256.0).to_bits(), 0x3f82);
}

#[test]
fn single_values_are_read_as_the_host_type() {
    let reference = reference();
    let cases = reference.cases("items");
    let case = &cases[0];
    let value = case.float("value");
    assert_eq!(case.array("half").item::<F16>().unwrap().to_f32(), value);
    assert_eq!(case.array("brain").item::<Bf16>().unwrap().to_f32(), Bf16::from_f32(value).to_f32());
    assert_eq!(case.array("complex").item::<Complex>().unwrap(), Complex::new(case.float("re"), case.float("im")));
    // an array of another type is converted, as for the other element types
    let x = Array::scalar(0.5f32).unwrap();
    assert_eq!(x.item::<F16>().unwrap().to_bits(), 0x3800);
    assert_eq!(x.item::<Bf16>().unwrap().to_bits(), 0x3f00);
    assert_eq!(x.item::<Complex>().unwrap(), Complex::new(0.5, 0.0));
    assert_eq!(case.array("half").item::<f32>().unwrap(), value);
    // more than one element is an error
    assert!(Array::from_slice(&[F16::from_f32(1.0); 2], &[2]).unwrap().item::<F16>().is_err());
}

#[test]
fn complex_slices_go_in_and_come_back() {
    let reference = reference();
    let cases = reference.cases("complex");
    let case = &cases[0];
    let (re, im) = (case.array("re").to_vec_f32().unwrap(), case.array("im").to_vec_f32().unwrap());
    let host: Vec<Complex> = re.iter().zip(&im).map(|(&re, &im)| Complex::new(re, im)).collect();
    // what Python stored reads as the host type
    assert_eq!(case.array("output").to_vec::<Complex>().unwrap(), host);
    // and what the host writes is the array Python made
    let x = Array::from_slice(&host, &[3, 4]).unwrap();
    assert_eq!(x.dtype(), Some(Dtype::Complex64));
    assert_eq!(x.real().unwrap().to_vec_f32().unwrap(), re);
    assert_eq!(x.imag().unwrap().to_vec_f32().unwrap(), im);
    assert_eq!(x.transpose().unwrap().to_vec::<Complex>().unwrap()[1], host[4]);
    // a transform's result, read whole
    let spectrum = fft::fft(case.array("re"), None, -1, Norm::Backward).unwrap().to_vec::<Complex>().unwrap();
    let expected = case.array("spectrum").to_vec::<Complex>().unwrap();
    assert_eq!(spectrum.len(), expected.len());
    for (got, expected) in spectrum.iter().zip(&expected) {
        assert!((got.re - expected.re).abs() <= 1e-5 && (got.im - expected.im).abs() <= 1e-5, "{got:?} {expected:?}");
    }
    // a transform of host values
    let signal = [Complex::new(0.0, 1.0), Complex::new(0.0, -1.0)];
    let turned = fft::fft(&Array::from_slice(&signal, &[2]).unwrap(), None, -1, Norm::Backward).unwrap();
    assert_eq!(turned.to_vec::<Complex>().unwrap(), vec![Complex::new(0.0, 0.0), Complex::new(0.0, 2.0)]);
    assert_eq!(Array::scalar(Complex::new(1.0, -1.0)).unwrap().item::<Complex>().unwrap(), Complex::new(1.0, -1.0));
    assert!(x.to_vec::<f32>().is_err());
    assert!(case.array("re").to_vec::<Complex>().is_err());
}

/// The same bits under the types of the `half` and `num-complex` crates.
#[cfg(all(feature = "half", feature = "num-complex"))]
#[test]
fn the_types_of_other_crates_are_elements_too() {
    let halves = [half::f16::from_f32(1.5), half::f16::from_f32(-0.25)];
    let x = Array::from_slice(&halves, &[2]).unwrap();
    assert_eq!(x.dtype(), Some(Dtype::Float16));
    assert_eq!(x.to_vec::<half::f16>().unwrap(), halves);
    assert_eq!(x.to_vec::<F16>().unwrap(), vec![F16::from_f32(1.5), F16::from_f32(-0.25)]);
    assert_eq!(x.sum(None, false).unwrap().item::<half::f16>().unwrap().to_f32(), 1.25);
    let brains = [half::bf16::from_f32(3.0), half::bf16::from_f32(1e-3)];
    let y = Array::from_slice(&brains, &[2]).unwrap();
    assert_eq!(y.dtype(), Some(Dtype::Bfloat16));
    assert_eq!(y.to_vec::<half::bf16>().unwrap(), brains);
    assert_eq!(y.to_vec::<Bf16>().unwrap()[1].to_bits(), brains[1].to_bits());
    // the two libraries round alike
    for value in [0.1f32, 1.0 / 3.0, 65519.0, 65520.0, 1e-7, 3e-8, -2.5e-5] {
        assert_eq!(half::f16::from_f32(value).to_bits(), F16::from_f32(value).to_bits(), "{value}");
        assert_eq!(half::bf16::from_f32(value).to_bits(), Bf16::from_f32(value).to_bits(), "{value}");
    }
    let host = [num_complex::Complex::new(1.0f32, 2.0), num_complex::Complex::new(-3.0, 0.5)];
    let z = Array::from_slice(&host, &[2]).unwrap();
    assert_eq!(z.dtype(), Some(Dtype::Complex64));
    assert_eq!(z.to_vec::<num_complex::Complex<f32>>().unwrap(), host);
    assert_eq!(z.to_vec::<Complex>().unwrap()[1], Complex::new(-3.0, 0.5));
    assert_eq!(z.sum(None, false).unwrap().item::<num_complex::Complex<f32>>().unwrap(), host[0] + host[1]);
    assert!(x.to_vec::<half::bf16>().is_err());
}
