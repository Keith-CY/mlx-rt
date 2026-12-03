//! Where MLX's shader library comes from. With `embed-metallib` (a default feature), from the
//! bytes inside the test binary; CI also runs this test from a copy of the binary in an empty
//! directory, with the build's mlx.metallib moved away, so that no file could have served.
use mlx_rt::{metal, Array};

#[test]
fn the_shader_library_is_loaded_once_the_gpu_is_used() {
    let x = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    // a kernel of the library (matmul) and one compiled at first use (softmax)
    let y = x.matmul(&x).unwrap().softmax(-1).unwrap();
    let values = y.to_vec_f32().unwrap();
    assert_eq!(values.len(), 4);
    assert!((values[0] + values[1] - 1.0).abs() < 1e-5);

    let origin = metal::library_origin().unwrap().expect("loaded by now");
    if cfg!(feature = "embed-metallib") {
        assert_eq!(origin, "data");
        assert!(metal::embedded_size() > 0);
    } else {
        assert!(origin.ends_with(".metallib"), "{origin}");
        assert_eq!(metal::embedded_size(), 0);
    }
    println!("shader library: {origin}, {} bytes embedded", metal::embedded_size());
}
