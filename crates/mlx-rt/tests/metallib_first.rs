//! Alone in this file, so that the first call into MLX of the process is an operation that takes
//! the calling thread's stream before anything else: making that stream is MLX's first use of the
//! GPU, and the shader library inside the program (`embed-metallib`) has to be with MLX by then.
//! Given too late, MLX has already looked for a file: where the build left one it is used
//! instead of the embedded bytes, and a program copied elsewhere fails at its first operation.
use mlx_rt::{metal, Array, Dtype};

#[test]
fn an_operation_as_the_first_call_finds_the_embedded_shader_library() {
    let zeros = Array::zeros(&[2, 2], Dtype::Float32).unwrap();
    assert_eq!(zeros.to_vec_f32().unwrap(), vec![0.0; 4]);

    let origin = metal::library_origin().unwrap().expect("loaded by now");
    if cfg!(feature = "embed-metallib") {
        assert_eq!(origin, "data");
    } else {
        assert!(origin.ends_with(".metallib"), "{origin}");
    }
}
