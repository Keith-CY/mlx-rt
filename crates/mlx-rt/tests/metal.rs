//! What MLX says about the GPU, and GPU captures where Metal does not allow them.
use mlx_rt::{memory, metal, Array};

#[test]
fn device_info_describes_this_machine() {
    let info = metal::device_info().unwrap();
    println!("{info:?}");
    assert!(!info.name.is_empty());
    assert!(info.architecture.starts_with("applegpu") || !info.architecture.is_empty());
    // at least 4 GiB of memory, and arrays of at least 1 GiB
    assert!(info.memory_size >= 4 << 30, "{}", info.memory_size);
    assert!(info.max_buffer_length >= 1 << 30, "{}", info.max_buffer_length);
    assert!(info.max_recommended_working_set_size > 0 && info.max_recommended_working_set_size <= info.memory_size);
    assert!(info.resource_limit > 0);
    assert_eq!(info.max_recommended_working_set_size as usize, memory::recommended_working_set().unwrap());
    // the same on another thread, and again
    let elsewhere = std::thread::spawn(|| metal::device_info().unwrap()).join().unwrap();
    assert_eq!(elsewhere, info);
    assert_eq!(metal::device_info().unwrap(), info);
}

#[test]
fn a_capture_that_metal_refuses_is_an_error() {
    // stopping without a capture does nothing
    metal::stop_capture().unwrap();
    let dir = std::env::temp_dir().join(format!("mlx-rt-capture-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // Metal records only in a process started with MTL_CAPTURE_ENABLED=1, which a test run is
    // not; where it is, the capture starts and is ended here
    let trace = dir.join("step.gputrace");
    match metal::start_capture(&trace) {
        Ok(()) => {
            assert_eq!(std::env::var("MTL_CAPTURE_ENABLED").as_deref(), Ok("1"));
            let x = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
            assert_eq!(x.add(&x).unwrap().to_vec_f32().unwrap(), vec![2.0, 4.0]);
            metal::stop_capture().unwrap();
        }
        Err(error) => assert!(error.message().contains("start_capture"), "{error}"),
    }
    assert!(metal::start_capture(dir.join("with\0zero.gputrace")).is_err());
    // the GPU computes afterwards
    let x = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    assert_eq!(x.add(&x).unwrap().to_vec_f32().unwrap(), vec![2.0, 4.0]);
    let _ = std::fs::remove_dir_all(&dir);
}
