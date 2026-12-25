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
fn the_core_is_built_for_the_builds_target_or_an_earlier_macos() {
    let version = |text: &str| -> Option<(u32, u32)> {
        let mut parts = text.trim().split('.');
        let major = parts.next()?.parse().ok()?;
        let minor = parts.next().map_or(Some(0), |minor| minor.parse().ok())?;
        Some((major, minor))
    };
    let built_for = version(metal::built_for()).unwrap();
    assert!(built_for >= (14, 0), "{}", metal::built_for());
    // the target this test was compiled for, when one was named: MLX from source is built for
    // it, a prebuilt core for it or for an earlier macOS; unset, empty or earlier than 14.0, the
    // build is for 14.0
    match option_env!("MACOSX_DEPLOYMENT_TARGET").and_then(version) {
        Some(target) if target >= (14, 0) => assert!(built_for <= target, "{}", metal::built_for()),
        _ => assert_eq!(built_for, (14, 0)),
    }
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
