//! Alone in this file: the limits are the allocator's, one setting for the whole process.
use mlx_rt::{memory, Array};

const MIB: usize = 1 << 20;

/// Makes a 1 MiB array real and drops it again.
fn use_one_mebibyte() {
    // copied in from a slice: `Array::full` would be one value broadcast, with nothing to cache
    let array = Array::from_f32(&vec![1.0; 1 << 18], &[1 << 18]).unwrap();
    array.eval().unwrap();
}

#[test]
fn the_limits_are_set_and_reported() {
    // the memory limit: setting it returns the one before
    let default = memory::limit().unwrap();
    assert!(default > 1024 * MIB, "a default limit of {default} bytes");
    assert_eq!(memory::set_limit(1024 * MIB).unwrap(), default);
    assert_eq!(memory::limit().unwrap(), 1024 * MIB);
    use_one_mebibyte();
    assert_eq!(memory::set_limit(default).unwrap(), 1024 * MIB);
    assert_eq!(memory::limit().unwrap(), default);

    // the cache limit starts as the memory limit; freed memory is kept for reuse
    memory::clear_cache().unwrap();
    use_one_mebibyte();
    assert!(memory::cache().unwrap() >= MIB);
    // with a cache limit of zero nothing is kept
    assert_eq!(memory::set_cache_limit(0).unwrap(), default);
    memory::clear_cache().unwrap();
    use_one_mebibyte();
    assert_eq!(memory::cache().unwrap(), 0);
    assert_eq!(memory::set_cache_limit(default).unwrap(), 0);
    use_one_mebibyte();
    assert!(memory::cache().unwrap() >= MIB);

    // the wired limit starts at zero
    assert_eq!(memory::set_wired_limit(16 * MIB).unwrap(), 0);
    use_one_mebibyte();
    assert_eq!(memory::set_wired_limit(0).unwrap(), 16 * MIB);
    // more than the device's working set is refused, and the limit stays
    let err = memory::set_wired_limit(usize::MAX).unwrap_err();
    assert!(err.message().contains("wired limit"), "{err}");
    assert_eq!(memory::set_wired_limit(0).unwrap(), 0);

    // the most it may be is what the system recommends for the GPU
    let recommended = memory::recommended_working_set().unwrap();
    assert!(recommended > 1024 * MIB, "a recommended working set of {recommended} bytes");
    assert_eq!(memory::set_wired_limit(recommended).unwrap(), 0);
    assert!(memory::set_wired_limit(recommended + 1).is_err());
    assert_eq!(memory::set_wired_limit(0).unwrap(), recommended);
}
