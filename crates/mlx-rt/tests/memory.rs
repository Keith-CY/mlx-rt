//! Alone in this file, so no other test allocates in the process while it measures.
use mlx_rt::{concatenate, memory, synchronize, Array};

const MIB: usize = 1 << 20;

/// What one round of work leaves behind once its arrays are dropped should be nothing.
fn one_round(base: &Array) {
    let doubled = base.add(base).unwrap();
    doubled.eval().unwrap();
    // the calls that go through mlx-c's list of arrays, and a read that copies a view
    let halves = doubled.split(2, 0).unwrap();
    let joined = concatenate(&[&halves[1], &halves[0]], 0).unwrap();
    let every_other = joined.slice_axis(0, 0, 1 << 16, 2).unwrap();
    assert_eq!(every_other.to_vec_f32().unwrap().len(), 1 << 15);
}

#[test]
fn many_arrays_come_and_go_and_memory_does_not_grow() {
    // 65536 float32 values: 256 KiB per array
    let base = Array::from_f32(&vec![1.0; 1 << 16], &[1 << 16]).unwrap();
    // warm up: kernels get compiled and the allocator's cache fills
    for _ in 0..200 {
        one_round(&base);
    }
    // the counters are read once the GPU work so far has let go of its buffers
    synchronize().unwrap();
    let before = memory::active().unwrap();
    memory::reset_peak().unwrap();

    for _ in 0..2000 {
        one_round(&base);
    }
    synchronize().unwrap();
    let after = memory::active().unwrap();
    let peak = memory::peak().unwrap();
    let cache = memory::cache().unwrap();
    println!("active before {before} B, after {after} B, peak in between {peak} B, cache {cache} B");

    // 2000 rounds that each leaked one array would add 500 MiB
    assert!(after <= before + MIB, "active memory grew from {before} to {after} bytes");
    // a round holds a few 256 KiB arrays at once
    assert!(peak <= before + 2 * MIB, "peak {peak} bytes with {before} active before the loop");

    memory::clear_cache().unwrap();
    assert_eq!(memory::cache().unwrap(), 0);
}
