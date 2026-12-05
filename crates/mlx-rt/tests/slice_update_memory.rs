//! Alone in this file, so no other test allocates in the process while it measures.
use mlx_rt::{memory, synchronize, Array, Dtype};

const MIB: usize = 1 << 20;
/// 262144 float32 values: 1 MiB per row
const ROW: i32 = 1 << 18;
const ROWS: i32 = 64;

fn row(value: f32) -> Array {
    Array::from_f32(&vec![value; ROW as usize], &[1, ROW]).unwrap()
}

#[test]
fn writing_into_an_array_nobody_else_holds_does_not_copy_it() {
    // 64 MiB, of which the first row is written: after this the buffer is real, not one zero
    // broadcast to the shape
    let mut buffer = Array::zeros(&[ROWS, ROW], Dtype::Float32).unwrap();
    buffer = buffer.with_range(0, 0..1, &row(1.0)).unwrap();
    buffer.eval().unwrap();
    // the counters are read once the GPU work so far has let go of its buffers, the rows included
    synchronize().unwrap();
    let before = memory::active().unwrap();
    assert!(before >= ROWS as usize * MIB, "{before} bytes active with a 64 MiB array");
    memory::reset_peak().unwrap();

    // One row per step, the array replaced by the result every time. A copy in any step would put
    // a second 64 MiB next to the first while it is made.
    //
    // Each step waits for the GPU work of its evaluation to let go before the next one writes.
    // The evaluation holds the buffer of its result until Metal has reported the command buffer
    // as complete, on a thread of Metal's own, a moment after `eval` has returned; a write that
    // gets there first finds the buffer referred to twice, and MLX copies it. That copy is
    // MLX's to make, and not what this test is about.
    for step in 1..ROWS {
        buffer = buffer.with_range(0, step..step + 1, &row(step as f32 + 1.0)).unwrap();
        buffer.eval().unwrap();
        synchronize().unwrap();
    }
    let peak = memory::peak().unwrap();
    synchronize().unwrap();
    let after = memory::active().unwrap();
    println!("active before {before} B, after {after} B, peak {peak} B");
    assert!(peak <= before + 8 * MIB, "peak {peak} bytes with {before} active before: the buffer was copied");
    assert!(after <= before + MIB, "active memory grew from {before} to {after} bytes");

    // every row holds what was written to it
    let sums = buffer.sum(Some(1), false).unwrap().to_vec_f32().unwrap();
    let expected: Vec<f32> = (0..ROWS).map(|step| (step as f32 + 1.0) * ROW as f32).collect();
    assert_eq!(sums, expected);

    // With another handle to the array the write has to copy, and the other handle keeps the old
    // values: the reuse above is an optimization, not a change of meaning.
    let held = buffer.clone();
    memory::reset_peak().unwrap();
    buffer = buffer.with_range(0, 0..1, &row(-1.0)).unwrap();
    buffer.eval().unwrap();
    assert!(memory::peak().unwrap() >= before + (ROWS as usize - 1) * MIB, "a held array was written in place");
    assert_eq!(held.at(0, 0).unwrap().at(0, 0).unwrap().item_f32().unwrap(), 1.0);
    assert_eq!(buffer.at(0, 0).unwrap().at(0, 0).unwrap().item_f32().unwrap(), -1.0);
}
