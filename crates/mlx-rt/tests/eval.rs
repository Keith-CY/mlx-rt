use mlx_rt::{async_eval, eval_all, memory, synchronize, Array};

const MIB: usize = 1 << 20;

#[test]
fn eval_all_runs_every_array_in_one_call() {
    // nothing is allocated for a lazy array: 1 MiB each once evaluated
    let before = memory::active().unwrap();
    let ones = Array::full(&[1 << 18], 1.0f32).unwrap();
    let twos = ones.add(&ones).unwrap();
    let fours = twos.mul(&twos).unwrap();
    eval_all(&[&twos, &fours]).unwrap();
    let after = memory::active().unwrap();
    assert!(after >= before + 2 * MIB, "active went from {before} to {after} bytes");

    assert_eq!(twos.slice_axis(0, 0, 3, 1).unwrap().to_vec_f32().unwrap(), vec![2.0; 3]);
    assert_eq!(fours.slice_axis(0, 0, 3, 1).unwrap().to_vec_f32().unwrap(), vec![4.0; 3]);

    // evaluated arrays again, the same array twice, and no arrays at all
    eval_all(&[&twos, &fours, &twos]).unwrap();
    eval_all(&[]).unwrap();
}

#[test]
fn a_failure_during_eval_all_is_an_error() {
    let fine = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    let fine = fine.add(&fine).unwrap();
    // float64 does not compute on the GPU
    let wide = Array::from_slice(&[1.0f64, 2.0], &[2]).unwrap();
    let failed = wide.add(&wide).and_then(|sum| eval_all(&[&fine, &sum]));
    assert!(!failed.unwrap_err().message().is_empty());
    // the thread still works afterwards
    let again = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    let doubled = again.add(&again).unwrap();
    eval_all(&[&doubled]).unwrap();
    assert_eq!(doubled.to_vec_f32().unwrap(), vec![2.0, 4.0]);
}

#[test]
fn async_eval_starts_the_work_and_a_read_waits_for_it() {
    let a = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let mut power = a.clone();
    let mut sums = Vec::new();
    // each step is started before the previous one is read, as a decode loop does
    for _ in 0..4 {
        let next = power.matmul(&a).unwrap();
        let sum = next.sum(None, false).unwrap();
        async_eval(&[&next, &sum]).unwrap();
        sums.push(sum);
        power = next;
    }
    let sums: Vec<f32> = sums.iter().map(|sum| sum.item_f32().unwrap()).collect();
    assert_eq!(sums, vec![54.0, 290.0, 1558.0, 8370.0]);
    assert_eq!(power.to_vec_f32().unwrap(), vec![1069.0, 1558.0, 2337.0, 3406.0]);
    async_eval(&[]).unwrap();
}

#[test]
fn synchronize_waits_for_work_that_was_started() {
    // nothing started yet on this thread
    synchronize().unwrap();
    let a = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let product = a.matmul(&a).unwrap();
    async_eval(&[&product]).unwrap();
    synchronize().unwrap();
    assert_eq!(product.to_vec_f32().unwrap(), vec![7.0, 10.0, 15.0, 22.0]);
    // and again with nothing new
    synchronize().unwrap();
}
