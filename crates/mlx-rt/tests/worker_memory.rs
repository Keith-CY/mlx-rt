//! Alone in this file, so no other test allocates in the process while it measures.
use mlx_rt::{eval_all, memory, synchronize, Array, Owned, Worker};

const MIB: usize = 1 << 20;
/// 262144 float32 values: 1 MiB per array
const VALUES: i32 = 1 << 18;

/// A stand-in for a loaded model: 4 MiB of evaluated arrays.
struct Loaded {
    weights: Vec<Array>,
}

fn load() -> mlx_rt::Result<Loaded> {
    // copied in from slices, as weights are; `Array::full` would be one value broadcast
    let weights = (1..=4)
        .map(|n| Array::from_f32(&vec![n as f32; VALUES as usize], &[VALUES]))
        .collect::<mlx_rt::Result<Vec<_>>>()?;
    let all: Vec<&Array> = weights.iter().collect();
    eval_all(&all)?;
    Ok(Loaded { weights })
}

fn load_and_use(worker: &Worker) -> Owned<Loaded> {
    let loaded = worker.own(load).unwrap();
    let sum = worker.run_with(&loaded, |l| l.weights[3].sum(None, false)?.item_f32()).unwrap();
    assert_eq!(sum, 4.0 * VALUES as f32);
    loaded
}

/// Active memory once everything queued so far, drops included, has happened and the GPU work of
/// those jobs has let go of what it used. Without `synchronize` the buffers of the last job (the
/// 1 MiB array it summed, the sum and a temporary) are now and then still counted: MLX releases
/// them from a thread of Metal's a moment after the job's result is there.
fn active_after_the_queue(worker: &Worker) -> usize {
    worker
        .run(|| {
            synchronize()?;
            memory::active()
        })
        .unwrap()
}

#[test]
fn loading_and_unloading_on_the_worker_does_not_grow_memory() {
    let worker = Worker::spawn("loads").unwrap();
    // warm up: kernels get compiled and the allocator's cache fills
    for _ in 0..20 {
        drop(load_and_use(&worker));
    }
    let before = active_after_the_queue(&worker);
    memory::reset_peak().unwrap();

    // the measurement sees a load while its handle is alive
    let held = load_and_use(&worker);
    let loaded = active_after_the_queue(&worker);
    assert!(loaded >= before + 4 * MIB, "active went from {before} to {loaded} bytes with 4 MiB loaded");
    drop(held);

    for _ in 0..200 {
        drop(load_and_use(&worker));
    }
    let after = active_after_the_queue(&worker);
    let peak = memory::peak().unwrap();
    println!("active before {before} B, with one load {loaded} B, after 200 loads {after} B, peak {peak} B");

    // 200 loads that each stayed would add 800 MiB
    assert!(after <= before + MIB, "active memory grew from {before} to {after} bytes");
    // one load at a time: 4 MiB and the scalar of the sum
    assert!(peak <= before + 6 * MIB, "peak {peak} bytes with {before} active before the loop");

    // a worker that stops takes what it holds with it, whether or not the handle is still around;
    // MLX synchronizes a thread's GPU work when the thread ends, so nothing of it is counted after
    for round in 0..20 {
        let short_lived = Worker::spawn("comes and goes").unwrap();
        let loaded = load_and_use(&short_lived);
        if round % 2 == 0 {
            drop(short_lived);
            drop(loaded);
        } else {
            drop(loaded);
            drop(short_lived);
        }
    }
    let after_workers = active_after_the_queue(&worker);
    println!("active after 20 workers came and went {after_workers} B");
    assert!(after_workers <= before + MIB, "active memory grew from {before} to {after_workers} bytes");
}
