//! What a worker does with MLX's memory around and between steps. Alone in this file, and one
//! test at a time: the allocator's counters are the process's, and these tests read them.
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use mlx_rt::{memory, synchronize, Array, Priority, Step, Worker, WorkerOptions};

/// The tests of this file, one at a time
static ALONE: Mutex<()> = Mutex::new(());

const MIB: usize = 1 << 20;

/// Computes on 4 MiB and lets go of it, then returns how much MLX keeps in its cache.
fn leave_buffers_behind() -> mlx_rt::Result<usize> {
    let values = vec![1.0f32; MIB];
    let doubled = Array::from_f32(&values, &[MIB as i32])?.mul(&Array::scalar(2.0f32)?)?;
    doubled.eval()?;
    drop(doubled);
    synchronize()?;
    memory::cache()
}

#[test]
fn an_idle_worker_gives_the_cache_back_when_told_to() {
    let _alone = ALONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

    // by default the cache stays as it is
    let worker = Worker::spawn("keeps").unwrap();
    let cached = worker.run(leave_buffers_behind).unwrap();
    assert!(cached >= 4 * MIB, "{cached} bytes cached");
    thread::sleep(Duration::from_millis(200));
    assert!(worker.run(memory::cache).unwrap() >= 4 * MIB);
    drop(worker);

    let options = WorkerOptions::new().clear_cache_when_idle(Duration::from_millis(20));
    let worker = Worker::spawn_with("gives back", options).unwrap();
    let cached = worker.run(leave_buffers_behind).unwrap();
    assert!(cached >= 4 * MIB, "{cached} bytes cached");
    thread::sleep(Duration::from_millis(300));
    assert_eq!(worker.run(memory::cache).unwrap(), 0);
}

#[test]
fn a_worker_that_measures_gives_each_task_the_peak_of_its_steps() {
    let _alone = ALONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let worker = Worker::spawn_with("measures", WorkerOptions::new().measure_task_memory(true)).unwrap();
    // three steps; the second holds two arrays of 16 MiB at once, the others two of 4 MiB
    let mut step = 0;
    let task = worker.spawn_task(Priority::Normal, move |_| {
        step += 1;
        let values = if step == 2 { 4 * MIB } else { MIB };
        let a = Array::from_f32(&vec![1.0f32; values], &[values as i32])?;
        let b = a.mul(&a)?;
        b.eval()?;
        Ok(if step == 3 { Step::Done(()) } else { Step::More })
    });
    let control = task.control();
    task.wait().unwrap();
    let measured = control.memory().unwrap();
    println!("{measured:?}");
    // 32 MiB on top of what was there when the step started; less the 8 MiB of the step before if
    // MLX let go of them during the second step, which it may: it does so from a thread of Metal's
    assert!(measured.rise >= 24 * MIB, "{measured:?}");
    assert!(measured.rise <= 36 * MIB, "{measured:?}");
    assert!(measured.peak >= measured.rise);
    assert_eq!(control.steps(), 3);

    // a worker that does not measure says nothing
    let plain = Worker::spawn("plain").unwrap();
    let task = plain.spawn_task(Priority::Normal, |_| Ok(Step::Done(())));
    let control = task.control();
    task.wait().unwrap();
    assert_eq!(control.memory(), None);
}
