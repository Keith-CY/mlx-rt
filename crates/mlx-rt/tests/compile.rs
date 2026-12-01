use std::cell::Cell;
use std::rc::Rc;

use mlx_rt::{Array, Compiled, Dtype, Error, Worker};

/// `silu(gate) * x` written out: what the compiled version has to equal.
fn swiglu(gate: &Array, x: &Array) -> mlx_rt::Result<Array> {
    gate.mul(&gate.sigmoid()?)?.mul(x)
}

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{g} is not {w}");
    }
}

/// Whether MLX runs compiled functions as they are, because the environment says so.
fn disabled() -> bool {
    std::env::var_os("MLX_DISABLE_COMPILE").is_some()
}

#[test]
fn a_compiled_function_gives_what_the_plain_one_gives() {
    let compiled = Compiled::new(|inputs| Ok(vec![swiglu(&inputs[0], &inputs[1])?])).unwrap();
    let gate = Array::from_f32(&[-3.0, -0.5, 0.0, 0.25, 1.0, 6.0], &[2, 3]).unwrap();
    let x = Array::from_f32(&[1.0, -2.0, 3.0, 0.5, -0.25, 4.0], &[2, 3]).unwrap();
    let want = swiglu(&gate, &x).unwrap().to_vec_f32().unwrap();

    let out = compiled.call(&[&gate, &x]).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].shape(), vec![2, 3]);
    assert_eq!(out[0].dtype(), Some(Dtype::Float32));
    close(&out[0].to_vec_f32().unwrap(), &want);

    // the replay of the recording, on other values
    let gate = Array::from_f32(&[0.5, 1.5, -2.5, 0.0, 8.0, -8.0], &[2, 3]).unwrap();
    let want = swiglu(&gate, &x).unwrap().to_vec_f32().unwrap();
    close(&compiled.call(&[&gate, &x]).unwrap()[0].to_vec_f32().unwrap(), &want);
}

#[test]
fn integers_come_out_exactly_and_several_outputs_keep_their_order() {
    let compiled = Compiled::new(|inputs| {
        let (a, b) = (&inputs[0], &inputs[1]);
        Ok(vec![a.add(b)?, a.mul(b)?, a.sub(b)?.square()?])
    })
    .unwrap();
    let a = Array::from_i32(&[1, 2, 3, 4], &[4]).unwrap();
    let b = Array::from_i32(&[10, 20, 30, 40], &[4]).unwrap();
    for _ in 0..2 {
        let out = compiled.call(&[&a, &b]).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].to_vec_i32().unwrap(), vec![11, 22, 33, 44]);
        assert_eq!(out[1].to_vec_i32().unwrap(), vec![10, 40, 90, 160]);
        assert_eq!(out[2].to_vec_i32().unwrap(), vec![81, 324, 729, 1296]);
    }
}

#[test]
fn the_function_runs_once_per_shape_and_again_for_a_new_one() {
    let traces = Rc::new(Cell::new(0));
    let counter = traces.clone();
    let compiled = Compiled::new(move |inputs| {
        counter.set(counter.get() + 1);
        Ok(vec![inputs[0].exp()?.add(&inputs[0])?])
    })
    .unwrap();
    let plain = |x: &Array| x.exp().unwrap().add(x).unwrap().to_vec_f32().unwrap();

    // no operation has run on this thread before this call
    let short = Array::from_f32(&[0.0, 1.0, 2.0], &[3]).unwrap();
    let first = compiled.call(&[&short]).unwrap();
    assert_eq!(traces.get(), 1);
    close(&first[0].to_vec_f32().unwrap(), &plain(&short));
    let other = Array::from_f32(&[-1.0, 0.5, 3.0], &[3]).unwrap();
    close(&compiled.call(&[&other]).unwrap()[0].to_vec_f32().unwrap(), &plain(&other));
    if !disabled() {
        assert_eq!(traces.get(), 1, "the same shape was traced twice");
    }

    // a new shape: traced again, and right
    let long = Array::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[2, 4]).unwrap();
    let out = compiled.call(&[&long]).unwrap();
    assert_eq!(out[0].shape(), vec![2, 4]);
    close(&out[0].to_vec_f32().unwrap(), &plain(&long));
    if !disabled() {
        assert_eq!(traces.get(), 2);
    }

    // a new element type as well
    let ints = Array::from_i32(&[1, 2, 3], &[3]).unwrap();
    let out = compiled.call(&[&ints]).unwrap();
    close(&out[0].to_vec_f32().unwrap(), &plain(&ints));
    if !disabled() {
        assert_eq!(traces.get(), 3);
    }

    // and the first shape is still there
    close(&compiled.call(&[&short]).unwrap()[0].to_vec_f32().unwrap(), &plain(&short));
    if !disabled() {
        assert_eq!(traces.get(), 3);
    }
}

#[test]
fn shapeless_keeps_one_recording_for_every_shape_of_a_rank() {
    let traces = Rc::new(Cell::new(0));
    let counter = traces.clone();
    let compiled = Compiled::shapeless(move |inputs| {
        counter.set(counter.get() + 1);
        Ok(vec![swiglu(&inputs[0], &inputs[1])?])
    })
    .unwrap();
    for length in [1, 5, 2, 9] {
        let values: Vec<f32> = (0..length * 2).map(|i| i as f32 * 0.5 - 2.0).collect();
        let gate = Array::from_f32(&values, &[1, length, 2]).unwrap();
        let x = gate.add(&Array::scalar(1.0f32).unwrap()).unwrap();
        let out = compiled.call(&[&gate, &x]).unwrap();
        assert_eq!(out[0].shape(), vec![1, length, 2]);
        close(&out[0].to_vec_f32().unwrap(), &swiglu(&gate, &x).unwrap().to_vec_f32().unwrap());
    }
    if !disabled() {
        assert_eq!(traces.get(), 1);
    }
}

#[test]
fn an_error_of_the_function_comes_back_as_it_is() {
    let compiled = Compiled::new(|inputs| {
        if inputs.len() != 2 {
            return Err(Error::new(format!("two arrays, not {}", inputs.len())));
        }
        Ok(vec![inputs[0].add(&inputs[1])?])
    })
    .unwrap();
    let a = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    assert_eq!(compiled.call(&[&a]).unwrap_err().message(), "two arrays, not 1");

    // an error MLX makes inside the function: shapes that do not broadcast
    let b = Array::from_f32(&[1.0, 2.0, 3.0], &[3]).unwrap();
    let error = compiled.call(&[&a, &b]).unwrap_err();
    assert!(error.message().contains("broadcast"), "{error}");

    // nothing of the failed traces is left: the function still works
    let out = compiled.call(&[&a, &a]).unwrap();
    assert_eq!(out[0].to_vec_f32().unwrap(), vec![2.0, 4.0]);
    // and a failure after a success is a failure again
    assert!(compiled.call(&[&a, &b]).is_err());
    assert_eq!(compiled.call(&[]).unwrap_err().message(), "two arrays, not 0");
}

#[test]
fn reading_a_value_inside_the_function_is_an_error() {
    let compiled = Compiled::new(|inputs| {
        let first = inputs[0].sum(None, false)?.item_f32()?;
        Ok(vec![inputs[0].add(&Array::scalar(first)?)?])
    })
    .unwrap();
    if disabled() {
        return;
    }
    let a = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    assert!(compiled.call(&[&a]).is_err());
    // the thread is as usable as before
    assert_eq!(a.add(&a).unwrap().to_vec_f32().unwrap(), vec![2.0, 4.0]);
}

#[test]
fn a_panic_in_the_function_is_an_error_and_goes_no_further() {
    let armed = Rc::new(Cell::new(true));
    let trigger = armed.clone();
    let compiled = Compiled::new(move |inputs| {
        if trigger.get() {
            panic!("the function gave up");
        }
        Ok(vec![inputs[0].neg()?])
    })
    .unwrap();
    let a = Array::from_f32(&[1.0, -2.0], &[2]).unwrap();
    let error = compiled.call(&[&a]).unwrap_err();
    assert!(error.message().contains("panicked"), "{error}");
    assert!(error.message().contains("the function gave up"), "{error}");
    // a second time, to see the first left nothing half done
    assert!(compiled.call(&[&a]).unwrap_err().message().contains("the function gave up"));

    // the same function once it stops panicking
    armed.set(false);
    assert_eq!(compiled.call(&[&a]).unwrap()[0].to_vec_f32().unwrap(), vec![-1.0, 2.0]);
    // and MLX on this thread
    assert_eq!(a.add(&a).unwrap().to_vec_f32().unwrap(), vec![2.0, -4.0]);
}

#[test]
fn a_panic_with_a_formatted_message_keeps_the_message() {
    let compiled = Compiled::new(|inputs| -> mlx_rt::Result<Vec<Array>> { panic!("{} inputs", inputs.len()) }).unwrap();
    let error = compiled.call(&[]).unwrap_err();
    assert!(error.message().contains("0 inputs"), "{error}");
}

#[test]
fn the_closure_is_dropped_with_the_last_handle() {
    let held = Rc::new(());
    let inside = held.clone();
    let compiled = Compiled::new(move |inputs| {
        let _ = &inside;
        Ok(vec![inputs[0].square()?])
    })
    .unwrap();
    assert_eq!(Rc::strong_count(&held), 2);
    let a = Array::from_f32(&[3.0], &[1]).unwrap();
    let result = compiled.call(&[&a]).unwrap();

    let second = compiled.clone();
    drop(compiled);
    assert_eq!(Rc::strong_count(&held), 2, "a clone is still there");
    assert_eq!(second.call(&[&a]).unwrap()[0].to_vec_f32().unwrap(), vec![9.0]);
    drop(second);
    assert_eq!(Rc::strong_count(&held), 1, "the closure outlived its handles");

    // what it computed does not need it
    assert_eq!(result[0].to_vec_f32().unwrap(), vec![9.0]);
}

#[test]
fn a_function_that_was_never_called_is_dropped_too() {
    let held = Rc::new(());
    let inside = held.clone();
    let compiled = Compiled::shapeless(move |_| {
        let _ = &inside;
        Ok(Vec::new())
    })
    .unwrap();
    assert_eq!(Rc::strong_count(&held), 2);
    drop(compiled);
    assert_eq!(Rc::strong_count(&held), 1);
}

#[test]
fn a_captured_array_is_a_constant_of_the_recording() {
    let weight = Array::from_f32(&[10.0, 100.0], &[2]).unwrap();
    let compiled = Compiled::new(move |inputs| Ok(vec![inputs[0].mul(&weight)?.add(&inputs[0])?])).unwrap();
    for values in [[1.0f32, 2.0], [3.0, -1.0]] {
        let x = Array::from_f32(&values, &[2]).unwrap();
        let out = compiled.call(&[&x]).unwrap();
        close(&out[0].to_vec_f32().unwrap(), &[values[0] * 11.0, values[1] * 101.0]);
    }
}

#[test]
fn a_compiled_function_can_call_another() {
    let inner = Compiled::new(|inputs| Ok(vec![inputs[0].mul(&inputs[0].sigmoid()?)?])).unwrap();
    let outer = Compiled::new(move |inputs| {
        let mut activated = inner.call(&[&inputs[0]])?;
        let activated = activated.pop().ok_or_else(|| Error::new("no output"))?;
        Ok(vec![activated.mul(&inputs[1])?])
    })
    .unwrap();
    let gate = Array::from_f32(&[-1.0, 0.5, 2.0], &[3]).unwrap();
    let x = Array::from_f32(&[2.0, 4.0, -8.0], &[3]).unwrap();
    let want = swiglu(&gate, &x).unwrap().to_vec_f32().unwrap();
    for _ in 0..2 {
        close(&outer.call(&[&gate, &x]).unwrap()[0].to_vec_f32().unwrap(), &want);
    }
}

#[test]
fn no_outputs_and_no_inputs_are_allowed() {
    let nothing = Compiled::new(|_| Ok(Vec::new())).unwrap();
    assert!(nothing.call(&[]).unwrap().is_empty());
    let constant = Compiled::new(|_| Ok(vec![Array::from_i32(&[7, 8], &[2])?])).unwrap();
    assert_eq!(constant.call(&[]).unwrap()[0].to_vec_i32().unwrap(), vec![7, 8]);
}

#[test]
fn a_worker_keeps_a_compiled_function_between_jobs() {
    struct Model {
        activation: Compiled,
        traces: Rc<Cell<usize>>,
    }
    let worker = Worker::spawn("compile").unwrap();
    let model = worker
        .own(|| {
            let traces = Rc::new(Cell::new(0));
            let counter = traces.clone();
            let activation = Compiled::shapeless(move |inputs| {
                counter.set(counter.get() + 1);
                Ok(vec![inputs[0].mul(&inputs[0].sigmoid()?)?])
            })?;
            Ok(Model { activation, traces })
        })
        .unwrap();
    for length in [2usize, 5, 3] {
        let (sum, traces) = worker
            .run_with(&model, move |model| {
                let x = Array::ones(&[length as i32], Dtype::Float32)?;
                let y = model.activation.call(&[&x])?;
                Ok((y[0].sum(None, false)?.item_f32()?, model.traces.get()))
            })
            .unwrap();
        // silu(1) = 0.731058...
        assert!((sum - 0.731_058_6 * length as f32).abs() < 1e-4, "{sum}");
        if !disabled() {
            assert_eq!(traces, 1);
        }
    }

    // a panic in the function, inside a job: an error for the submitter, and the worker goes on
    let broken = worker.own(|| Compiled::new(|_| -> mlx_rt::Result<Vec<Array>> { panic!("no") })).unwrap();
    let error = worker.run_with(&broken, |broken| broken.call(&[]).map(|_| ())).unwrap_err();
    assert!(error.message().contains("a compiled function panicked: no"), "{error}");
    let sum = worker.run(|| Array::from_f32(&[1.0, 2.0], &[2])?.sum(None, false)?.item_f32()).unwrap();
    assert_eq!(sum, 3.0);
}
