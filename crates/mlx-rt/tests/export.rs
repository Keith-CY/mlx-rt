//! Functions exported from Python MLX (`mx.export_function` and `mx.exporter`, by
//! tools/make_reference.py into tests/reference/files/) loaded and called here against what they
//! gave in Python (the `functions` and `written` groups), and the same functions exported here,
//! with one trace or several, with named inputs or without, and loaded back against the same.
//! With `MLX_RT_WRITTEN_DIR` set, the files exported here are left there for
//! tools/read_written.py, which has Python load and call them.
use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rt::{export_function, export_function_with, Array, Dtype, Error, Exporter, ImportedFunction, Worker};

mod support;

use support::{keep, Case, Reference};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference/files");

fn reference() -> Reference {
    Reference::load("functions")
}

fn file(name: &str) -> String {
    format!("{DIR}/{name}")
}

/// A directory of a test's own under the system's temporary one, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-rt-export-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn functions_exported_from_python_give_what_they_gave_there() {
    let reference = reference();
    let cases = reference.cases("function");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let function = ImportedFunction::load(file(case.params["file"].as_str().unwrap())).unwrap();
        let mut inputs = vec![case.array("x")];
        if let Some(y) = reference.arrays.get(&format!("{}.y", case.name)) {
            inputs.push(y);
        }
        let outputs = function.call(&inputs).unwrap();
        assert_eq!(outputs.len(), 1, "{}", case.name);
        case.compare("output", &outputs[0], 1e-5);
        // and again: a loaded function is called as often as wanted
        case.compare("output", &function.call(&inputs).unwrap()[0], 1e-5);
    }
}

#[test]
fn a_function_with_a_keyword_argument_and_two_results() {
    let reference = reference();
    let case = &reference.cases("function_named")[0];
    let function = ImportedFunction::load(file("keywords.mlxfn")).unwrap();
    let (x, scale) = (case.array("x"), case.array("scale"));
    let outputs = function.call_with(&[x], &[("scale", scale)]).unwrap();
    assert_eq!(outputs.len(), 2);
    case.compare("output", &outputs[0], 1e-6);
    case.compare("index", &outputs[1], 0.0);
    // another value of the keyword argument is another result: it is an input, not a constant
    let doubled = function.call_with(&[x], &[("scale", &Array::scalar(0.5f32).unwrap())]).unwrap();
    let ratio = doubled[0].div(&outputs[0]).unwrap().to_vec_f32().unwrap();
    assert!(ratio.iter().all(|r| (r - 2.0).abs() < 1e-5));
    // without it, with another name, or by position, the call is not one the file has
    assert!(function.call(&[x]).is_err());
    assert!(function.call_with(&[x], &[("factor", scale)]).is_err());
    assert!(function.call(&[x, scale]).is_err());
    assert!(function.call_with(&[x], &[("sc\0ale", scale)]).is_err());
}

#[test]
fn a_loaded_function_takes_only_the_inputs_it_was_traced_for() {
    let layer = ImportedFunction::load(file("layer.mlxfn")).unwrap();
    let fits = Array::zeros(&[2, 4], Dtype::Float32).unwrap();
    assert_eq!(layer.call(&[&fits]).unwrap()[0].shape(), vec![2, 3]);
    // another shape, another element type, another number of inputs
    assert!(layer.call(&[&Array::zeros(&[5, 4], Dtype::Float32).unwrap()]).is_err());
    assert!(layer.call(&[&Array::zeros(&[2, 4], Dtype::Int32).unwrap()]).is_err());
    assert!(layer.call(&[&fits, &fits]).is_err());
    assert!(layer.call(&[]).is_err());
    // a shapeless export takes any shape of the rank it was traced with
    let shapeless = ImportedFunction::load(file("shapeless.mlxfn")).unwrap();
    for shape in [[1, 1], [2, 2], [9, 5]] {
        assert_eq!(shapeless.call(&[&Array::ones(&shape, Dtype::Float32).unwrap()]).unwrap()[0].shape(), shape);
    }
    // the errors leave the function and the thread usable
    assert_eq!(layer.call(&[&fits]).unwrap()[0].shape(), vec![2, 3]);
}

#[test]
fn what_is_not_an_exported_function_is_an_error() {
    assert!(ImportedFunction::load(file("missing.mlxfn")).is_err());
    assert!(ImportedFunction::load(file("vector.npy")).is_err());
    let scratch = Scratch::new("bad");
    let empty = scratch.0.join("empty.mlxfn");
    std::fs::write(&empty, b"").unwrap();
    assert!(ImportedFunction::load(&empty).is_err());
    let whole = std::fs::read(file("layer.mlxfn")).unwrap();
    let cut = scratch.0.join("cut.mlxfn");
    std::fs::write(&cut, &whole[..whole.len() / 2]).unwrap();
    assert!(ImportedFunction::load(&cut).is_err());
    // and loading works afterwards
    assert!(ImportedFunction::load(file("layer.mlxfn")).is_ok());
}

#[test]
fn a_function_exported_here_is_loaded_back() {
    let scratch = Scratch::new("round-trip");
    let path = scratch.0.join("affine.mlxfn");
    let weight = Array::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap();
    let x = Array::from_f32(&[1.0, 0.0, -1.0], &[1, 3]).unwrap();
    let captured = weight.clone();
    // the weight is captured: it goes into the file as a constant
    export_function(
        &path,
        move |inputs| Ok(vec![inputs[0].matmul(&captured)?, inputs[0].sum(None, false)?]),
        &[&x],
        false,
    )
    .unwrap();
    drop(weight);
    let function = ImportedFunction::load(&path).unwrap();
    let outputs = function.call(&[&x]).unwrap();
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].to_vec_f32().unwrap(), vec![-4.0, -4.0]);
    assert_eq!(outputs[1].item_f32().unwrap(), 0.0);
    let other = Array::from_f32(&[0.0, 1.0, 0.0], &[1, 3]).unwrap();
    assert_eq!(function.call(&[&other]).unwrap()[0].to_vec_f32().unwrap(), vec![3.0, 4.0]);
    assert!(function.call(&[&Array::zeros(&[2, 3], Dtype::Float32).unwrap()]).is_err());

    // shapeless: one trace for every shape of the rank
    let path = scratch.0.join("silu.mlxfn");
    export_function(&path, |inputs| Ok(vec![inputs[0].mul(&inputs[0].sigmoid()?)?]), &[&x], true).unwrap();
    let silu = ImportedFunction::load(&path).unwrap();
    let wide = Array::from_f32(&[0.0; 10], &[2, 5]).unwrap();
    assert_eq!(silu.call(&[&wide]).unwrap()[0].to_vec_f32().unwrap(), vec![0.0; 10]);

    // on a worker: loaded there, kept there, called there
    let worker = Worker::spawn("imported").unwrap();
    let on_worker = path.clone();
    let got = worker
        .run(move || {
            let silu = ImportedFunction::load(&on_worker)?;
            silu.call(&[&Array::from_f32(&[0.0, 0.0], &[1, 2])?])?[0].to_vec_f32()
        })
        .unwrap();
    assert_eq!(got, vec![0.0, 0.0]);
}

#[test]
fn a_function_that_fails_while_it_is_exported_says_why() {
    let scratch = Scratch::new("fails");
    let path = scratch.0.join("fails.mlxfn");
    let x = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    let failed = export_function(&path, |_| Err(Error::new("no such layer")), &[&x], false).unwrap_err();
    assert_eq!(failed.message(), "no such layer");
    // reading a value inside the trace is an error, as in a compiled function
    assert!(
        export_function(&path, |inputs| inputs[0].item_f32().map(|_| vec![inputs[0].clone()]), &[&x], false).is_err()
    );
    let panicked = export_function(&path, |_| panic!("inside the trace"), &[&x], false).unwrap_err();
    assert!(panicked.message().contains("inside the trace"), "{panicked}");
    // a directory that is not there
    let nowhere = scratch.0.join("missing/f.mlxfn");
    assert!(export_function(&nowhere, |inputs| Ok(vec![inputs[0].clone()]), &[&x], false).is_err());
    // and the thread exports afterwards
    export_function(&path, |inputs| inputs[0].add(&inputs[0]).map(|sum| vec![sum]), &[&x], false).unwrap();
    assert_eq!(ImportedFunction::load(&path).unwrap().call(&[&x]).unwrap()[0].to_vec_f32().unwrap(), vec![2.0, 4.0]);
}

/// `affine` of the `written` group of tools/make_reference.py: the input plus a captured bias,
/// times `scale` when that is given, plus `shift` when that is.
fn affine(bias: Array) -> impl Fn(&[Array], &HashMap<String, Array>) -> mlx_rt::Result<Vec<Array>> {
    move |inputs, named| {
        let mut y = inputs[0].add(&bias)?;
        if let Some(scale) = named.get("scale") {
            y = y.mul(scale)?;
        }
        if let Some(shift) = named.get("shift") {
            y = y.add(shift)?;
        }
        Ok(vec![y])
    }
}

/// The named inputs of a case of the `written` group.
fn named<'a>(case: &'a Case<'_>) -> Vec<(&'a str, &'a Array)> {
    let names = case.params["named"].as_array().unwrap();
    names.iter().map(|name| name.as_str().unwrap()).map(|name| (name, case.array(name))).collect()
}

#[test]
fn a_function_python_exported_for_several_kinds_of_named_inputs() {
    let reference = Reference::load("written");
    let cases = reference.cases("named_traces");
    assert_eq!(cases.len(), 4);
    let function = ImportedFunction::load(file("named_traces.mlxfn")).unwrap();
    for case in &cases {
        let outputs = function.call_with(&[case.array("x")], &named(case)).unwrap();
        assert_eq!(outputs.len(), 1, "{}", case.name);
        case.compare("output", &outputs[0], 1e-5);
    }
    // a kind it was not exported for: the wide input with the other shift, a name it has not
    let (plain, wide) = (&cases[0], &cases[3]);
    assert!(function.call_with(&[wide.array("x")], &[("shift", cases[2].array("shift"))]).is_err());
    assert!(function.call_with(&[plain.array("x")], &[("bias", cases[2].array("shift"))]).is_err());
}

#[test]
fn an_exporter_adds_traces_with_named_inputs_to_one_file() {
    let reference = Reference::load("written");
    let cases = reference.cases("named_traces");
    let scratch = Scratch::new("named-traces");
    let path = scratch.0.join("affine.mlxfn");
    // the captured bias as a value: one still to be read from its file cannot be written
    let bias = cases[0].array("bias").clone();
    let unread = Exporter::with_named(&path, affine(bias.clone()), false).unwrap();
    assert!(unread.trace_with(&[cases[0].array("x")], &[]).is_err());
    drop(unread);
    // that failed while the trace was being written: what is left is not a function
    assert!(ImportedFunction::load(&path).is_err());
    bias.eval().unwrap();
    let exporter = Exporter::with_named(&path, affine(bias), false).unwrap();
    // before the first trace the file is a function that takes nothing
    let none = ImportedFunction::load(&path).unwrap();
    assert!(none.call(&[cases[0].array("x")]).is_err());
    assert!(none.call(&[]).is_err());
    for (traced, case) in cases.iter().enumerate() {
        exporter.trace_with(&[case.array("x")], &named(case)).unwrap();
        // the file is whole after every trace, and takes the kinds traced so far
        let so_far = ImportedFunction::load(&path).unwrap();
        for (at, case) in cases.iter().enumerate() {
            let outputs = so_far.call_with(&[case.array("x")], &named(case));
            match at <= traced {
                // what Python computed for the same function
                true => case.compare("output", &outputs.unwrap()[0], 1e-5),
                false => assert!(outputs.is_err(), "{} after {traced} traces", case.name),
            }
        }
    }
    drop(exporter);
    keep("named_traces.mlxfn", &std::fs::read(&path).unwrap());
    // a named input is an input: another value gives another result
    let function = ImportedFunction::load(&path).unwrap();
    let x = cases[1].array("x");
    let (once, twice) = (Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap());
    let single = function.call_with(&[x], &[("scale", &once)]).unwrap();
    let double = function.call_with(&[x], &[("scale", &twice)]).unwrap();
    assert_eq!(double[0].to_vec_f32().unwrap(), single[0].add(&single[0]).unwrap().to_vec_f32().unwrap());
}

#[test]
fn an_exporter_adds_positional_traces_to_one_file() {
    let reference = reference();
    let cases: Vec<Case<'_>> =
        reference.cases("function").into_iter().filter(|case| case.params["file"] == "two_traces.mlxfn").collect();
    assert_eq!(cases.len(), 2);
    let scratch = Scratch::new("traces");
    let path = scratch.0.join("scaled.mlxfn");
    // `scaled` of the `functions` group
    let scaled =
        |inputs: &[Array]| -> mlx_rt::Result<Vec<Array>> { Ok(vec![inputs[0].mul(&inputs[1])?.sum(Some(-1), false)?]) };
    let exporter = Exporter::new(&path, scaled, false).unwrap();
    exporter.trace(&[cases[0].array("x"), cases[0].array("y")]).unwrap();
    // without names, `trace_with` is `trace`
    exporter.trace_with(&[cases[1].array("x"), cases[1].array("y")], &[]).unwrap();

    // a kind it has: an error that leaves the file and the exporter as they were
    let before = std::fs::read(&path).unwrap();
    let again = exporter.trace(&[cases[0].array("x"), cases[0].array("y")]).unwrap_err();
    assert!(again.message().contains("twice"), "{again}");
    // names for a function that takes none
    let refused = exporter.trace_with(&[cases[0].array("x")], &[("y", cases[0].array("y"))]).unwrap_err();
    assert!(refused.message().contains("with_named"), "{refused}");
    assert!(exporter.trace_with(&[cases[0].array("x")], &[("y\0", cases[0].array("y"))]).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
    // a third kind
    let (ones, twos) = (Array::ones(&[7], Dtype::Float32).unwrap(), Array::full(&[7], 2.0f32).unwrap());
    exporter.trace(&[&ones, &twos]).unwrap();
    drop(exporter);

    let function = ImportedFunction::load(&path).unwrap();
    for case in &cases {
        let outputs = function.call(&[case.array("x"), case.array("y")]).unwrap();
        // what Python computed for the same function
        case.compare("output", &outputs[0], 1e-5);
    }
    assert_eq!(function.call(&[&ones, &twos]).unwrap()[0].item_f32().unwrap(), 14.0);
    assert!(function.call(&[&ones]).is_err());
    keep("two_traces.mlxfn", &std::fs::read(&path).unwrap());

    // shapeless: one trace per combination of ranks
    let path = scratch.0.join("silu.mlxfn");
    let exporter = Exporter::new(&path, |inputs| Ok(vec![inputs[0].mul(&inputs[0].sigmoid()?)?]), true).unwrap();
    exporter.trace(&[&Array::zeros(&[2, 2], Dtype::Float32).unwrap()]).unwrap();
    exporter.trace(&[&Array::zeros(&[2], Dtype::Float32).unwrap()]).unwrap();
    // another shape of a rank it has is the same kind
    assert!(exporter.trace(&[&Array::zeros(&[5], Dtype::Float32).unwrap()]).is_err());
    drop(exporter);
    let silu = ImportedFunction::load(&path).unwrap();
    for shape in [&[9][..], &[3, 5], &[1, 1]] {
        assert_eq!(silu.call(&[&Array::zeros(shape, Dtype::Float32).unwrap()]).unwrap()[0].shape(), shape);
    }
    assert!(silu.call(&[&Array::zeros(&[2, 2, 2], Dtype::Float32).unwrap()]).is_err());

    // on a worker: made there, traced there, dropped there
    let worker = Worker::spawn("exporter").unwrap();
    let on_worker = scratch.0.join("worker.mlxfn");
    let got = worker
        .run(move || {
            let exporter = Exporter::new(&on_worker, |inputs| Ok(vec![inputs[0].add(&inputs[0])?]), false)?;
            exporter.trace(&[&Array::from_f32(&[1.0, 2.0], &[2])?])?;
            exporter.trace(&[&Array::from_f32(&[1.0], &[1])?])?;
            drop(exporter);
            ImportedFunction::load(&on_worker)?.call(&[&Array::from_f32(&[3.0], &[1])?])?[0].to_vec_f32()
        })
        .unwrap();
    assert_eq!(got, vec![6.0]);
}

#[test]
fn a_function_is_exported_with_named_inputs() {
    let reference = reference();
    let case = &reference.cases("function_named")[0];
    let scratch = Scratch::new("named");
    let path = scratch.0.join("two.mlxfn");
    let (x, scale) = (case.array("x"), case.array("scale"));
    // `two` of the `functions` group, which Python exported as keywords.mlxfn
    export_function_with(
        &path,
        |inputs, named| Ok(vec![inputs[0].mul(&named["scale"])?, inputs[0].argmax(Some(-1), false)?]),
        &[x],
        &[("scale", scale)],
        false,
    )
    .unwrap();
    keep("keywords.mlxfn", &std::fs::read(&path).unwrap());
    let function = ImportedFunction::load(&path).unwrap();
    let outputs = function.call_with(&[x], &[("scale", scale)]).unwrap();
    assert_eq!(outputs.len(), 2);
    case.compare("output", &outputs[0], 1e-6);
    case.compare("index", &outputs[1], 0.0);
    // without the named input, under another name, or by position it is not a call the file has
    assert!(function.call(&[x]).is_err());
    assert!(function.call_with(&[x], &[("factor", scale)]).is_err());
    assert!(function.call(&[x, scale]).is_err());

    // named inputs alone, shapeless, given in another order than they were exported in
    let path = scratch.0.join("difference.mlxfn");
    let (a, b) = (Array::from_f32(&[5.0, 7.0], &[2]).unwrap(), Array::from_f32(&[1.0, 2.0], &[2]).unwrap());
    export_function_with(
        &path,
        |inputs, named| {
            assert!(inputs.is_empty() && named.len() == 2);
            Ok(vec![named["a"].sub(&named["b"])?])
        },
        &[],
        &[("a", &a), ("b", &b)],
        true,
    )
    .unwrap();
    let difference = ImportedFunction::load(&path).unwrap();
    assert_eq!(difference.call_with(&[], &[("b", &b), ("a", &a)]).unwrap()[0].to_vec_f32().unwrap(), vec![4.0, 5.0]);
    let (long_a, long_b) = (Array::full(&[3], 9.0f32).unwrap(), Array::full(&[3], 1.0f32).unwrap());
    let out = difference.call_with(&[], &[("a", &long_a), ("b", &long_b)]).unwrap();
    assert_eq!(out[0].to_vec_f32().unwrap(), vec![8.0; 3]);
    assert!(difference.call_with(&[], &[("a", &a)]).is_err());
    assert!(difference.call(&[&a, &b]).is_err());

    // what fails says why, and the thread exports afterwards
    let failed = export_function_with(&path, |_, _| Err(Error::new("no such layer")), &[x], &[("scale", scale)], false);
    assert_eq!(failed.unwrap_err().message(), "no such layer");
    let panicked = export_function_with(&path, |_, named| Ok(vec![named["absent"].clone()]), &[x], &[], false);
    assert!(panicked.unwrap_err().message().contains("panicked"));
    let identity =
        |inputs: &[Array], _: &HashMap<String, Array>| -> mlx_rt::Result<Vec<Array>> { Ok(vec![inputs[0].clone()]) };
    assert!(export_function_with(&path, identity, &[x], &[("sc\0ale", scale)], false).is_err());
    assert!(export_function_with(scratch.0.join("missing/f.mlxfn"), identity, &[x], &[], false).is_err());
    export_function_with(&path, identity, &[x], &[("unused", scale)], false).unwrap();
    let unused = ImportedFunction::load(&path).unwrap();
    assert_eq!(unused.call_with(&[x], &[("unused", scale)]).unwrap()[0].shape(), x.shape());
}

#[test]
fn an_exporter_whose_trace_failed_takes_no_more() {
    let scratch = Scratch::new("failed-trace");
    let path = scratch.0.join("picky.mlxfn");
    // doubles vectors, refuses matrices, panics on anything else
    let picky = |inputs: &[Array]| -> mlx_rt::Result<Vec<Array>> {
        match inputs[0].shape().len() {
            1 => Ok(vec![inputs[0].add(&inputs[0])?]),
            2 => Err(Error::new("no matrices")),
            _ => panic!("no cubes"),
        }
    };
    let vector = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    let matrix = Array::zeros(&[2, 2], Dtype::Float32).unwrap();
    let cube = Array::zeros(&[2, 2, 2], Dtype::Float32).unwrap();
    let doubles = |path: &PathBuf| {
        let function = ImportedFunction::load(path).unwrap();
        assert_eq!(function.call(&[&vector]).unwrap()[0].to_vec_f32().unwrap(), vec![2.0, 4.0]);
    };

    let exporter = Exporter::new(&path, picky, false).unwrap();
    exporter.trace(&[&vector]).unwrap();
    let before = std::fs::read(&path).unwrap();
    assert_eq!(exporter.trace(&[&matrix]).unwrap_err().message(), "no matrices");
    // the exporter is finished, also for what it could have traced; the file holds what it held
    for input in [&matrix, &cube, &Array::zeros(&[5], Dtype::Float32).unwrap()] {
        let after = exporter.trace(&[input]).unwrap_err();
        assert!(after.message().contains("earlier trace"), "{after}");
        assert!(exporter.trace_with(&[input], &[]).is_err());
    }
    drop(exporter);
    assert_eq!(std::fs::read(&path).unwrap(), before);
    doubles(&path);

    // a panic in the function is an error of the trace, and finishes the exporter as well
    let exporter = Exporter::new(&path, picky, false).unwrap();
    exporter.trace(&[&vector]).unwrap();
    let panicked = exporter.trace(&[&cube]).unwrap_err();
    assert!(panicked.message().contains("no cubes"), "{panicked}");
    assert!(exporter.trace(&[&Array::zeros(&[5], Dtype::Float32).unwrap()]).is_err());
    drop(exporter);
    doubles(&path);

    // with named inputs too, when the first trace is the one that fails
    let named = Exporter::with_named(&path, |_, _| Err(Error::new("nothing at all")), false).unwrap();
    assert_eq!(named.trace_with(&[&vector], &[("scale", &vector)]).unwrap_err().message(), "nothing at all");
    assert!(named.trace(&[&vector]).unwrap_err().message().contains("earlier trace"));
    drop(named);
    assert!(ImportedFunction::load(&path).unwrap().call(&[&vector]).is_err());

    // a file that cannot be made
    let nowhere = scratch.0.join("missing/f.mlxfn");
    assert!(Exporter::new(&nowhere, picky, false).is_err());
    assert!(Exporter::with_named(&nowhere, |inputs, _| Ok(inputs.to_vec()), false).is_err());
    // and the thread exports afterwards
    let exporter = Exporter::new(&path, picky, false).unwrap();
    exporter.trace(&[&vector]).unwrap();
    drop(exporter);
    doubles(&path);
}

#[test]
fn traces_with_names_go_before_positional_ones_of_the_same_kinds() {
    // with a scale, the input times it; without, the first input minus the second
    let either = |inputs: &[Array], named: &HashMap<String, Array>| -> mlx_rt::Result<Vec<Array>> {
        match named.get("scale") {
            Some(scale) => Ok(vec![inputs[0].mul(scale)?]),
            None => Ok(vec![inputs[0].sub(&inputs[1])?]),
        }
    };
    let scratch = Scratch::new("order");
    let (x, y) = (Array::from_f32(&[1.0, 1.0], &[2]).unwrap(), Array::from_f32(&[3.0, 3.0], &[2]).unwrap());
    let values = |outputs: mlx_rt::Result<Vec<Array>>| outputs.unwrap()[0].to_vec_f32().unwrap();

    // the named trace first: both are in the file, and each call finds its own
    let path = scratch.0.join("named-first.mlxfn");
    let exporter = Exporter::with_named(&path, either, false).unwrap();
    exporter.trace_with(&[&x], &[("scale", &y)]).unwrap();
    exporter.trace(&[&x, &y]).unwrap();
    drop(exporter);
    let function = ImportedFunction::load(&path).unwrap();
    assert_eq!(values(function.call_with(&[&x], &[("scale", &y)])), [3.0, 3.0]);
    assert_eq!(values(function.call(&[&x, &y])), [-2.0, -2.0]);

    // the positional trace first: MLX takes the named one for a repetition of it, and the
    // exporter goes on with other kinds
    let path = scratch.0.join("positional-first.mlxfn");
    let exporter = Exporter::with_named(&path, either, false).unwrap();
    exporter.trace(&[&x, &y]).unwrap();
    let refused = exporter.trace_with(&[&x], &[("scale", &y)]).unwrap_err();
    assert!(refused.message().contains("twice"), "{refused}");
    let half = Array::scalar(0.5f32).unwrap();
    exporter.trace_with(&[&x], &[("scale", &half)]).unwrap();
    drop(exporter);
    let function = ImportedFunction::load(&path).unwrap();
    assert_eq!(values(function.call(&[&x, &y])), [-2.0, -2.0]);
    assert_eq!(values(function.call_with(&[&x], &[("scale", &half)])), [0.5, 0.5]);
}
