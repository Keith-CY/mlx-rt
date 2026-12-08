//! Functions exported from Python MLX (`mx.export_function`, by tools/make_reference.py into
//! tests/reference/files/) loaded and called here against what they gave in Python (the
//! `functions` group), and functions exported here and loaded back.
use std::path::PathBuf;

use mlx_rt::{export_function, Array, Dtype, Error, ImportedFunction, Worker};

mod support;

use support::Reference;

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
