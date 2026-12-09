//! The array operations beyond a transformer's forward pass against the Python MLX of the pinned
//! version: the `ops` and `products` groups of tools/make_reference.py. For each operation, what
//! Python computes from the same inputs, what a small case gives by hand, and what is an error.
use std::cell::Cell;
use std::rc::Rc;

use mlx_rt::nn::{self, SinusoidalOptions};
use mlx_rt::{
    addmm, block_masked_mm, broadcast_arrays, gather_qqmm, inner, kron, meshgrid, outer, qqmm, random, tensordot,
    tensordot_axes, vecdot, version, Array, Compiled, Dtype, Indexing, Quantization,
};
use serde_json::Value;

mod support;

use support::{Case, Reference};

/// Element-wise float32 results, relative to their size: a few units in the last place.
const ELEMENTWISE: f32 = 1e-6;

fn reference() -> Reference {
    Reference::load("ops")
}

fn ints(value: &Value) -> Vec<i32> {
    value.as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect()
}

/// The axes of a case: `None` where Python was given none.
fn axes(case: &Case<'_>) -> Option<Vec<i32>> {
    let value = &case.params["axes"];
    (!value.is_null()).then(|| ints(value))
}

/// Requires `got` to be the array Python stored under `role`, element for element.
fn same(case: &Case<'_>, role: &str, got: &Array) {
    case.compare(role, got, 0.0);
}

/// Requires `got` to differ from the array Python stored under `role` by no more than `tolerance`
/// times the stored value's size, or times `floor` where the value is smaller than that.
fn close(case: &Case<'_>, role: &str, got: &Array, floor: f32, tolerance: f32) {
    let expected = case.array(role);
    assert_eq!(got.shape(), expected.shape(), "{}.{role}", case.name);
    assert_eq!(got.dtype(), expected.dtype(), "{}.{role}", case.name);
    let (got, expected) = (got.astype(Dtype::Float32).unwrap(), expected.astype(Dtype::Float32).unwrap());
    let size = expected.abs().unwrap().maximum(&Array::scalar(floor).unwrap()).unwrap();
    let worst = got.sub(&expected).unwrap().abs().unwrap().div(&size).unwrap().max(None, false).unwrap();
    let worst = worst.item_f32().unwrap();
    println!("parity | {}.{role} | {} | {tolerance:e} | {worst:e}", case.name, case.dtype);
    // written so that a NaN fails
    assert!(worst <= tolerance, "{}.{role} is off by {worst} of its size, more than {tolerance}", case.name);
}

/// The arrays Python stored under `role_0`, `role_1`, ...
fn numbered<'a>(case: &'a Case<'_>, role: &str, count: usize) -> Vec<&'a Array> {
    (0..count).map(|i| case.array(&format!("{role}_{i}"))).collect()
}

fn disabled() -> bool {
    std::env::var_os("MLX_DISABLE_COMPILE").is_some()
}

#[test]
fn the_ops_reference_was_made_with_the_pinned_core() {
    assert_eq!(reference().listing["mlx_version"].as_str().unwrap(), version().unwrap());
}

// Indexing

#[test]
fn masked_scatter_matches_python() {
    let reference = reference();
    let cases = reference.cases("masked_scatter");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let out = case.array("a").masked_scatter(case.array("mask"), case.array("values")).unwrap();
        same(&case, "output", &out);
    }
}

#[test]
fn masked_scatter_refuses_masks_that_do_not_fit() {
    let a = Array::zeros(&[2, 3], Dtype::Float32).unwrap();
    let values = Array::ones(&[6], Dtype::Float32).unwrap();
    // a mask has to be bool
    assert!(a.masked_scatter(&Array::ones(&[2, 3], Dtype::Int32).unwrap(), &values).is_err());
    // and its shape the beginning of the array's
    let columns = Array::from_slice(&[true, false, true], &[3]).unwrap();
    assert!(a.masked_scatter(&columns, &values).is_err());
    let deeper = Array::from_slice(&[true; 12], &[2, 3, 2]).unwrap();
    assert!(a.masked_scatter(&deeper, &values).is_err());
    // the array is as it was
    assert_eq!(a.to_vec_f32().unwrap(), vec![0.0; 6]);
}

#[test]
fn dynamic_slices_match_python() {
    let reference = reference();
    let cases = reference.cases("slice_dynamic");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let out = case
            .array("a")
            .slice_dynamic(case.array("start"), &ints(&case.params["axes"]), &ints(&case.params["slice_size"]))
            .unwrap();
        same(&case, "output", &out);
    }
    let cases = reference.cases("slice_update_dynamic");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let out = case
            .array("a")
            .slice_update_dynamic(case.array("update"), case.array("start"), &ints(&case.params["axes"]))
            .unwrap();
        same(&case, "output", &out);
    }
}

#[test]
fn a_dynamic_slice_is_the_static_one_at_the_same_position() {
    let a = Array::arange(0.0, 60.0, 1.0, Dtype::Float32).unwrap().reshape(&[3, 4, 5]).unwrap();
    for position in 0..3 {
        let at = Array::from_i32(&[position], &[1]).unwrap();
        let dynamic = a.slice_dynamic(&at, &[1], &[3, 2, 5]).unwrap();
        let fixed = a.slice_axis(1, position, position + 2, 1).unwrap();
        assert_eq!(dynamic.to_vec_f32().unwrap(), fixed.to_vec_f32().unwrap());

        let update = Array::full(&[3, 2, 5], -1.0f32).unwrap();
        let dynamic = a.slice_update_dynamic(&update, &at, &[1]).unwrap();
        let fixed = a.slice_update_axis(&update, 1, position, position + 2, 1).unwrap();
        assert_eq!(dynamic.to_vec_f32().unwrap(), fixed.to_vec_f32().unwrap());
    }
    // a scalar position for one axis, of another integer type
    let at = Array::scalar(2u32).unwrap();
    let dynamic = a.slice_dynamic(&at, &[-1], &[3, 4, 3]).unwrap();
    assert_eq!(dynamic.to_vec_f32().unwrap(), a.range(-1, 2..5).unwrap().to_vec_f32().unwrap());
}

#[test]
fn dynamic_slices_refuse_what_can_be_checked_before_the_position_is_known() {
    let a = Array::zeros(&[3, 4], Dtype::Float32).unwrap();
    let at = Array::from_i32(&[1], &[1]).unwrap();
    // one size per axis, none larger than the array
    assert!(a.slice_dynamic(&at, &[1], &[3]).is_err());
    assert!(a.slice_dynamic(&at, &[1], &[3, 5]).is_err());
    // as many positions as axes, and axes that exist
    assert!(a.slice_dynamic(&at, &[0, 1], &[1, 1]).is_err());
    assert!(a.slice_dynamic(&at, &[2], &[1, 1]).is_err());
    assert!(a.slice_dynamic(&at, &[-3], &[1, 1]).is_err());
    // positions are integers, in at most one dimension
    let fraction = Array::from_f32(&[1.0], &[1]).unwrap();
    assert!(a.slice_dynamic(&fraction, &[1], &[3, 2]).is_err());
    let matrix = Array::from_i32(&[1], &[1, 1]).unwrap();
    assert!(a.slice_dynamic(&matrix, &[1], &[3, 2]).is_err());

    let update = Array::ones(&[3, 2], Dtype::Float32).unwrap();
    assert!(a.slice_update_dynamic(&update, &at, &[0, 1]).is_err());
    assert!(a.slice_update_dynamic(&update, &at, &[2]).is_err());
    assert!(a.slice_update_dynamic(&update, &fraction, &[1]).is_err());
    // an update longer than the array along an axis
    let long = Array::ones(&[3, 9], Dtype::Float32).unwrap();
    assert!(a.slice_update_dynamic(&long, &at, &[1]).is_err());
}

#[test]
fn a_compiled_step_writes_at_a_moving_offset_without_retracing() {
    let traces = Rc::new(Cell::new(0));
    let counter = traces.clone();
    // what a decoding step does to its cache: write this step's row at the offset, then read the
    // two newest rows; the offset is an input, an array like the others
    let step = Compiled::new(move |inputs| {
        counter.set(counter.get() + 1);
        let (cache, row, offset, window) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3]);
        let cache = cache.slice_update_dynamic(row, offset, &[1])?;
        let newest = cache.slice_dynamic(window, &[1], &[1, 2, 2])?;
        Ok(vec![cache, newest])
    })
    .unwrap();

    let mut cache = Array::zeros(&[1, 8, 2], Dtype::Float32).unwrap();
    let mut expected = vec![0.0f32; 16];
    for position in 0..8i32 {
        let values = [position as f32 + 1.0, -(position as f32) - 1.0];
        let row = Array::from_f32(&values, &[1, 1, 2]).unwrap();
        let offset = Array::from_i32(&[position], &[1]).unwrap();
        let window = Array::from_i32(&[(position - 1).max(0)], &[1]).unwrap();
        let mut out = step.call(&[&cache, &row, &offset, &window]).unwrap();
        let newest = out.pop().unwrap();
        cache = out.pop().unwrap();

        expected[2 * position as usize..2 * position as usize + 2].copy_from_slice(&values);
        assert_eq!(cache.to_vec_f32().unwrap(), expected, "the cache after position {position}");
        let first = 2 * (position - 1).max(0) as usize;
        assert_eq!(newest.to_vec_f32().unwrap(), expected[first..first + 4], "the window at position {position}");
    }
    if !disabled() {
        assert_eq!(traces.get(), 1, "eight positions were traced {} times", traces.get());
    }

    // the same step with the offset as a number in the graph: right, but one trace per position
    for position in 0..3i32 {
        let traces = Rc::new(Cell::new(0));
        let counter = traces.clone();
        let fixed = Compiled::new(move |inputs| {
            counter.set(counter.get() + 1);
            Ok(vec![inputs[0].slice_update_axis(&inputs[1], 1, position, position + 1, 1)?])
        })
        .unwrap();
        let row = Array::full(&[1, 1, 2], 9.0f32).unwrap();
        let zeros = Array::zeros(&[1, 8, 2], Dtype::Float32).unwrap();
        let out = fixed.call(&[&zeros, &row]).unwrap();
        assert_eq!(out[0].to_vec_f32().unwrap()[2 * position as usize], 9.0);
        if !disabled() {
            assert_eq!(traces.get(), 1);
        }
    }
}

#[test]
fn slice_updates_that_combine_match_python() {
    let reference = reference();
    let mut seen = Vec::new();
    for case in reference.cases("slice_update_with") {
        let (a, update) = (case.array("a"), case.array("update"));
        let (start, stop, step) = (ints(&case.params["start"]), ints(&case.params["stop"]), ints(&case.params["step"]));
        let function = case.params["fn"].as_str().unwrap();
        let out = match function {
            "add" => a.slice_update_add(update, &start, &stop, &step),
            "prod" => a.slice_update_prod(update, &start, &stop, &step),
            "max" => a.slice_update_max(update, &start, &stop, &step),
            "min" => a.slice_update_min(update, &start, &stop, &step),
            other => panic!("no slice update {other}"),
        }
        .unwrap();
        close(&case, "output", &out, 1.0, ELEMENTWISE);
        seen.push(function.to_string());
    }
    assert_eq!(seen, ["add", "prod", "max", "min"]);

    // on integers, by hand
    let a = Array::from_i32(&[1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let update = Array::from_i32(&[10, 3], &[2, 1]).unwrap();
    let (start, stop, step) = ([0, 1], [2, 3], [1, 1]);
    let values = |out: mlx_rt::Result<Array>| out.unwrap().to_vec_i32().unwrap();
    assert_eq!(values(a.slice_update_add(&update, &start, &stop, &step)), [1, 12, 13, 4, 8, 9]);
    assert_eq!(values(a.slice_update_prod(&update, &start, &stop, &step)), [1, 20, 30, 4, 15, 18]);
    assert_eq!(values(a.slice_update_max(&update, &start, &stop, &step)), [1, 10, 10, 4, 5, 6]);
    assert_eq!(values(a.slice_update_min(&update, &start, &stop, &step)), [1, 2, 3, 4, 3, 3]);
    // the array itself is not changed
    assert_eq!(a.to_vec_i32().unwrap(), [1, 2, 3, 4, 5, 6]);
    // one start, stop and step per axis; an update that broadcasts to the slice
    assert!(a.slice_update_add(&update, &[0], &[2], &[1]).is_err());
    let wide = Array::from_i32(&[1, 2, 3], &[1, 3]).unwrap();
    assert!(a.slice_update_add(&wide, &start, &stop, &step).is_err());
}

#[test]
fn rearrangements_match_python() {
    let reference = reference();
    let cases = reference.cases("roll");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let (a, shifts) = (case.array("a"), ints(&case.params["shifts"]));
        match axes(&case).as_deref() {
            None => same(&case, "output", &a.roll(shifts[0], None).unwrap()),
            Some(&[axis]) => {
                same(&case, "output", &a.roll(shifts[0], Some(axis)).unwrap());
                same(&case, "output", &a.roll_axes(&shifts, &[axis]).unwrap());
            }
            Some(several) => same(&case, "output", &a.roll_axes(&shifts, several).unwrap()),
        }
    }
    let cases = reference.cases("diag");
    assert_eq!(cases.len(), 2);
    for case in cases {
        same(&case, "output", &case.array("a").diag(case.int("k")).unwrap());
    }
    let cases = reference.cases("diagonal");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let out = case.array("a").diagonal(case.int("offset"), case.int("axis1"), case.int("axis2")).unwrap();
        same(&case, "output", &out);
    }
    for case in reference.cases("unstack") {
        let parts = case.array("a").unstack(case.int("axis")).unwrap();
        assert_eq!(parts.len(), case.int("count") as usize);
        for (i, part) in parts.iter().enumerate() {
            same(&case, &format!("output_{i}"), part);
        }
    }
    for case in reference.cases("broadcast_arrays") {
        let count = case.int("count") as usize;
        let outs = broadcast_arrays(&numbered(&case, "a", count)).unwrap();
        assert_eq!(outs.len(), count);
        for (i, out) in outs.iter().enumerate() {
            same(&case, &format!("output_{i}"), out);
        }
    }
    let cases = reference.cases("atleast");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let a = case.array("a");
        same(&case, "output_1", &a.atleast_1d().unwrap());
        same(&case, "output_2", &a.atleast_2d().unwrap());
        same(&case, "output_3", &a.atleast_3d().unwrap());
    }
}

#[test]
fn rearrangements_refuse_axes_and_shapes_that_do_not_exist() {
    let a = Array::arange(0.0, 24.0, 1.0, Dtype::Float32).unwrap().reshape(&[2, 3, 4]).unwrap();
    assert!(a.roll(1, Some(3)).is_err());
    assert!(a.roll_axes(&[1, 2], &[0]).is_err());
    assert!(a.roll_axes(&[1], &[5]).is_err());
    // a diagonal is of a matrix or makes one
    assert!(a.diag(0).is_err());
    assert!(a.diagonal(0, 1, 1).is_err());
    assert!(a.diagonal(0, 0, 3).is_err());
    let vector = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    assert!(vector.diagonal(0, 0, 1).is_err());
    assert!(a.unstack(3).is_err());
    let (two, three) = (Array::zeros(&[2], Dtype::Float32).unwrap(), Array::zeros(&[3], Dtype::Float32).unwrap());
    assert!(broadcast_arrays(&[&two, &three]).is_err());
    // rolling by the length of the axis, or more, wraps around
    assert_eq!(a.roll(4, Some(2)).unwrap().to_vec_f32().unwrap(), a.to_vec_f32().unwrap());
    assert_eq!(a.roll(5, Some(2)).unwrap().to_vec_f32().unwrap(), a.roll(1, Some(2)).unwrap().to_vec_f32().unwrap());
}

// Element-wise

/// The same for float16, whose last place at 1 is 1e-3.
const ELEMENTWISE_HALF: f32 = 2e-3;

/// And for bfloat16, whose last place at 1 is 8e-3.
const ELEMENTWISE_BRAIN: f32 = 1.6e-2;

/// The tolerance for an element-wise result of the case's element type.
fn elementwise(case: &Case<'_>) -> f32 {
    match case.dtype {
        "float16" => ELEMENTWISE_HALF,
        "bfloat16" => ELEMENTWISE_BRAIN,
        "float32" => ELEMENTWISE,
        _ => 0.0,
    }
}

#[test]
fn element_wise_functions_match_python() {
    let reference = reference();
    let mut seen = std::collections::BTreeSet::new();
    for case in reference.cases("unary") {
        let x = case.array("x");
        let function = case.params["fn"].as_str().unwrap();
        let out = match function {
            "log1p" => x.log1p(),
            "log2" => x.log2(),
            "log10" => x.log10(),
            "expm1" => x.expm1(),
            "sign" => x.sign(),
            "reciprocal" => x.reciprocal(),
            "trunc" => x.trunc(),
            "tan" => x.tan(),
            "sinh" => x.sinh(),
            "cosh" => x.cosh(),
            "arcsin" => x.arcsin(),
            "arccos" => x.arccos(),
            "arctan" => x.arctan(),
            "arcsinh" => x.arcsinh(),
            "arccosh" => x.arccosh(),
            "arctanh" => x.arctanh(),
            "erfinv" => x.erfinv(),
            other => panic!("no unary {other}"),
        }
        .unwrap();
        // near zero the result is as small as its argument, and is held to its own size
        let floor = if case.name.ends_with("_small") { 1e-7 } else { 1.0 };
        // MLX's Metal log1p is x * log(1 + x) / ((1 + x) - 1), as exact as the GPU's log is next
        // to 1: 1.8e-7 of the result on an Apple M6, 4.4e-3 on the GPU of a hosted macOS runner
        let tolerance = if case.name == "unary_log1p_small" { 1e-2 } else { elementwise(&case) };
        close(&case, "output", &out, floor, tolerance);
        seen.insert(function.to_string());
    }
    assert_eq!(seen.len(), 17);
    for case in reference.cases("binary") {
        let (a, b) = (case.array("a"), case.array("b"));
        match case.params["fn"].as_str().unwrap() {
            "arctan2" => close(&case, "output", &a.arctan2(b).unwrap(), 1.0, ELEMENTWISE),
            "logical_xor" => same(&case, "output", &a.logical_xor(b).unwrap()),
            other => panic!("no binary {other}"),
        }
    }
    let cases = reference.cases("special");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let x = case.array("x");
        let out = match case.params["fn"].as_str().unwrap() {
            "isfinite" => x.isfinite(),
            "isposinf" => x.isposinf(),
            "isneginf" => x.isneginf(),
            other => panic!("no special {other}"),
        }
        .unwrap();
        same(&case, "output", &out);
    }
}

#[test]
fn the_functions_for_small_arguments_keep_their_precision() {
    // log(1 + x) in float32 loses the digits of x below 1e-7; log1p does not
    let x = Array::from_f32(&[1e-10, -3e-9, 2.5e-8], &[3]).unwrap();
    for (got, wanted) in x.log1p().unwrap().to_vec_f32().unwrap().iter().zip([1e-10f32, -3e-9, 2.5e-8]) {
        assert!((got - wanted).abs() <= wanted.abs() * 1e-6, "log1p gave {got} for {wanted}");
    }
    for (got, wanted) in x.expm1().unwrap().to_vec_f32().unwrap().iter().zip([1e-10f32, -3e-9, 2.5e-8]) {
        assert!((got - wanted).abs() <= wanted.abs() * 1e-6, "expm1 gave {got} for {wanted}");
    }
    // the inverse functions undo their functions
    let x = Array::from_f32(&[-0.9, -0.3, 0.0, 0.45, 0.8], &[5]).unwrap();
    let back = |y: Array| y.sub(&x).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap();
    assert!(back(x.erfinv().unwrap().erf().unwrap()) <= 1e-5);
    assert!(back(x.arcsin().unwrap().sin().unwrap()) <= 1e-5);
    assert!(back(x.arctanh().unwrap().tanh().unwrap()) <= 1e-5);
    assert!(back(x.sinh().unwrap().arcsinh().unwrap()) <= 1e-5);
    // outside its domain a function gives not a number, not an error
    let outside = Array::from_f32(&[2.0], &[1]).unwrap();
    assert!(outside.arcsin().unwrap().item_f32().unwrap().is_nan());
    assert!(outside.erfinv().unwrap().item_f32().unwrap().is_nan());
}

#[test]
fn comparisons_within_a_tolerance_match_python() {
    let reference = reference();
    let cases = reference.cases("isclose");
    assert_eq!(cases.len(), 3);
    let mut verdicts = Vec::new();
    for case in cases {
        let (a, b) = (case.array("a"), case.array("b"));
        let (rtol, atol, equal_nan) =
            (case.params["rtol"].as_f64().unwrap(), case.params["atol"].as_f64().unwrap(), case.flag("equal_nan"));
        same(&case, "output", &a.isclose(b, rtol, atol, equal_nan).unwrap());
        let all = a.allclose(b, rtol, atol, equal_nan).unwrap();
        same(&case, "all", &all);
        verdicts.push(all.item::<bool>().unwrap());
    }
    assert_eq!(verdicts, [false, false, true]);

    let cases = reference.cases("array_equal");
    assert_eq!(cases.len(), 4);
    let mut verdicts = Vec::new();
    for case in cases {
        let (a, b) = (case.array("a"), case.array("b"));
        let (plain, with_nan) = (a.array_equal(b, false).unwrap(), a.array_equal(b, true).unwrap());
        same(&case, "output", &plain);
        same(&case, "output_equal_nan", &with_nan);
        verdicts.push((plain.item::<bool>().unwrap(), with_nan.item::<bool>().unwrap()));
    }
    // the same, one element moved, another shape, the same with a NaN in it
    assert_eq!(verdicts, [(true, true), (false, false), (false, false), (false, true)]);
}

#[test]
fn divmod_matches_python() {
    let reference = reference();
    let cases = reference.cases("divmod");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let (a, b) = (case.array("a"), case.array("b"));
        let (quotient, remainder) = a.divmod(b).unwrap();
        close(&case, "quotient", &quotient, 1.0, elementwise(&case));
        close(&case, "remainder", &remainder, 1.0, elementwise(&case));
        // the two halves are the operations of the same names
        assert_eq!(
            quotient.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(),
            a.floor_divide(b).unwrap().astype(Dtype::Float32).unwrap().to_vec_f32().unwrap()
        );
        assert_eq!(
            remainder.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(),
            a.remainder(b).unwrap().astype(Dtype::Float32).unwrap().to_vec_f32().unwrap()
        );
    }
}

#[test]
fn element_wise_functions_of_two_arrays_refuse_shapes_that_do_not_broadcast() {
    let (two, three) = (Array::zeros(&[2], Dtype::Float32).unwrap(), Array::zeros(&[3], Dtype::Float32).unwrap());
    assert!(two.arctan2(&three).is_err());
    assert!(two.logical_xor(&three).is_err());
    assert!(two.divmod(&three).is_err());
    assert!(two.isclose(&three, 1e-5, 1e-8, false).is_err());
    assert!(two.allclose(&three, 1e-5, 1e-8, false).is_err());
    // array_equal alone answers for any two shapes
    assert!(!two.array_equal(&three, false).unwrap().item::<bool>().unwrap());
}

// Creation

fn dtype_of(name: &str) -> Dtype {
    match name {
        "bool" => Dtype::Bool,
        "uint8" => Dtype::Uint8,
        "uint32" => Dtype::Uint32,
        "int32" => Dtype::Int32,
        "int64" => Dtype::Int64,
        "float16" => Dtype::Float16,
        "bfloat16" => Dtype::Bfloat16,
        "float32" => Dtype::Float32,
        other => panic!("no element type {other}"),
    }
}

#[test]
fn matrices_made_from_a_rule_match_python() {
    let reference = reference();
    let cases = reference.cases("eye");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let out = Array::eye(case.int("n"), case.int("m"), case.int("k"), dtype_of(case.dtype)).unwrap();
        same(&case, "output", &out);
    }
    let cases = reference.cases("tri");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let out = Array::tri(case.int("n"), case.int("m"), case.int("k"), dtype_of(case.dtype)).unwrap();
        same(&case, "output", &out);
    }
    for case in reference.cases("identity") {
        same(&case, "output", &Array::identity(case.int("n"), Dtype::Float32).unwrap());
    }
    let cases = reference.cases("linspace");
    assert_eq!(cases.len(), 6);
    for case in cases {
        let (start, stop) = (case.params["start"].as_f64().unwrap(), case.params["stop"].as_f64().unwrap());
        let out = Array::linspace(start, stop, case.int("num"), case.flag("endpoint"), dtype_of(case.dtype)).unwrap();
        close(&case, "output", &out, 1.0, elementwise(&case));
    }
    // both ends are there
    let ends = Array::linspace(-2.0, 6.0, 5, true, Dtype::Float32).unwrap().to_vec_f32().unwrap();
    assert_eq!(ends, [-2.0, 0.0, 2.0, 4.0, 6.0]);
    // or the first only, as the positions of a period are counted
    let open = Array::linspace(-2.0, 6.0, 4, false, Dtype::Float32).unwrap().to_vec_f32().unwrap();
    assert_eq!(open, [-2.0, 0.0, 2.0, 4.0]);
    assert!(Array::linspace(0.0, 1.0, 0, true, Dtype::Float32).unwrap().is_empty());
}

#[test]
fn grids_and_likes_match_python() {
    let reference = reference();
    let cases = reference.cases("meshgrid");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let indexing = match case.params["indexing"].as_str().unwrap() {
            "xy" => Indexing::Xy,
            "ij" => Indexing::Ij,
            other => panic!("no indexing {other}"),
        };
        let outs = meshgrid(&numbered(&case, "a", 3), case.flag("sparse"), indexing).unwrap();
        assert_eq!(outs.len(), 3);
        for (i, out) in outs.iter().enumerate() {
            same(&case, &format!("output_{i}"), out);
        }
    }
    let cases = reference.cases("like");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let a = case.array("a");
        same(&case, "zeros", &a.zeros_like().unwrap());
        same(&case, "ones", &a.ones_like().unwrap());
        same(&case, "full", &a.full_like(case.array("fill")).unwrap());
    }
}

#[test]
fn creation_refuses_sizes_and_shapes_that_make_no_array() {
    assert!(Array::linspace(0.0, 1.0, -1, true, Dtype::Float32).is_err());
    assert!(Array::eye(-1, 2, 0, Dtype::Float32).is_err());
    assert!(Array::identity(-1, Dtype::Float32).is_err());
    // a fill value broadcasts to the shape
    let matrix = Array::zeros(&[2, 2], Dtype::Float32).unwrap();
    let vector = Array::zeros(&[3], Dtype::Float32).unwrap();
    assert!(matrix.full_like(&vector).is_err());
    // an eye whose diagonal is outside the matrix is all zeros
    assert_eq!(Array::eye(2, 2, 5, Dtype::Int32).unwrap().to_vec_i32().unwrap(), [0; 4]);
    // by hand
    assert_eq!(Array::eye(2, 3, 1, Dtype::Int32).unwrap().to_vec_i32().unwrap(), [0, 1, 0, 0, 0, 1]);
    assert_eq!(Array::tri(3, 3, 0, Dtype::Int32).unwrap().to_vec_i32().unwrap(), [1, 0, 0, 1, 1, 0, 1, 1, 1]);
    let (x, y) = (Array::from_i32(&[1, 2, 3], &[3]).unwrap(), Array::from_i32(&[7, 8], &[2]).unwrap());
    let grid = meshgrid(&[&x, &y], false, Indexing::Xy).unwrap();
    assert_eq!(grid[0].shape(), vec![2, 3]);
    assert_eq!(grid[0].to_vec_i32().unwrap(), [1, 2, 3, 1, 2, 3]);
    assert_eq!(grid[1].to_vec_i32().unwrap(), [7, 7, 7, 8, 8, 8]);
    let grid = meshgrid(&[&x, &y], false, Indexing::Ij).unwrap();
    assert_eq!(grid[0].shape(), vec![3, 2]);
    assert_eq!(grid[0].to_vec_i32().unwrap(), [1, 1, 2, 2, 3, 3]);
}

// Reductions and search

/// A reduction over the axes of a case, by the form that takes them: all axes, one, or several.
fn over_axes(
    case: &Case<'_>,
    one: impl Fn(Option<i32>, bool) -> mlx_rt::Result<Array>,
    several: impl Fn(&[i32], bool) -> mlx_rt::Result<Array>,
) -> Vec<Array> {
    let keep = case.flag("keep_dims");
    match axes(case).as_deref() {
        None => vec![one(None, keep).unwrap()],
        Some(&[axis]) => vec![one(Some(axis), keep).unwrap(), several(&[axis], keep).unwrap()],
        Some(axes) => vec![several(axes, keep).unwrap()],
    }
}

#[test]
fn scans_match_python() {
    let reference = reference();
    let mut seen = std::collections::BTreeMap::new();
    for case in reference.cases("scan") {
        let a = case.array("a");
        let (axis, reverse, inclusive) = (case.int("axis"), case.flag("reverse"), case.flag("inclusive"));
        let function = case.params["fn"].as_str().unwrap();
        let out = match function {
            "cumprod" => a.cumprod(axis, reverse, inclusive),
            "cummax" => a.cummax(axis, reverse, inclusive),
            "cummin" => a.cummin(axis, reverse, inclusive),
            "logcumsumexp" => a.logcumsumexp(axis, reverse, inclusive),
            other => panic!("no scan {other}"),
        }
        .unwrap();
        if inclusive {
            close(&case, "output", &out, 1.0, elementwise(&case));
        } else {
            // an exclusive scan starts from its identity, an infinity for a maximum, a minimum
            // and a logarithm of a sum: compared as values, since infinities have no difference
            let (got, wanted) = (out.to_vec_f32().unwrap(), case.array("output").to_vec_f32().unwrap());
            assert_eq!(got.len(), wanted.len());
            for (got, wanted) in got.iter().zip(&wanted) {
                let near = (got - wanted).abs() <= ELEMENTWISE * wanted.abs().max(1.0);
                assert!(got == wanted || near, "{}: {got} for {wanted}", case.name);
            }
        }
        *seen.entry(function.to_string()).or_insert(0) += 1;
    }
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        [
            ("cummax".to_string(), 3),
            ("cummin".to_string(), 3),
            ("cumprod".to_string(), 4),
            ("logcumsumexp".to_string(), 3)
        ]
    );
    // by hand
    let a = Array::from_i32(&[2, 5, 3, 7, 1], &[5]).unwrap();
    assert_eq!(a.cumprod(0, false, true).unwrap().to_vec_i32().unwrap(), [2, 10, 30, 210, 210]);
    assert_eq!(a.cummax(0, false, true).unwrap().to_vec_i32().unwrap(), [2, 5, 5, 7, 7]);
    assert_eq!(a.cummin(0, true, true).unwrap().to_vec_i32().unwrap(), [1, 1, 1, 1, 1]);
    assert_eq!(a.cummin(0, false, true).unwrap().to_vec_i32().unwrap(), [2, 2, 2, 2, 1]);
    assert!(a.cumprod(1, false, true).is_err());
    assert!(a.cummax(-2, false, true).is_err());
    assert!(a.logcumsumexp(1, false, true).is_err());
}

#[test]
fn medians_and_counts_match_python() {
    let reference = reference();
    let cases = reference.cases("median");
    assert_eq!(cases.len(), 7);
    for case in cases {
        let a = case.array("a");
        for out in over_axes(&case, |axis, keep| a.median(axis, keep), |axes, keep| a.median_axes(axes, keep)) {
            close(&case, "output", &out, 1.0, ELEMENTWISE);
        }
    }
    for case in reference.cases("median_nan") {
        let out = case.array("a").median(Some(1), false).unwrap().to_vec_f32().unwrap();
        let expected = case.array("output").to_vec_f32().unwrap();
        assert!(out[0].is_nan() && expected[0].is_nan());
        assert_eq!(out[1], expected[1]);
    }
    let cases = reference.cases("count_nonzero");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let a = case.array("a");
        let outs =
            over_axes(&case, |axis, keep| a.count_nonzero(axis, keep), |axes, keep| a.count_nonzero_axes(axes, keep));
        for out in outs {
            same(&case, "output", &out);
        }
    }
    // by hand: an even count takes the mean of the two in the middle, and integers give float32
    let a = Array::from_i32(&[9, 1, 4, 2], &[4]).unwrap();
    let median = a.median(None, false).unwrap();
    assert_eq!(median.dtype(), Some(Dtype::Float32));
    assert_eq!(median.item_f32().unwrap(), 3.0);
    assert_eq!(a.count_nonzero(None, false).unwrap().item_i32().unwrap(), 4);
    assert!(a.median(Some(1), false).is_err());
    assert!(a.median_axes(&[0, 0], false).is_err());
    assert!(a.count_nonzero(Some(1), false).is_err());
    let empty = Array::zeros(&[0], Dtype::Float32).unwrap();
    assert!(empty.median(None, false).is_err());
}

#[test]
fn differences_and_traces_match_python() {
    let reference = reference();
    let cases = reference.cases("diff");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let out = case.array("a").diff(case.int("n"), case.int("axis")).unwrap();
        close(&case, "output", &out, 1.0, elementwise(&case));
    }
    let cases = reference.cases("trace");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let out = case.array("a").trace(case.int("offset"), case.int("axis1"), case.int("axis2")).unwrap();
        close(&case, "output", &out, 1.0, elementwise(&case));
    }
    let a = Array::from_i32(&[1, 4, 9, 16], &[2, 2]).unwrap();
    assert_eq!(a.diff(1, 1).unwrap().to_vec_i32().unwrap(), [3, 7]);
    assert_eq!(a.trace(0, 0, 1).unwrap().item_i32().unwrap(), 17);
    assert!(a.diff(-1, 0).is_err());
    assert!(a.diff(1, 2).is_err());
    assert!(a.trace(0, 0, 0).is_err());
    assert!(a.trace(0, 0, 2).is_err());
    assert!(a.reshape(&[4]).unwrap().trace(0, 0, 1).is_err());
}

#[test]
fn searches_match_python() {
    let reference = reference();
    let cases = reference.cases("searchsorted");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let out = case.array("a").searchsorted(case.array("values"), case.flag("right")).unwrap();
        assert_eq!(out.dtype(), Some(Dtype::Uint32));
        same(&case, "output", &out);
    }
    // by hand: before the equal elements, or after them
    let sorted = Array::from_i32(&[1, 3, 3, 3, 8], &[5]).unwrap();
    let values = Array::from_i32(&[0, 3, 5, 9], &[4]).unwrap();
    assert_eq!(sorted.searchsorted(&values, false).unwrap().to_vec::<u32>().unwrap(), [0, 1, 4, 5]);
    assert_eq!(sorted.searchsorted(&values, true).unwrap().to_vec::<u32>().unwrap(), [0, 4, 4, 5]);
    // the sequence searched is one-dimensional
    let matrix = sorted.reshape(&[5, 1]).unwrap();
    assert!(matrix.searchsorted(&values, false).is_err());
}

#[test]
fn unique_matches_python() {
    let reference = reference();
    let cases = reference.cases("unique");
    assert_eq!(cases.len(), 5);
    for case in cases {
        let a = case.array("a");
        let fill = reference.arrays.get(&format!("{}.fill", case.name));
        let all = a.unique_all(case.int("size"), fill).unwrap();
        same(&case, "values", &all.values);
        same(&case, "index", &all.index);
        same(&case, "inverse", &all.inverse);
        same(&case, "counts", &all.counts);
        same(&case, "values", &a.unique(case.int("size"), fill).unwrap());
    }
    // by hand: six distinct values in a result of eight
    let a = Array::from_i32(&[5, 2, 9, 2, 7, 5, 5, 0, 9, 9, 2, 3], &[3, 4]).unwrap();
    let all = a.unique_all(8, Some(&Array::scalar(-1i32).unwrap())).unwrap();
    assert_eq!(all.values.to_vec_i32().unwrap(), [0, 2, 3, 5, 7, 9, -1, -1]);
    assert_eq!(all.counts.to_vec_i32().unwrap(), [1, 3, 1, 3, 1, 3, 0, 0]);
    assert_eq!(all.index.to_vec::<u32>().unwrap()[..6], [7, 1, 11, 0, 4, 2]);
    assert_eq!(all.inverse.shape(), vec![3, 4]);
    assert_eq!(all.inverse.to_vec::<u32>().unwrap(), [3, 1, 5, 1, 4, 3, 3, 0, 5, 5, 1, 2]);
    // taking the values at the inverse gives the array back
    let back = all.values.take(&all.inverse.reshape(&[-1]).unwrap(), 0).unwrap();
    assert_eq!(back.to_vec_i32().unwrap(), a.to_vec_i32().unwrap());
    // without a fill value the smallest value pads
    assert_eq!(a.unique(8, None).unwrap().to_vec_i32().unwrap(), [0, 2, 3, 5, 7, 9, 0, 0]);
    assert!(a.unique(-1, None).is_err());
    assert!(a.unique(8, Some(&Array::from_i32(&[1, 2], &[2]).unwrap())).is_err());
    let empty = Array::zeros(&[0], Dtype::Int32).unwrap();
    assert!(empty.unique(3, None).is_err());
}

// Products

/// Sums of a few dozen products against the CPU's, as in tests/moe.rs.
const PRODUCTS: f32 = 1e-4;

#[test]
fn products_match_python() {
    let reference = reference();
    let cases = reference.cases("tensordot");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let out = tensordot(case.array("a"), case.array("b"), case.int("axes")).unwrap();
        close(&case, "output", &out, 1.0, PRODUCTS);
    }
    for case in reference.cases("tensordot_axes") {
        let (axes_a, axes_b) = (ints(&case.params["axes_a"]), ints(&case.params["axes_b"]));
        let out = tensordot_axes(case.array("a"), case.array("b"), &axes_a, &axes_b).unwrap();
        close(&case, "output", &out, 1.0, PRODUCTS);
    }
    let cases = reference.cases("outer");
    assert_eq!(cases.len(), 2);
    for case in cases {
        close(&case, "output", &outer(case.array("a"), case.array("b")).unwrap(), 1.0, ELEMENTWISE);
    }
    let cases = reference.cases("inner");
    assert_eq!(cases.len(), 2);
    for case in cases {
        close(&case, "output", &inner(case.array("a"), case.array("b")).unwrap(), 1.0, PRODUCTS);
    }
    let cases = reference.cases("vecdot");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let out = vecdot(case.array("a"), case.array("b"), case.int("axis")).unwrap();
        close(&case, "output", &out, 1.0, PRODUCTS);
    }
    let cases = reference.cases("addmm");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let out =
            addmm(case.array("c"), case.array("a"), case.array("b"), case.float("alpha"), case.float("beta")).unwrap();
        // float16 sums of sixteen products: a few units in the last place at their size
        let tolerance = if case.dtype == "float16" { 1e-2 } else { PRODUCTS };
        close(&case, "output", &out, 1.0, tolerance);
    }
    let cases = reference.cases("kron");
    assert_eq!(cases.len(), 2);
    for case in cases {
        close(&case, "output", &kron(case.array("a"), case.array("b")).unwrap(), 1.0, ELEMENTWISE);
    }
}

#[test]
fn products_by_hand_and_what_they_refuse() {
    let a = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let b = Array::from_f32(&[0.0, 1.0, 1.0, 0.0], &[2, 2]).unwrap();
    let values = |out: mlx_rt::Result<Array>| out.unwrap().to_vec_f32().unwrap();
    // one pair of axes is the matrix product
    assert_eq!(values(tensordot(&a, &b, 1)), values(a.matmul(&b)));
    assert_eq!(values(tensordot_axes(&a, &b, &[1], &[0])), values(a.matmul(&b)));
    assert_eq!(values(tensordot(&a, &b, 2)), [5.0]);
    assert_eq!(values(inner(&a, &b)), [2.0, 1.0, 4.0, 3.0]);
    assert_eq!(values(vecdot(&a, &b, -1)), [2.0, 3.0]);
    assert_eq!(values(vecdot(&a, &b, 0)), [3.0, 2.0]);
    let (u, v) = (Array::from_f32(&[1.0, 2.0], &[2]).unwrap(), Array::from_f32(&[3.0, 4.0, 5.0], &[3]).unwrap());
    assert_eq!(outer(&u, &v).unwrap().shape(), vec![2, 3]);
    assert_eq!(values(outer(&u, &v)), [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]);
    assert_eq!(kron(&a, &b).unwrap().shape(), vec![4, 4]);
    assert_eq!(values(kron(&u, &v)), [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]);
    // alpha * (a @ b) + beta * c
    assert_eq!(values(addmm(&u, &a, &b, 2.0, 10.0)), [14.0, 22.0, 18.0, 26.0]);

    assert!(tensordot(&a, &b, 3).is_err());
    assert!(tensordot(&a, &b, -1).is_err());
    assert!(tensordot_axes(&a, &b, &[0, 1], &[0]).is_err());
    assert!(tensordot_axes(&a, &v, &[1], &[0]).is_err());
    assert!(inner(&a, &v).is_err());
    assert!(vecdot(&a, &v, -1).is_err());
    assert!(vecdot(&a, &b, 2).is_err());
    assert!(vecdot(&Array::scalar(1.0f32).unwrap(), &u, 0).is_err());
    assert!(addmm(&u, &a, &v, 1.0, 1.0).is_err());
    assert!(addmm(&v, &a, &b, 1.0, 1.0).is_err());
}

/// `block_masked_mm` and `hadamard_transform` have a group of their own, `products`.
fn block_products() -> Reference {
    let reference = Reference::load("products");
    assert_eq!(reference.listing["mlx_version"].as_str().unwrap(), version().unwrap());
    reference
}

#[test]
fn block_masked_products_match_python() {
    let reference = block_products();
    let cases = reference.cases("block_masked_mm");
    assert_eq!(cases.len(), 9);
    for case in cases {
        let mask = |role: &str| reference.arrays.get(&format!("{}.{role}", case.name));
        let masks = [mask("mask_out"), mask("mask_lhs"), mask("mask_rhs")];
        assert!(masks.iter().any(Option::is_some), "{}", case.name);
        let product =
            || block_masked_mm(case.array("a"), case.array("b"), case.int("block_size"), masks[0], masks[1], masks[2]);
        // float16 sums of up to 64 products: a few units in the last place at their size
        let tolerance = if case.dtype == "float16" { 1e-2 } else { PRODUCTS };
        close(&case, "output", &product().unwrap(), 1.0, tolerance);
        if !mlx_rt::cpu::available() {
            continue;
        }
        // on the CPU, where the reference was computed, MLX has the product for float32 alone;
        // the CPU's sums differ from one machine to another as the GPU's do
        match case.dtype {
            "float32" => close(&case, "output", &mlx_rt::on_cpu(product).unwrap(), 1.0, PRODUCTS),
            _ => assert!(mlx_rt::on_cpu(|| product()?.eval()).is_err(), "{}", case.name),
        }
    }
}

#[test]
fn block_masked_products_by_hand_and_what_they_refuse() {
    let ones = Array::ones(&[64, 64], Dtype::Float32).unwrap();
    let grid = |values: &[bool]| Array::from_slice(values, &[2, 2]).unwrap();
    // the four blocks of 32 by 32 of a result, by their first elements
    let corners = |out: Array| -> Vec<f32> {
        let values = out.to_vec_f32().unwrap();
        // every element of a block equals its first here
        for (at, value) in values.iter().enumerate() {
            let (row, column) = (at / 64, at % 64);
            assert_eq!(*value, values[(row / 32) * 32 * 64 + (column / 32) * 32], "{row}, {column}");
        }
        vec![values[0], values[32], values[32 * 64], values[32 * 64 + 32]]
    };
    let masked = |out: Option<&Array>, lhs: Option<&Array>, rhs: Option<&Array>| {
        corners(block_masked_mm(&ones, &ones, 32, out, lhs, rhs).unwrap())
    };
    let diagonal = grid(&[true, false, false, true]);
    // blocks of the result that are not computed are zero
    assert_eq!(masked(Some(&diagonal), None, None), [64.0, 0.0, 0.0, 64.0]);
    // a block of the left side that is left out counts as zeros: half of a row's 64 products
    let upper_right = grid(&[true, false, true, true]);
    assert_eq!(masked(None, Some(&upper_right), None), [32.0, 32.0, 64.0, 64.0]);
    assert_eq!(masked(None, None, Some(&upper_right)), [64.0, 32.0, 64.0, 32.0]);
    assert_eq!(masked(Some(&diagonal), Some(&upper_right), Some(&upper_right)), [32.0, 0.0, 0.0, 32.0]);
    // masks of numbers multiply their blocks
    let halves = Array::from_f32(&[0.5, 1.0, 1.0, 2.0], &[2, 2]).unwrap();
    assert_eq!(masked(Some(&halves), None, None), [32.0, 64.0, 64.0, 128.0]);
    assert_eq!(masked(None, Some(&halves), None), [48.0, 48.0, 96.0, 96.0]);
    // one element for every block of 64, a mask broadcast over two products
    let pair = Array::ones(&[2, 64, 64], Dtype::Float32).unwrap();
    let whole = Array::from_slice(&[false], &[1, 1]).unwrap();
    let out = block_masked_mm(&pair, &ones, 64, Some(&whole), None, None).unwrap();
    assert_eq!(out.shape(), vec![2, 64, 64]);
    assert_eq!(out.sum(None, false).unwrap().item_f32().unwrap(), 0.0);
    // without a mask it is the matrix product, whatever the block size
    let plain = block_masked_mm(&ones, &ones, 7, None, None, None).unwrap();
    assert_eq!(plain.to_vec_f32().unwrap(), ones.matmul(&ones).unwrap().to_vec_f32().unwrap());

    // block sizes other than 32 and 64, whole numbers, sides and masks that do not fit
    assert!(block_masked_mm(&ones, &ones, 16, Some(&diagonal), None, None).is_err());
    assert!(block_masked_mm(&ones, &ones, 0, Some(&diagonal), None, None).is_err());
    let whole_numbers = Array::ones(&[64, 64], Dtype::Int32).unwrap();
    assert!(block_masked_mm(&whole_numbers, &whole_numbers, 32, Some(&diagonal), None, None).is_err());
    let narrow = Array::ones(&[32, 64], Dtype::Float32).unwrap();
    assert!(block_masked_mm(&ones, &narrow, 32, Some(&diagonal), None, None).is_err());
    let three = Array::from_slice(&[true; 9], &[3, 3]).unwrap();
    assert!(block_masked_mm(&ones, &ones, 32, Some(&three), None, None).is_err());
    assert!(block_masked_mm(&ones, &ones, 32, None, Some(&three), None).is_err());
    assert!(block_masked_mm(&Array::scalar(1.0f32).unwrap(), &ones, 32, Some(&diagonal), None, None).is_err());
    // and the thread computes afterwards
    assert_eq!(masked(Some(&diagonal), None, None), [64.0, 0.0, 0.0, 64.0]);
}

#[test]
fn hadamard_transforms_match_python() {
    let reference = block_products();
    let cases = reference.cases("hadamard_transform");
    assert_eq!(cases.len(), 14);
    for case in cases {
        let scale = case.params["scale"].as_f64().map(|scale| scale as f32);
        let transform = || case.array("x").hadamard_transform(scale);
        // sums of up to 1024 terms; in the 16-bit types a unit in the last place at 2 to 4
        let tolerance = match case.dtype {
            "float32" => 1e-5,
            "float16" => 4e-3,
            _ => 2e-2,
        };
        close(&case, "output", &transform().unwrap(), 1.0, tolerance);
        if mlx_rt::cpu::available() {
            close(&case, "output", &mlx_rt::on_cpu(transform).unwrap(), 1.0, tolerance);
        }
    }
}

#[test]
fn hadamard_transforms_by_hand_and_what_they_refuse() {
    let x = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
    // the rows of the matrix of 4: + + + +, + - + -, + + - -, + - - +
    assert_eq!(x.hadamard_transform(Some(1.0)).unwrap().to_vec_f32().unwrap(), [10.0, -2.0, -4.0, 0.0]);
    // the default scale is 1 / sqrt(4), with which the transform is its own inverse
    let once = x.hadamard_transform(None).unwrap();
    assert_eq!(once.to_vec_f32().unwrap(), [5.0, -1.0, -2.0, 0.0]);
    assert_eq!(once.hadamard_transform(None).unwrap().to_vec_f32().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    // along the last axis, each row on its own
    let rows = Array::from_f32(&[1.0, 1.0, 1.0, -1.0], &[2, 2]).unwrap();
    assert_eq!(rows.hadamard_transform(Some(1.0)).unwrap().to_vec_f32().unwrap(), [2.0, 0.0, 0.0, 2.0]);
    // the element type: the 16-bit floats are kept, whole numbers become float32
    for dtype in [Dtype::Float16, Dtype::Bfloat16] {
        assert_eq!(x.astype(dtype).unwrap().hadamard_transform(None).unwrap().dtype(), Some(dtype));
    }
    let whole = Array::from_slice(&[1i32, 2, 3, 4], &[4]).unwrap().hadamard_transform(Some(1.0)).unwrap();
    assert_eq!((whole.dtype(), whole.to_vec_f32().unwrap()), (Some(Dtype::Float32), vec![10.0, -2.0, -4.0, 0.0]));
    // a single value is only scaled
    let single = Array::scalar(3.0f32).unwrap();
    assert_eq!(single.hadamard_transform(Some(2.0)).unwrap().item_f32().unwrap(), 6.0);
    assert_eq!(single.hadamard_transform(None).unwrap().item_f32().unwrap(), 3.0);

    // an empty array is refused at once; a length MLX has no transform for when it is evaluated
    assert!(Array::zeros(&[0, 4], Dtype::Float32).unwrap().hadamard_transform(None).is_err());
    for length in [3, 6, 36] {
        let odd = Array::ones(&[2, length], Dtype::Float32).unwrap().hadamard_transform(None).unwrap();
        assert_eq!(odd.shape(), vec![2, length]);
        assert!(odd.eval().is_err(), "{length}");
    }
    // and the thread computes afterwards
    assert_eq!(x.hadamard_transform(Some(1.0)).unwrap().to_vec_f32().unwrap(), [10.0, -2.0, -4.0, 0.0]);
}

fn float_scheme(mode: &str) -> Quantization {
    match mode {
        "nvfp4" => Quantization::Nvfp4,
        "mxfp4" => Quantization::Mxfp4,
        "mxfp8" => Quantization::Mxfp8,
        other => panic!("no quantization mode {other}"),
    }
}

/// A product of both sides quantized against the product of the two sides unpacked, computed on
/// the CPU: sums of 64 products of values rounded to 4 or 8 bits. The kernel and the unpacking
/// share the rounding, so what is left is the order of the sums.
const QUANTIZED_BOTH: f32 = 1e-4;

#[test]
fn products_of_two_quantized_sides_match_python() {
    let reference = reference();
    let cases = reference.cases("qqmm");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let scheme = float_scheme(case.params["mode"].as_str().unwrap());
        let global = case.flag("global").then(|| (case.array("scale_x"), case.array("scale_w")));
        let x = case.array("x");
        let out = qqmm(x, case.array("packed"), Some(case.array("scales")), scheme, global).unwrap();
        close(&case, "output", &out, 1.0, PRODUCTS);
        close(&case, "unpacked", &out, 1.0, QUANTIZED_BOTH);
        // a matrix that is not packed is packed on the way
        let out = qqmm(x, case.array("w"), None, scheme, global).unwrap();
        close(&case, "output_plain_w", &out, 1.0, PRODUCTS);
        close(&case, "unpacked", &out, 1.0, QUANTIZED_BOTH);
    }
    let cases = reference.cases("gather_qqmm");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let scheme = float_scheme(case.params["mode"].as_str().unwrap());
        let out = gather_qqmm(
            case.array("x"),
            case.array("packed"),
            Some(case.array("scales")),
            None,
            Some(case.array("rhs")),
            scheme,
            None,
            case.flag("sorted"),
        )
        .unwrap();
        close(&case, "output", &out, 1.0, PRODUCTS);
        close(&case, "unpacked", &out, 1.0, QUANTIZED_BOTH);
    }
}

#[test]
fn products_of_two_quantized_sides_refuse_what_they_cannot_multiply() {
    let reference = reference();
    let case = &reference.cases("qqmm")[0];
    let (x, w, packed, scales) = (case.array("x"), case.array("w"), case.array("packed"), case.array("scales"));
    // the affine scheme has biases, which have no place here
    let affine = Quantization::Affine { group_size: 64, bits: 4 };
    assert!(qqmm(x, w, None, affine, None).is_err());
    assert!(gather_qqmm(x, w, None, None, None, affine, None, false).is_err());
    // a packed matrix comes with its scales
    assert!(qqmm(x, packed, None, Quantization::Nvfp4, None).is_err());
    // the last axes agree
    let narrow = x.range(-1, ..32).unwrap();
    assert!(qqmm(&narrow, w, None, Quantization::Nvfp4, None).is_err());
    assert!(qqmm(&narrow, packed, Some(scales), Quantization::Nvfp4, None).is_err());
    // floating-point activations
    let whole = x.astype(Dtype::Int32).unwrap();
    assert!(qqmm(&whole, w, None, Quantization::Nvfp4, None).is_err());
    // per-tensor scales are nvfp4's, float32 scalars
    let one = Array::scalar(1.0f32).unwrap();
    assert!(qqmm(x, w, None, Quantization::Mxfp8, Some((&one, &one))).is_err());
    let pair = Array::from_f32(&[1.0, 1.0], &[2]).unwrap();
    assert!(qqmm(x, w, None, Quantization::Nvfp4, Some((&pair, &one))).is_err());
}

// The CPU stream

/// Whether `x`, of float64, is `expected`. MLX computes float64 on the CPU only, so an operation
/// on such an array evaluates only if it was built on the CPU stream.
#[cfg(feature = "cpu")]
fn doubles(x: &Array, expected: &[f64]) -> bool {
    matches!(x.to_vec::<f64>().as_deref(), Ok(values) if values == expected)
}

#[cfg(feature = "cpu")]
#[test]
fn the_operations_follow_on_cpu() {
    use mlx_rt::on_cpu;

    let x = Array::from_slice(&[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let row = Array::from_slice(&[10.0f64, 20.0, 30.0], &[3]).unwrap();
    let two = Array::from_slice(&[2.0f64], &[1]).unwrap();
    // outside, on the GPU, float64 is refused
    assert!(x.split(3, 1).is_err());
    assert!(x.cumprod(1, false, true).is_err());

    // the operations with several results
    let parts = on_cpu(|| x.split(3, 1)).unwrap();
    assert_eq!(parts.len(), 3);
    assert!(doubles(&parts[0], &[1.0, 4.0]) && doubles(&parts[2], &[3.0, 6.0]));
    let parts = on_cpu(|| x.split_at(&[1], 1)).unwrap();
    assert!(doubles(&parts[0], &[1.0, 4.0]) && doubles(&parts[1], &[2.0, 3.0, 5.0, 6.0]));
    let rows = on_cpu(|| x.unstack(0)).unwrap();
    assert!(doubles(&rows[0], &[1.0, 2.0, 3.0]) && doubles(&rows[1], &[4.0, 5.0, 6.0]));
    let both = on_cpu(|| broadcast_arrays(&[&x, &row])).unwrap();
    assert!(doubles(&both[1], &[10.0, 20.0, 30.0, 10.0, 20.0, 30.0]));
    let grids = on_cpu(|| meshgrid(&[&row, &two], false, Indexing::Xy)).unwrap();
    assert!(doubles(&grids[0], &[10.0, 20.0, 30.0]) && doubles(&grids[1], &[2.0, 2.0, 2.0]));
    let (quotient, remainder) = on_cpu(|| row.divmod(&Array::from_slice(&[4.0f64, 7.0, 8.0], &[3])?)).unwrap();
    assert!(doubles(&quotient, &[2.0, 2.0, 3.0]) && doubles(&remainder, &[2.0, 6.0, 6.0]));
    let repeated = Array::from_slice(&[3.0f64, 1.0, 3.0, 2.0, 1.0], &[5]).unwrap();
    let unique = on_cpu(|| repeated.unique_all(3, None)).unwrap();
    assert!(doubles(&unique.values, &[1.0, 2.0, 3.0]));
    assert_eq!(unique.counts.to_vec_i32().unwrap(), [2, 1, 2]);
    // new keys are the same numbers wherever they are made
    let key = random::key(7).unwrap();
    let (first, second) = on_cpu(|| random::split(&key)).unwrap();
    let (gpu_first, gpu_second) = random::split(&key).unwrap();
    assert_eq!(first.to_vec::<u32>().unwrap(), gpu_first.to_vec::<u32>().unwrap());
    assert_eq!(second.to_vec::<u32>().unwrap(), gpu_second.to_vec::<u32>().unwrap());

    // and a few of those with one result
    assert!(doubles(&on_cpu(|| x.cumprod(1, false, true)).unwrap(), &[1.0, 2.0, 6.0, 4.0, 20.0, 120.0]));
    assert!(doubles(&on_cpu(|| x.diff(1, 1)).unwrap(), &[1.0, 1.0, 1.0, 1.0]));
    assert!(doubles(&on_cpu(|| x.roll(1, Some(1))).unwrap(), &[3.0, 1.0, 2.0, 6.0, 4.0, 5.0]));
    assert!(doubles(&on_cpu(|| x.median(Some(1), false)).unwrap(), &[2.0, 5.0]));
    assert!(doubles(&on_cpu(|| Array::eye(2, 2, 0, Dtype::Float64)).unwrap(), &[1.0, 0.0, 0.0, 1.0]));
    let steps = on_cpu(|| Array::linspace(0.0, 1.0, 5, true, Dtype::Float64)).unwrap();
    assert!(doubles(&steps, &[0.0, 0.25, 0.5, 0.75, 1.0]));
    assert!(doubles(&on_cpu(|| outer(&two, &row)).unwrap(), &[20.0, 40.0, 60.0]));
    assert!(doubles(&on_cpu(|| tensordot(&x, &x, 2)).unwrap(), &[91.0]));
    assert!(doubles(&on_cpu(|| nn::leaky_relu(&x.neg()?, 0.5)).unwrap(), &[-0.5, -1.0, -1.5, -2.0, -2.5, -3.0]));

    let reference = reference();
    let case = &reference.cases("qqmm")[0];
    let scheme = float_scheme(case.params["mode"].as_str().unwrap());
    let (x, packed, scales) = (case.array("x"), case.array("packed"), case.array("scales"));
    // a product of two quantized sides is the CPU's too, by a packed matrix
    let out = on_cpu(|| qqmm(x, packed, Some(scales), scheme, None)).unwrap();
    close(case, "unpacked", &out, 1.0, QUANTIZED_BOTH);
    // one that is not packed is packed on the way on the GPU only: an error at the evaluation
    let out = on_cpu(|| qqmm(x, case.array("w"), None, scheme, None)).unwrap();
    assert!(out.eval().unwrap_err().to_string().contains("Weights must be quantized"));
    // and the product over chosen matrices is the GPU's alone
    let case = &reference.cases("gather_qqmm")[0];
    let scheme = float_scheme(case.params["mode"].as_str().unwrap());
    let (x, packed, scales, rhs) = (case.array("x"), case.array("packed"), case.array("scales"), case.array("rhs"));
    let out = on_cpu(|| gather_qqmm(x, packed, Some(scales), None, Some(rhs), scheme, None, false)).unwrap();
    assert!(out.eval().unwrap_err().to_string().contains("GatherQQMM"));
    // the thread computes on the GPU again after the errors
    let out = gather_qqmm(x, packed, Some(scales), None, Some(rhs), scheme, None, false).unwrap();
    close(case, "output", &out, 1.0, PRODUCTS);
}

// Random

fn key_of(case: &Case<'_>) -> Array {
    random::key(case.params["seed"].as_u64().unwrap()).unwrap()
}

#[test]
fn draws_from_a_key_match_python() {
    let reference = reference();
    let cases = reference.cases("gumbel");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let out = random::gumbel(&ints(&case.params["shape"]), dtype_of(case.dtype), Some(&key_of(&case))).unwrap();
        close(&case, "output", &out, 1.0, elementwise(&case));
    }
    let cases = reference.cases("truncated_normal");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let out = random::truncated_normal(
            &ints(&case.params["shape"]),
            dtype_of(case.dtype),
            case.float("lower"),
            case.float("upper"),
            Some(&key_of(&case)),
        )
        .unwrap();
        close(&case, "output", &out, 1.0, elementwise(&case));
    }
    for case in reference.cases("bernoulli") {
        let out = random::bernoulli(&ints(&case.params["shape"]), case.float("p"), Some(&key_of(&case))).unwrap();
        same(&case, "output", &out);
    }
    for case in reference.cases("bernoulli_each") {
        same(&case, "output", &random::bernoulli_each(case.array("p"), Some(&key_of(&case))).unwrap());
    }
    let cases = reference.cases("randint");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let out = random::randint(
            &ints(&case.params["shape"]),
            dtype_of(case.dtype),
            case.int("low"),
            case.int("high"),
            Some(&key_of(&case)),
        )
        .unwrap();
        same(&case, "output", &out);
    }
    for case in reference.cases("permutation") {
        same(&case, "output", &random::permutation(case.int("count"), Some(&key_of(&case))).unwrap());
    }
    let cases = reference.cases("shuffle");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let out = random::shuffle(case.array("x"), case.int("axis"), Some(&key_of(&case))).unwrap();
        same(&case, "output", &out);
    }
}

#[test]
fn draws_have_the_properties_of_their_distributions() {
    let key = random::key(11).unwrap();
    let mean = |a: &Array| a.astype(Dtype::Float32).unwrap().mean(None, false).unwrap().item_f32().unwrap();

    // 4096 draws of a coin of 0.3: within 0.05 of it five times in a trillion
    let coins = random::bernoulli(&[64, 64], 0.3, Some(&key)).unwrap();
    assert_eq!(coins.dtype(), Some(Dtype::Bool));
    assert!((mean(&coins) - 0.3).abs() <= 0.05, "mean {}", mean(&coins));
    assert_eq!(mean(&random::bernoulli(&[64], 0.0, Some(&key)).unwrap()), 0.0);
    assert_eq!(mean(&random::bernoulli(&[64], 1.0, Some(&key)).unwrap()), 1.0);
    let each = Array::from_f32(&[0.0, 1.0, 1.0, 0.0], &[2, 2]).unwrap();
    let drawn = random::bernoulli_each(&each, Some(&key)).unwrap();
    assert_eq!(drawn.to_vec::<bool>().unwrap(), [false, true, true, false]);

    let dice = random::randint(&[64, 64], Dtype::Int32, -3, 4, Some(&key)).unwrap();
    let values = dice.to_vec_i32().unwrap();
    assert!(values.iter().all(|v| (-3..4).contains(v)));
    for face in -3..4 {
        assert!(values.contains(&face), "no {face} in 4096 draws of seven values");
    }

    let order = random::permutation(100, Some(&key)).unwrap();
    assert_eq!(order.dtype(), Some(Dtype::Uint32));
    let mut sorted = order.to_vec::<u32>().unwrap();
    assert_ne!(sorted, (0..100).collect::<Vec<u32>>());
    sorted.sort_unstable();
    assert_eq!(sorted, (0..100).collect::<Vec<u32>>());
    // shuffling is taking at that order
    let x = Array::arange(0.0, 200.0, 1.0, Dtype::Float32).unwrap().reshape(&[100, 2]).unwrap();
    let shuffled = random::shuffle(&x, 0, Some(&key)).unwrap();
    assert_eq!(shuffled.to_vec_f32().unwrap(), x.take(&order, 0).unwrap().to_vec_f32().unwrap());

    let cut = random::truncated_normal(&[64, 64], Dtype::Float32, -1.0, 0.5, Some(&key)).unwrap();
    let values = cut.to_vec_f32().unwrap();
    assert!(values.iter().all(|v| (-1.0..=0.5).contains(v)));
    // the mean of a standard normal between -1 and 0.5
    assert!((mean(&cut) + 0.2066).abs() <= 0.05, "mean {}", mean(&cut));

    // the Gumbel distribution's mean is Euler's constant; 0.1 off is five standard errors
    let noise = random::gumbel(&[64, 64], Dtype::Float32, Some(&key)).unwrap();
    assert!((mean(&noise) - 0.5772).abs() <= 0.1, "mean {}", mean(&noise));
    // the largest of logits plus Gumbel noise is a draw from their distribution
    let logits = Array::from_f32(&[0.0, 2.0f32.ln(), 5.0f32.ln()], &[1, 3]).unwrap();
    let noise = random::gumbel(&[4096, 3], Dtype::Float32, Some(&key)).unwrap();
    let picks = logits.add(&noise).unwrap().argmax(Some(1), false).unwrap().to_vec::<u32>().unwrap();
    let share = |index: u32| picks.iter().filter(|&&p| p == index).count() as f32 / 4096.0;
    assert!((share(0) - 0.125).abs() <= 0.03 && (share(1) - 0.25).abs() <= 0.04 && (share(2) - 0.625).abs() <= 0.04);
}

#[test]
fn a_key_decides_the_draw_and_no_key_draws_from_the_thread() {
    let (key, other) = (random::key(5).unwrap(), random::key(6).unwrap());
    let draw =
        |key: Option<&Array>| random::randint(&[32], Dtype::Int32, 0, 1 << 20, key).unwrap().to_vec_i32().unwrap();
    assert_eq!(draw(Some(&key)), draw(Some(&key)));
    assert_ne!(draw(Some(&key)), draw(Some(&other)));
    // without a key: the thread's sequence, which a seed restarts
    random::seed(3).unwrap();
    let (first, second) = (draw(None), draw(None));
    assert_ne!(first, second);
    random::seed(3).unwrap();
    assert_eq!(draw(None), first);

    let gumbel = |key: &Array| random::gumbel(&[16], Dtype::Float32, Some(key)).unwrap().to_vec_f32().unwrap();
    assert_eq!(gumbel(&key), gumbel(&key));
    assert_ne!(gumbel(&key), gumbel(&other));
    let order = |key: &Array| random::permutation(16, Some(key)).unwrap().to_vec::<u32>().unwrap();
    assert_eq!(order(&key), order(&key));
    assert_ne!(order(&key), order(&other));
}

#[test]
fn draws_refuse_element_types_and_keys_that_do_not_fit() {
    let key = random::key(1).unwrap();
    // integers are drawn as integers, floats as floats
    assert!(random::randint(&[4], Dtype::Float32, 0, 4, Some(&key)).is_err());
    assert!(random::gumbel(&[4], Dtype::Int32, Some(&key)).and_then(|a| a.eval()).is_err());
    assert!(random::truncated_normal(&[4], Dtype::Int32, -1.0, 1.0, Some(&key)).is_err());
    // probabilities are floating-point
    let whole = Array::from_i32(&[0, 1], &[2]).unwrap();
    assert!(random::bernoulli_each(&whole, Some(&key)).is_err());
    // a key is two uint32 words
    let not_a_key = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    assert!(random::gumbel(&[4], Dtype::Float32, Some(&not_a_key)).and_then(|a| a.eval()).is_err());
    assert!(random::permutation(4, Some(&not_a_key)).and_then(|a| a.eval()).is_err());
    assert!(random::shuffle(&whole, 1, Some(&key)).and_then(|a| a.eval()).is_err());
}

// The activations and positional encodings of mlx.nn

#[test]
fn activations_match_python() {
    let reference = reference();
    let mut seen = std::collections::BTreeSet::new();
    for case in reference.cases("activation") {
        let x = case.array("x");
        let function = case.params["fn"].as_str().unwrap();
        let out = match function {
            "relu6" => nn::relu6(x),
            "mish" => nn::mish(x),
            "hardswish" => nn::hardswish(x),
            "selu" => nn::selu(x),
            "log_sigmoid" => nn::log_sigmoid(x),
            "softsign" => nn::softsign(x),
            other => panic!("no activation {other}"),
        }
        .unwrap();
        close(&case, "output", &out, 1.0, elementwise(&case));
        seen.insert(format!("{function} {}", case.dtype));
    }
    // six functions in three floating-point types, three of them on integers
    assert_eq!(seen.len(), 21);

    let mut seen = std::collections::BTreeSet::new();
    for case in reference.cases("activation_with") {
        let (x, number) = (case.array("x"), case.float("number"));
        let function = case.params["fn"].as_str().unwrap();
        let out = match function {
            "leaky_relu" => nn::leaky_relu(x, number),
            "elu" => nn::elu(x, number),
            "celu" => nn::celu(x, number),
            "softshrink" => nn::softshrink(x, number),
            "hard_shrink" => nn::hard_shrink(x, number),
            "step" => nn::step(x, number),
            other => panic!("no activation {other}"),
        }
        .unwrap();
        close(&case, "output", &out, 1.0, elementwise(&case));
        seen.insert(format!("{function} {number} {}", case.dtype));
    }
    // six functions with two numbers each in three types, and one on integers
    assert_eq!(seen.len(), 37);

    let cases = reference.cases("hard_tanh");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let out = nn::hard_tanh(case.array("x"), case.float("min_val"), case.float("max_val")).unwrap();
        close(&case, "output", &out, 1.0, elementwise(&case));
    }
    let cases = reference.cases("along_axis");
    assert_eq!(cases.len(), 13);
    for case in cases {
        let (x, axis) = (case.array("x"), case.int("axis"));
        let out = match case.params["fn"].as_str().unwrap() {
            "log_softmax" => nn::log_softmax(x, axis),
            "softmin" => nn::softmin(x, axis),
            other => panic!("no activation {other}"),
        }
        .unwrap();
        close(&case, "output", &out, 1.0, elementwise(&case));
    }
    let cases = reference.cases("prelu");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let out = nn::prelu(case.array("x"), case.array("alpha")).unwrap();
        close(&case, "output", &out, 1.0, elementwise(&case));
    }
}

#[test]
fn activations_by_hand_and_what_they_refuse() {
    let x = Array::from_f32(&[-4.0, -1.0, 0.0, 0.25, 2.0, 8.0], &[6]).unwrap();
    let values = |out: mlx_rt::Result<Array>| out.unwrap().to_vec_f32().unwrap();
    assert_eq!(values(nn::relu6(&x)), [0.0, 0.0, 0.0, 0.25, 2.0, 6.0]);
    assert_eq!(values(nn::leaky_relu(&x, 0.5)), [-2.0, -0.5, 0.0, 0.25, 2.0, 8.0]);
    assert_eq!(values(nn::hard_tanh(&x, -1.0, 1.0)), [-1.0, -1.0, 0.0, 0.25, 1.0, 1.0]);
    assert_eq!(values(nn::hard_shrink(&x, 0.5)), [-4.0, -1.0, 0.0, 0.0, 2.0, 8.0]);
    assert_eq!(values(nn::softshrink(&x, 0.5)), [-3.5, -0.5, 0.0, 0.0, 1.5, 7.5]);
    let near = |got: Vec<f32>, wanted: &[f32]| {
        assert_eq!(got.len(), wanted.len());
        for (got, wanted) in got.iter().zip(wanted) {
            assert!((got - wanted).abs() <= 1e-6, "{got} for {wanted}");
        }
    };
    near(values(nn::softsign(&x)), &[-0.8, -0.5, 0.0, 0.2, 2.0 / 3.0, 8.0 / 9.0]);
    near(values(nn::hardswish(&x)), &[0.0, -1.0 / 3.0, 0.0, 0.25 * 3.25 / 6.0, 2.0 * 5.0 / 6.0, 8.0]);
    near(values(nn::elu(&x, 2.0))[..2].to_vec(), &[2.0 * ((-4.0f32).exp() - 1.0), 2.0 * ((-1.0f32).exp() - 1.0)]);
    let steps = nn::step(&x, 0.25).unwrap();
    assert_eq!(steps.dtype(), Some(Dtype::Int32));
    assert_eq!(steps.to_vec_i32().unwrap(), [0, 0, 0, 1, 1, 1]);
    // each slope has its own recording, and the slope is what was asked for each time
    assert_eq!(values(nn::leaky_relu(&x, 0.25))[..2], [-1.0, -0.25]);
    assert_eq!(values(nn::leaky_relu(&x, 0.5))[..2], [-2.0, -0.5]);
    // the logarithms of probabilities that sum to one
    let rows = x.reshape(&[2, 3]).unwrap();
    let total = nn::log_softmax(&rows, -1).unwrap().exp().unwrap().sum(Some(-1), false).unwrap();
    for sum in total.to_vec_f32().unwrap() {
        assert!((sum - 1.0).abs() <= 1e-6);
    }
    assert!(nn::log_softmax(&rows, 2).is_err());
    assert!(nn::softmin(&rows, 2).is_err());
    // a slope per channel has to broadcast against the input
    let slopes = Array::from_f32(&[0.1, 0.2], &[2]).unwrap();
    assert!(nn::prelu(&rows, &slopes).is_err());
    near(values(nn::prelu(&rows, &slopes.reshape(&[2, 1]).unwrap())), &[-0.4, -0.1, 0.0, 0.25, 2.0, 8.0]);
}

#[test]
fn sinusoidal_positions_match_python() {
    let reference = reference();
    let cases = reference.cases("sinusoidal");
    assert_eq!(cases.len(), 7);
    for case in cases {
        let p = case.params;
        let options = SinusoidalOptions {
            min_freq: p["min_freq"].as_f64().unwrap(),
            max_freq: p["max_freq"].as_f64().unwrap(),
            scale: p["scale"].as_f64(),
            cos_first: case.flag("cos_first"),
            full_turns: case.flag("full_turns"),
        };
        let out = nn::sinusoidal_positional_encoding(case.array("x"), case.int("dims"), &options).unwrap();
        // sines and cosines of arguments up to the hundreds, where the last place of the argument
        // is 1e-5 of a turn
        close(&case, "output", &out, 1.0, 1e-5);
    }
    // by hand: position 0 is all sines 0 and all cosines 1, times the scale
    let zero = Array::from_f32(&[0.0], &[1]).unwrap();
    let options = SinusoidalOptions { scale: Some(1.0), ..Default::default() };
    let out = nn::sinusoidal_positional_encoding(&zero, 6, &options).unwrap();
    assert_eq!(out.shape(), vec![1, 6]);
    assert_eq!(out.to_vec_f32().unwrap(), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let options = SinusoidalOptions { scale: Some(1.0), cos_first: true, ..Default::default() };
    let out = nn::sinusoidal_positional_encoding(&zero, 6, &options).unwrap();
    assert_eq!(out.to_vec_f32().unwrap(), [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    // the dimensions come in pairs
    for dims in [0, -2, 5] {
        assert!(nn::sinusoidal_positional_encoding(&zero, dims, &SinusoidalOptions::default()).is_err());
    }
}

#[test]
fn alibi_biases_match_python() {
    let reference = reference();
    let cases = reference.cases("alibi");
    assert_eq!(cases.len(), 5);
    for case in cases {
        let out = nn::alibi_bias(
            case.int("queries"),
            case.int("keys"),
            case.int("heads"),
            case.int("offset"),
            dtype_of(case.dtype),
        )
        .unwrap();
        close(&case, "output", &out, 1.0, elementwise(&case));
    }
    // by hand: two heads have the slopes 1/16 and 1/256
    let out = nn::alibi_bias(2, 3, 2, 0, Dtype::Float32).unwrap();
    assert_eq!(out.shape(), vec![1, 2, 2, 3]);
    let sixteenth = 1.0 / 16.0;
    let first = [0.0, -sixteenth, -2.0 * sixteenth, -sixteenth, 0.0, -sixteenth];
    assert_eq!(out.to_vec_f32().unwrap()[..6], first);
    assert_eq!(out.to_vec_f32().unwrap()[7], -1.0 / 256.0);
    // with a cache: only the rows of the new positions
    let step = nn::alibi_bias(3, 3, 2, 2, Dtype::Float32).unwrap();
    assert_eq!(step.shape(), vec![1, 2, 1, 3]);
    assert_eq!(step.to_vec_f32().unwrap()[..3], [-2.0 * sixteenth, -sixteenth, 0.0]);
    assert!(nn::alibi_bias(2, 2, 0, 0, Dtype::Float32).is_err());
}
