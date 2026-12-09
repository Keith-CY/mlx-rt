//! Mixture-of-experts operations and helpers (`mlx_rt::moe`, `gather_mm`, `gather_qmm`, scatter
//! and its kin) against the Python MLX of the pinned version and mlx-lm's `SwitchGLU`: the `moe`
//! group of tools/make_reference.py.
use std::collections::HashMap;

use mlx_rt::moe::{sort_by_expert, top_k_route, SwitchLinear};
use mlx_rt::{
    gather_mm, gather_qmm, segmented_mm, version, Array, Dtype, Linear, Params, Quantization, QuantizationConfig,
};
use serde_json::Value;

mod support;

use support::{hashed, packed_weights, small, Case, Reference};

/// Sums of a few dozen products of values of the order of one, against the CPU's (the reference
/// computes the products there): their size reaches the tens, where a float32 has a tenth of its
/// precision at 1, and the GPU sums in another order, which MLX picks by the GPU's generation and
/// the number of rows.
const PRODUCTS: f32 = 1e-4;

fn reference() -> Reference {
    Reference::load("moe")
}

fn u32s(array: &Array) -> Vec<u32> {
    array.to_vec::<u32>().unwrap()
}

#[test]
fn the_moe_reference_was_made_with_the_pinned_core() {
    assert_eq!(reference().listing["mlx_version"].as_str().unwrap(), version().unwrap());
}

#[test]
fn gather_mm_matches_python() {
    let reference = reference();
    let mut sorted = Vec::new();
    for case in reference.cases("gather_mm") {
        let lhs = reference.arrays.get(&format!("{}.lhs", case.name));
        let is_sorted = case.flag("sorted");
        let out = gather_mm(case.array("a"), case.array("b"), lhs, Some(case.array("rhs")), is_sorted).unwrap();
        case.compare("output", &out, PRODUCTS);
        sorted.push(is_sorted);
    }
    assert!(sorted.contains(&true) && sorted.contains(&false));
}

#[test]
fn gather_qmm_matches_python() {
    let reference = reference();
    let mut seen = Vec::new();
    for case in reference.cases("gather_qmm") {
        let scheme = Quantization::Affine { group_size: 64, bits: case.int("bits") };
        let out = gather_qmm(
            case.array("x"),
            case.array("packed"),
            case.array("scales"),
            Some(case.array("biases")),
            None,
            Some(case.array("rhs")),
            true,
            scheme,
            case.flag("sorted"),
        )
        .unwrap();
        case.compare("output", &out, PRODUCTS);
        seen.push((case.int("bits"), case.flag("sorted")));
    }
    seen.sort();
    assert_eq!(seen, [(4, false), (4, true), (8, false), (8, true)]);
}

#[test]
fn segmented_mm_matches_python() {
    for case in reference().cases("segmented_mm") {
        let out = segmented_mm(case.array("a"), case.array("b"), case.array("segments")).unwrap();
        case.compare("output", &out, PRODUCTS);
    }
}

#[test]
fn a_partition_has_the_kth_element_in_place() {
    for case in reference().cases("partition") {
        let (x, kth) = (case.array("x"), case.int("kth"));
        let n = x.shape()[1];
        let place = if kth < 0 { n + kth } else { kth };
        let ours = x.partition(kth, -1).unwrap().to_vec_f32().unwrap();
        let python = case.array("output").to_vec_f32().unwrap();
        let positions = x.argpartition(kth, -1).unwrap();
        let picked = x.take_along_axis(&positions, -1).unwrap().to_vec_f32().unwrap();
        for row in 0..x.shape()[0] as usize {
            let at = |v: &[f32], i: i32| v[row * n as usize + i as usize];
            assert_eq!(at(&ours, place), at(&python, place), "{} row {row}", case.name);
            // the argpartition picks the same arrangement
            assert_eq!(at(&picked, place), at(&ours, place));
            for i in 0..n {
                let ordered =
                    if i < place { at(&ours, i) <= at(&ours, place) } else { at(&ours, i) >= at(&ours, place) };
                assert!(ordered, "{} row {row}: position {i} on the wrong side", case.name);
            }
        }
    }
}

#[test]
fn put_along_axis_matches_python() {
    for case in reference().cases("put_along_axis") {
        let out =
            case.array("x").put_along_axis(case.array("indices"), case.array("values"), case.int("axis")).unwrap();
        case.compare("output", &out, 0.0);
    }
}

#[test]
fn scatter_and_gather_match_python() {
    let reference = reference();
    let mut hows = Vec::new();
    for case in reference.cases("scatter") {
        let (x, updates) = (case.array("x"), case.array("updates"));
        let indices = [case.array("rows"), case.array("cols")];
        let how = case.params["how"].as_str().unwrap();
        let out = match how {
            "set" => x.scatter(&indices, updates, &[0, 1]),
            "add" => x.scatter_add(&indices, updates, &[0, 1]),
            "max" => x.scatter_max(&indices, updates, &[0, 1]),
            "min" => x.scatter_min(&indices, updates, &[0, 1]),
            "prod" => x.scatter_prod(&indices, updates, &[0, 1]),
            other => panic!("scatter {other}"),
        }
        .unwrap();
        case.compare("output", &out, 1e-6);
        hows.push(how.to_string());
    }
    assert_eq!(hows.len(), 5);
    for case in reference.cases("gather") {
        let x = case.array("x");
        let out = x.gather(&[case.array("rows"), case.array("cols")], &[0, 1], &[1, 1, 3]).unwrap();
        // [indices, 1, 1, 3] as gather gives it; x[rows, cols] drops the axes of length one
        assert_eq!(out.shape(), [5, 1, 1, 3]);
        case.compare("output", &out.squeeze_axes(&[1, 2]).unwrap(), 0.0);
    }
    let x = Array::zeros(&[3], Dtype::Float32).unwrap();
    let error = x.scatter(&[], &x, &[0]).unwrap_err();
    assert!(error.message().contains("0 index arrays for 1 axes"), "{error}");
}

#[test]
fn bit_operations_match_python() {
    for case in reference().cases("bits") {
        let (words, shifts) = (case.array("words"), case.array("shifts"));
        let fifteen = Array::scalar(15u32).unwrap();
        let nibbles = words.right_shift(shifts).unwrap().bitwise_and(&fifteen).unwrap();
        assert_eq!(u32s(&nibbles), u32s(case.array("nibbles")));
        assert_eq!(u32s(&words.left_shift(shifts).unwrap()), u32s(case.array("left")));
        assert_eq!(u32s(&words.bitwise_xor(&nibbles).unwrap()), u32s(case.array("xor")));
        assert_eq!(u32s(&words.bitwise_invert().unwrap()), u32s(case.array("invert")));
        let bytes = words.view(Dtype::Uint8).unwrap();
        assert_eq!(bytes.shape(), [4, 12]);
        assert_eq!(bytes.to_vec::<u8>().unwrap(), case.array("bytes").to_vec::<u8>().unwrap());
        // the low four bits of a word, put back into it, change nothing
        let low = words.bitwise_and(&fifteen).unwrap();
        assert_eq!(u32s(&low.bitwise_or(words).unwrap()), u32s(words));
    }
}

#[test]
fn fp8_matches_python() {
    for case in reference().cases("fp8") {
        let encoded = case.array("x").to_fp8().unwrap();
        assert_eq!(encoded.dtype(), Some(Dtype::Uint8));
        assert_eq!(encoded.to_vec::<u8>().unwrap(), case.array("encoded").to_vec::<u8>().unwrap());
        case.compare("decoded", &encoded.from_fp8(Dtype::Float32).unwrap(), 0.0);
    }
}

/// The (expert, weight) pairs of each row, by expert.
fn pairs(experts: &Array, weights: &Array) -> Vec<Vec<(u32, f32)>> {
    let k = *experts.shape().last().unwrap() as usize;
    let weights = weights.astype(Dtype::Float32).unwrap();
    let (e, w) = (u32s(&experts.astype(Dtype::Uint32).unwrap()), weights.to_vec_f32().unwrap());
    e.chunks(k)
        .zip(w.chunks(k))
        .map(|(e, w)| {
            let mut row: Vec<(u32, f32)> = e.iter().copied().zip(w.iter().copied()).collect();
            row.sort_by_key(|&(expert, _)| expert);
            row
        })
        .collect()
}

#[test]
fn top_k_route_matches_mlx_lm_s_router() {
    for case in reference().cases("top_k_route") {
        let route = top_k_route(case.array("probabilities"), case.int("k"), true).unwrap();
        assert_eq!(route.experts.dtype(), Some(Dtype::Uint32));
        let (ours, python) =
            (pairs(&route.experts, &route.weights), pairs(case.array("experts"), case.array("weights")));
        for (row, (a, b)) in ours.iter().zip(&python).enumerate() {
            assert_eq!(
                a.iter().map(|p| p.0).collect::<Vec<_>>(),
                b.iter().map(|p| p.0).collect::<Vec<_>>(),
                "row {row}"
            );
            for (x, y) in a.iter().zip(b) {
                assert!((x.1 - y.1).abs() <= 1e-6, "row {row}: weights {a:?} and {b:?}");
            }
        }
        // unnormalised: the probabilities themselves
        let raw = top_k_route(case.array("probabilities"), case.int("k"), false).unwrap();
        let sums = raw.weights.sum(Some(-1), false).unwrap().to_vec_f32().unwrap();
        assert!(sums.iter().all(|&s| s < 1.0));
    }
    let scores = Array::zeros(&[2, 4], Dtype::Float32).unwrap();
    assert!(top_k_route(&scores, 5, true).is_err());
    assert!(top_k_route(&scores, 0, true).is_err());
}

/// One projection of a stored layer.
fn projection(case: &Case<'_>, proj: &str) -> SwitchLinear {
    let first = case.params["weights"].as_str().unwrap();
    let get = |what: &str| case.reference.arrays.get(&format!("{first}.{proj}.{what}")).cloned();
    let weight = get("weight").unwrap();
    match case.int("bits") {
        0 => SwitchLinear::new(weight, None),
        bits => {
            let scheme = Quantization::Affine { group_size: 64, bits };
            SwitchLinear::quantized(weight, get("scales").unwrap(), get("biases"), None, scheme).unwrap()
        }
    }
}

/// mlx-lm's `SwitchGLU` written with the helpers: `down(silu(gate(x)) * up(x))` per routed
/// expert, sorted by expert when there are 64 pairs or more.
fn switch_glu(gate: &SwitchLinear, up: &SwitchLinear, down: &SwitchLinear, x: &Array, experts: &Array) -> Array {
    let x = x.expand_dims(-2).unwrap().expand_dims(-3).unwrap();
    let glu = |x: &Array, idx: &Array, sorted: bool| {
        let g = gate.forward(x, idx, sorted).unwrap();
        let h = g.mul(&g.sigmoid().unwrap()).unwrap().mul(&up.forward(x, idx, sorted).unwrap()).unwrap();
        down.forward(&h, idx, sorted).unwrap()
    };
    let y = if experts.len() >= 64 {
        let sorted = sort_by_expert(experts).unwrap();
        let ascending = u32s(&sorted.experts);
        assert!(ascending.windows(2).all(|w| w[0] <= w[1]));
        sorted.unsort(&glu(&sorted.rows(&x).unwrap(), &sorted.experts, true)).unwrap()
    } else {
        glu(&x, experts, false)
    };
    y.squeeze_axes(&[-2]).unwrap()
}

#[test]
fn a_toy_moe_layer_matches_mlx_lm_s_switch_glu() {
    let reference = reference();
    let mut seen = Vec::new();
    for case in reference.cases("switch_glu") {
        let (gate, up, down) =
            (projection(&case, "gate_proj"), projection(&case, "up_proj"), projection(&case, "down_proj"));
        assert_eq!(gate.experts(), 8);
        let out = switch_glu(&gate, &up, &down, case.array("x"), case.array("experts"));
        case.compare("output", &out, PRODUCTS);
        seen.push((case.int("bits"), case.int("tokens")));
    }
    seen.sort();
    assert_eq!(seen, [(0, 4), (0, 40), (4, 4), (4, 40), (8, 4), (8, 40)]);
}

#[test]
fn sorted_and_unsorted_give_the_same_layer() {
    let reference = reference();
    for case in reference.cases("switch_glu").iter().filter(|case| case.int("tokens") == 40) {
        let (gate, up, down) =
            (projection(case, "gate_proj"), projection(case, "up_proj"), projection(case, "down_proj"));
        let (x, experts) = (case.array("x"), case.array("experts"));
        let sorted = switch_glu(&gate, &up, &down, x, experts);
        // the unsorted path on the same tokens, ten at a time (fewer than 64 pairs)
        let parts: Vec<Array> = (0..4)
            .map(|i| {
                let x = x.slice_axis(0, i * 10, (i + 1) * 10, 1).unwrap();
                let e = experts.slice_axis(0, i * 10, (i + 1) * 10, 1).unwrap();
                switch_glu(&gate, &up, &down, &x, &e)
            })
            .collect();
        let unsorted = mlx_rt::concatenate(&parts.iter().collect::<Vec<_>>(), 0).unwrap();
        let worst = sorted.sub(&unsorted).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap();
        println!("moe | {} | sorted against unsorted | {worst:e}", case.name);
        assert!(worst <= PRODUCTS, "{}: {worst}", case.name);
    }
}

#[test]
fn a_switch_linear_loads_from_a_checkpoint_and_checks_its_packing() {
    use mlx_rt::Parameters;
    let reference = reference();
    let get = |key: &str| reference.arrays.get(key).unwrap().clone();
    let scheme = Quantization::Affine { group_size: 64, bits: 4 };
    let arrays = HashMap::from([
        ("experts.weight".to_string(), get("switch_glu_q4_4.gate_proj.weight")),
        ("experts.scales".to_string(), get("switch_glu_q4_4.gate_proj.scales")),
        ("experts.biases".to_string(), get("switch_glu_q4_4.gate_proj.biases")),
        ("plain.weight".to_string(), get("switch_glu_plain_4.gate_proj.weight")),
        ("plain.bias".to_string(), Array::zeros(&[8, 64], Dtype::Float32).unwrap()),
    ]);
    let params = Params::new(arrays).with_quantization(QuantizationConfig::uniform(scheme));
    let experts = SwitchLinear::load(&params.sub("experts")).unwrap();
    assert_eq!(experts.quantization(), Some(scheme));
    let plain = SwitchLinear::load(&params.sub("plain")).unwrap();
    assert_eq!(plain.quantization(), None);
    let mut names = Vec::new();
    plain.parameters(&mut |name, _| names.push(name.to_string()));
    assert_eq!(names, ["weight", "bias"]);
    params.finish().unwrap();

    // packed with 8 bits and declared as 4: the rows do not have the same length
    let arrays = HashMap::from([
        ("experts.weight".to_string(), get("switch_glu_q8_4.gate_proj.weight")),
        ("experts.scales".to_string(), get("switch_glu_q8_4.gate_proj.scales")),
        ("experts.biases".to_string(), get("switch_glu_q8_4.gate_proj.biases")),
    ]);
    let params = Params::new(arrays).with_quantization(QuantizationConfig::uniform(scheme));
    assert!(SwitchLinear::load(&params.sub("experts")).is_err());

    // a dense matrix is not a stack of experts
    let params =
        Params::new(HashMap::from([("dense.weight".to_string(), Array::zeros(&[4, 4], Dtype::Float32).unwrap())]));
    assert!(SwitchLinear::load(&params.sub("dense")).unwrap_err().message().contains("[experts, outputs, inputs]"));
}

/// The arrays a case of the `moe_layouts` group stores under `<case>.<part>.`, by their names in
/// the checkpoint.
fn part(case: &Case<'_>, part: &str) -> HashMap<String, Array> {
    let prefix = format!("{}.{part}.", case.name);
    let arrays = &case.reference.arrays;
    arrays.iter().filter_map(|(k, v)| Some((k.strip_prefix(&prefix)?.to_string(), v.clone()))).collect()
}

/// How a case of the `moe_layouts` group packs its layers.
fn declared(case: &Case<'_>) -> QuantizationConfig {
    match case.params.get("mode").and_then(Value::as_str) {
        Some("mxfp4") => QuantizationConfig::uniform(Quantization::Mxfp4),
        _ => match case.params.get("bits").and_then(Value::as_i64) {
            Some(bits) => QuantizationConfig::uniform(Quantization::Affine {
                group_size: case.int("group_size"),
                bits: bits as i32,
            }),
            None => QuantizationConfig::none(),
        },
    }
}

/// Requires the arrays of `layer` to be the ones mlx-lm stacked for `proj`, bit for bit.
fn assert_stacked(case: &Case<'_>, proj: &str, layer: &SwitchLinear) {
    use mlx_rt::Parameters;
    let stacked = part(case, "stacked");
    let mut names = Vec::new();
    layer.parameters(&mut |name, array| {
        let expected = &stacked[&format!("{proj}.{name}")];
        assert_eq!(array.shape(), expected.shape(), "{}: {proj}.{name}", case.name);
        assert_eq!(array.dtype(), expected.dtype(), "{}: {proj}.{name}", case.name);
        assert!(array.array_equal(expected, false).unwrap().item::<bool>().unwrap(), "{}: {proj}.{name}", case.name);
        names.push(format!("{proj}.{name}"));
    });
    let of_proj = stacked.keys().filter(|k| k.starts_with(&format!("{proj}."))).count();
    assert_eq!(names.len(), of_proj, "{}: {names:?}", case.name);
}

/// Checkpoints that store every expert as a layer of its own, as conversions of Mixtral made
/// before mlx-lm kept the experts stacked do: plain, packed in 4 bits, packed as mxfp4, and plain
/// with a bias per expert. The stacks are the ones mlx-lm's own loading builds, and the layer
/// gives the output of mlx-lm's `SwitchGLU` on them.
#[test]
fn experts_stored_one_layer_each_are_stacked_as_mlx_lm_stacks_them() {
    let reference = Reference::load("moe_layouts");
    assert_eq!(reference.listing["mlx_version"].as_str().unwrap(), version().unwrap());
    let mut seen = Vec::new();
    for case in reference.cases("per_expert") {
        let count = case.int("experts");
        let params = Params::new(part(&case, "file")).with_quantization(declared(&case));
        let load = |proj: &str| {
            let name = case.params["projections"][proj].as_str().unwrap();
            let experts: Vec<Params> = (0..count).map(|e| params.sub("experts").sub(e).sub(name)).collect();
            let layer = SwitchLinear::load_each(&experts).unwrap();
            assert_eq!(layer.experts(), count);
            assert_stacked(&case, proj, &layer);
            layer
        };
        let (gate, up, down) = (load("gate_proj"), load("up_proj"), load("down_proj"));
        params.finish().unwrap();
        let out = switch_glu(&gate, &up, &down, case.array("x"), case.array("experts"));
        case.compare("output", &out, PRODUCTS);
        seen.push((case.name.to_string(), gate.quantization()));
    }
    seen.sort_by(|a, b| a.0.cmp(&b.0));
    let affine = Quantization::Affine { group_size: 64, bits: 4 };
    assert_eq!(
        seen,
        [
            ("per_expert_bias".to_string(), None),
            ("per_expert_mxfp4".to_string(), Some(Quantization::Mxfp4)),
            ("per_expert_plain".to_string(), None),
            ("per_expert_q4".to_string(), Some(affine)),
        ]
    );
}

/// Checkpoints as their authors publish them often hold the gate and up projections of every
/// expert in one array: the gate's rows above the up projection's (Qwen3.5's and Gemma 4's
/// mixture-of-experts models), or the two side by side in matrices stored inputs first
/// (Llama 4). Halving the array is the model's own business and two lines with `split`; the
/// halves are the stacks mlx-lm makes, and the layer gives mlx-lm's output.
#[test]
fn fused_gate_and_up_projections_are_halved_with_split() {
    let reference = Reference::load("moe_layouts");
    let mut seen = Vec::new();
    for case in reference.cases("fused") {
        let params = Params::new(part(&case, "file")).sub("experts");
        let (halves, down) = match case.name {
            "fused_rows" => {
                (params.take("gate_up_proj").unwrap().split(2, -2).unwrap(), params.take("down_proj").unwrap())
            }
            "fused_columns" => {
                let halves = params.take("gate_up_proj").unwrap().split(2, -1).unwrap();
                let halves = halves.iter().map(|half| half.swap_axes(1, 2).unwrap()).collect();
                (halves, params.take("down_proj").unwrap().swap_axes(1, 2).unwrap())
            }
            other => panic!("no layout for {other}"),
        };
        params.finish().unwrap();
        let mut halves = halves.into_iter();
        let gate = SwitchLinear::new(halves.next().unwrap(), None);
        let up = SwitchLinear::new(halves.next().unwrap(), None);
        let down = SwitchLinear::new(down, None);
        for (proj, layer) in [("gate_proj", &gate), ("up_proj", &up), ("down_proj", &down)] {
            assert_stacked(&case, proj, layer);
        }
        let out = switch_glu(&gate, &up, &down, case.array("x"), case.array("experts"));
        case.compare("output", &out, PRODUCTS);
        seen.push(case.name);
    }
    seen.sort();
    assert_eq!(seen, ["fused_columns", "fused_rows"]);
}

/// A stack packed as nvfp4 with a scale for each expert's matrix, as mlx-lm's conversion writes
/// it: a `global_scale` array beside the weight and the scales, and an entry in the config that
/// says so. The layer gives what the plain layer of the unpacked matrices gives, sorted and
/// unsorted, and what mlx-lm's own layer gave on the reference's GPU; without the scales it gives
/// something else.
#[test]
fn a_stack_packed_with_a_scale_per_expert_is_read_with_its_scales() {
    use mlx_rt::Parameters;
    let reference = Reference::load("moe_layouts");
    let cases = reference.cases("expert_scales");
    let first = &cases[0];
    let config = serde_json::json!({ "quantization": first.params["quantization"] }).to_string();
    assert!(config.contains(r#""global_scale":true"#), "{config}");
    let file =
        || Params::new(part(first, "file")).with_quantization(QuantizationConfig::from_config_json(&config).unwrap());
    let params = file();
    let load = |proj: &str| SwitchLinear::load(&params.sub("experts").sub(proj)).unwrap();
    let (gate, up, down) = (load("gate_proj"), load("up_proj"), load("down_proj"));
    params.finish().unwrap();
    assert_eq!(gate.quantization(), Some(Quantization::Nvfp4));
    assert_eq!(gate.names(), ["weight", "scales", "global_scale"]);
    assert!(format!("{gate:?}").contains("global_scale: true"));

    // the same arrays without the scales of the experts: another layer
    let params = file();
    let bare = |proj: &str| {
        let view = params.sub("experts").sub(proj);
        SwitchLinear::quantized(
            view.take("weight").unwrap(),
            view.take("scales").unwrap(),
            None,
            None,
            Quantization::Nvfp4,
        )
        .unwrap()
    };
    let (bare_gate, bare_up, bare_down) = (bare("gate_proj"), bare("up_proj"), bare("down_proj"));

    let mut seen = Vec::new();
    for case in &cases {
        let (x, experts) = (case.array("x"), case.array("experts"));
        let out = switch_glu(&gate, &up, &down, x, experts);
        // MLX multiplies by the packed matrices in the element type of the input, float32, and
        // the reference by the matrices unpacked to float32. The experts differ in size by powers
        // of two, and the outputs of the largest reach the hundreds.
        let largest = case.array("output").abs().unwrap().max(None, false).unwrap().item_f32().unwrap();
        case.compare("output", &out, PRODUCTS * largest.max(1.0));
        let from_mlx_lm = case.worst("output_mlx_lm", &out);
        let without = case.worst("output", &switch_glu(&bare_gate, &bare_up, &bare_down, x, experts));
        println!(
            "moe | {} | largest output {largest:.1} | from mlx-lm on its GPU {from_mlx_lm:e} | without the scales {without:e}",
            case.name
        );
        assert!(from_mlx_lm <= 1e-2 * largest.max(1.0), "{}: {from_mlx_lm} from mlx-lm's output", case.name);
        assert!(without > largest, "{}: the scales of the experts change nothing ({without})", case.name);
        seen.push(case.int("tokens"));
    }
    seen.sort();
    assert_eq!(seen, [4, 40]);
}

/// Where a scale per matrix has no place, loading says so: on a dense layer, with another
/// packing than nvfp4, with another shape or element type than one float32 per expert, and when
/// the config declares scales the checkpoint does not have.
#[test]
fn a_scale_per_expert_is_checked() {
    let reference = Reference::load("moe_layouts");
    let first = &reference.cases("expert_scales")[0];
    let get = |name: &str| part(first, "file")[&format!("experts.gate_proj.{name}")].clone();
    let stack = || SwitchLinear::quantized(get("weight"), get("scales"), None, None, Quantization::Nvfp4).unwrap();
    assert!(stack().with_global_scale(get("global_scale")).is_ok());
    let count = stack().experts();
    let why = |scale: Array| stack().with_global_scale(scale).unwrap_err().message().to_string();
    assert!(why(Array::ones(&[count + 1], Dtype::Float32).unwrap()).contains("not one float32 for each matrix"));
    assert!(why(Array::ones(&[count], Dtype::Float16).unwrap()).contains("not one float32 for each matrix"));
    let plain = SwitchLinear::new(Array::zeros(&[count, 4, 16], Dtype::Float32).unwrap(), None);
    assert!(plain.with_global_scale(get("global_scale")).unwrap_err().message().contains("are not packed"));
    let w = small(&[count, 4, 64], 1, 6, Dtype::Float32);
    for scheme in [Quantization::Affine { group_size: 64, bits: 4 }, Quantization::Mxfp4] {
        let (weight, scales, biases) = mlx_rt::quantize(&w, scheme).unwrap();
        let other = SwitchLinear::quantized(weight, scales, biases, None, scheme).unwrap();
        assert!(other.with_global_scale(get("global_scale")).unwrap_err().message().contains("only Nvfp4 has one"));
    }

    // in a checkpoint: a dense layer with such an array, and a stack whose config promises one
    let (weight, scales, _) = mlx_rt::quantize(&small(&[4, 64], 2, 6, Dtype::Float32), Quantization::Nvfp4).unwrap();
    let arrays = HashMap::from([
        ("dense.weight".to_string(), weight),
        ("dense.scales".to_string(), scales),
        ("dense.global_scale".to_string(), Array::ones(&[], Dtype::Float32).unwrap()),
        ("stack.weight".to_string(), get("weight")),
        ("stack.scales".to_string(), get("scales")),
    ]);
    let config = QuantizationConfig::from_config_json(
        r#"{"quantization": {"mode": "nvfp4", "stack": {"mode": "nvfp4", "global_scale": true},
            "affine": {"bits": 4, "global_scale": true}}}"#,
    )
    .unwrap();
    assert_eq!(config.for_path("stack").unwrap(), Some(Quantization::Nvfp4));
    assert!(config.for_path("affine").unwrap_err().message().contains("only nvfp4 has a scale for a whole matrix"));
    let params = Params::new(arrays).with_quantization(config);
    let dense = Linear::load(&params.sub("dense")).err().unwrap();
    assert!(dense.message().contains("it is read for a stack of experts only"), "{dense}");
    let promised = SwitchLinear::load(&params.sub("stack")).unwrap_err();
    assert!(promised.message().contains("the checkpoint has no stack.global_scale"), "{promised}");
}

/// Experts that cannot be one stack are refused by name: packed differently from one another,
/// of different shapes, some with a bias and some without, or already a stack.
#[test]
fn experts_that_differ_are_not_stacked() {
    let w = |outs: i32, seed: u32| small(&[outs, 64], seed, 6, Dtype::Float32);
    let packed = |arrays: &mut HashMap<String, Array>, path: &str, scheme: Quantization, seed: u32| {
        let (weight, scales, biases) = mlx_rt::quantize(&w(8, seed), scheme).unwrap();
        arrays.insert(format!("{path}.weight"), weight);
        arrays.insert(format!("{path}.scales"), scales);
        arrays.extend(biases.map(|biases| (format!("{path}.biases"), biases)));
    };
    let (four, eight) =
        (Quantization::Affine { group_size: 64, bits: 4 }, Quantization::Affine { group_size: 64, bits: 8 });
    let mut arrays = HashMap::new();
    packed(&mut arrays, "mixed.0.up", four, 1);
    packed(&mut arrays, "mixed.1.up", eight, 2);
    packed(&mut arrays, "half.0.up", four, 3);
    arrays.insert("half.1.up.weight".to_string(), w(8, 4));
    arrays.insert("shapes.0.up.weight".to_string(), w(8, 5));
    arrays.insert("shapes.1.up.weight".to_string(), w(4, 6));
    arrays.insert("bias.0.up.weight".to_string(), w(8, 7));
    arrays.insert("bias.1.up.weight".to_string(), w(8, 8));
    arrays.insert("bias.1.up.bias".to_string(), Array::zeros(&[8], Dtype::Float32).unwrap());
    arrays.insert("stack.0.up.weight".to_string(), Array::zeros(&[2, 8, 64], Dtype::Float32).unwrap());
    let config = QuantizationConfig::uniform(four).with_layer("mixed.1.up", eight);
    let params = Params::new(arrays).with_quantization(config);
    let refused = |name: &str, count: i32| {
        let experts: Vec<Params> = (0..count).map(|e| params.sub(name).sub(e).sub("up")).collect();
        SwitchLinear::load_each(&experts).unwrap_err().message().to_string()
    };
    let mixed = refused("mixed", 2);
    assert!(mixed.contains("mixed.1.up is packed as Affine { group_size: 64, bits: 8 }, unlike mixed.0.up"), "{mixed}");
    assert!(refused("half", 2).contains("half.1.up is plain, unlike half.0.up"));
    assert!(refused("shapes", 2).contains("shapes.1.up has a weight of shape [4, 64], unlike shapes.0.up"));
    assert!(refused("bias", 2).contains("bias.1.up has a bias, unlike bias.0.up"));
    assert!(refused("stack", 1).contains("stack.0.up.weight has shape [2, 8, 64], not [outputs, inputs]"));
    assert!(refused("missing", 1).contains("the checkpoint has no array named missing.0.up.weight"));
    assert!(SwitchLinear::load_each(&[]).is_err());
}

/// A mixture-of-experts block as checkpoints have it: a plain router, a stack of quantized
/// experts, and a shared expert behind a gate. mlx-lm's `Qwen2MoeSparseMoeBlock`, written with
/// the helpers.
struct Block {
    router: Linear,
    experts: [SwitchLinear; 3],
    shared: [Linear; 3],
    shared_gate: Linear,
    per_token: i32,
}

/// How far a bfloat16 router score may be from the reference's: four units in the last place of
/// the largest scores, which are between an eighth and a quarter.
const SCORE_TOLERANCE_BFLOAT16: f32 = 4e-3;

const PROJECTIONS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

impl Block {
    /// The block the `moe_block` group of tools/make_reference.py describes, its weights made
    /// again from the formula and read the way a checkpoint's are: by path, each layer packed as
    /// the config says, the experts by its default and the others by entries of their own.
    fn load(shape: &Value, dtype: Dtype) -> Block {
        let int = |value: &Value| value.as_i64().unwrap() as i32;
        let (experts, hidden) = (int(&shape["experts"]), int(&shape["hidden"]));
        let mut arrays = HashMap::new();
        let mut entries = serde_json::Map::new();
        let router = &shape["router"];
        arrays.insert(
            "mlp.gate.weight".to_string(),
            small(&[experts, hidden], int(&router["seed"]) as u32, int(&router["shift"]), dtype),
        );
        let mut packed = |path: String, part: &Value, seed: &Value, lead: &[i32], inputs: i32| {
            let (bits, group) = (int(&part["bits"]), int(&part["group_size"]));
            let (weight, scales, biases) =
                packed_weights(lead, inputs, bits, group, int(seed) as u32, int(&part["shift"]), dtype);
            arrays.insert(format!("{path}.weight"), weight);
            arrays.insert(format!("{path}.scales"), scales);
            arrays.insert(format!("{path}.biases"), biases);
            entries.insert(path, serde_json::json!({"group_size": group, "bits": bits}));
        };
        for (part, inner, lead) in [("switch_mlp", "inner", Some(experts)), ("shared_expert", "shared", None)] {
            let inner = int(&shape[inner]);
            for (proj, (outputs, inputs)) in PROJECTIONS.iter().zip([(inner, hidden), (inner, hidden), (hidden, inner)])
            {
                let lead: Vec<i32> = lead.into_iter().chain([outputs]).collect();
                packed(format!("mlp.{part}.{proj}"), &shape[part], &shape[part]["seeds"][proj], &lead, inputs);
            }
        }
        let gate = &shape["shared_expert_gate"];
        packed("mlp.shared_expert_gate".to_string(), gate, &gate["seed"], &[1], hidden);

        // the config of a mixed-precision checkpoint: the experts' packing as the default, an
        // entry for every other layer, and the same again under the older key
        let experts_packing = &shape["switch_mlp"];
        for proj in PROJECTIONS {
            entries.remove(&format!("mlp.switch_mlp.{proj}"));
        }
        entries.insert("group_size".into(), experts_packing["group_size"].clone());
        entries.insert("bits".into(), experts_packing["bits"].clone());
        entries.insert("mode".into(), "affine".into());
        let config = serde_json::json!({"quantization": entries.clone(), "quantization_config": entries}).to_string();
        let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config).unwrap());
        let mlp = params.sub("mlp");
        let stack = |proj: &str| SwitchLinear::load(&mlp.sub("switch_mlp").sub(proj)).unwrap();
        let dense = |proj: &str| Linear::load(&mlp.sub("shared_expert").sub(proj)).unwrap();
        let block = Block {
            router: Linear::load(&mlp.sub("gate")).unwrap(),
            experts: PROJECTIONS.map(stack),
            shared: PROJECTIONS.map(dense),
            shared_gate: Linear::load(&mlp.sub("shared_expert_gate")).unwrap(),
            per_token: int(&shape["per_token"]),
        };
        params.finish().unwrap();
        block
    }

    /// The experts and weights of each token of `x`, `[..., hidden]`.
    fn route(&self, x: &Array) -> mlx_rt::moe::Routing {
        let scores = self.router.forward(x).unwrap().softmax_precise(-1).unwrap();
        top_k_route(&scores, self.per_token, false).unwrap()
    }

    /// The block's output for `x`, `[..., hidden]`, with the routing given, its pairs sorted by
    /// expert or not.
    fn forward(&self, x: &Array, experts: &Array, weights: &Array, sort: bool) -> Array {
        let silu = |g: &Array| g.mul(&g.sigmoid().unwrap()).unwrap();
        let [gate, up, down] = &self.experts;
        let glu = |x: &Array, idx: &Array, sorted: bool| {
            let h = silu(&gate.forward(x, idx, sorted).unwrap()).mul(&up.forward(x, idx, sorted).unwrap()).unwrap();
            down.forward(&h, idx, sorted).unwrap()
        };
        let x4 = x.expand_dims(-2).unwrap().expand_dims(-3).unwrap();
        let y = if sort {
            let sorted = sort_by_expert(experts).unwrap();
            sorted.unsort(&glu(&sorted.rows(&x4).unwrap(), &sorted.experts, true)).unwrap()
        } else {
            glu(&x4, experts, false)
        };
        let y = y.squeeze_axes(&[-2]).unwrap().mul(&weights.expand_dims(-1).unwrap()).unwrap();
        let y = y.sum(Some(-2), false).unwrap();
        let [gate, up, down] = &self.shared;
        let shared = down.forward(&silu(&gate.forward(x).unwrap()).mul(&up.forward(x).unwrap()).unwrap()).unwrap();
        y.add(&self.shared_gate.forward(x).unwrap().sigmoid().unwrap().mul(&shared).unwrap()).unwrap()
    }
}

#[test]
fn the_weights_made_by_formula_are_the_reference_s() {
    let reference = Reference::load("moe_block");
    assert_eq!(reference.listing["mlx_version"].as_str().unwrap(), version().unwrap());
    let count = 1 << 20;
    let at = Array::arange(0.0, count as f64, 257.0, Dtype::Int32).unwrap();
    let words = hashed(count, 7).take(&at, 0).unwrap();
    assert_eq!(u32s(&words), u32s(reference.arrays.get("check_hashed").unwrap()));
    // not all alike
    let mut distinct = u32s(&words);
    distinct.sort();
    distinct.dedup();
    assert!(distinct.len() > 4000);
    let values = small(&[count as i32], 7, 6, Dtype::Bfloat16).take(&at, 0).unwrap();
    let python = reference.arrays.get("check_small").unwrap();
    assert_eq!(values.dtype(), python.dtype());
    let f32s = |a: &Array| a.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    assert_eq!(f32s(&values), f32s(python));
}

/// 256 experts of 2048 to 512 to 2048 features in 3 bits, 8 per token, a shared expert in 8 bits
/// in groups of 128: three sequences of eight tokens and three of one, in float32 and bfloat16,
/// each with its pairs sorted by expert and unsorted. The reference took tokens whose 8th score
/// is well above the 9th in both types, so the experts routed to here are its experts.
#[test]
fn a_block_of_a_large_checkpoint_s_shapes_matches_mlx_lm() {
    let reference = Reference::load("moe_block");
    let mut seen = Vec::new();
    for dtype in [Dtype::Float32, Dtype::Bfloat16] {
        let name = if dtype == Dtype::Float32 { "float32" } else { "bfloat16" };
        let cases: Vec<Case<'_>> = reference.cases("moe_block").into_iter().filter(|c| c.dtype == name).collect();
        let shape = &cases[0].params["block"];
        let block = Block::load(shape, dtype);
        assert_eq!(block.experts[0].experts(), 256);
        assert_eq!(block.experts[0].quantization(), Some(Quantization::Affine { group_size: 64, bits: 3 }));
        assert_eq!(block.shared[2].quantization(), Some(Quantization::Affine { group_size: 128, bits: 8 }));
        assert_eq!(block.shared_gate.quantization(), Some(Quantization::Affine { group_size: 64, bits: 8 }));
        assert_eq!(block.router.quantization(), None);
        // The outputs are of the order of ten. In float32 they are sums of 2048 products, computed
        // in another order than the CPU's; in bfloat16 every layer's result is rounded to 8 bits.
        let tolerance = if dtype == Dtype::Float32 { 1e-4 } else { 0.25 };
        // A score is a softmax of sums of 2048 products. In float32 the sums are exact (the
        // inputs and the router are whole multiples of powers of two); in bfloat16 the GPU's sums
        // are a unit or two in the last place from the CPU's, a hundredth of a score each.
        let score_tolerance = if dtype == Dtype::Float32 { 1e-6 } else { SCORE_TOLERANCE_BFLOAT16 };
        let int = |value: &Value| value.as_i64().unwrap() as i32;
        let inputs = &shape["x"];
        let pool = small(
            &[int(&inputs["pool"]), int(&shape["hidden"])],
            int(&inputs["seed"]) as u32,
            int(&inputs["shift"]),
            dtype,
        );
        for case in cases {
            let dims: Vec<i32> = case.params["shape"].as_array().unwrap().iter().map(int).collect();
            let rows: Vec<i32> = case.params["rows"].as_array().unwrap().iter().map(int).collect();
            let x =
                pool.take(&Array::from_i32(&rows, &[rows.len() as i32]).unwrap(), 0).unwrap().reshape(&dims).unwrap();
            let (experts, weights) = (case.array("experts"), case.array("weights"));
            assert_eq!(experts.shape(), [dims[0], dims[1], 8]);
            // The same experts with the same weights: in the reference the last score taken of
            // every token is an eighth of itself or more above the first one left.
            let clear = inputs["clear"].as_f64().unwrap() as f32;
            assert!(clear >= 0.125 && case.float("gap") >= clear, "{}: a gap of {}", case.name, case.float("gap"));
            let route = block.route(&x);
            assert_eq!(route.weights.dtype(), Some(dtype));
            let (ours, python) = (pairs(&route.experts, &route.weights), pairs(experts, weights));
            assert_eq!(ours.len(), (dims[0] * dims[1]) as usize);
            let mut score_apart = 0f32;
            for (row, (a, b)) in ours.iter().zip(&python).enumerate() {
                let experts = |row: &[(u32, f32)]| row.iter().map(|p| p.0).collect::<Vec<_>>();
                assert_eq!(experts(a), experts(b), "{} token {row}", case.name);
                score_apart = a.iter().zip(b).map(|(x, y)| (x.1 - y.1).abs()).fold(score_apart, f32::max);
            }
            println!(
                "moe block | {} | scores from the reference {score_apart:e} | allowed {score_tolerance:e}",
                case.name
            );
            assert!(score_apart <= score_tolerance, "{}: scores off by {score_apart}", case.name);
            let sorted = block.forward(&x, experts, weights, true);
            let unsorted = block.forward(&x, experts, weights, false);
            case.compare("output", &sorted, tolerance);
            case.compare("output", &unsorted, tolerance);
            let apart = case.worst("output", &sorted).max(case.worst("output", &unsorted));
            let between =
                sorted.astype(Dtype::Float32).unwrap().sub(&unsorted.astype(Dtype::Float32).unwrap()).unwrap();
            let between = between.abs().unwrap().max(None, false).unwrap().item_f32().unwrap();
            let size = case.array("output").astype(Dtype::Float32).unwrap().abs().unwrap().max(None, false).unwrap();
            println!(
                "moe block | {} | largest output {:.2} | from the reference {apart:e} | sorted against unsorted {between:e}",
                case.name,
                size.item_f32().unwrap()
            );
            assert!(between <= tolerance, "{}: sorted and unsorted differ by {between}", case.name);
            seen.push((name, dims[1]));
        }
    }
    assert_eq!(seen, [("float32", 8), ("float32", 1), ("bfloat16", 8), ("bfloat16", 1)]);
}
