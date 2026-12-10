//! Adapters beside a layer, against mlx-lm's `LoRALinear` and `DoRALinear` (the `lora` group of
//! tools/make_reference.py): one adapter for every row, rows with different adapters and with
//! none, adapter directories as mlx-lm writes them and in PEFT's layout, and what is refused.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use mlx_rt::lora::{AdaptedLinear, Adapter, AdapterRef, AdapterRows, AdapterSet};
use mlx_rt::{
    load_safetensors, random, save_safetensors, Array, Dtype, Linear, Params, Quantization, QuantizationConfig,
};

mod support;

use support::{Case, Reference};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference/lora");

fn has(case: &Case<'_>, role: &str) -> Option<Array> {
    case.reference.arrays.get(&format!("{}.{role}", case.name)).cloned()
}

/// The layer of a case, plain or packed as its parameters say.
fn base(case: &Case<'_>) -> Linear {
    let weight = case.array("weight").clone();
    match case.params["bits"].as_i64() {
        Some(bits) => {
            let scheme = Quantization::Affine { group_size: case.int("group_size"), bits: bits as i32 };
            Linear::quantized(weight, case.array("scales").clone(), has(case, "biases"), has(case, "bias"), scheme)
                .unwrap()
        }
        None => Linear::new(weight, has(case, "bias")),
    }
}

/// The adapter whose arrays a case has under `prefix`, for the layer `layer`.
fn adapter(case: &Case<'_>, prefix: &str, key: u8, scale: f32) -> Adapter {
    let array = |leaf: &str| case.array(&format!("{prefix}{leaf}")).clone();
    let empty = Adapter::new([key; 16]);
    match has(case, &format!("{prefix}m")) {
        Some(m) => empty.dora("layer", array("lora_a"), array("lora_b"), m, scale).unwrap(),
        None => empty.lora("layer", array("lora_a"), array("lora_b"), scale).unwrap(),
    }
}

fn floats(array: &Array) -> Vec<f32> {
    array.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap()
}

/// Requires `got` to be `expected` within `relative` of the largest expected value (or of one).
fn close(what: &str, got: &Array, expected: &Array, relative: f32) {
    assert_eq!(got.shape(), expected.shape(), "{what}");
    assert_eq!(got.dtype(), expected.dtype(), "{what}");
    let (got, expected) = (floats(got), floats(expected));
    let largest = expected.iter().fold(1f32, |m, v| m.max(v.abs()));
    let worst = got.iter().zip(&expected).fold(0f32, |m, (g, e)| m.max((g - e).abs()));
    println!("parity | {what} | {:e} | {worst:e}", relative * largest);
    // written so that a NaN fails
    assert!(worst <= relative * largest, "{what} is off by {worst}, more than {}", relative * largest);
}

/// Requires the two arrays to hold the same bits.
fn same_bits(what: &str, got: &Array, expected: &Array) {
    assert_eq!(got.shape(), expected.shape(), "{what}");
    assert_eq!(got.dtype(), expected.dtype(), "{what}");
    let bits = |array: &Array| floats(array).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(got), bits(expected), "{what}");
}

/// How far the library on the GPU may be from mlx-lm on the CPU, relative to the largest value.
fn relative(case: &Case<'_>) -> f32 {
    match case.dtype {
        "float32" => 5e-5,
        "bfloat16" => 2e-2,
        other => panic!("{}: no tolerance for {other}", case.name),
    }
}

#[test]
fn one_adapter_for_every_row_is_mlx_lms_layer() {
    let reference = Reference::load("lora");
    for case in reference.cases("adapted_linear") {
        let set = AdapterSet::new();
        let plain = base(&case);
        let layer = set.linear("layer", base(&case)).unwrap();
        let loaded = set.insert(adapter(&case, "", 1, case.float("scale"))).unwrap();
        let (x, x3) = (case.array("x"), case.array("x3"));
        let rows = set.rows(&[Some(loaded.id()); 5]).unwrap();
        close(
            &format!("{}.output", case.name),
            &layer.forward(x, &rows).unwrap(),
            case.array("output"),
            relative(&case),
        );
        // [sequences, length, inputs], an adapter per sequence
        let rows = set.rows(&[Some(loaded.id()), Some(loaded.id())]).unwrap();
        close(
            &format!("{}.output3", case.name),
            &layer.forward(x3, &rows).unwrap(),
            case.array("output3"),
            relative(&case),
        );
        // without an adapter: the layer, to the bit, whether or not adapters are loaded
        let none = layer.forward(x, &AdapterRows::none()).unwrap();
        close(&format!("{}.plain", case.name), &none, case.array("plain"), relative(&case));
        same_bits(case.name, &none, &plain.forward(x).unwrap());
        assert!(set.rows(&[None; 5]).unwrap().is_none());
    }
}

/// The set, the layer and the adapters of a `mixed_rows` case.
fn mixed(case: &Case<'_>) -> (AdapterSet, AdaptedLinear, Vec<AdapterRef>) {
    let set = AdapterSet::new();
    let layer = set.linear("layer", base(case)).unwrap();
    let adapters = case.params["adapters"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, kind)| {
            let made = adapter(case, &format!("adapters.{i}."), i as u8, kind["scale"].as_f64().unwrap() as f32);
            assert_eq!(made.rank("layer"), Some(kind["rank"].as_i64().unwrap() as i32));
            assert_eq!(made.is_dora("layer"), kind["dora"].as_bool());
            set.insert(made).unwrap()
        })
        .collect();
    (set, layer, adapters)
}

fn picks(case: &Case<'_>, param: &str, adapters: &[AdapterRef]) -> Vec<Option<u32>> {
    case.params[param]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| usize::try_from(a.as_i64().unwrap()).ok().map(|a| adapters[a].id()))
        .collect()
}

/// The ways a test runs the rows of a pass ([`AdapterSet::set_vector_rows`]): never as vectors
/// (each adapter's rows together), as vectors where an adapter has one row and together where it
/// has more, and always as vectors.
const WAYS: [usize; 3] = [0, 1, usize::MAX];

#[test]
fn rows_with_different_adapters_are_what_each_gets_alone() {
    let reference = Reference::load("lora");
    for case in reference.cases("mixed_rows") {
        let (set, layer, adapters) = mixed(&case);
        let plain = base(&case);
        let tolerance = relative(&case);
        for ways in WAYS {
            set.set_vector_rows(ways);
            assert_eq!(set.vector_rows(), ways);
            let name = format!("{} (vectors up to {ways} rows)", case.name);
            let x = case.array("x");
            let of_row = picks(&case, "rows", &adapters);
            let got = layer.forward(x, &set.rows(&of_row).unwrap()).unwrap();
            // every row as mlx-lm's layer of its adapter gives it alone
            close(&format!("{name}.output"), &got, case.array("output"), tolerance);
            let unadapted = plain.forward(x).unwrap();
            for (row, pick) in of_row.iter().enumerate() {
                let r = row as i32..row as i32 + 1;
                let (got_row, x_row) = (got.range(0, r.clone()).unwrap(), x.range(0, r.clone()).unwrap());
                match pick {
                    // a row without an adapter: the bits of the layer without adapters
                    None => same_bits(&format!("{name} row {row}"), &got_row, &unadapted.range(0, r).unwrap()),
                    // and a row with one: what this library gives the row alone
                    Some(_) => {
                        let alone = layer.forward(&x_row, &set.rows(&[*pick]).unwrap()).unwrap();
                        close(&format!("{name} row {row} alone"), &got_row, &alone, tolerance);
                    }
                }
            }
            // sequences of several positions, an adapter per sequence
            let x3 = case.array("x3");
            let of_sequence = picks(&case, "sequences", &adapters);
            let got = layer.forward(x3, &set.rows(&of_sequence).unwrap()).unwrap();
            close(&format!("{name}.output3"), &got, case.array("output3"), tolerance);
            let unadapted = plain.forward(x3).unwrap();
            for (row, pick) in of_sequence.iter().enumerate() {
                if pick.is_none() {
                    let r = row as i32..row as i32 + 1;
                    same_bits(&name, &got.range(0, r.clone()).unwrap(), &unadapted.range(0, r).unwrap());
                }
            }
            // sequences of one position: rows as vectors where the rows are few
            let x31 = x.reshape(&[-1, 1, x.shape()[1]]).unwrap();
            let got = layer.forward(&x31, &set.rows(&of_row).unwrap()).unwrap();
            let expected = case.array("output").expand_dims(1).unwrap();
            close(&format!("{name}.output, rows of one position"), &got, &expected, tolerance);

            // the other ways the rows can lie: every row with an adapter of one kind, in the order
            // of the stack and not; every row with an adapter, of several kinds; one adapted row
            let id = |a: usize| Some(adapters[a].id());
            let layouts: [Vec<Option<u32>>; 5] = [
                vec![id(1), id(1), id(2), id(2), id(2)],
                vec![id(2), id(1), id(2), id(1), id(1)],
                vec![id(3), id(0), id(5), id(4), id(1)],
                vec![None, None, id(4), None, None],
                vec![id(0), id(0), id(0), id(0), id(0)],
            ];
            let x = x.range(0, 0..5).unwrap();
            for layout in layouts {
                let got = layer.forward(&x, &set.rows(&layout).unwrap()).unwrap();
                for (row, pick) in layout.iter().enumerate() {
                    let r = row as i32..row as i32 + 1;
                    let alone = layer.forward(&x.range(0, r.clone()).unwrap(), &set.rows(&[*pick]).unwrap()).unwrap();
                    close(&format!("{name} {layout:?} row {row}"), &got.range(0, r).unwrap(), &alone, tolerance);
                }
            }
        }
    }
}

#[test]
fn rows_as_vectors_give_what_rows_together_give() {
    // the two ways of multiplying the rows of a pass, against each other and against mlx-lm, over
    // batches of every kind of adapter and of none: what changes is the order of the sums
    let reference = Reference::load("lora");
    for case in reference.cases("mixed_rows") {
        let (set, layer, adapters) = mixed(&case);
        let plain = base(&case);
        let x = case.array("x");
        let of_row = picks(&case, "rows", &adapters);
        let mut outputs = Vec::new();
        for ways in WAYS {
            set.set_vector_rows(ways);
            outputs.push(layer.forward(x, &set.rows(&of_row).unwrap()).unwrap());
        }
        for (ways, got) in WAYS.iter().zip(&outputs) {
            let name = format!("{} (vectors up to {ways} rows)", case.name);
            close(&format!("{name}.output"), got, case.array("output"), relative(&case));
            close(&format!("{name} against the rows together"), got, &outputs[0], relative(&case));
        }
        // rows without an adapter: the layer's bits whichever way the others go
        let unadapted = plain.forward(x).unwrap();
        for (row, pick) in of_row.iter().enumerate() {
            if pick.is_none() {
                let r = row as i32..row as i32 + 1;
                for got in &outputs {
                    same_bits(case.name, &got.range(0, r.clone()).unwrap(), &unadapted.range(0, r.clone()).unwrap());
                }
            }
        }
    }
}

/// `x @ W^T + b + scale * (x @ a) @ b`, by plain operations, as mlx-lm's `LoRALinear` computes it.
fn lora_by_hand(base: &Linear, a: &Array, b: &Array, scale: f32, x: &Array) -> Array {
    let low = x.matmul(a).unwrap().matmul(b).unwrap().mul_scalar(scale).unwrap();
    base.forward(x).unwrap().add(&low.astype(x.dtype().unwrap()).unwrap()).unwrap()
}

#[test]
fn a_prompt_and_decoding_rows_in_one_pass_are_each_their_adapters() {
    // A step as a batcher makes it: rows of sequences being decoded, each on an adapter of its own
    // (of two ranks) or on none, and a prompt's piece of 40 rows on one adapter. By default the
    // decoding rows go as vectors and the prompt's rows together, in the same pass.
    let (inputs, outputs) = (48, 40);
    let weight = normal(&[outputs, inputs], 11).mul_scalar(0.25).unwrap();
    let bias = normal(&[outputs], 12);
    let matrices: Vec<(Array, Array, f32)> = [4, 4, 8, 8, 4]
        .into_iter()
        .enumerate()
        .map(|(i, rank)| {
            let a = normal(&[inputs, rank], 20 + i as u64).mul_scalar(0.25).unwrap();
            let b = normal(&[rank, outputs], 30 + i as u64).mul_scalar(0.25).unwrap();
            (a, b, 0.5 + i as f32)
        })
        .collect();
    for dtype in [Dtype::Float32, Dtype::Bfloat16] {
        let set = AdapterSet::new();
        let plain = Linear::new(weight.astype(dtype).unwrap(), Some(bias.astype(dtype).unwrap()));
        let layer = set.linear("layer", plain.clone()).unwrap();
        let loaded: Vec<AdapterRef> = matrices
            .iter()
            .enumerate()
            .map(|(i, (a, b, scale))| {
                set.insert(Adapter::new([i as u8; 16]).lora("layer", a.clone(), b.clone(), *scale).unwrap()).unwrap()
            })
            .collect();
        // decoding rows 0 to 5, then the prompt's piece on adapter 4
        let mut of_row: Vec<Option<usize>> = vec![Some(0), Some(2), None, Some(1), Some(3), Some(0)];
        of_row.extend(std::iter::repeat_n(Some(4), 40));
        let ids: Vec<Option<u32>> = of_row.iter().map(|a| a.map(|a| loaded[a].id())).collect();
        let x = normal(&[of_row.len() as i32, inputs], 13).astype(dtype).unwrap();
        let tolerance = if dtype == Dtype::Float32 { 5e-5 } else { 2e-2 };
        let unadapted = plain.forward(&x).unwrap();
        let mut got_by_ways = Vec::new();
        for ways in [mlx_rt::lora::VECTOR_ROWS, 0, usize::MAX] {
            set.set_vector_rows(ways);
            let got = layer.forward(&x, &set.rows(&ids).unwrap()).unwrap();
            for (row, pick) in of_row.iter().enumerate() {
                let r = row as i32..row as i32 + 1;
                let what = format!("{dtype:?}, vectors up to {ways} rows, row {row}");
                match pick {
                    Some(a) => {
                        let (lora_a, lora_b, scale) = &matrices[*a];
                        let expected = lora_by_hand(&plain, lora_a, lora_b, *scale, &x.range(0, r.clone()).unwrap());
                        close(&what, &got.range(0, r).unwrap(), &expected, tolerance);
                    }
                    None => same_bits(&what, &got.range(0, r.clone()).unwrap(), &unadapted.range(0, r).unwrap()),
                }
            }
            got_by_ways.push(got);
        }
        close(
            &format!("{dtype:?}: the default against the rows together"),
            &got_by_ways[0],
            &got_by_ways[1],
            tolerance,
        );
        close(
            &format!("{dtype:?}: all as vectors against the rows together"),
            &got_by_ways[2],
            &got_by_ways[1],
            tolerance,
        );
    }
}

#[test]
fn adapters_are_removed_when_nothing_uses_them() {
    let reference = Reference::load("lora");
    let case = reference.cases("mixed_rows").into_iter().find(|c| c.name == "mixed_plain_float32").unwrap();
    let (set, layer, mut adapters) = mixed(&case);
    let x = case.array("x").range(0, 0..4).unwrap();
    // adapters 1 and 2 in the arrays of the LoRA adapters, 4 in those of DoRA; 2 goes
    let kept = [Some(adapters[1].id()), None, Some(adapters[4].id()), Some(adapters[1].id())];
    let before = layer.forward(&x, &set.rows(&kept).unwrap()).unwrap();
    before.eval().unwrap();
    // 64 inputs, 24 outputs, float32: the matrices and a scale, and for DoRA a float32 per output
    assert_eq!(set.bytes_of(&adapters[1]), Some(4 * (64 + 24) * 4 + 4));
    assert_eq!(set.bytes_of(&adapters[4]), Some(8 * (64 + 24) * 4 + 4 + 24 * 4));
    let total = set.bytes();
    assert!(set.held().unwrap() >= total);

    let gone = adapters.remove(2);
    let (id, bytes) = (gone.id(), set.bytes_of(&gone).unwrap());
    // a copy is still out, as a running request holds one: nothing is released, and it still works
    let held_by_request = gone.clone();
    assert!(!set.remove(gone).unwrap());
    assert_eq!(set.len(), 6);
    let with_removed = layer.forward(&x, &set.rows(&[Some(id), None, None, Some(id)]).unwrap()).unwrap();
    with_removed.eval().unwrap();
    // the last copy gone: released at the next rows
    drop(held_by_request);
    let after = layer.forward(&x, &set.rows(&kept).unwrap()).unwrap();
    assert_eq!((set.len(), set.bytes()), (5, total - bytes));
    same_bits("after a removal", &after, &before);
    let error = set.rows(&[Some(id)]).unwrap_err();
    assert!(error.message().contains(&format!("adapter {id} is not loaded")), "{error}");
    // every adapter removed: the layer alone
    for adapter in adapters {
        assert!(set.remove(adapter).unwrap());
    }
    assert!(set.is_empty());
    assert_eq!(set.bytes(), 0);
}

/// The model of the `adapter_directory` cases: three blocks, `x + v_proj(tanh(q_proj(x)))`.
struct Tiny {
    blocks: Vec<(AdaptedLinear, AdaptedLinear)>,
}

impl Tiny {
    fn new(case: &Case<'_>, set: &AdapterSet) -> Tiny {
        let prefix = format!("{}.model.", case.name);
        let arrays: HashMap<String, Array> = case
            .reference
            .arrays
            .iter()
            .filter_map(|(name, array)| Some((name.strip_prefix(&prefix)?.to_string(), array.clone())))
            .collect();
        let mut params = Params::new(arrays);
        if case.flag("quantized") {
            params =
                params.with_quantization(QuantizationConfig::uniform(Quantization::Affine { group_size: 32, bits: 4 }));
        }
        let blocks = (0..3)
            .map(|index| {
                let layer = |name: &str| {
                    let sub = params.sub("layers").sub(index).sub(name);
                    set.linear(sub.path(), Linear::load(&sub).unwrap()).unwrap()
                };
                (layer("q_proj"), layer("v_proj"))
            })
            .collect();
        params.finish().unwrap();
        Tiny { blocks }
    }

    fn forward(&self, x: &Array, rows: &AdapterRows) -> Array {
        let mut x = x.clone();
        for (q_proj, v_proj) in &self.blocks {
            let mixed = v_proj.forward(&q_proj.forward(&x, rows).unwrap().tanh().unwrap(), rows).unwrap();
            x = x.add(&mixed).unwrap();
        }
        x
    }
}

#[test]
fn adapter_directories_of_mlx_lm_and_of_peft_load() {
    let reference = Reference::load("lora");
    let mut keys = Vec::new();
    for case in reference.cases("adapter_directory") {
        let set = AdapterSet::new();
        let model = Tiny::new(&case, &set);
        let x = case.array("x");
        close(
            &format!("{}.plain", case.name),
            &model.forward(x, &AdapterRows::none()),
            case.array("plain"),
            relative(&case),
        );

        let adapter = Adapter::from_dir(format!("{DIR}/{}", case.name)).unwrap();
        let modules: Vec<String> =
            case.params["modules"].as_array().unwrap().iter().map(|m| m.as_str().unwrap().to_string()).collect();
        assert_eq!(adapter.modules(), modules, "{}", case.name);
        for module in &modules {
            assert_eq!(adapter.rank(module), Some(case.int("rank")));
            assert_eq!(adapter.scale(module), Some(case.float("scale")));
            assert_eq!(adapter.is_dora(module), Some(case.params["kind"] == "dora"));
        }
        // the same files, the same key; other files, another
        let key = adapter.key();
        assert_eq!(key, Adapter::from_mlx_lm_dir(format!("{DIR}/{}", case.name)).unwrap().key());
        assert!(!keys.contains(&key));
        keys.push(key);

        let loaded = set.insert(adapter).unwrap();
        assert_eq!(loaded.key(), key);
        let rows = set.rows(&[Some(loaded.id()); 4]).unwrap();
        // what the model gives after mlx-lm's load_adapters
        close(&format!("{}.output", case.name), &model.forward(x, &rows), case.array("output"), relative(&case));

        // the same adapter in PEFT's layout: the same output, beside the first in one batch
        let peft = Adapter::from_peft_dir(format!("{DIR}/{}_peft", case.name)).unwrap();
        assert_eq!(peft.modules(), modules);
        assert_eq!(peft.scale(&modules[0]), Some(case.float("scale")));
        assert_ne!(peft.key(), key);
        let peft = set.insert(Adapter::from_dir(format!("{DIR}/{}_peft", case.name)).unwrap()).unwrap();
        let rows = set.rows(&[Some(peft.id()), None, Some(loaded.id()), Some(peft.id())]).unwrap();
        let got = model.forward(x, &rows);
        for row in [0, 2, 3] {
            let r = row..row + 1;
            close(
                &format!("{}_peft row {row}", case.name),
                &got.range(0, r.clone()).unwrap(),
                &case.array("output").range(0, r).unwrap(),
                relative(&case),
            );
        }
        close(
            &format!("{}_peft row 1", case.name),
            &got.range(0, 1..2).unwrap(),
            &case.array("plain").range(0, 1..2).unwrap(),
            relative(&case),
        );

        // a model whose layers are named otherwise: an error that names the array, and renamed
        let elsewhere = AdapterSet::new();
        let prefixed = set_with_prefix(&case, &elsewhere);
        let adapter = Adapter::from_dir(format!("{DIR}/{}", case.name)).unwrap();
        let error = elsewhere.insert(adapter).unwrap_err();
        let first = &modules[0];
        assert!(
            error.message().contains(&format!("{first}.lora_a: {first} is not an adapted layer of the model")),
            "{error}"
        );
        assert!(error.message().contains(&format!("it has body.{first}")), "{error}");
        assert!(elsewhere.is_empty());
        let adapter =
            Adapter::from_dir(format!("{DIR}/{}", case.name)).unwrap().rename(|path| format!("body.{path}")).unwrap();
        let loaded = elsewhere.insert(adapter).unwrap();
        let rows = elsewhere.rows(&[Some(loaded.id()); 4]).unwrap();
        close(&format!("{} renamed", case.name), &prefixed.forward(x, &rows), case.array("output"), relative(&case));
    }
}

/// [`Tiny`] with its layers under `body.`.
fn set_with_prefix(case: &Case<'_>, set: &AdapterSet) -> Tiny {
    let inner = AdapterSet::new();
    let model = Tiny::new(case, &inner);
    let blocks = model
        .blocks
        .iter()
        .enumerate()
        .map(|(index, (q_proj, v_proj))| {
            let layer = |name: &str, layer: &AdaptedLinear| {
                set.linear(&format!("body.layers.{index}.{name}"), layer.base().clone()).unwrap()
            };
            (layer("q_proj", q_proj), layer("v_proj", v_proj))
        })
        .collect();
    Tiny { blocks }
}

fn normal(shape: &[i32], seed: u64) -> Array {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed).unwrap())).unwrap()
}

/// A directory of its own for a test's files.
fn scratch(name: &str) -> PathBuf {
    let dir = scratch_root().join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Where a run of the tests keeps its files; removed at the end of the test that writes them,
/// after the arrays read from them were evaluated.
fn scratch_root() -> PathBuf {
    std::env::temp_dir().join(format!("mlx-rt-lora-{}", std::process::id()))
}

fn write(dir: &Path, file: &str, config: &str, arrays: &[(&str, Array)]) {
    let arrays: HashMap<String, Array> = arrays.iter().map(|(name, array)| (name.to_string(), array.clone())).collect();
    save_safetensors(dir.join(file), &arrays, &HashMap::new()).unwrap();
    std::fs::write(dir.join("adapter_config.json"), config).unwrap();
}

#[test]
fn what_does_not_fit_is_an_error_that_names_the_array() {
    let set = AdapterSet::new();
    // 8 inputs, 6 outputs
    let layer = set.linear("blocks.0.proj", Linear::new(normal(&[6, 8], 1), None)).unwrap();
    assert!(set.linear("blocks.0.proj", Linear::new(normal(&[6, 8], 1), None)).is_err());
    let (a, b) = (normal(&[8, 2], 2), normal(&[2, 6], 3));
    let message = |result: mlx_rt::Result<Adapter>| result.unwrap_err().message().to_string();
    let inserted = |adapter: Adapter| set.insert(adapter).unwrap_err().message().to_string();

    // the two matrices of a layer disagree on the rank
    let error = message(Adapter::new([0; 16]).lora("blocks.0.proj", a.clone(), normal(&[3, 6], 4), 1.0));
    assert!(error.contains("blocks.0.proj.lora_a has shape [8, 2]"), "{error}");
    assert!(error.contains("blocks.0.proj.lora_b has shape [3, 6]: ranks 2 and 3"), "{error}");
    // matrices for a stack of experts, magnitudes of another length
    let error = message(Adapter::new([0; 16]).lora("blocks.0.proj", normal(&[4, 2, 8], 4), b.clone(), 1.0));
    assert!(error.contains("blocks.0.proj.lora_a has shape [4, 2, 8], not [inputs, rank]"), "{error}");
    let error = message(Adapter::new([0; 16]).dora("blocks.0.proj", a.clone(), b.clone(), normal(&[5], 4), 1.0));
    assert!(error.contains("blocks.0.proj.m has shape [5], not [6]"), "{error}");
    // arrays that are not floating-point numbers
    let whole = |array: &Array| array.astype(Dtype::Int32).unwrap();
    let error = message(Adapter::new([0; 16]).lora("blocks.0.proj", whole(&a), b.clone(), 1.0));
    assert!(error.contains("blocks.0.proj.lora_a has element type Int32"), "{error}");
    let error = message(Adapter::new([0; 16]).lora("blocks.0.proj", a.clone(), whole(&b), 1.0));
    assert!(error.contains("blocks.0.proj.lora_b has element type Int32"), "{error}");
    let error =
        message(Adapter::new([0; 16]).dora("blocks.0.proj", a.clone(), b.clone(), whole(&normal(&[6], 4)), 1.0));
    assert!(error.contains("blocks.0.proj.m has element type Int32"), "{error}");

    // a layer the model does not have
    let error = inserted(Adapter::new([0; 16]).lora("blocks.1.proj", a.clone(), b.clone(), 1.0).unwrap());
    assert!(error.contains("blocks.1.proj.lora_a: blocks.1.proj is not an adapted layer of the model"), "{error}");
    // matrices for a layer of other sizes
    let error = inserted(Adapter::new([0; 16]).lora("blocks.0.proj", normal(&[16, 2], 4), b.clone(), 1.0).unwrap());
    assert!(error.contains("blocks.0.proj.lora_a has shape [16, 2], not [8, rank] for a layer of 8 inputs"), "{error}");
    let error = inserted(Adapter::new([0; 16]).lora("blocks.0.proj", a.clone(), normal(&[2, 5], 4), 1.0).unwrap());
    assert!(error.contains("blocks.0.proj.lora_b has shape [2, 5], not [rank, 6] for a layer of 6 outputs"), "{error}");
    // matrices with an infinity or a NaN
    let infinite = a.mul_scalar(f32::INFINITY).unwrap();
    let error = inserted(Adapter::new([0; 16]).lora("blocks.0.proj", infinite, b.clone(), 1.0).unwrap());
    assert!(error.contains("blocks.0.proj.lora_a or blocks.0.proj.lora_b has values that are not finite"), "{error}");
    let nan = b.mul_scalar(f32::NAN).unwrap();
    let error = inserted(Adapter::new([0; 16]).lora("blocks.0.proj", a.clone(), nan, 1.0).unwrap());
    assert!(error.contains("has values that are not finite"), "{error}");
    // nothing was loaded by any of them
    assert!(set.is_empty());
    let x = normal(&[3, 8], 5);
    let loaded = set.insert(Adapter::new([0; 16]).lora("blocks.0.proj", a.clone(), b.clone(), 1.0).unwrap()).unwrap();
    // rows that are not the rows of x, an adapter that was never loaded
    let rows = set.rows(&[Some(loaded.id()), None]).unwrap();
    let error = layer.forward(&x, &rows).unwrap_err();
    assert!(error.message().contains("x of shape [3, 8] for 2 rows"), "{error}");
    assert!(set.rows(&[Some(u32::MAX)]).unwrap_err().message().contains("is not loaded"));
    // the adapter of another model's set, the first of each: it is not this set's, whatever its
    // number, and this set's is not the other's
    let other = AdapterSet::new();
    let _same_path = other.linear("blocks.0.proj", Linear::new(normal(&[6, 8], 1), None)).unwrap();
    let foreign =
        other.insert(Adapter::new([1; 16]).lora("blocks.0.proj", a.clone(), b.clone(), 2.0).unwrap()).unwrap();
    assert_ne!(foreign.id(), loaded.id());
    let error = set.rows(&[None, Some(foreign.id())]).unwrap_err();
    assert!(error.message().contains(&format!("adapter {} is not loaded", foreign.id())), "{error}");
    assert!(other.rows(&[Some(loaded.id())]).is_err());
    assert_eq!(other.bytes_of(&loaded), None);
    assert!(other.remove(loaded.clone()).unwrap_err().message().contains("is not loaded in this set"));
    // layers come before adapters
    assert!(set.linear("blocks.1.proj", Linear::new(normal(&[6, 8], 1), None)).is_err());

    // directories
    let lora =
        r#"{"fine_tune_type": "lora", "num_layers": 1, "lora_parameters": {"rank": 2, "scale": 3.0, "dropout": 0.0}}"#;
    let from = |name: &str, config: &str, arrays: &[(&str, Array)]| {
        let dir = scratch(name);
        write(&dir, "adapters.safetensors", config, arrays);
        Adapter::from_dir(&dir)
    };
    let good = [("blocks.0.proj.lora_a", a.clone()), ("blocks.0.proj.lora_b", b.clone())];
    let adapter = from("good", lora, &good).unwrap();
    assert_eq!((adapter.rank("blocks.0.proj"), adapter.scale("blocks.0.proj")), (Some(2), Some(3.0)));
    // an array that is not an adapter's: a whole weight
    let error =
        message(from("stray", lora, &[good[0].clone(), good[1].clone(), ("blocks.0.proj.weight", normal(&[6, 8], 1))]));
    assert!(error.contains("blocks.0.proj.weight") && error.contains("is not an array of an adapter"), "{error}");
    let error = message(from("half", lora, &good[..1]));
    assert!(error.contains("has no blocks.0.proj.lora_b"), "{error}");
    let error =
        message(from("magnitudes", lora, &[good[0].clone(), good[1].clone(), ("blocks.0.proj.m", normal(&[6], 1))]));
    assert!(error.contains("blocks.0.proj.m") && error.contains("fine_tune_type is lora"), "{error}");
    let dora = lora.replace("\"lora\"", "\"dora\"");
    let error = message(from("no-magnitudes", &dora, &good));
    assert!(error.contains("has no blocks.0.proj.m, and fine_tune_type is dora"), "{error}");
    let error = message(from("rank", &lora.replace("\"rank\": 2", "\"rank\": 8"), &good));
    assert!(
        error.contains("blocks.0.proj.lora_a has shape [8, 2], rank 2, and adapter_config.json gives rank 8"),
        "{error}"
    );
    let error = message(from("full", &lora.replace("\"lora\"", "\"full\""), &good));
    assert!(error.contains("fine_tune_type is full"), "{error}");
    let error = message(from("alpha", r#"{"lora_parameters": {"rank": 2, "alpha": 16}}"#, &good));
    assert!(error.contains("has no lora_parameters.scale"), "{error}");
    let empty = scratch("empty");
    assert!(message(Adapter::from_dir(&empty)).contains("has neither adapters.safetensors"));

    // PEFT's layout: alpha over the rank, alpha over its root, an alpha of a layer's own
    let peft = |name: &str, config: &str, arrays: &[(&str, Array)]| {
        let dir = scratch(name);
        write(&dir, "adapter_model.safetensors", config, arrays);
        Adapter::from_dir(&dir)
    };
    let (pa, pb) = (normal(&[4, 8], 6), normal(&[6, 4], 7));
    let good = [
        ("base_model.model.blocks.0.proj.lora_A.weight", pa.clone()),
        ("base_model.model.blocks.0.proj.lora_B.weight", pb.clone()),
    ];
    let config = |more: &str| format!(r#"{{"peft_type": "LORA", "r": 4, "lora_alpha": 16{more}}}"#);
    let adapter = peft("peft", &config(""), &good).unwrap();
    assert_eq!((adapter.rank("blocks.0.proj"), adapter.scale("blocks.0.proj")), (Some(4), Some(4.0)));
    let adapter = peft("rslora", &config(r#", "use_rslora": true"#), &good).unwrap();
    assert_eq!(adapter.scale("blocks.0.proj"), Some(8.0));
    let adapter = peft("pattern", &config(r#", "alpha_pattern": {"0.proj": 2}"#), &good).unwrap();
    assert_eq!(adapter.scale("blocks.0.proj"), Some(0.5));
    // transposed: the same product as the matrices the other way round
    let other = AdapterSet::new();
    let layer = other.linear("blocks.0.proj", Linear::new(normal(&[6, 8], 1), None)).unwrap();
    let first = other.insert(peft("first", &config(""), &good).unwrap()).unwrap();
    let second = other
        .insert(
            Adapter::new([9; 16]).lora("blocks.0.proj", pa.transpose().unwrap(), pb.transpose().unwrap(), 4.0).unwrap(),
        )
        .unwrap();
    let x = normal(&[2, 8], 8);
    let got = layer.forward(&x, &other.rows(&[Some(first.id()), Some(second.id())]).unwrap()).unwrap();
    let again = layer.forward(&x, &other.rows(&[Some(second.id()), Some(first.id())]).unwrap()).unwrap();
    close("PEFT's matrices transposed", &got, &again, 1e-6);

    let error = message(peft("kind", r#"{"peft_type": "IA3"}"#, &good));
    assert!(error.contains("peft_type is \"IA3\""), "{error}");
    let error = message(peft("fan", &config(r#", "fan_in_fan_out": true"#), &good));
    assert!(error.contains("fan_in_fan_out"), "{error}");
    let error = message(peft("bias", &config(r#", "bias": "all""#), &good));
    assert!(error.contains("bias is \"all\""), "{error}");
    let embedding = [good[0].clone(), good[1].clone(), ("base_model.model.embed.lora_embedding_A", normal(&[4, 9], 1))];
    let error = message(peft("embedding", &config(""), &embedding));
    assert!(error.contains("base_model.model.embed.lora_embedding_A"), "{error}");
    let error = message(peft("no-dora", &config(r#", "use_dora": true"#), &good));
    assert!(error.contains("has no blocks.0.proj.lora_magnitude_vector, and use_dora is set"), "{error}");
    let magnitudes =
        [good[0].clone(), good[1].clone(), ("base_model.model.blocks.0.proj.lora_magnitude_vector", normal(&[6], 1))];
    let adapter = peft("dora", &config(r#", "use_dora": true"#), &magnitudes).unwrap();
    assert_eq!(adapter.is_dora("blocks.0.proj"), Some(true));
    let _ = std::fs::remove_dir_all(scratch_root());
}

#[test]
fn the_reference_adapters_are_as_mlx_lm_names_them() {
    // the files the tests above read: mlx-lm's names and shapes, PEFT's transposed
    let (arrays, _) = load_safetensors(format!("{DIR}/tiny_lora/adapters.safetensors")).unwrap();
    assert_eq!(arrays["layers.2.q_proj.lora_a"].shape(), vec![32, 4]);
    assert_eq!(arrays["layers.2.q_proj.lora_b"].shape(), vec![4, 32]);
    assert!(!arrays.contains_key("layers.0.q_proj.lora_a"));
    let (arrays, _) = load_safetensors(format!("{DIR}/tiny_dora_4_bit_peft/adapter_model.safetensors")).unwrap();
    assert_eq!(arrays["base_model.model.layers.0.v_proj.lora_A.weight"].shape(), vec![2, 32]);
    assert_eq!(arrays["base_model.model.layers.0.v_proj.lora_B.weight"].shape(), vec![32, 2]);
    assert_eq!(arrays["base_model.model.layers.0.v_proj.lora_magnitude_vector"].shape(), vec![32]);
}
