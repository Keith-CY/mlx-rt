//! Temporary: where a prompt read in chunks starts to differ from the prompt read at once.
use mlx_rt::fast::{gated_delta_update, scaled_dot_product_attention, Mask};
use mlx_rt::{
    concatenate, eval_all, load_safetensors, quantize, quantized_matmul, random, Array, Dtype, Error, Parameters,
    Params, Quantization, QuantizationConfig, Result,
};
use qwen35::model::{token_ids, Cache, Config, Model};

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference/tiny_f32.safetensors");

fn load() -> Result<Model> {
    let (mut arrays, mut metadata) = load_safetensors(TINY)?;
    arrays.retain(|name, _| !name.starts_with("ref."));
    let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
    let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
    let model = Model::new(&Config::from_json(&config)?, &params)?;
    params.finish()?;
    model.eval()?;
    Ok(model)
}

fn compare(a: &Array, b: &Array) -> String {
    let a = a.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    let b = b.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    if a.len() != b.len() {
        return format!("lengths {} {}", a.len(), b.len());
    }
    let differ = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let largest = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    format!("{differ}/{} {largest:e}", a.len())
}

fn layers(model: &Model, tokens: &[i32], size: usize) -> String {
    let mut whole = Vec::new();
    let mut cache = Cache::new(&model.config);
    model.hidden(&token_ids(tokens).unwrap(), &mut cache, Some(&mut whole)).unwrap();
    let all: Vec<&Array> = whole.iter().collect();
    eval_all(&all).unwrap();
    let mut report = format!("chunks of {size}:");
    let mut cache = Cache::new(&model.config);
    let mut at = 0;
    for (index, piece) in tokens.chunks(size).enumerate() {
        let mut trace = Vec::new();
        model.hidden(&token_ids(piece).unwrap(), &mut cache, Some(&mut trace)).unwrap();
        let mut outputs = cache.arrays();
        outputs.extend(trace.iter());
        eval_all(&outputs).unwrap();
        let end = at + piece.len() as i32;
        if index < 2 || end == tokens.len() as i32 {
            report += &format!("\n  piece {index}:");
            for (layer, (mine, theirs)) in trace.iter().zip(&whole).enumerate() {
                report += &format!(" [{layer}] {}", compare(mine, &theirs.range(1, at..end).unwrap()));
            }
        }
        at = end;
    }
    report
}

fn ops() -> String {
    let key = random::key(3).unwrap();
    let x = random::normal(&[1, 96, 128], Dtype::Float32, 0.0, 1.0, Some(&key)).unwrap();
    let w = random::normal(&[256, 128], Dtype::Float32, 0.0, 0.1, Some(&random::key(4).unwrap())).unwrap();
    let mut report = String::from("ops:");
    // plain matmul
    let whole = x.matmul(&w.transpose_axes(&[1, 0]).unwrap()).unwrap();
    for (start, end) in [(0, 16), (80, 96), (0, 32), (64, 96)] {
        let part = x.range(1, start..end).unwrap().matmul(&w.transpose_axes(&[1, 0]).unwrap()).unwrap();
        report += &format!("\n  matmul {start}..{end}: {}", compare(&part, &whole.range(1, start..end).unwrap()));
    }
    // quantized
    let scheme = Quantization::Affine { group_size: 64, bits: 4 };
    let (wq, scales, biases) = quantize(&w, scheme).unwrap();
    let whole = quantized_matmul(&x, &wq, &scales, biases.as_ref(), true, scheme).unwrap();
    for (start, end) in [(0, 16), (80, 96), (0, 32), (0, 8), (95, 96)] {
        let part = quantized_matmul(&x.range(1, start..end).unwrap(), &wq, &scales, biases.as_ref(), true, scheme);
        let part = part.unwrap();
        report += &format!("\n  qmm {start}..{end}: {}", compare(&part, &whole.range(1, start..end).unwrap()));
    }
    // attention: 4 heads over 2 of keys and values, head size 32
    let q = random::normal(&[1, 4, 96, 32], Dtype::Float32, 0.0, 1.0, Some(&random::key(5).unwrap())).unwrap();
    let k = random::normal(&[1, 2, 96, 32], Dtype::Float32, 0.0, 1.0, Some(&random::key(6).unwrap())).unwrap();
    let v = random::normal(&[1, 2, 96, 32], Dtype::Float32, 0.0, 1.0, Some(&random::key(7).unwrap())).unwrap();
    let whole = scaled_dot_product_attention(&q, &k, &v, 0.17, Mask::Causal).unwrap();
    for (start, end) in [(0, 16), (80, 96), (16, 32)] {
        let (qs, ks, vs) = (q.range(2, start..end).unwrap(), k.range(2, ..end).unwrap(), v.range(2, ..end).unwrap());
        let part = scaled_dot_product_attention(&qs, &ks, &vs, 0.17, Mask::Causal).unwrap();
        report += &format!("\n  sdpa {start}..{end}: {}", compare(&part, &whole.range(2, start..end).unwrap()));
    }
    // the gated delta recurrence, carried over in two calls
    let gq = random::normal(&[1, 96, 2, 128], Dtype::Float32, 0.0, 0.1, Some(&random::key(8).unwrap())).unwrap();
    let gk = random::normal(&[1, 96, 2, 128], Dtype::Float32, 0.0, 0.1, Some(&random::key(9).unwrap())).unwrap();
    let gv = random::normal(&[1, 96, 4, 32], Dtype::Float32, 0.0, 1.0, Some(&random::key(10).unwrap())).unwrap();
    let g = random::uniform(&[1, 96, 4], Dtype::Float32, 0.5, 1.0, Some(&random::key(11).unwrap())).unwrap();
    let beta = random::uniform(&[1, 96, 4], Dtype::Float32, 0.0, 1.0, Some(&random::key(12).unwrap())).unwrap();
    let (whole, _) = gated_delta_update(&gq, &gk, &gv, &g, &beta, None, None).unwrap();
    let r = |a: &Array, s: i32, e: i32| a.range(1, s..e).unwrap();
    let pieces = |s: i32, e: i32| [r(&gq, s, e), r(&gk, s, e), r(&gv, s, e), r(&g, s, e), r(&beta, s, e)];
    let [a0, a1, a2, a3, a4] = pieces(0, 80);
    let (first, state) = gated_delta_update(&a0, &a1, &a2, &a3, &a4, None, None).unwrap();
    let [b0, b1, b2, b3, b4] = pieces(80, 96);
    let (second, _) = gated_delta_update(&b0, &b1, &b2, &b3, &b4, Some(&state), None).unwrap();
    report += &format!("\n  delta 0..80: {}", compare(&first, &r(&whole, 0, 80)));
    report += &format!("\n  delta 80..96: {}", compare(&second, &r(&whole, 80, 96)));
    let joined = concatenate(&[&first, &second], 1).unwrap();
    report += &format!("\n  delta joined: {}", compare(&joined, &whole));
    report
}

#[test]
fn where_chunks_differ() {
    let model = load().unwrap();
    let tokens: Vec<i32> = (0..96).map(|i| (i * 37 + 11) % 256).collect();
    let mut report = String::new();
    for size in [16, 32, 48, 8] {
        report += &layers(&model, &tokens, size);
        report += "\n";
    }
    report += &ops();
    panic!("\n{report}");
}
