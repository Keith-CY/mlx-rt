use std::collections::HashMap;

use mlx_rt::moe::SwitchLinear;
use mlx_rt::{dequantize, quantize, quantized_matmul, random, Array, Dtype, Params, Quantization, QuantizationConfig};

fn worst(a: &Array, b: &Array) -> f32 {
    assert_eq!(a.shape(), b.shape());
    a.sub(b).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap()
}

/// Verifies that NVIDIA ModelOpt `weight_scale_2` (direct multiplicative per-expert scale)
/// matches BOTH MLX's GPU `gather_qmm(..., global_scale = 2688.0 * weight_scale_2)` AND
/// single-expert `quantized_matmul(...) * weight_scale_2[e]` AND FP32 dequantized matmul.
#[test]
fn nvfp4_weight_scale_2_matches_gather_qmm_and_single_expert() {
    let experts = 8i32;
    let out_dim = 64i32;
    let in_dim = 128i32;
    let w_raw =
        random::normal(&[experts, out_dim, in_dim], Dtype::Float32, 0.0, 1.0, Some(&random::key(42).unwrap())).unwrap();
    let (packed, scales, biases) = quantize(&w_raw, Quantization::Nvfp4).unwrap();
    assert!(biases.is_none());

    // Distinct per-expert multiplicative scales (just like NVIDIA ModelOpt weight_scale_2)
    let ws2_vals: Vec<f32> = (0..experts).map(|e| 0.015 * (e as f32 + 1.0)).collect();
    let ws2 = Array::from_slice(&ws2_vals, &[experts]).unwrap();

    let arrays = HashMap::from([
        ("mlp.gate_proj.weight".to_string(), packed.clone()),
        ("mlp.gate_proj.scales".to_string(), scales.clone()),
        ("mlp.gate_proj.weight_scale_2".to_string(), ws2.clone()),
    ]);
    let cfg =
        QuantizationConfig::from_config_json(r#"{"quantization":{"bits":4,"group_size":16,"mode":"nvfp4"}}"#).unwrap();
    let params = Params::new(arrays).with_quantization(cfg);
    let switch_lin = SwitchLinear::load(&params.sub("mlp.gate_proj")).unwrap();
    params.finish().unwrap();
    assert_eq!(switch_lin.quantization(), Some(Quantization::Nvfp4));

    let tokens = 4i32;
    let x =
        random::normal(&[tokens, 1, 1, in_dim], Dtype::Bfloat16, 0.0, 1.0, Some(&random::key(99).unwrap())).unwrap();
    let picks = Array::from_i32(&[0, 3, 7, 1, 5, 2, 6, 4], &[tokens, 2]).unwrap();
    let out_switch = switch_lin.forward(&x, &picks, false).unwrap(); // [tokens, 2, 1, out_dim]

    // Compare every (token, slot) against single-expert quantized_matmul * ws2[e] and FP32 dequantized reference
    let x_2d = x.reshape(&[tokens, in_dim]).unwrap();
    let unpacked = dequantize(&packed, &scales, None, Quantization::Nvfp4).unwrap().astype(Dtype::Float32).unwrap();
    let picks_vec: Vec<i32> = picks.reshape(&[-1]).unwrap().to_vec().unwrap();

    let mut max_vs_single = 0.0f32;
    let mut max_vs_dequant = 0.0f32;
    for t in 0..tokens {
        let xt = x_2d.slice_axis(0, t, t + 1, 1).unwrap();
        for slot in 0..2i32 {
            let e = picks_vec[(t * 2 + slot) as usize];
            let sw_row = out_switch
                .slice(&[t, slot, 0, 0], &[t + 1, slot + 1, 1, out_dim], &[1, 1, 1, 1])
                .unwrap()
                .reshape(&[1, out_dim])
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap();
            let we = packed.at(0, e).unwrap();
            let se = scales.at(0, e).unwrap();
            let single_row = quantized_matmul(&xt, &we, &se, None, true, Quantization::Nvfp4)
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap()
                .mul(&Array::scalar(ws2_vals[e as usize]).unwrap())
                .unwrap();
            let ref_row = xt
                .astype(Dtype::Float32)
                .unwrap()
                .matmul(&unpacked.at(0, e).unwrap().transpose().unwrap())
                .unwrap()
                .mul(&Array::scalar(ws2_vals[e as usize]).unwrap())
                .unwrap();
            max_vs_single = max_vs_single.max(worst(&sw_row, &single_row));
            max_vs_dequant = max_vs_dequant.max(worst(&sw_row, &ref_row));
        }
    }
    println!("nvfp4 weight_scale_2 parity: vs_single={max_vs_single:e}, vs_fp32_dequant={max_vs_dequant:e}");
    assert!(max_vs_single <= 2e-2, "SwitchLinear(gather_qmm) vs single-expert mismatch: {max_vs_single}");
    assert!(max_vs_dequant <= 2e-2, "SwitchLinear(gather_qmm) vs dequant reference mismatch: {max_vs_dequant}");
}
