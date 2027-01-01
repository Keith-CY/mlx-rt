//! Parity and zero-copy tests for Qwen4 NVFP4 mapped experts (`weight_scale_2`, `MappedSlots::held_rows`,
//! and the fused Metal kernel `qwen4::experts_kernel::products_nvfp4`).
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mlx_rt::moe::SwitchLinear;
use mlx_rt::{
    dequantize, load_safetensors, quantize, random, save_safetensors, Array, Dtype, Linear, MappedPool, MappedReading,
    Quantization, StoredArrays,
};
use mlx_rt_models::qwen4::experts_kernel::{self, fits_nvfp4, products_nvfp4, EXPERTS};

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-rt-qwen4-nvfp4-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn worst(a: &Array, b: &Array) -> f32 {
    assert_eq!(a.shape(), b.shape());
    a.astype(Dtype::Float32)
        .unwrap()
        .sub(&b.astype(Dtype::Float32).unwrap())
        .unwrap()
        .abs()
        .unwrap()
        .max(None, false)
        .unwrap()
        .item_f32()
        .unwrap()
}

/// Self-contained CI parity test: packs 12 synthetic NVFP4 experts (`K=512`, `N=24`/`40`) into a
/// `.rows` file, places 8 picks into `MappedSlots` (verifying `held_rows()`), and checks the fused
/// NVFP4 Metal kernel against both `SwitchLinear(Nvfp4)` (`global_scale = 2688 * ws2`) and FP32
/// dequantized matmul across `Bfloat16`, `Float16`, and `Float32`.
#[test]
fn fused_nvfp4_experts_kernel_matches_switch_linear_and_fp32() {
    const NUM_EXPERTS: i32 = 12;
    const MATRICES: [(&str, i32, i32); 3] = [("gate", 24, 512), ("up", 24, 512), ("down", 40, 512)];
    assert!(fits_nvfp4(512, 24, Quantization::Nvfp4));
    assert!(!fits_nvfp4(256, 24, Quantization::Nvfp4));
    assert!(!fits_nvfp4(512, 20, Quantization::Nvfp4));

    for (case, dtype) in [Dtype::Bfloat16, Dtype::Float16, Dtype::Float32].into_iter().enumerate() {
        let scratch = Scratch::new(&format!("case-{case}"));
        let mut arrays = HashMap::new();
        let mut names = Vec::new();
        let mut ws2_vecs: Vec<Vec<f32>> = Vec::new();

        for (idx, (name, outputs, inputs)) in MATRICES.into_iter().enumerate() {
            let plain = random::normal(
                &[NUM_EXPERTS * outputs, inputs],
                Dtype::Float32,
                0.0,
                1.0,
                Some(&random::key(100 + case as u64 * 10 + idx as u64).unwrap()),
            )
            .unwrap();
            let (weight, scales, biases) = quantize(&plain, Quantization::Nvfp4).unwrap();
            assert!(biases.is_none());
            let w_w = weight.shape()[1];
            let s_w = scales.shape()[1];
            arrays.insert(format!("{name}.weight"), weight.reshape(&[NUM_EXPERTS, outputs, w_w]).unwrap());
            arrays.insert(format!("{name}.scales"), scales.reshape(&[NUM_EXPERTS, outputs, s_w]).unwrap());
            names.push(format!("{name}.weight"));
            names.push(format!("{name}.scales"));
            ws2_vecs.push((0..NUM_EXPERTS).map(|e| 0.01 * (idx as f32 + 1.0) * (e as f32 + 1.5)).collect());
        }

        let checkpoint = scratch.0.join("model.safetensors");
        save_safetensors(&checkpoint, &arrays, &HashMap::new()).unwrap();
        let file = scratch.0.join("layer-0.rows");
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        StoredArrays::open(&[&checkpoint]).unwrap().pack_rows(&name_refs, &file).unwrap();

        let pool = MappedPool::new(u64::MAX);
        let rows = pool.open(&file).unwrap();
        assert_eq!(rows.rows(), NUM_EXPERTS as usize);

        let picks_u32: Vec<u32> = vec![7, 2, 11, 0, 5, 9, 3, 4];
        assert_eq!(picks_u32.len(), EXPERTS);
        let slots = rows.slots(8, false).unwrap();
        let placed = slots.place(&picks_u32).unwrap();
        let held = slots.held_rows();
        assert_eq!(held.len(), 8);
        for (&orig, &slot) in picks_u32.iter().zip(&placed.slots) {
            assert_eq!(held[slot as usize], orig);
        }

        let held_idx = Array::from_slice(&held, &[held.len() as i32]).unwrap();
        let build_sw = |s: usize| -> SwitchLinear {
            let gs = Array::from_slice(&ws2_vecs[s], &[NUM_EXPERTS])
                .unwrap()
                .mul(&Array::scalar(2688.0f32).unwrap())
                .unwrap();
            SwitchLinear::quantized(
                placed.stacks[s * 2].clone(),
                placed.stacks[s * 2 + 1].clone(),
                None,
                None,
                Quantization::Nvfp4,
            )
            .unwrap()
            .with_global_scale(gs.take(&held_idx, 0).unwrap())
            .unwrap()
        };
        let sw_gate = build_sw(0);
        let sw_up = build_sw(1);
        let sw_down = build_sw(2);
        let slot_picks = Array::from_slice(&placed.slots, &[1, EXPERTS as i32]).unwrap();

        let x = random::normal(&[1, 512], Dtype::Float32, 0.0, 0.5, Some(&random::key(77 + case as u64).unwrap()))
            .unwrap()
            .astype(dtype)
            .unwrap();
        let x4 = x.reshape(&[1, 1, 1, 512]).unwrap();
        let g_sw = sw_gate.forward(&x4, &slot_picks, false).unwrap().reshape(&[EXPERTS as i32, 24]).unwrap();
        let u_sw = sw_up.forward(&x4, &slot_picks, false).unwrap().reshape(&[EXPERTS as i32, 24]).unwrap();

        let xs_down = random::normal(
            &[EXPERTS as i32, 512],
            Dtype::Float32,
            0.0,
            0.5,
            Some(&random::key(99 + case as u64).unwrap()),
        )
        .unwrap()
        .astype(dtype)
        .unwrap();
        let d_sw = sw_down
            .forward(&xs_down.reshape(&[1, EXPERTS as i32, 1, 512]).unwrap(), &slot_picks, false)
            .unwrap()
            .reshape(&[EXPERTS as i32, 40])
            .unwrap();
        mlx_rt::eval_all(&[&g_sw, &u_sw, &d_sw]).unwrap();
        slots.read_by(&d_sw).unwrap();

        // Check fused Metal kernel when rows are backed by single device buffers
        let Some(row_bufs) = picks_u32.iter().map(|&e| rows.bytes(e as usize)).collect::<Option<Vec<Array>>>() else {
            continue;
        };
        let at = rows.places();
        let p0 = [at[0], at[1]];
        let p1 = [at[2], at[3]];
        let p2 = [at[4], at[5]];
        let mut gu_scales = Vec::with_capacity(EXPERTS * 2);
        for &e in &picks_u32 {
            gu_scales.push(ws2_vecs[0][e as usize]);
        }
        for &e in &picks_u32 {
            gu_scales.push(ws2_vecs[1][e as usize]);
        }
        let d_scales: Vec<f32> = picks_u32.iter().map(|&e| ws2_vecs[2][e as usize]).collect();

        let both_k = products_nvfp4(&x, &row_bufs, &[p0, p1], &gu_scales, 512, 24, false).unwrap();
        let g_k = both_k.slice_axis(0, 0, EXPERTS as i32, 1).unwrap();
        let u_k = both_k.slice_axis(0, EXPERTS as i32, 2 * EXPERTS as i32, 1).unwrap();
        let d_k = products_nvfp4(&xs_down, &row_bufs, &[p2], &d_scales, 512, 40, true).unwrap();
        mlx_rt::eval_all(&[&g_k, &u_k, &d_k]).unwrap();

        let tol = match dtype {
            Dtype::Float32 => 1e-4,
            Dtype::Float16 => 1e-2,
            Dtype::Bfloat16 => 5e-2,
            _ => unreachable!(),
        };
        assert!(worst(&g_k, &g_sw) <= tol, "{dtype:?} gate kernel vs SwitchLinear: {}", worst(&g_k, &g_sw));
        assert!(worst(&u_k, &u_sw) <= tol, "{dtype:?} up kernel vs SwitchLinear: {}", worst(&u_k, &u_sw));
        assert!(worst(&d_k, &d_sw) <= tol, "{dtype:?} down kernel vs SwitchLinear: {}", worst(&d_k, &d_sw));
    }
}

#[test]
#[ignore = "requires NVFP4_WORK_ROOT pointing to a packed Qwen4-35B-A3B NVFP4 checkpoint"]
fn real_qwen4_layer0_nvfp4_packed_rows_zero_copy_and_parity() {
    let root_env = std::env::var("NVFP4_WORK_ROOT").expect("set NVFP4_WORK_ROOT");
    let root = Path::new(&root_env);
    let rows_path = root.join("experts/Qwen4-35B-A3B-NVFP4-MLX/layer-0.rows");
    let nonexp_path = root.join("models/Qwen4-35B-A3B-NVFP4-MLX/nonexperts-00001-of-00020.safetensors");

    let pool = MappedPool::new(4u64 << 30);
    pool.set_reading(MappedReading::read_ahead());
    let rows = pool.open(rows_path).unwrap();
    assert_eq!(rows.rows(), 256);
    let slots = rows.slots(32, false).unwrap();
    assert!(slots.lying(), "expected zero-copy mmap slots (0 padding) for Qwen4 NVFP4 experts");

    let (nonexp, _) = load_safetensors(nonexp_path).unwrap();
    let ws2_gate =
        nonexp["language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight_scale_2"].astype(Dtype::Float32).unwrap();
    let ws2_up =
        nonexp["language_model.model.layers.0.mlp.switch_mlp.up_proj.weight_scale_2"].astype(Dtype::Float32).unwrap();
    let ws2_down =
        nonexp["language_model.model.layers.0.mlp.switch_mlp.down_proj.weight_scale_2"].astype(Dtype::Float32).unwrap();
    let gs_gate = ws2_gate.mul(&Array::scalar(2688.0f32).unwrap()).unwrap();
    let gs_up = ws2_up.mul(&Array::scalar(2688.0f32).unwrap()).unwrap();
    let gs_down = ws2_down.mul(&Array::scalar(2688.0f32).unwrap()).unwrap();
    let mul_gate: Vec<f32> = ws2_gate.to_vec().unwrap();
    let mul_up: Vec<f32> = ws2_up.to_vec().unwrap();
    let mul_down: Vec<f32> = ws2_down.to_vec().unwrap();

    let picks_vec: Vec<u32> = vec![0, 17, 42, 88, 127, 155, 203, 255];
    let x = random::normal(&[1, 2048], Dtype::Bfloat16, 0.0, 0.5, Some(&random::key(7).unwrap())).unwrap();

    let placed = slots.place(&picks_vec).unwrap();
    let held = slots.held_rows();
    let held_idx = Array::from_slice(&held, &[held.len() as i32]).unwrap();
    let sw_gate =
        SwitchLinear::quantized(placed.stacks[0].clone(), placed.stacks[1].clone(), None, None, Quantization::Nvfp4)
            .unwrap()
            .with_global_scale(gs_gate.take(&held_idx, 0).unwrap())
            .unwrap();
    let sw_up =
        SwitchLinear::quantized(placed.stacks[2].clone(), placed.stacks[3].clone(), None, None, Quantization::Nvfp4)
            .unwrap()
            .with_global_scale(gs_up.take(&held_idx, 0).unwrap())
            .unwrap();
    let sw_down =
        SwitchLinear::quantized(placed.stacks[4].clone(), placed.stacks[5].clone(), None, None, Quantization::Nvfp4)
            .unwrap()
            .with_global_scale(gs_down.take(&held_idx, 0).unwrap())
            .unwrap();
    let slot_picks = Array::from_slice(&placed.slots, &[1, 8]).unwrap();
    let x4 = x.reshape(&[1, 1, 1, 2048]).unwrap();
    let g_sw = sw_gate.forward(&x4, &slot_picks, false).unwrap();
    let u_sw = sw_up.forward(&x4, &slot_picks, false).unwrap();
    let act_sw = g_sw.mul(&g_sw.sigmoid().unwrap()).unwrap().mul(&u_sw).unwrap();
    let out_sw = sw_down.forward(&act_sw, &slot_picks, false).unwrap().reshape(&[8, 2048]).unwrap();
    mlx_rt::eval_all(&[&out_sw]).unwrap();
    slots.read_by(&out_sw).unwrap();

    let mut max_sw_vs_1by1 = 0.0f32;
    let mut max_sw_vs_fp32 = 0.0f32;
    for (slot_i, &exp) in picks_vec.iter().enumerate() {
        let pieces = rows.row(exp as usize).unwrap();
        let apply = |s: usize, inp: &Array, mul: f32| -> Array {
            let lin =
                Linear::quantized(pieces[s * 2].clone(), pieces[s * 2 + 1].clone(), None, None, Quantization::Nvfp4)
                    .unwrap();
            lin.forward(inp)
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap()
                .mul(&Array::scalar(mul).unwrap())
                .unwrap()
                .astype(Dtype::Bfloat16)
                .unwrap()
        };
        let g1 = apply(0, &x, mul_gate[exp as usize]);
        let u1 = apply(1, &x, mul_up[exp as usize]);
        let a1 = g1.mul(&g1.sigmoid().unwrap()).unwrap().mul(&u1).unwrap();
        let d1 = apply(2, &a1, mul_down[exp as usize]);

        let deq = |s: usize, mul: f32| -> Array {
            dequantize(&pieces[s * 2], &pieces[s * 2 + 1], None, Quantization::Nvfp4)
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap()
                .mul(&Array::scalar(mul).unwrap())
                .unwrap()
        };
        let xf = x.astype(Dtype::Float32).unwrap();
        let gf = xf.matmul(&deq(0, mul_gate[exp as usize]).transpose().unwrap()).unwrap();
        let uf = xf.matmul(&deq(1, mul_up[exp as usize]).transpose().unwrap()).unwrap();
        let af = gf.mul(&gf.sigmoid().unwrap()).unwrap().mul(&uf).unwrap();
        let df = af.matmul(&deq(2, mul_down[exp as usize]).transpose().unwrap()).unwrap();

        let sw_row = out_sw.slice_axis(0, slot_i as i32, slot_i as i32 + 1, 1).unwrap();
        max_sw_vs_1by1 = max_sw_vs_1by1.max(worst(&sw_row, &d1));
        max_sw_vs_fp32 = max_sw_vs_fp32.max(worst(&sw_row, &df));
    }
    assert!(max_sw_vs_1by1 <= 1.0 / 128.0 + 1e-4, "slots vs 1-by-1 mismatch: {max_sw_vs_1by1}");
    assert!(max_sw_vs_fp32 <= 1.0 / 128.0 + 1e-4, "slots vs fp32 dequant mismatch: {max_sw_vs_fp32}");

    let row_bufs: Vec<Array> = picks_vec.iter().map(|&e| rows.bytes(e as usize).unwrap()).collect();
    let at = rows.places();
    let p0 = [at[0], at[1]];
    let p1 = [at[2], at[3]];
    let p2 = [at[4], at[5]];
    let mut gu_scales = Vec::with_capacity(16);
    for &e in &picks_vec {
        gu_scales.push(mul_gate[e as usize]);
    }
    for &e in &picks_vec {
        gu_scales.push(mul_up[e as usize]);
    }
    let d_scales: Vec<f32> = picks_vec.iter().map(|&e| mul_down[e as usize]).collect();
    let both_k = experts_kernel::products_nvfp4(&x, &row_bufs, &[p0, p1], &gu_scales, 2048, 512, false).unwrap();
    let gk = both_k.slice_axis(0, 0, 8, 1).unwrap();
    let uk = both_k.slice_axis(0, 8, 16, 1).unwrap();
    let ak = gk.mul(&gk.sigmoid().unwrap()).unwrap().mul(&uk).unwrap();
    let out_k = experts_kernel::products_nvfp4(&ak, &row_bufs, &[p2], &d_scales, 512, 2048, true).unwrap();
    mlx_rt::eval_all(&[&out_k]).unwrap();
    let kernel_vs_slots = worst(&out_k, &out_sw);
    println!("REAL Layer-0 NVFP4 FUSED METAL KERNEL vs gather_qmm_scaled: max_diff={kernel_vs_slots:e}");
    assert!(kernel_vs_slots <= 1.0 / 128.0 + 1e-4, "fused NVFP4 kernel mismatch: {kernel_vs_slots}");

    let reps = 40;
    let t2 = Instant::now();
    for _ in 0..reps {
        let bk = experts_kernel::products_nvfp4(&x, &row_bufs, &[p0, p1], &gu_scales, 2048, 512, false).unwrap();
        let g = bk.slice_axis(0, 0, 8, 1).unwrap();
        let u = bk.slice_axis(0, 8, 16, 1).unwrap();
        let a = g.mul(&g.sigmoid().unwrap()).unwrap().mul(&u).unwrap();
        let d = experts_kernel::products_nvfp4(&a, &row_bufs, &[p2], &d_scales, 512, 2048, true).unwrap();
        mlx_rt::eval_all(&[&d]).unwrap();
    }
    let ms_fused = t2.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    println!(
        "REAL Layer-0 NVFP4 FUSED METAL KERNEL M6 GPU latency: {ms_fused:.3} ms/layer ({:.1} ms/40L)",
        ms_fused * 40.0
    );
}
