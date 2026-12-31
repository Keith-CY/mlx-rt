//! Tests for Qwen4 LastKV (10L -> 1L cross-layer KV sharing): config parsing, bounded sink-window
//! cache, Online-Softmax 2-way LSE merge, synthetic multi-mode consumer attention, and opt-in
//! real-weights parity against `ZefanCai/LastKV-Qwen4-Preview/lastkv_alphas.safetensors`.
use std::path::Path;
use std::time::Instant;

use mlx_rt::{load_safetensors, random, Array, Dtype};
use mlx_rt_models::qwen4::config::Config;
use mlx_rt_models::qwen4::lastkv::{
    lastkv_consumer_attend, merge_lse_2way, xh_combine, xh_dual_q, BoundedSinkWindowKv, ConsumerAdapter,
    LastKvAdapters, LastKvConfig, PrevChunkMode,
};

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

/// Self-contained CI test: verifies `LastKvConfig` JSON parsing, KV memory compression math,
/// Online-Softmax `merge_lse_2way` (including `-inf` empty branch), and `BoundedSinkWindowKv`
/// O(1) retention over 8,192 streaming tokens.
#[test]
fn lastkv_config_memory_lse_and_bounded_sink_window() {
    let cfg_json: serde_json::Value = serde_json::json!({
        "lastkv_donor_layers": [27],
        "lastkv_consumer_to_donor": {
            "3": 27, "7": 27, "11": 27, "15": 27, "19": 27,
            "23": 27, "31": 27, "35": 27, "39": 27
        },
        "lastkv_chunk_size": 2048,
        "lastkv_sink_tokens": 1024,
        "lastkv_prev_chunk_mode": "sliding_1c",
        "lastkv_use_prev_chunk_blend": false,
        "lastkv_keep_own_indexer": true,
        "lastkv_use_cross_head_dual_donor": true,
        "lastkv_use_dyn_adapter": true,
        "lastkv_dyn_rank": 128,
        "lastkv_use_kv_adapter": true,
        "lastkv_alphas_path": "lastkv_alphas.safetensors"
    });
    let lkv = LastKvConfig::from_json_value(&cfg_json).unwrap().expect("expected LastKvConfig");
    assert_eq!(lkv.donor_layers, vec![27]);
    assert_eq!(lkv.consumer_layers(), vec![3, 7, 11, 15, 19, 23, 31, 35, 39]);
    assert_eq!(lkv.prev_chunk_mode, PrevChunkMode::Sliding1c);
    assert_eq!(lkv.consumer_kv_cap(), 3072);

    // 32K x 8 concurrent: 5,120 MiB -> 944 MiB (-81.6%)
    let cmp_32k = lkv.kv_memory_comparison(10, 2, 256, 2, 32_768, 8);
    assert_eq!(cmp_32k.full_kv_bytes, 5120 * 1024 * 1024);
    assert_eq!(cmp_32k.lastkv_total_bytes, 944 * 1024 * 1024);
    assert!(cmp_32k.reduction_pct > 81.5 && cmp_32k.reduction_pct < 81.7);

    // Online-Softmax 2-way LSE merge (including -inf empty branch)
    let o1 = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let o2 = Array::from_slice(&[5.0f32, 6.0, 7.0, 8.0], &[2, 2]).unwrap();
    let l1 = Array::from_slice(&[0.0f32, f32::NEG_INFINITY], &[2, 1]).unwrap();
    let l2 = Array::from_slice(&[0.0f32, 1.5f32], &[2, 1]).unwrap();
    let (om, lm) = merge_lse_2way(&o1, &l1, &o2, &l2).unwrap();
    let om_v: Vec<f32> = om.reshape(&[-1]).unwrap().to_vec().unwrap();
    let lm_v: Vec<f32> = lm.reshape(&[-1]).unwrap().to_vec().unwrap();
    assert!((om_v[0] - 3.0).abs() < 1e-5 && (om_v[1] - 4.0).abs() < 1e-5);
    assert!((om_v[2] - 7.0).abs() < 1e-5 && (om_v[3] - 8.0).abs() < 1e-5);
    assert!((lm_v[0] - 2.0f32.ln()).abs() < 1e-5 && (lm_v[1] - 1.5).abs() < 1e-5);

    // BoundedSinkWindowKv O(1) bound over 8,192 streaming tokens
    let mut kv = BoundedSinkWindowKv::new(lkv.sink_tokens, lkv.own_window_tokens(), 2, 256, Dtype::Bfloat16);
    let step_k = Array::zeros(&[512, 2, 256], Dtype::Bfloat16).unwrap();
    let step_v = Array::zeros(&[512, 2, 256], Dtype::Bfloat16).unwrap();
    for step in 0..16 {
        kv.append(&step_k, &step_v, step * 512).unwrap();
    }
    let (_, _, positions) = kv.view().unwrap();
    assert_eq!(kv.len(), 3072);
    assert_eq!(&positions[..4], &[0, 1, 2, 3]);
    assert_eq!(&positions[1020..1024], &[1020, 1021, 1022, 1023]);
    assert_eq!(positions[1024], 8192 - 2048);
    assert_eq!(*positions.last().unwrap(), 8191);
}

/// Self-contained CI test: runs `xh_dual_q` -> `lastkv_consumer_attend` -> `xh_combine` across all
/// 3 `PrevChunkMode`s and both `donor_after_consumer` directions on synthetic GPU tensors.
#[test]
fn lastkv_synthetic_consumer_attend_all_modes() {
    let r = 16i32;
    let norm = |shape: &[i32], seed: u64, std: f32| {
        random::normal(shape, Dtype::Float32, 0.0, std, Some(&random::key(seed).unwrap())).unwrap()
    };
    let q = norm(&[6, 16, 256], 1, 0.3);
    let gate = norm(&[6, 16, 256], 2, 0.5);
    let k_own = norm(&[2, 36, 256], 3, 0.3);
    let v_own = norm(&[2, 36, 256], 4, 0.3);
    let k_don = norm(&[2, 36, 256], 5, 0.3);
    let v_don = norm(&[2, 36, 256], 6, 0.3);

    let batch_start = 30i32;
    let n_total = 36i32;
    let q_pos: Vec<i32> = (batch_start..n_total).collect();
    let own_pos: Vec<i32> = (0..n_total).collect();
    let scale = 256.0f32.powf(-0.5);

    for &donor_after in &[true, false] {
        let adapter = ConsumerAdapter {
            layer_id: if donor_after { 3 } else { 31 },
            donor_layer_id: 27,
            donor_after_consumer: donor_after,
            alpha_k: [0.65, 0.70],
            alpha_v: [0.60, 0.68],
            alpha_idx: 0.5,
            mk_rope_a_hi: norm(&[2, 2, 32], 10, 0.2),
            mk_rope_b_hi: norm(&[2, 2, 32], 11, 0.2),
            mk_nope_hi_bmm: norm(&[2, 192, 384], 12, 0.05),
            mv_hi_bmm: norm(&[2, 512, 256], 13, 0.05),
            mk_rope_a_lo: None,
            mk_rope_b_lo: None,
            mk_nope_lo_bmm: None,
            mv_lo_bmm: None,
            dynq_w13: Some(norm(&[16, 192, 2 * r], 14, 0.05)),
            dynq_w2: Some(norm(&[16, r, 384], 15, 0.05)),
            dyno_w1: Some(norm(&[16, 512, r], 16, 0.05)),
            dyno_wq: Some(norm(&[16, 192, r], 17, 0.05)),
            dyno_w2: Some(norm(&[16, r, 256], 18, 0.05)),
            rope_d: 64,
            head_dim: 256,
            work_dtype: Dtype::Float32,
        };

        let (q_hi0, q_hi1) = xh_dual_q(&q, &adapter, false).unwrap();
        assert_eq!(q_hi0.shape(), [6, 16, 256]);
        assert_eq!(q_hi1.shape(), [6, 16, 256]);

        let donor_end = if donor_after { batch_start } else { n_total };
        let k_d_eff = k_don.slice_axis(1, 0, donor_end, 1).unwrap();
        let v_d_eff = v_don.slice_axis(1, 0, donor_end, 1).unwrap();
        let don_pos: Vec<i32> = (0..donor_end).collect();

        for mode in [PrevChunkMode::Sliding1c, PrevChunkMode::Blend, PrevChunkMode::Sliding1cBlend1c] {
            let (o_own, o_h0, o_h1) = lastkv_consumer_attend(
                &q,
                &q_hi0,
                &q_hi1,
                &k_own,
                &v_own,
                &k_d_eff,
                &v_d_eff,
                &q_pos,
                &own_pos,
                &don_pos,
                batch_start,
                mode,
                8,
                4,
                donor_after,
                adapter.alpha_k,
                adapter.alpha_v,
                scale,
            )
            .unwrap();
            let out = xh_combine(&o_own, &o_h0, &o_h1, &q, &gate, &adapter, None).unwrap();
            assert_eq!(out.shape(), [6, 16, 256]);
            let vals: Vec<f32> = out.reshape(&[-1]).unwrap().to_vec().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "non-finite output for donor_after={donor_after}, mode={mode:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires LASTKV_META_DIR with lastkv_alphas.safetensors and golden reference"]
fn lastkv_qwen4_real_weights_parity_and_m6_gpu_bench() {
    let meta_env = std::env::var("LASTKV_META_DIR").expect("set LASTKV_META_DIR");
    let meta_dir = Path::new(&meta_env);
    let cfg_path = meta_dir.join("config.json");
    let alphas_path = meta_dir.join("lastkv_alphas.safetensors");
    let golden_path = meta_dir.join("lastkv_golden_reference.safetensors");

    let cfg_text = std::fs::read_to_string(&cfg_path).unwrap();
    let cfg = Config::from_json(&cfg_text).unwrap();
    let lkv = cfg.lastkv.as_ref().expect("expected LastKvConfig in LastKV-Qwen4-Preview config.json");
    assert_eq!(lkv.donor_layers, vec![27]);
    assert_eq!(lkv.consumer_layers(), vec![3, 7, 11, 15, 19, 23, 31, 35, 39]);

    let adapters_f32 = LastKvAdapters::load_file(&alphas_path, lkv, Dtype::Float32).unwrap();
    assert_eq!(adapters_f32.consumers.len(), 9);

    let (golden, _) = load_safetensors(&golden_path).unwrap();
    let q = &golden["in.q"];
    let gate = &golden["in.gate"];
    let k_own = &golden["in.k_own"];
    let v_own = &golden["in.v_own"];
    let k_don = &golden["in.k_don"];
    let v_don = &golden["in.v_don"];

    let n_total = 36i32;
    let batch_start = 30i32;
    let q_pos: Vec<i32> = (batch_start..n_total).collect();
    let own_pos: Vec<i32> = (0..n_total).collect();
    let scale = 256.0f32.powf(-0.5);

    let mut max_q_err = 0.0f32;
    let mut max_out_err = 0.0f32;
    for (idx, &lid) in [3, 7, 11, 15, 19, 23, 31, 35, 39].iter().enumerate() {
        let adapter = &adapters_f32.consumers[&lid];
        assert_eq!(adapter.donor_after_consumer, lid < 27);

        let (q_hi0, q_hi1) = xh_dual_q(q, adapter, false).unwrap();
        let e0 = worst(&q_hi0, &golden[&format!("L{lid}.q_hi0")]);
        let e1 = worst(&q_hi1, &golden[&format!("L{lid}.q_hi1")]);
        max_q_err = max_q_err.max(e0).max(e1);
        assert!(e0 < 1e-4 && e1 < 1e-4, "L{lid} xh_dual_q err: e0={e0:e}, e1={e1:e}");

        let donor_end = if adapter.donor_after_consumer { batch_start } else { n_total };
        let k_d_eff = k_don.slice_axis(1, 0, donor_end, 1).unwrap();
        let v_d_eff = v_don.slice_axis(1, 0, donor_end, 1).unwrap();
        let don_pos: Vec<i32> = (0..donor_end).collect();

        let modes: &[(&str, PrevChunkMode)] = if idx == 0 || idx == 6 {
            &[
                ("sliding_1c", PrevChunkMode::Sliding1c),
                ("blend", PrevChunkMode::Blend),
                ("sliding_1c_blend_1c", PrevChunkMode::Sliding1cBlend1c),
            ]
        } else {
            &[("sliding_1c", PrevChunkMode::Sliding1c)]
        };
        for &(mname, mode) in modes {
            let (o_own, o_h0, o_h1) = lastkv_consumer_attend(
                q,
                &q_hi0,
                &q_hi1,
                k_own,
                v_own,
                &k_d_eff,
                &v_d_eff,
                &q_pos,
                &own_pos,
                &don_pos,
                batch_start,
                mode,
                8,
                4,
                adapter.donor_after_consumer,
                adapter.alpha_k,
                adapter.alpha_v,
                scale,
            )
            .unwrap();
            let out = xh_combine(&o_own, &o_h0, &o_h1, q, gate, adapter, None).unwrap();
            let eo = worst(&out, &golden[&format!("L{lid}.{mname}.out")]);
            max_out_err = max_out_err.max(eo);
            assert!(eo < 1e-4, "L{lid} {mname} out err={eo:e}");
        }
    }
    println!("ALL 9 REAL CONSUMER LAYERS + 3 MODES PARITY PASS! max_q_err={max_q_err:e}, max_out_err={max_out_err:e}");

    let adapters_bf16 = LastKvAdapters::load_file(&alphas_path, lkv, Dtype::Bfloat16).unwrap();
    for &tokens in &[1i32, 8, 64] {
        let qb = Array::zeros(&[tokens, 16, 256], Dtype::Bfloat16).unwrap();
        let gb = Array::zeros(&[tokens, 16, 256], Dtype::Bfloat16).unwrap();
        let a0 = &adapters_bf16.consumers[&3];
        let (h0, h1) = xh_dual_q(&qb, a0, false).unwrap();
        let c0 = xh_combine(&qb, &h0, &h1, &qb, &gb, a0, None).unwrap();
        mlx_rt::eval_all(&[&c0]).unwrap();

        let reps = 20;
        let t0 = Instant::now();
        for _ in 0..reps {
            let mut outs = Vec::with_capacity(9);
            for adapter in adapters_bf16.consumers.values() {
                let (qh0, qh1) = xh_dual_q(&qb, adapter, false).unwrap();
                let c = xh_combine(&qb, &qh0, &qh1, &qb, &gb, adapter, None).unwrap();
                outs.push(c);
            }
            let refs: Vec<&Array> = outs.iter().collect();
            mlx_rt::eval_all(&refs).unwrap();
        }
        let ms_all9 = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        println!("GPU BF16 adapter overhead (T={tokens:2}): all 9 layers = {ms_all9:.2} ms/step");
    }
}
