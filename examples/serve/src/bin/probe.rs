//! Probes: the cost of picking tokens with filters and penalties, and of one streamed chunk.
use std::time::Instant;

use mlx_rt::serve::{probe_batched, probe_kept, probe_sample, Sampling, PROBE_MODE};
use mlx_rt::{random, Array, Dtype};
use serde_json::json;

const VOCABULARY: i32 = 248_320;

fn quantiles(mut values: Vec<f64>) -> (f64, f64, f64) {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let at = |q: f64| values[((values.len() - 1) as f64 * q).round() as usize];
    (at(0.5), at(0.1), at(0.9))
}

fn logits(rows: i32, scale: f32, seed: u64) -> mlx_rt::Result<Array> {
    let key = random::key(seed)?;
    let made = random::normal(&[rows, VOCABULARY], Dtype::Float32, 0.0, scale, Some(&key))?.astype(Dtype::Float16)?;
    made.eval()?;
    Ok(made)
}

/// Build and evaluation time of `pick` over `rounds` different logits, in ms: medians and the
/// 10th and 90th percentiles.
fn time(name: &str, rows: i32, pick: &dyn Fn(&Array, u64) -> mlx_rt::Result<Array>) -> mlx_rt::Result<()> {
    let inputs: Vec<Array> = (0..8).map(|i| logits(rows, 3.0, 100 + i)).collect::<mlx_rt::Result<_>>()?;
    let (mut build, mut run) = (Vec::new(), Vec::new());
    for round in 0..220u64 {
        let input = &inputs[(round % 8) as usize];
        let start = Instant::now();
        let picked = pick(input, round)?;
        let built = Instant::now();
        picked.eval()?;
        let _ = picked.astype(Dtype::Int32)?.to_vec_i32()?;
        let done = Instant::now();
        if round >= 20 {
            build.push((built - start).as_secs_f64() * 1e3);
            run.push((done - built).as_secs_f64() * 1e3);
        }
    }
    let (b, b10, b90) = quantiles(build);
    let (r, r10, r90) = quantiles(run);
    println!(
        "{{\"what\":\"{name}\",\"rows\":{rows},\"build_ms\":{b:.4},\"build_p10\":{b10:.4},\"build_p90\":{b90:.4},\"eval_ms\":{r:.4},\"eval_p10\":{r10:.4},\"eval_p90\":{r90:.4}}}"
    );
    Ok(())
}

fn sample_probe() -> mlx_rt::Result<()> {
    let base = Sampling::greedy();
    let warm = Sampling { temperature: 0.7, seed: 7, ..base.clone() };
    let settings: Vec<(&str, Sampling)> = vec![
        ("greedy", base.clone()),
        ("temperature", warm.clone()),
        ("top_k", Sampling { top_k: Some(20), ..warm.clone() }),
        ("top_p", Sampling { top_p: Some(0.8), ..warm.clone() }),
        ("min_p", Sampling { min_p: Some(0.05), ..warm.clone() }),
        ("top_k+top_p", Sampling { top_k: Some(20), top_p: Some(0.8), ..warm.clone() }),
    ];
    let widths: &[i32] = if std::env::var_os("PROBE_KEPT_SHOW").is_some() { &[] } else { &[1, 4, 8] };
    for &rows in widths {
        for (name, sampling) in &settings {
            for mode in [0u8, 1, 2] {
                if mode > 0 && sampling.top_k.is_none() {
                    continue;
                }
                PROBE_MODE.store(mode, std::sync::atomic::Ordering::Relaxed);
                let label = format!("{name} mode{mode}");
                time(&label, rows, &|input, round| {
                    let each: Vec<(Sampling, u64, Vec<u32>)> =
                        (0..rows).map(|r| (sampling.clone(), round * 16 + r as u64, Vec::new())).collect();
                    probe_sample(input, &each)
                })?;
            }
        }
        PROBE_MODE.store(0, std::sync::atomic::Ordering::Relaxed);
        let both = Sampling { top_k: Some(20), top_p: Some(0.8), ..warm.clone() };
        time("top_k+top_p one chain for all rows", rows, &|input, round| {
            let indices: Vec<u64> = (0..rows).map(|r| round * 16 + r as u64).collect();
            probe_batched(input, &both, &indices)
        })?;
        // penalties at temperature 0, after 1,000 and 16,000 tokens
        for (seen_tokens, range) in [(1_000usize, 20_000u32), (16_000, 20_000), (16_000, 3_000)] {
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            let seen: Vec<u32> = (0..seen_tokens)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((state >> 33) as u32) % range
                })
                .collect();
            let mut unique = seen.clone();
            unique.sort_unstable();
            unique.dedup();
            let penalised = Sampling { repetition_penalty: Some(1.1), ..base.clone() };
            let label = format!("repetition_penalty seen {seen_tokens} unique {}", unique.len());
            time(&label, rows, &|input, round| {
                let each: Vec<(Sampling, u64, Vec<u32>)> =
                    (0..rows).map(|r| (penalised.clone(), round * 16 + r as u64, seen.clone())).collect();
                probe_sample(input, &each)
            })?;
            // the host's part: the copy, the sort and the removal of doubles, per row
            let start = Instant::now();
            for _ in 0..1000 {
                let mut copy: Vec<i32> = seen.iter().map(|&t| t as i32).collect();
                copy.sort_unstable();
                copy.dedup();
                std::hint::black_box(&copy);
            }
            println!(
                "{{\"what\":\"host sort of seen {seen_tokens} (range {range})\",\"micros\":{:.2}}}",
                start.elapsed().as_secs_f64() * 1e6 / 1000.0
            );
        }
    }
    // the kept set and the token: main's path against one sort
    let (mut rows_checked, mut kept_differ, mut token_differ, mut kept_sizes) = (0u32, 0u32, 0u32, 0usize);
    for (round, scale) in [1.0f32, 2.0, 3.0, 4.0, 6.0, 8.0].iter().enumerate() {
        let all = logits(64, *scale, 1000 + round as u64)?;
        for row in 0..64 {
            let one = all.at(0, row)?;
            for (top_k, top_p, min_p, temperature) in
                [(20, Some(0.8), None, 0.7f32), (20, Some(0.95), None, 1.0), (40, Some(0.9), Some(0.05), 0.7), (5, Some(0.5), None, 0.3)]
            {
                let sampling = Sampling {
                    temperature,
                    top_k: Some(top_k),
                    top_p,
                    min_p,
                    seed: row as u64,
                    ..Sampling::greedy()
                };
                let mut kept = Vec::new();
                let mut token = Vec::new();
                for mode in [0u8, 1] {
                    PROBE_MODE.store(mode, std::sync::atomic::Ordering::Relaxed);
                    kept.push(probe_kept(&one, &sampling)?);
                    let picked = probe_sample(&one.reshape(&[1, VOCABULARY])?, &[(sampling.clone(), 5, Vec::new())])?;
                    token.push(picked.astype(Dtype::Int32)?.to_vec_i32()?);
                }
                rows_checked += 1;
                kept_sizes += kept[0].len();
                if kept[0] != kept[1] && std::env::var_os("PROBE_KEPT_SHOW").is_some() {
                    let values = one.astype(Dtype::Float32)?.to_vec_f32()?;
                    let mut sorted = values.clone();
                    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
                    let kth = sorted[top_k as usize - 1];
                    let ties = values.iter().filter(|&&v| v == kth).count();
                    let only0: Vec<(u32, f32)> = kept[0].iter().filter(|i| !kept[1].contains(i)).map(|&i| (i, values[i as usize])).collect();
                    let only1: Vec<(u32, f32)> = kept[1].iter().filter(|i| !kept[0].contains(i)).map(|&i| (i, values[i as usize])).collect();
                    let least0 = kept[0].iter().map(|&i| values[i as usize]).fold(f32::INFINITY, f32::min);
                    println!("differ: k {top_k} p {top_p:?} scale {scale} main {} one-sort {} kth {kth} tied at kth {ties} least kept by main {least0} only main {only0:?} only one-sort {only1:?}", kept[0].len(), kept[1].len());
                }
                kept_differ += u32::from(kept[0] != kept[1]);
                token_differ += u32::from(token[0] != token[1]);
            }
        }
    }
    println!(
        "{{\"what\":\"kept set, main against one sort\",\"cases\":{rows_checked},\"kept_differ\":{kept_differ},\"token_differ\":{token_differ},\"mean_kept\":{:.2}}}",
        kept_sizes as f64 / rows_checked as f64
    );
    Ok(())
}

/// One chunk of a streamed chat answer as the server builds it, and the same bytes from a
/// prefix and a suffix made once with only the piece escaped per chunk.
fn json_probe() {
    let pieces = [" the", " answer", "，", " \"quoted\"\n", " naïve", "。", " 42", " tokens"];
    let (id, created, model) = ("chatcmpl-0000000000000042", 1_798_000_000u64, "Qwen4-35B-A3B-oQ3e-mtp");
    let rounds = 200_000usize;
    for pass in 0..3 {
        let mut out: Vec<u8> = Vec::with_capacity(1 << 16);
        let start = Instant::now();
        for i in 0..rounds {
            let piece = pieces[i % pieces.len()];
            let said = json!({"role": "assistant", "content": piece});
            let choice = json!({"index": 0, "delta": said, "finish_reason": None::<&str>});
            let value = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [choice]});
            let data = format!("data: {value}\n\n");
            let framed = [format!("{:x}\r\n", data.len()).as_bytes(), data.as_bytes(), b"\r\n"].concat();
            out.clear();
            out.extend_from_slice(&framed);
            std::hint::black_box(&out);
        }
        let built = start.elapsed().as_secs_f64() * 1e9 / rounds as f64;
        let example = String::from_utf8_lossy(&out).into_owned();
        // the template: what does not change between the chunks of one answer
        let whole = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "\u{1}"}, "finish_reason": None::<&str>}]})
        .to_string();
        let (prefix, suffix) = whole.split_once("\"\\u0001\"").expect("the mark");
        let prefix = format!("data: {prefix}");
        let suffix = format!("{suffix}\n\n");
        let mut data: Vec<u8> = Vec::with_capacity(512);
        let start = Instant::now();
        for i in 0..rounds {
            let piece = pieces[i % pieces.len()];
            data.clear();
            data.extend_from_slice(prefix.as_bytes());
            serde_json::to_writer(&mut data, piece).expect("a string");
            data.extend_from_slice(suffix.as_bytes());
            out.clear();
            use std::io::Write;
            write!(out, "{:x}\r\n", data.len()).expect("a vector");
            out.extend_from_slice(&data);
            out.extend_from_slice(b"\r\n");
            std::hint::black_box(&out);
        }
        let templated = start.elapsed().as_secs_f64() * 1e9 / rounds as f64;
        let same = example == String::from_utf8_lossy(&out);
        println!(
            "{{\"what\":\"one chunk\",\"pass\":{pass},\"built_ns\":{built:.0},\"templated_ns\":{templated:.0},\"same_bytes\":{same},\"bytes\":{}}}",
            out.len()
        );
    }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("sample") => sample_probe().expect("the sample probe"),
        Some("json") => json_probe(),
        _ => eprintln!("probe sample | json"),
    }
}
