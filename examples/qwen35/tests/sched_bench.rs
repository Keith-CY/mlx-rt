//! Runs every measurement of `sched_bench` on the small model of the repository, with sizes that
//! take seconds. The numbers mean nothing at this size; what is checked is that each measurement
//! runs to its end and writes the records it should.
use std::process::Command;

use serde_json::Value;

const TINY: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/mlx-rt-models/tests/qwen35/reference/tiny_f32.safetensors");

fn run(command: &str, extra: &[&str]) -> Vec<Value> {
    let output = Command::new(env!("CARGO_BIN_EXE_sched_bench"))
        .args([command, "--tiny", TINY, "--prompt-tokens", "96", "--decode-steps", "6", "--arrivals", "2"])
        .args(["--chunks", "16,48", "--ttft-chunks", "0,32", "--pair-chunk", "32", "--m7-chunk", "16"])
        .args(["--m5-chunks", "32", "--m2-chunks", "32", "--m2-tokens", "64", "--m2-ops", "2", "--m2-mb", "1"])
        .args(["--sched-sizes", "t20:16:48,32", "--yield-sizes", "32,t20:16:48", "--yield-calls", "100"])
        .args(extra)
        .output()
        .unwrap();
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success(), "{command}: {}\n{text}", String::from_utf8_lossy(&output.stderr));
    text.lines().map(|line| serde_json::from_str(line).unwrap_or_else(|e| panic!("{line}: {e}"))).collect()
}

fn of<'a>(records: &'a [Value], m: &str, what: &str) -> Vec<&'a Value> {
    records.iter().filter(|record| record["m"] == m && record["what"] == what).collect()
}

#[test]
fn every_measurement_runs_on_the_small_model() {
    let records = run("all", &["--note", "a test"]);
    assert_eq!(records[0]["m"], "conditions");
    assert_eq!(records[0]["note"], "a test");
    assert_eq!(records[1]["long_prompt_tokens"], 96);
    let done: Vec<&str> = records.iter().filter(|r| r["m"] == "done").map(|r| r["what"].as_str().unwrap()).collect();
    assert_eq!(done, ["m1", "m5", "m6", "m7", "ttft", "sched", "yield", "m2", "m3", "m4"]);

    // M1: both ways of decoding at a short and at a long cache, and a prefill per chunk size,
    // which all pick the same token
    let decodes = of(&records, "M1", "decode");
    assert_eq!(decodes.len(), 4);
    assert!(decodes.iter().all(|record| record["step_ms"]["n"] == 6));
    let prefills = of(&records, "M1", "prefill");
    assert_eq!(prefills.iter().map(|r| r["chunk_ms"]["n"].as_u64().unwrap()).collect::<Vec<_>>(), [6, 2]);
    assert_eq!(prefills[0]["first_token"], prefills[1]["first_token"]);

    // M2: the defaults, one value of each threshold, and both; command buffers were counted
    let sweep = of(&records, "M2", "decode");
    let settings: Vec<(&Value, &Value)> = sweep.iter().map(|record| (&record["ops"], &record["mb"])).collect();
    assert_eq!(format!("{settings:?}"), "[(Null, Null), (Number(2), Null), (Null, Number(1)), (Number(2), Number(1))]");
    assert!(sweep.iter().all(|record| record["buffers"]["min"].as_f64().unwrap() >= 1.0), "{sweep:?}");
    // a lower threshold on operations cannot give fewer command buffers
    assert!(sweep[1]["buffers"]["mean"].as_f64().unwrap() >= sweep[0]["buffers"]["mean"].as_f64().unwrap());
    assert_eq!(of(&records, "M2", "prefill").len(), 4);

    // M3 and M4: decode steps were taken while the other thread was reading its prompt or around
    // it, and the classes asked for are the ones the threads report
    let pairs: Vec<&Value> = records.iter().filter(|record| record["what"] == "two-queues").collect();
    assert_eq!(pairs.len(), 3);
    for pair in &pairs {
        assert_eq!(pair["decode_alone_ms"]["n"], 6);
        assert!(pair["prefill_with_decode"]["tokens_per_s"].as_f64().unwrap() > 0.0);
    }
    assert_eq!(pairs[1]["class_prefill"], "utility");
    assert_eq!(pairs[2]["class_prefill"], "background");
    assert_eq!(pairs[2]["class_decode"], "user-interactive");
    // and behind a gate, the prefill read without yield points and with them: the decode loop ran its
    // steps during the prefill, and the prefill it held up gave the result of its run alone
    let gated = of(&records, "M3", "gated");
    assert_eq!(gated.len(), 2);
    assert_eq!((gated[0]["yields"].as_bool(), gated[1]["yields"].as_bool()), (Some(false), Some(true)));
    assert!(gated.iter().all(|r| r["decode_during_prefill_ms"]["n"] == 6), "{gated:?}");
    assert!(gated.iter().all(|r| r["prefill_identical"] == true), "{gated:?}");

    // M5: evaluating at every layer boundary gives the same result, and a time per layer
    let layered = of(&records, "M5", "prefill");
    assert_eq!(layered.len(), 2);
    assert_eq!(layered[0]["logits"], layered[1]["logits"]);
    assert_eq!(layered[1]["layer_ms"]["n"], 3 * 4);
    assert_eq!(of(&records, "M5", "decode")[1]["layer_ms"]["n"], 6 * 4);

    // M6: with and without clearing for each chunk size, and what the model holds
    assert!(of(&records, "M6", "held")[0]["model_mib"].as_f64().unwrap() > 0.0);
    let memory = of(&records, "M6", "prefill");
    assert_eq!(memory.len(), 4);
    assert_eq!(memory[1]["clear_ms"]["n"], 6);
    assert!(memory[0]["kv_cache_held_mib"].as_f64().unwrap() > 0.0);
    assert_eq!(of(&records, "M6", "settle").len(), 2);

    // M7: the prefill that alternates with decode steps ends as the one that ran alone
    let alternating = of(&records, "M7", "alternating");
    assert_eq!(alternating.len(), 3);
    assert!(alternating.iter().all(|record| record["b_result_same_as_alone"] == true), "{alternating:?}");

    // the interactive request: every arrival is recorded, and the background prefill it cut into
    // gives the result of its undisturbed run
    assert_eq!(of(&records, "TTFT", "arrival").len(), 2 * 2);
    let summaries = of(&records, "TTFT", "summary");
    assert_eq!(summaries.len(), 2);
    assert!(summaries.iter().all(|record| record["background_identical"] == true), "{summaries:?}");

    // the same through the scheduler: every arrival is recorded, and a background prefill that read
    // the chunks of its undisturbed run gives its result; with fixed chunks that is every run
    assert_eq!(of(&records, "SCHED", "probe-alone").len(), 1);
    assert_eq!(of(&records, "SCHED", "arrival").len(), 2 * 2);
    let alone = of(&records, "SCHED", "background-alone");
    assert_eq!(alone.len(), 2);
    assert_eq!(alone[0]["chunk_tokens_all"][0], 16);
    assert_eq!(alone[1]["chunk_tokens_all"], serde_json::json!([32, 32, 32]));
    let summaries = of(&records, "SCHED", "summary");
    assert_eq!(summaries.len(), 2);
    assert!(summaries.iter().all(|r| r["identical_with_same_chunks"] == r["same_chunks"]), "{summaries:?}");
    assert_eq!(summaries[1]["same_chunks"], 2);

    // yield points: with nobody waiting, a prefill with them gives the result of one without when it
    // read the same chunks, which with fixed chunks it does; three pieces of 32 tokens, a yield
    // point after each of the first three of the four layers
    let quiet = of(&records, "YIELD", "nobody-waiting");
    assert_eq!(quiet.len(), 2);
    assert_eq!(quiet[0]["same_chunks"], true);
    assert_eq!(quiet[0]["identical"], true);
    assert_eq!(quiet[0]["yield_ms"]["n"], 9);
    assert!(quiet.iter().all(|r| r["identical"] == r["same_chunks"]), "{quiet:?}");
    let calls: Vec<&str> = of(&records, "YIELD", "call").into_iter().map(|r| r["priority"].as_str().unwrap()).collect();
    assert_eq!(calls, ["Interactive", "Normal", "Background"]);
    // and the request arriving during a prefill with them, as in `sched`
    assert_eq!(of(&records, "YIELD", "arrival").len(), 2 * 2);
    let summaries = of(&records, "YIELD", "summary");
    assert_eq!(summaries.len(), 2);
    assert!(summaries.iter().all(|r| r["identical_with_same_chunks"] == r["same_chunks"]), "{summaries:?}");
    assert_eq!(summaries[0]["same_chunks"], 2);
}

#[test]
fn an_unknown_argument_is_refused() {
    let output =
        Command::new(env!("CARGO_BIN_EXE_sched_bench")).args(["m1", "--tiny", TINY, "--chunk", "8"]).output().unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown argument --chunk"));
}
