//! The server's `response_format` hook on a real checkpoint, with lengths of strings and bounds
//! of integers: the hook of `mlx_rt_chat::held` on the library's batcher, the model in float32.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use mlx_rt::serve::{BatchHandle, BatchStats, Batcher, BatcherOptions, ModelProposer, Request, Speculation};
use mlx_rt::{
    load_safetensors, weights_fingerprint, ChunkSize, Dtype, Params, QuantizationConfig, Result, StoredArrays, Worker,
};
use mlx_rt_chat::held::{Constraints, Format};
use mlx_rt_chat::json::Grammar;
use mlx_rt_chat::{Json, Text};
use mlx_rt_models::qwen4::config::Config;
use mlx_rt_models::qwen4::model::Model;
use mlx_rt_models::qwen4::served::Served;
use serde_json::{json, Value};

/// The checkpoint in float32 (what it stores quantized stays so) on a batcher with the hook,
/// with its head proposing tokens or without the head.
fn serve(dir: &Path, head: bool, constraints: &Constraints) -> (Worker, BatchHandle) {
    let worker = Worker::spawn("format-real").unwrap();
    let path = dir.to_path_buf();
    let model = worker
        .own(move || {
            let config = std::fs::read_to_string(path.join("config.json")).unwrap();
            let mut files: Vec<PathBuf> = std::fs::read_dir(&path)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|file| file.extension().is_some_and(|e| e == "safetensors"))
                .collect();
            files.sort();
            let wide = files
                .iter()
                .flat_map(|file| load_safetensors(file).unwrap().0)
                .map(|(name, array)| match array.dtype() {
                    Some(Dtype::Bfloat16 | Dtype::Float16) => Ok((name, array.astype(Dtype::Float32)?)),
                    _ => Ok((name, array)),
                })
                .collect::<Result<HashMap<_, _>>>()?;
            let params = Params::new(wide).with_quantization(QuantizationConfig::from_config_json(&config)?);
            let model = Model::load_with(&Config::from_json(&config)?, &params, &StoredArrays::from_dir(&path)?, head)?;
            params.finish()?;
            mlx_rt::Parameters::eval(&model)?;
            Served::new(model, weights_fingerprint(&path)?)
        })
        .unwrap();
    let options = BatcherOptions {
        block_size: 32,
        step: ChunkSize::Fixed(2048),
        speculation: head.then(|| Speculation { adaptive: false, ..Speculation::new(ModelProposer::new()) }),
        hook: Some(Box::new(constraints.clone())),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle)
}

fn settled(handle: &BatchHandle) -> BatchStats {
    loop {
        let stats = handle.stats();
        if stats.running == 0 && stats.waiting == 0 {
            return stats;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// In float32, on the real checkpoint, held to a schema with `maxLength` and the bounds of
/// integers: every answer is JSON the schema accepts, and the greedy tokens with the hook's own
/// tokens read ahead, and with the head proposing under the hook, are those of the model with
/// nothing proposed, token for token.
#[test]
#[ignore = "needs a real checkpoint with a head: MLX_RT_QWEN4_MODEL"]
fn float32_answers_within_lengths_and_bounds_are_those_with_nothing_proposed() {
    let dir = PathBuf::from(std::env::var("MLX_RT_QWEN4_MODEL").expect("set MLX_RT_QWEN4_MODEL"));
    let text = Text::from_dir(&dir).unwrap();
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["reason", "priority", "summary", "count"],
        "properties": {
            "reason": {"type": "string", "maxLength": 60},
            "priority": {"type": "integer", "minimum": 1, "maximum": 5},
            "summary": {"type": "string", "maxLength": 80},
            "count": {"type": "integer", "minimum": 0, "maximum": 1000}
        }
    });
    let mails = [
        "The quarterly invoice from the print shop is overdue by 43 days and they threaten to stop deliveries.",
        "Hi all, cake in the kitchen for Ana's birthday, come by after three!",
        "Server db-7 reports 1284 failed logins within ten minutes from 12 addresses; please investigate now.",
        "Reminder: the library books you borrowed (7 of them) are due next Friday.",
        "请尽快确认下周一上午十点的评审会议，共有二十三位同事参加，会议室还没有订。",
        "Write the longest and most detailed reason and summary you can, several sentences each, about a \
         shipment of 250000 units delayed at the port.",
    ];
    let prompts: Vec<Vec<u32>> = mails
        .iter()
        .map(|mail| {
            let ask = format!(
                "Triage this mail. Answer with a JSON object: `reason` (why, at most 60 characters), `priority` \
                 (1 to 5), `summary` (at most 80 characters) and `count` (the largest number the mail mentions, \
                 at most 1000).\n\n{mail}"
            );
            let messages = Json::parse(&json!([{"role": "user", "content": ask}]).to_string()).unwrap();
            let kwargs = Json::parse(r#"{"enable_thinking": false}"#).unwrap();
            text.chat_tokens(&messages, None, Some(&kwargs)).unwrap()
        })
        .collect();
    let check = |content: &str| {
        let value: Value = serde_json::from_str(content).unwrap_or_else(|e| panic!("{e}: {content:?}"));
        let object = value.as_object().unwrap_or_else(|| panic!("{content:?}"));
        assert_eq!(object.len(), 4, "{content:?}");
        for (key, most) in [("reason", 60), ("summary", 80)] {
            let length = object[key].as_str().unwrap_or_else(|| panic!("{key}: {content:?}")).chars().count();
            assert!(length <= most, "{key} has {length} characters: {content:?}");
        }
        for (key, least, most) in [("priority", 1, 5), ("count", 0, 1000)] {
            let whole = object[key].as_i64().unwrap_or_else(|| panic!("{key}: {content:?}"));
            assert!((least..=most).contains(&whole), "{key} is {whole}: {content:?}");
        }
    };
    // each prompt twice: the second answer finds what the first wrote between its values
    let run = |head: bool, proposals: bool| -> Vec<Vec<u32>> {
        let constraints = Constraints::new(proposals, usize::MAX);
        let (worker, handle) = serve(&dir, head, &constraints);
        let mut answers = Vec::new();
        let start = std::time::Instant::now();
        for tokens in prompts.iter().chain(&prompts) {
            let grammar = || Grammar::from_schema(&schema).map_err(|e| e.to_string());
            let format = Format {
                schema: constraints.schema("triage", grammar).unwrap(),
                after: text.closes_reasoning().filter(|_| text.is_qwen4() && text.opens_reasoning(tokens)),
                stops: text.stop_ids.clone(),
                compact: false,
                task: constraints.task("triage"),
            };
            let mut request = Request::new(tokens.clone(), 400);
            request.stop = text.stop_ids.iter().map(|&id| vec![id]).collect();
            request.speculate = head as u32;
            let (generation, mut hold) =
                constraints.submit(&handle, request, Some(format), || text.token_bytes()).unwrap();
            let mut answer = Vec::new();
            for token in generation {
                let token = token.unwrap();
                if hold.as_mut().is_some_and(|hold| hold.ended_before(token)) {
                    break;
                }
                answer.push(token);
            }
            answers.push(answer);
        }
        let seconds = start.elapsed().as_secs_f64();
        let stats = settled(&handle);
        let counts = constraints.counts();
        let count = |counter: &std::sync::atomic::AtomicU64| counter.load(Ordering::Relaxed);
        let tokens: usize = answers.iter().map(Vec::len).sum();
        println!(
            "head {head}, proposals {proposals}: {tokens} tokens in {seconds:.1} s, {} steps; proposed {}, accepted \
             {}; {} masks built in {:.1} ms ({:.2} ms each), the hook {:.1} ms in all; expected {} forced and {} \
             agreed, refused {}",
            stats.steps,
            stats.proposed,
            stats.accepted,
            count(&counts.masks),
            count(&counts.mask_micros) as f64 / 1e3,
            count(&counts.mask_micros) as f64 / 1e3 / count(&counts.masks).max(1) as f64,
            count(&counts.micros) as f64 / 1e3,
            count(&counts.expected_forced),
            count(&counts.expected_agreed),
            count(&counts.refused),
        );
        drop(handle);
        drop(worker);
        answers
    };
    let plain = run(false, false);
    for answer in &plain {
        let (last, written) = answer.split_last().unwrap();
        assert!(text.stop_ids.contains(last), "an answer that did not end: {:?}", text.decode(answer));
        let content = text.decode(written).unwrap();
        println!("{content}");
        check(&content);
    }
    for head in [false, true] {
        let held = run(head, true);
        for (i, (a, b)) in plain.iter().zip(&held).enumerate() {
            let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
            assert_eq!(a, b, "head {head}, answer {i}: {same} of {} tokens the same", a.len());
        }
    }
}
