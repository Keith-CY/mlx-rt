//! What holding lengths of strings and bounds of integers costs with a real vocabulary: the
//! states an answer passes through at its tokens (each needs a mask of the vocabulary, built
//! once and kept by whoever holds the answers), and the time [`Vocabulary::allowed`] takes at
//! them. Ignored unless asked for:
//!
//! - `MLX_RT_QWEN4_MODEL`: a checkpoint's directory, for its tokenizer.
//!
//! Prints a line per case; with `--release` for times worth reading.
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;

use mlx_rt_chat::json::{Grammar, State, Vocabulary};
use mlx_rt_chat::Text;
use serde_json::{json, Value};

const ENGLISH: &str = "The supplier confirmed that the delayed shipment of spare parts will leave the port on \
    Thursday, and asks whether the open invoice can be settled before the end of the month. ";
const CHINESE: &str =
    "供应商确认延误的备件将于周四离港，并询问未结清的发票能否在月底之前付清，另外下周的评审会议需要提前预订会议室。";

/// `count` characters of `text`, repeated as often as it takes.
fn characters(text: &str, count: usize) -> String {
    text.chars().cycle().take(count).collect()
}

/// The states of `grammar` at the tokens of `answer`, the one before its first token included,
/// and how many tokens it has.
fn states(text: &Text, vocabulary: &Vocabulary, grammar: &Grammar, answer: &str) -> (Vec<State>, usize) {
    let tokens = text.encode_plain(answer).unwrap();
    let mut state = grammar.start();
    let mut states = vec![state];
    for &token in &tokens {
        let bytes = vocabulary.bytes(token).unwrap_or_else(|| panic!("token {token} writes nothing"));
        state = grammar.feed(&state, bytes).unwrap_or_else(|| panic!("not taken: {answer}"));
        states.push(state);
    }
    assert!(grammar.complete(&state), "{answer}");
    (states, tokens.len())
}

#[test]
#[ignore = "needs a real checkpoint's tokenizer: MLX_RT_QWEN4_MODEL"]
fn masks_of_lengths_and_bounds() {
    let dir = PathBuf::from(std::env::var("MLX_RT_QWEN4_MODEL").expect("MLX_RT_QWEN4_MODEL"));
    let text = Text::from_dir(&dir).unwrap();
    let start = Instant::now();
    let vocabulary = Vocabulary::new(text.token_bytes());
    println!("a vocabulary of {} tokens, read in {:.1} ms", vocabulary.len(), start.elapsed().as_secs_f64() * 1e3);
    let object = |key: &str, held: Value, free: Value| {
        let schema = |value: Value| json!({"type": "object", "additionalProperties": false, "required": [key], "properties": {key: value}});
        (schema(held), schema(free))
    };
    let string =
        |key: &str, most: u64| object(key, json!({"type": "string", "maxLength": most}), json!({"type": "string"}));
    let whole = |key: &str, least: i64, most: i64| {
        object(key, json!({"type": "integer", "minimum": least, "maximum": most}), json!({"type": "integer"}))
    };
    let texts = |key: &str, lengths: &[usize]| -> Vec<String> {
        lengths
            .iter()
            .flat_map(|&length| [ENGLISH, CHINESE].map(|text| json!({key: characters(text, length)}).to_string()))
            .collect()
    };
    let numbers = |key: &str, values: &[i64]| -> Vec<String> {
        values.iter().map(|value| json!({key: value}).to_string()).collect()
    };
    let cases: Vec<(&str, (Value, Value), Vec<String>)> = vec![
        ("maxLength 60", string("reason", 60), texts("reason", &[0, 12, 37, 60])),
        ("maxLength 80", string("summary", 80), texts("summary", &[0, 25, 61, 80])),
        ("maxLength 1000", string("body", 1000), texts("body", &[90, 400, 1000])),
        ("integer 1 to 5", whole("priority", 1, 5), numbers("priority", &[1, 2, 3, 4, 5])),
        ("integer 0 to 1000", whole("count", 0, 1000), numbers("count", &[0, 7, 10, 42, 100, 538, 999, 1000])),
        (
            "integer -500000 to 500000",
            whole("offset", -500_000, 500_000),
            numbers("offset", &[0, -1, 77, -4096, 123456, -500000, 500000]),
        ),
    ];
    for (name, (held, free), answers) in &cases {
        let mut line = format!("{name}: {} answers", answers.len());
        for (kind, schema) in [("held", held), ("free", free)] {
            let grammar = Grammar::from_schema(schema).unwrap();
            let (mut distinct, mut most, mut tokens) = (HashSet::new(), 0usize, 0usize);
            for answer in answers {
                let (states, count) = states(&text, &vocabulary, &grammar, answer);
                most = most.max(states.iter().collect::<HashSet<_>>().len());
                tokens += count;
                distinct.extend(states);
            }
            // each state's mask, built as whoever holds an answer builds it: once
            let (mut total, mut slowest, mut allowed) = (0.0f64, 0.0f64, 0usize);
            for state in &distinct {
                let start = Instant::now();
                let mask = vocabulary.allowed(&grammar, state);
                let seconds = start.elapsed().as_secs_f64();
                total += seconds;
                slowest = slowest.max(seconds);
                allowed += mask.iter().filter(|allowed| **allowed).count();
            }
            line += &format!(
                "; {kind}: {tokens} tokens, {} states ({most} the most in one answer), a mask in {:.2} ms ({:.2} the \
                 slowest), {} tokens allowed on average",
                distinct.len(),
                total * 1e3 / distinct.len() as f64,
                slowest * 1e3,
                allowed / distinct.len(),
            );
        }
        println!("{line}");
    }
}
