//! Chat requests to prompts on the template of `tests/tiny-tools`, against what Hugging Face
//! transformers renders for each of them through mlx-lm's handling of the messages
//! (`tests/tiny-tools/reference.json`, written by `tools/template_reference.py make`). The
//! tokenizer has one token per byte, the byte's value: the ids are the prompt's bytes.
use std::path::{Path, PathBuf};

use mlx_rt_chat::{Json, Text};
use serde_json::Value;

const TOOLS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tiny-tools");

fn failure<T>(result: Result<T, mlx_rt_chat::Failure>) -> String {
    result.err().expect("an error").to_string()
}

#[test]
fn every_request_of_the_reference() {
    let text = Text::from_dir(Path::new(TOOLS)).unwrap();
    let reference = std::fs::read_to_string(format!("{TOOLS}/reference.json")).unwrap();
    let reference: Value = serde_json::from_str(&reference).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    assert!(cases.len() >= 7);
    for case in cases {
        // the body as the file has it: the order of the keys is part of what is checked
        let request = Json::parse(case["body"].as_str().unwrap()).unwrap();
        let (ids, images) = text.request_prompt(&request).unwrap();
        assert!(images.is_empty());
        let bytes: Vec<u8> = ids.iter().map(|&id| u8::try_from(id).unwrap()).collect();
        assert_eq!(String::from_utf8_lossy(&bytes), case["text"].as_str().unwrap(), "{}", case["name"]);
    }
}

#[test]
fn what_a_request_must_have() {
    let text = Text::from_dir(Path::new(TOOLS)).unwrap();
    let request = |body: &str| text.request_prompt(&Json::parse(body).unwrap());
    assert_eq!(failure(request(r#"{"prompt": "hi"}"#)), "`messages` is needed");
    assert_eq!(failure(request(r#"{"messages": {"role": "user"}}"#)), "`messages` is a list");
    let call = r#"{"function": {"name": "now", "arguments": "{not json"}}"#;
    let body = format!(
        r#"{{"messages": [{{"role": "user", "content": "hi"}}, {{"role": "assistant", "content": null, "tool_calls": [{call}]}}]}}"#
    );
    assert!(failure(request(&body)).starts_with("the arguments of a tool call are not JSON: "));
}

#[test]
fn a_model_without_a_template() {
    let dir: PathBuf = std::env::temp_dir().join(format!("mlx-rt-chat-no-template-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(format!("{TOOLS}/tokenizer.json"), dir.join("tokenizer.json")).unwrap();
    let text = Text::from_dir(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    let text = text.unwrap();
    // no tokenizer_config.json, generation_config.json or config.json: nothing ends a generation
    assert!(text.stop_ids.is_empty());
    let request = Json::parse(r#"{"messages": [{"role": "user", "content": "hi"}]}"#).unwrap();
    assert_eq!(failure(text.request_prompt(&request)), "the model has no chat template");
    // a plain prompt needs none
    assert_eq!(text.encode("hi").unwrap(), [104, 105]);

    let missing = std::env::temp_dir().join(format!("mlx-rt-chat-nothing-{}", std::process::id()));
    assert!(failure(Text::from_dir(&missing)).starts_with(&missing.join("tokenizer.json").display().to_string()));
}

/// A template that marks the assistant's tokens with `{% generation %}` renders as the same
/// template without the tags.
#[test]
fn a_template_with_generation_tags() {
    let template = "{%- for message in messages -%}\n    {%- if message.role == 'assistant' -%}\n        \
        {{- '<a>' -}}\n        {%- generation -%}\n        {%- set said = message.content | trim -%}\n        \
        {{- said + '</a>' -}}\n        {%- endgeneration -%}\n        {{- '\\n' -}}\n    {%- else -%}\n        \
        {{- '<u>' + message.content + '</u>\\n' -}}\n    {%- endif -%}\n{%- endfor -%}\n\
        {%- if add_generation_prompt -%}\n    {{- '<a>' -}}\n{%- endif -%}\n";
    let prompt = |template: &str, name: &str| {
        let dir: PathBuf = std::env::temp_dir().join(format!("mlx-rt-chat-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(format!("{TOOLS}/tokenizer.json"), dir.join("tokenizer.json")).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), template).unwrap();
        let text = Text::from_dir(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        let body = r#"{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": " yes "},
            {"role": "user", "content": "more"}]}"#;
        let (ids, _) = text.unwrap().request_prompt(&Json::parse(body).unwrap()).unwrap();
        String::from_utf8(ids.iter().map(|&id| u8::try_from(id).unwrap()).collect()).unwrap()
    };
    let plain = template.replace("{%- generation -%}\n", "").replace("{%- endgeneration -%}\n", "");
    assert!(!plain.contains("generation -%}"));
    let with_tags = prompt(template, "generation-tags");
    assert_eq!(with_tags, "<u>hi</u>\n<a>yes</a>\n<u>more</u>\n<a>");
    assert_eq!(with_tags, prompt(&plain, "no-generation-tags"));
}

#[test]
fn the_turns_of_a_conversation_name_the_same_points() {
    let text = Text::from_dir(Path::new(TOOLS)).unwrap();
    let points = |body: &str| {
        let request = Json::parse(body).unwrap();
        let (prompt, _) = text.request_prompt(&request).unwrap();
        let points = text.turn_points(&request, &prompt);
        (prompt, points)
    };
    let start = r#"{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is the time?"}"#;
    let (first, first_points) = points(&format!(r#"{{"messages": [{start}]}}"#));
    let (next, next_points) = points(&format!(
        r#"{{"messages": [{start}, {{"role": "assistant", "content": "Noon."}}, {{"role": "user", "content": "And the day?"}}]}}"#
    ));
    // the two prompts part where the answer starts, or a token further on (this template opens
    // the conversation's last assistant message with another tag than the earlier ones): the
    // next request names a position after the user message that both prompts have, and the
    // position before it
    let parts = first.iter().zip(&next).take_while(|(a, b)| a == b).count() as u32;
    let system = first_points[0];
    let answer = next_points.iter().copied().filter(|&point| point <= parts).max().unwrap();
    assert!(answer > system + 1 && parts - answer <= 1, "{answer} of {next_points:?}, parting at {parts}");
    assert!(next_points.contains(&(answer - 1)), "{next_points:?}");
    // the first request names it too, unless its prompt ends there
    assert_eq!(first_points.contains(&answer), (answer as usize) < first.len(), "{first_points:?}");
    // the end of the system message is the first point of both, and the next request names
    // every point of the first
    assert!(system < parts, "{first_points:?}");
    assert_eq!(first_points[0], next_points[0]);
    for point in &first_points {
        assert!(next_points.contains(point), "{point} of {first_points:?} in {next_points:?}");
    }
    assert!(next_points.windows(2).all(|pair| pair[0] < pair[1]), "{next_points:?}");
    // and where its own answer starts, further on, unless its prompt ends there
    assert!(next_points.iter().all(|&point| (point as usize) < next.len()));
    // nothing to name without messages before the answer but the one
    let (_, alone) = points(r#"{"messages": [{"role": "user", "content": "hi"}]}"#);
    assert!(alone.len() <= 2, "{alone:?}");
}
