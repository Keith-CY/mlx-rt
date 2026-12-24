//! Requests read and answers written, without a model: what a body sets, the prompt of a
//! completion, images placed in a prompt, and generated tokens to the chunks of a stream and to
//! one body, on the tokenizer of `crates/mlx-rt-chat/tests/tiny-tools` (one token per byte, the
//! byte's value).
use std::path::Path;
use std::sync::Arc;

use mlx_rt::serve::Finish;
use mlx_rt_chat::{Json, Text};
use mlx_rt_models::{ImageTokens, PreparedImage};
use mlx_rt_server::{
    bearer, content_hash, error_body, expand_images, image_hash, place_images, usage, Answer, Invalid, Kind, Limits,
    Params, Piece, Policy, Prepared, Refusal, ResponseFormat, Shape, Source, Stops,
};
use serde_json::{json, Value};

const TOOLS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../mlx-rt-chat/tests/tiny-tools");

fn text() -> Text {
    Text::from_dir(Path::new(TOOLS)).unwrap()
}

fn refused(body: Value) -> String {
    Params::parse(&body, &Limits::default()).expect_err("the body is refused").to_string()
}

#[test]
fn a_body_that_sets_nothing_has_the_defaults() {
    let params = Params::parse(&json!({}), &Limits::default()).unwrap();
    assert!(!params.stream && !params.usage_chunk && !params.ignore_eos);
    assert_eq!(params.max_tokens, 256);
    assert_eq!(params.sampling.temperature, 1.0);
    assert_eq!((params.sampling.top_k, params.sampling.top_p, params.sampling.min_p), (None, None, None));
    assert_eq!((params.sampling.repetition_penalty, params.sampling.presence_penalty), (None, None));
    assert!(params.stops.is_empty());
    assert_eq!(params.frequency_penalty, None);
    assert_eq!(params.num_draft_tokens, None);
    assert_eq!(params.response_format, None);
}

#[test]
fn a_body_sets_what_the_interface_names() {
    let body = json!({
        "max_tokens": 7, "max_completion_tokens": 9, "temperature": 0, "top_p": 0.5, "top_k": 40, "min_p": 0.1,
        "repetition_penalty": 1.1, "presence_penalty": 0.5, "frequency_penalty": 0.25, "seed": 3, "stop": ["a", "bc"], "ignore_eos": true,
        "num_draft_tokens": 4, "stream": true, "stream_options": {"include_usage": true}, "n": 1,
        "response_format": {"type": "json_object"},
    });
    let params = Params::parse(&body, &Limits::default()).unwrap();
    // `max_completion_tokens` before `max_tokens`
    assert_eq!(params.max_tokens, 9);
    assert_eq!(params.sampling.temperature, 0.0);
    assert_eq!((params.sampling.top_k, params.sampling.top_p, params.sampling.min_p), (Some(40), Some(0.5), Some(0.1)));
    assert_eq!((params.sampling.repetition_penalty, params.sampling.presence_penalty), (Some(1.1), Some(0.5)));
    assert_eq!(params.frequency_penalty, Some(0.25));
    assert_eq!(params.sampling.seed, 3);
    assert_eq!(params.stops, ["a", "bc"]);
    assert!(params.ignore_eos && params.stream && params.usage_chunk);
    assert_eq!(params.num_draft_tokens, Some(4));
    assert_eq!(params.response_format, Some(ResponseFormat::JsonObject));
}

#[test]
fn values_that_change_nothing_are_left_out() {
    let body = json!({"top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0,
        "frequency_penalty": 0.0, "stop": "x", "response_format": {"type": "text"}});
    let params = Params::parse(&body, &Limits::default()).unwrap();
    assert_eq!(params.frequency_penalty, None);
    assert_eq!((params.sampling.top_k, params.sampling.top_p, params.sampling.min_p), (None, None, None));
    assert_eq!((params.sampling.repetition_penalty, params.sampling.presence_penalty), (None, None));
    assert_eq!(params.stops, ["x"]);
    assert_eq!(params.response_format, None);
}

#[test]
fn a_schema_is_kept_as_the_request_wrote_it() {
    let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}});
    let body = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}});
    let params = Params::parse(&body, &Limits::default()).unwrap();
    assert_eq!(params.response_format, Some(ResponseFormat::JsonSchema(schema)));
}

#[test]
fn what_a_body_has_wrong_is_said() {
    assert_eq!(refused(json!({"max_tokens": 0})), "`max_tokens` is between 1 and 1000000");
    assert_eq!(refused(json!({"max_tokens": 1000001})), "`max_tokens` is between 1 and 1000000");
    assert_eq!(refused(json!({"n": 2})), "only `n` = 1 is served");
    assert_eq!(refused(json!({"stop": 3})), "`stop` is a string or a list of strings");
    assert_eq!(
        refused(json!({"response_format": {"type": "xml"}})),
        "`response_format.type` is `text`, `json_object` or `json_schema`"
    );
    assert_eq!(
        refused(json!({"response_format": {"type": "json_schema"}})),
        "`response_format.json_schema.schema` is missing"
    );
    // the first of two
    assert_eq!(refused(json!({"max_tokens": 0, "n": 2})), "`max_tokens` is between 1 and 1000000");
}

#[test]
fn limits_bound_and_default_max_tokens() {
    let limits = Limits::new().max_tokens(100).default_max_tokens(32);
    assert_eq!(Params::parse(&json!({}), &limits).unwrap().max_tokens, 32);
    assert_eq!(Params::parse(&json!({"max_tokens": 100}), &limits).unwrap().max_tokens, 100);
    let error = Params::parse(&json!({"max_tokens": 101}), &limits).unwrap_err().to_string();
    assert_eq!(error, "`max_tokens` is between 1 and 100");
    assert_eq!(Limits::default(), Limits::new());
    assert_eq!(Limits::new().max_body_bytes(Some(5)).max_prompt_tokens(Some(6)).max_body_bytes, Some(5));
}

#[test]
fn the_prompt_of_a_completion() {
    let body = json!({"prompt": "hi"});
    assert!(matches!(Source::completion(&body), Ok(Source::Text("hi"))));
    let body = json!({"prompt": ["hi"]});
    assert!(matches!(Source::completion(&body), Ok(Source::Text("hi"))));
    let body = json!({"prompt": [1, 2, 3]});
    assert!(matches!(Source::completion(&body), Ok(Source::Tokens(ids)) if ids == [1, 2, 3]));
    for body in [json!({}), json!({"prompt": 3}), json!({"prompt": ["a", "b"]}), json!({"prompt": [1, "a"]})] {
        let error = Source::completion(&body).unwrap_err().to_string();
        assert_eq!(error, "`prompt` is a string or a list of token ids");
    }
}

fn image(soft_tokens: usize) -> PreparedImage {
    PreparedImage { height: 1, width: 1, pixels: vec![0.0; 3], soft_tokens, places: None }
}

#[test]
fn images_take_their_places_in_the_prompt() {
    let tokens = ImageTokens { image: 9, begin: 7, end: 8 };
    // the first placeholder bare, the second between the begin and end tokens already
    let (prompt, placed) = expand_images(vec![1, 9, 2, 7, 9, 8, 3], vec![image(2), image(3)], tokens).unwrap();
    assert_eq!(prompt, [1, 7, 9, 9, 8, 2, 7, 9, 9, 9, 8, 3]);
    assert_eq!(placed.iter().map(|(start, image)| (*start, image.soft_tokens)).collect::<Vec<_>>(), [(2, 2), (7, 3)]);
    let error = expand_images(vec![1, 9], vec![], tokens).unwrap_err().to_string();
    assert_eq!(error, "0 images and 1 places for them in the prompt");
}

#[test]
fn errors_and_usage_have_the_interface_s_shape() {
    assert_eq!(error_body("no", "server_error"), json!({"error": {"message": "no", "type": "server_error"}}));
    let refusal = Refusal::invalid("the prompt is empty");
    assert_eq!(refusal.status, 400);
    assert_eq!(refusal.body, json!({"error": {"message": "the prompt is empty", "type": "invalid_request_error"}}));
    assert_eq!(refusal.message(), "the prompt is empty");
    assert_eq!(Refusal::server(503, "busy").body["error"]["type"], "server_error");
    assert_eq!(
        usage(10, 5, 4),
        json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 4}})
    );
    assert!(bearer(Some("Bearer key"), "key") && bearer(Some("Bearer key "), "key"));
    assert!(!bearer(Some("Bearer other"), "key") && !bearer(Some("key"), "key") && !bearer(None, "key"));
}

/// A request for `kind` with the prompt `abc`.
fn prepared(kind: Kind, stream: bool) -> Prepared {
    let mut prepared = Prepared::new(kind, "tiny", b"abc".iter().map(|&byte| byte.into()).collect(), 16);
    prepared.stream = stream;
    prepared
}

/// The answer to `prepared` whose tokens are the bytes of `generated`: what each token sent,
/// and what the end sent.
fn answered(mut prepared: Prepared, generated: &str, finish: Finish) -> (Option<Value>, Vec<Value>, Vec<Value>) {
    let text = text();
    let mut answer = Answer::new(&mut prepared, 5, None, Arc::new(()));
    let opening = answer.opening();
    let mut sent = Vec::new();
    for byte in generated.bytes() {
        sent.extend(answer.push(&text, byte.into()).unwrap());
        if answer.done() {
            break;
        }
    }
    let last = answer.finish(&text, Some(&finish), 2);
    (opening, sent, last)
}

#[test]
fn a_chat_answer_in_one_body() {
    let (opening, sent, last) = answered(prepared(Kind::Chat, false), "hello", Finish::Length);
    assert!(opening.is_none() && sent.is_empty());
    let [body] = last.as_slice() else { panic!("one body: {last:?}") };
    assert_eq!(body["id"], "chatcmpl-5");
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "tiny");
    assert!(body["created"].as_u64().unwrap() > 0);
    assert_eq!(
        body["choices"],
        json!([{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "length"}])
    );
    assert_eq!(body["usage"], usage(3, 5, 2));
}

#[test]
fn a_completion_in_one_body() {
    let (_, _, last) = answered(prepared(Kind::Completion, false), "hello", Finish::Stop);
    assert_eq!(last[0]["id"], "cmpl-5");
    assert_eq!(last[0]["object"], "text_completion");
    assert_eq!(last[0]["choices"], json!([{"index": 0, "text": "hello", "finish_reason": "stop", "logprobs": null}]));
}

#[test]
fn a_stream_has_a_chunk_per_token_and_the_usage_on_the_last() {
    let (opening, sent, last) = answered(prepared(Kind::Chat, true), "hé", Finish::Stop);
    let opening = opening.expect("a chat stream opens with the role");
    assert_eq!(opening["object"], "chat.completion.chunk");
    assert_eq!(
        opening["choices"],
        json!([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}])
    );
    assert!(opening.get("usage").is_none());
    // three tokens: the é is two bytes, and its first sends an empty chunk
    let contents: Vec<&str> =
        sent.iter().map(|chunk| chunk["choices"][0]["delta"]["content"].as_str().unwrap()).collect();
    assert_eq!(contents, ["h", "", "é"]);
    assert!(sent.iter().all(|chunk| chunk["choices"][0]["finish_reason"].is_null() && chunk.get("usage").is_none()));
    let [end] = last.as_slice() else { panic!("one last chunk: {last:?}") };
    assert_eq!(end["choices"][0]["finish_reason"], "stop");
    assert_eq!(end["choices"][0]["delta"]["content"], "");
    assert_eq!(end["usage"], usage(3, 3, 2));
    // one answer, one id and one time
    assert!(sent
        .iter()
        .chain([end])
        .all(|chunk| chunk["id"] == opening["id"] && chunk["created"] == opening["created"]));
}

#[test]
fn the_usage_on_a_chunk_of_its_own_when_asked() {
    let mut prepared = prepared(Kind::Chat, true);
    prepared.usage_chunk = true;
    let (_, _, last) = answered(prepared, "hi", Finish::Length);
    let [end, alone] = last.as_slice() else { panic!("two last chunks: {last:?}") };
    assert_eq!(end["choices"][0]["finish_reason"], "length");
    assert!(end.get("usage").is_none());
    assert_eq!(alone["choices"], json!([]));
    assert_eq!(alone["usage"], usage(3, 2, 2));
}

#[test]
fn a_completion_stream_has_no_opening_chunk() {
    let (opening, sent, _) = answered(prepared(Kind::Completion, true), "hi", Finish::Length);
    assert!(opening.is_none());
    assert_eq!(sent[0]["object"], "text_completion");
    assert_eq!(sent[0]["choices"], json!([{"index": 0, "text": "h", "finish_reason": null, "logprobs": null}]));
}

#[test]
fn a_stop_string_ends_the_answer_and_is_not_in_it() {
    let mut request = prepared(Kind::Chat, false);
    request.stops = vec!["END".into()];
    // the generation ran to its `max_tokens`; the answer stopped
    let (_, _, last) = answered(request, "abENDcd", Finish::Length);
    assert_eq!(last[0]["choices"][0]["message"]["content"], "ab");
    assert_eq!(last[0]["choices"][0]["finish_reason"], "stop");
    // the tokens up to the one that completed the stop string are counted
    assert_eq!(last[0]["usage"]["completion_tokens"], 5);
}

#[test]
fn an_end_of_sequence_token_is_counted_and_not_written() {
    let mut request = prepared(Kind::Chat, true);
    request.stop_ids = vec![b'!'.into()];
    let (_, sent, last) = answered(request, "hi!", Finish::Stop);
    assert_eq!(sent.len(), 2);
    assert_eq!(last[0]["usage"]["completion_tokens"], 3);
    assert_eq!(last[0]["choices"][0]["finish_reason"], "stop");
}

#[test]
fn reasoning_goes_apart_from_the_content() {
    let mut request = prepared(Kind::Chat, false);
    request.reasoning = Some(true);
    let (_, _, last) = answered(request, "let me see\n</think>\n\nfour", Finish::Stop);
    assert_eq!(
        last[0]["choices"][0]["message"],
        json!({"role": "assistant", "content": "four", "reasoning_content": "let me see"})
    );
    let mut request = prepared(Kind::Chat, true);
    request.reasoning = Some(true);
    let (_, sent, last) = answered(request, "hm</think>ok", Finish::Stop);
    let mut chunks = sent;
    chunks.extend(last);
    let joined = |key: &str| -> String {
        chunks.iter().filter_map(|chunk| chunk["choices"][0]["delta"][key].as_str()).collect()
    };
    assert_eq!((joined("reasoning_content"), joined("content")), ("hm".to_string(), "ok".to_string()));
}

const CALL: &str = "I will look.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
    </function>\n</tool_call>";

fn tools() -> Json {
    Json::parse(
        r#"[{"type": "function", "function": {"name": "get_weather", "parameters":
            {"type": "object", "properties": {"city": {"type": "string"}}}}}]"#,
    )
    .unwrap()
}

#[test]
fn calls_of_tools_are_read_out_of_the_answer() {
    let mut request = prepared(Kind::Chat, false);
    request.tools = Some(Some(tools()));
    let (_, _, last) = answered(request, CALL, Finish::Stop);
    let choice = &last[0]["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "I will look.");
    assert_eq!(
        choice["message"]["tool_calls"],
        json!([{"id": "call_chatcmpl-5_0", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}])
    );

    // in a stream the call is whole in one delta, with its index
    let mut request = prepared(Kind::Chat, true);
    request.tools = Some(Some(tools()));
    let (_, sent, last) = answered(request, CALL, Finish::Stop);
    let mut chunks = sent;
    chunks.extend(last);
    let calls: Vec<&Value> = chunks.iter().filter_map(|chunk| chunk["choices"][0]["delta"].get("tool_calls")).collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0][0]["index"], 0);
    assert_eq!(calls[0][0]["function"]["name"], "get_weather");
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");

    // an answer that is a call alone has no content
    let mut request = prepared(Kind::Chat, false);
    request.tools = Some(None);
    let (_, _, last) = answered(request, "<tool_call>\n<function=a>\n</function>\n</tool_call>", Finish::Stop);
    assert!(last[0]["choices"][0]["message"]["content"].is_null());
    // and one cut by `max_tokens` keeps its reason
    let mut request = prepared(Kind::Chat, false);
    request.tools = Some(None);
    let (_, _, last) = answered(request, "<tool_call>\n<function=a>\n</function>\n</tool_call>", Finish::Length);
    assert_eq!(last[0]["choices"][0]["finish_reason"], "length");
}

/// A policy that puts a field of its own in every answer.
struct Marked;

impl Policy for Marked {
    fn extend(&self, shape: Shape, value: &mut Value) {
        value["shape"] = json!(format!("{shape:?}"));
    }
}

#[test]
fn a_policy_adds_fields_to_chunks_and_bodies() {
    let text = text();
    for (stream, shape) in [(true, "Chunk"), (false, "Answer")] {
        let mut request = prepared(Kind::Chat, stream);
        let mut answer = Answer::new(&mut request, 1, None, Arc::new(Marked));
        let mut values: Vec<Value> = answer.opening().into_iter().collect();
        values.extend(answer.push(&text, b'a'.into()).unwrap());
        values.extend(answer.finish(&text, Some(&Finish::Stop), 0));
        assert!(!values.is_empty() && values.iter().all(|value| value["shape"] == shape), "{values:?}");
    }
}

/// Takes the usage out of the chunks that have choices.
struct UsageAlone;

impl Policy for UsageAlone {
    fn extend(&self, shape: Shape, value: &mut Value) {
        if shape == Shape::Chunk && value["choices"].as_array().is_some_and(|choices| !choices.is_empty()) {
            value.as_object_mut().unwrap().remove("usage");
        }
    }
}

#[test]
fn a_policy_is_given_the_chunk_of_the_usage_as_it_is_sent() {
    let text = text();
    for usage_chunk in [true, false] {
        let mut request = prepared(Kind::Chat, true);
        request.usage_chunk = usage_chunk;
        let mut answer = Answer::new(&mut request, 1, None, Arc::new(UsageAlone));
        answer.push(&text, b'a'.into()).unwrap();
        let last = answer.finish(&text, Some(&Finish::Stop), 0);
        assert_eq!(last.len(), 1 + usize::from(usage_chunk));
        assert!(last[0].get("usage").is_none(), "{last:?}");
        if usage_chunk {
            assert_eq!(last[1]["choices"], json!([]));
            assert_eq!(last[1]["usage"]["total_tokens"], 4);
        }
    }
}

#[test]
fn a_request_adds_fields_to_the_usage_of_its_answer() {
    for stream in [false, true] {
        let mut request = prepared(Kind::Chat, stream);
        request.usage.insert("dropped_messages".to_string(), json!(4));
        let (_, _, last) = answered(request, "hi", Finish::Stop);
        let mut expected = usage(3, 2, 2);
        expected["dropped_messages"] = json!(4);
        assert_eq!(last.last().unwrap()["usage"], expected);
    }
    // on the chunk of the usage alone too
    let mut request = prepared(Kind::Chat, true);
    request.usage_chunk = true;
    request.usage.insert("dropped_messages".to_string(), json!(2));
    let (_, _, last) = answered(request, "hi", Finish::Stop);
    assert!(last[0].get("usage").is_none());
    assert_eq!(last[1]["usage"]["dropped_messages"], 2);
}

#[test]
fn an_answer_tells_its_counts_and_its_finish_reason() {
    let text = text();
    let mut request = prepared(Kind::Chat, true);
    let mut answer = Answer::new(&mut request, 1, None, Arc::new(()));
    assert_eq!((answer.prompt_tokens(), answer.completion_tokens(), answer.finish_reason()), (3, 0, None));
    answer.push(&text, b'a'.into()).unwrap();
    assert_eq!((answer.completion_tokens(), answer.finish_reason()), (1, None));
    answer.finish(&text, Some(&Finish::Length), 0);
    assert_eq!(answer.finish_reason(), Some("length"));
    let mut request = prepared(Kind::Completion, false);
    let mut answer = Answer::new(&mut request, 2, None, Arc::new(()));
    answer.finish(&text, Some(&Finish::Stop), 0);
    assert_eq!(answer.finish_reason(), Some("stop"));
}

#[test]
fn the_default_policy_changes_nothing() {
    let policy: &dyn Policy = &();
    assert!(policy.error(&mlx_rt::Error::new("no")).is_none());
    assert!(policy.authorized("/v1/models", None));
    let mut request = prepared(Kind::Chat, false);
    assert!(policy.review(&mut request, &json!({})).is_ok());
    let mut value = json!({"a": 1});
    policy.extend(Shape::Health, &mut value);
    assert_eq!(value, json!({"a": 1}));
}

#[test]
fn a_strict_server_refuses_values_of_the_wrong_type_or_out_of_range() {
    let strict = Limits::default().strict(true);
    let wrong = [
        (json!({"temperature": "hot"}), "temperature", "`temperature` is a number"),
        (json!({"temperature": -1}), "temperature", "`temperature` is out of range"),
        (json!({"top_p": 2}), "top_p", "`top_p` is out of range"),
        (json!({"min_p": true}), "min_p", "`min_p` is a number"),
        (json!({"top_k": 1.5}), "top_k", "`top_k` is an integer of at least -1"),
        (json!({"repetition_penalty": -0.5}), "repetition_penalty", "`repetition_penalty` is out of range"),
        (json!({"presence_penalty": []}), "presence_penalty", "`presence_penalty` is a number"),
        (json!({"frequency_penalty": "1"}), "frequency_penalty", "`frequency_penalty` is a number"),
        (json!({"max_tokens": "many"}), "max_tokens", "`max_tokens` is a number"),
        (json!({"max_completion_tokens": 0}), "max_completion_tokens", "`max_completion_tokens` is out of range"),
        (json!({"stop": ["a", 1]}), "stop", "`stop` is a string or a list of strings"),
    ];
    for (body, name, message) in wrong {
        let error = Params::parse(&body, &strict).expect_err("refused");
        assert_eq!(Invalid::of(&error), Some(&Invalid::Field { name, message: message.to_string() }), "{body}");
        assert_eq!(error.to_string(), message);
        // a server that is not strict reads the request as if the value were not there
        if !["max_completion_tokens", "temperature"].contains(&name) || body[name].is_string() {
            let params = Params::parse(&body, &Limits::default()).unwrap_or_else(|e| panic!("{body}: {e}"));
            assert_eq!((params.max_tokens, params.sampling.temperature), (256, 1.0), "{body}");
        }
    }
    // nothing, `null` and the values that turn a thing off are no errors
    let body = json!({"temperature": null, "top_p": 0, "top_k": -1, "min_p": 0, "repetition_penalty": 0,
        "max_tokens": null, "stop": null, "presence_penalty": -2, "frequency_penalty": 0});
    let params = Params::parse(&body, &strict).unwrap();
    assert_eq!((params.sampling.temperature, params.sampling.top_k, params.sampling.top_p), (1.0, None, Some(0.0)));
    assert_eq!(params.sampling.repetition_penalty, Some(0.0));
    // what a body has wrong without `strict` is told the same way
    let error = Params::parse(&json!({"n": 2}), &Limits::default()).unwrap_err();
    assert!(matches!(Invalid::of(&error), Some(Invalid::Field { name: "n", .. })));
}

#[test]
fn too_many_tokens_asked_for_and_n_are_refused_clamped_or_not_looked_at() {
    let limits = Limits::default().max_tokens(10);
    let error = Params::parse(&json!({"max_tokens": 99}), &limits).unwrap_err();
    assert!(matches!(Invalid::of(&error), Some(Invalid::Field { name: "max_tokens", .. })));
    let clamped = limits.clone().clamp_max_tokens(true);
    assert_eq!(Params::parse(&json!({"max_tokens": 99}), &clamped).unwrap().max_tokens, 10);
    assert_eq!(Params::parse(&json!({"max_tokens": 4}), &clamped).unwrap().max_tokens, 4);
    // 0 is still no number of tokens
    assert!(Params::parse(&json!({"max_tokens": 0}), &clamped).is_err());
    assert!(Params::parse(&json!({"n": 3}), &Limits::default()).is_err());
    assert!(Params::parse(&json!({"n": 3}), &Limits::default().ignore_n(true)).is_ok());
}

#[test]
fn images_take_their_places_by_the_tokens_they_take() {
    let tokens = ImageTokens { image: 9, begin: 7, end: 8 };
    let (prompt, starts) = place_images(vec![1, 9, 2, 7, 9, 8, 3], &[2, 3], tokens).unwrap();
    assert_eq!(prompt, [1, 7, 9, 9, 8, 2, 7, 9, 9, 9, 8, 3]);
    assert_eq!(starts, [2, 7]);
    let error = place_images(vec![1, 9], &[], tokens).unwrap_err();
    assert!(matches!(Invalid::of(&error), Some(Invalid::Images { .. })), "{error}");
}

#[test]
fn the_hashes_of_images_are_the_same_in_every_build() {
    let hex = |hash: [u8; 16]| hash.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    assert_eq!(hex(content_hash(b"")), "63e82037a53a149961d2effe54e0f714");
    assert_eq!(hex(content_hash(b"an image file")), "0aa268e48fc2e234ccb943ff4ab7ad16");
    let image = PreparedImage { height: 1, width: 1, pixels: vec![0.0, 0.5, 1.0], soft_tokens: 4, places: None };
    assert_eq!(hex(image_hash(&image)), "12e6a54af073ae934a463077ab6127a7");
    // of what the tower sees: not of how many tokens the image takes
    assert_eq!(image_hash(&image), image_hash(&PreparedImage { soft_tokens: 9, ..image.clone() }));
    assert_ne!(image_hash(&image), image_hash(&PreparedImage { width: 3, ..image.clone() }));
}

/// The answer to `prepared` whose tokens are the bytes of `generated`, taken in its parts.
fn taken(mut prepared: Prepared, generated: &str) -> (Answer, Vec<Piece>) {
    let text = text();
    let mut answer = Answer::new(&mut prepared, 5, None, Arc::new(()));
    let mut pieces = Vec::new();
    for byte in generated.bytes() {
        pieces.extend(answer.take(&text, byte.into()).unwrap());
        if answer.done() {
            break;
        }
    }
    pieces.push(answer.rest(&text));
    (answer, pieces)
}

#[test]
fn an_answer_is_taken_in_its_parts_streamed_or_not() {
    let generated = format!("hm</think>\n\n{CALL}");
    for stream in [false, true] {
        let mut request = prepared(Kind::Chat, stream);
        request.reasoning = Some(true);
        request.tools = Some(Some(tools()));
        let (mut answer, pieces) = taken(request, &generated);
        let joined = |part: fn(&Piece) -> &str| pieces.iter().map(part).collect::<String>();
        // the text as the model wrote it, a piece per token, and the same text told apart
        assert_eq!(joined(|piece| &piece.text), generated);
        assert_eq!(pieces.len(), generated.len() + 1);
        assert_eq!(joined(|piece| &piece.reasoning), "hm");
        assert_eq!(joined(|piece| &piece.content), "I will look.");
        let calls: Vec<_> = pieces.iter().flat_map(|piece| &piece.calls).collect();
        assert_eq!(calls.len(), 1);
        assert_eq!((calls[0].0, calls[0].1.name.as_str()), (0, "get_weather"));
        assert!(pieces.iter().any(Piece::is_empty));
        let closing = answer.close(Some(&Finish::Stop), 1);
        assert_eq!(closing.finish_reason, "tool_calls");
        assert_eq!(answer.finish_reason(), Some("tool_calls"));
        assert_eq!(closing.usage, usage(3, generated.len(), 1));
    }
}

#[test]
fn the_chunks_of_a_stream_are_made_of_the_parts() {
    let text = text();
    let generated = "hm</think>ok";
    let mut request = prepared(Kind::Chat, true);
    request.reasoning = Some(true);
    let (_, sent, _) = answered(request, generated, Finish::Stop);
    let mut request = prepared(Kind::Chat, true);
    request.reasoning = Some(true);
    let mut answer = Answer::new(&mut request, 5, None, Arc::new(()));
    let mut made = Vec::new();
    for byte in generated.bytes() {
        let piece = answer.take(&text, byte.into()).unwrap().unwrap();
        made.push(answer.chunk(&piece));
    }
    let without_time = |chunks: &[Value]| -> Vec<Value> {
        let mut chunks = chunks.to_vec();
        chunks.iter_mut().for_each(|chunk| chunk["created"] = json!(0));
        chunks
    };
    assert_eq!(without_time(&made), without_time(&sent));
    assert_eq!(made[0]["created"], json!(answer.created()));
}

#[test]
fn a_caller_matches_stop_strings_in_the_content_it_sends() {
    // the answer's own way: before the stop string, wherever it is written
    let mut request = prepared(Kind::Chat, false);
    request.reasoning = Some(true);
    request.stops = vec!["END".into()];
    let (_, _, last) = answered(request, "the END</think>ab", Finish::Length);
    assert_eq!(last[0]["choices"][0]["message"].get("content"), Some(&json!("")));

    // the caller's: in the content alone, after what it changes, with the stop string kept
    let text = text();
    let mut request = prepared(Kind::Chat, false);
    request.reasoning = Some(true);
    let mut stops = Stops::new(vec!["END".into(), String::new()]).keeping(true);
    let mut answer = Answer::new(&mut request, 5, None, Arc::new(()));
    let (mut thought, mut content) = (String::new(), String::new());
    for byte in "the END</think>a b E N D c d".bytes() {
        let Some(piece) = answer.take(&text, byte.into()).unwrap() else { continue };
        thought.push_str(&piece.reasoning);
        // what the caller changes: no spaces
        content.push_str(&stops.push(&piece.content.replace(' ', "")));
        if stops.stopped() {
            answer.end();
            break;
        }
    }
    assert!(answer.done());
    assert_eq!((thought.as_str(), content.as_str()), ("the END", "abEND"));
    let closing = answer.close(Some(&Finish::Length), 0);
    assert_eq!(closing.finish_reason, "stop");
    assert_eq!(closing.usage["completion_tokens"], "the END</think>a b E N D".len());
}

#[test]
fn stop_strings_hold_back_what_may_be_their_start() {
    let mut stops = Stops::new(vec!["END".into(), "ab".into()]);
    assert_eq!(stops.push("xE"), "x");
    assert_eq!(stops.push("N"), "");
    assert_eq!(stops.push("x a"), "ENx ");
    assert!(!stops.stopped());
    // the string that ends first, and nothing of it or after it
    assert_eq!(stops.push("bEND"), "");
    assert!(stops.stopped());
    assert_eq!((stops.push("more"), stops.finish()), (String::new(), String::new()));
    // an answer that ends on what could have started one has it
    let mut stops = Stops::new(vec!["END".into()]);
    assert_eq!((stops.push("soEN"), stops.finish()), ("so".to_string(), "EN".to_string()));
    // none to match: everything goes on
    let mut stops = Stops::new(Vec::new());
    assert_eq!(stops.push("END"), "END");
}
