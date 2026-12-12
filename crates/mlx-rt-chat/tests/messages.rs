//! A request's messages before the template: images taken out of them, `data:` URLs read, and the
//! messages as mlx-lm's server gives them to a template.
use mlx_rt_chat::{data_url, image_parts, qwen35, template_messages, Json};

fn json(text: &str) -> Json {
    Json::parse(text).unwrap()
}

fn failure<T>(result: Result<T, mlx_rt_chat::Failure>) -> String {
    result.err().expect("an error").to_string()
}

#[test]
fn image_url_parts_become_image_parts() {
    let messages = json(
        r#"[{"role": "system", "content": "be brief"},
            {"role": "user", "content": [{"type": "text", "text": "and these?"},
                                         {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAEC"}},
                                         {"type": "image_url", "image_url": "data:image/jpeg;base64,AwQ="},
                                         {"type": "image"}]}]"#,
    );
    let (messages, urls) = image_parts(&messages).unwrap();
    assert_eq!(urls, ["data:image/png;base64,AAEC", "data:image/jpeg;base64,AwQ="]);
    let expected = json(
        r#"[{"role": "system", "content": "be brief"},
            {"role": "user", "content": [{"type": "text", "text": "and these?"},
                                         {"type": "image"}, {"type": "image"}, {"type": "image"}]}]"#,
    );
    assert_eq!(messages, expected);

    let audio = json(r#"[{"role": "user", "content": [{"type": "input_audio"}]}]"#);
    assert_eq!(
        failure(image_parts(&audio)),
        r#"a content part of type Some("input_audio"): text and image_url are read"#
    );
    let no_url = json(r#"[{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]"#);
    assert_eq!(failure(image_parts(&no_url)), "an `image_url` part without a URL");
}

#[test]
fn data_urls_in_base64() {
    assert_eq!(data_url("data:image/png;base64,AAEC").unwrap(), [0, 1, 2]);
    // padded or not, with line breaks, in the URL-safe alphabet
    assert_eq!(data_url("data:image/png;base64,AwQ=").unwrap(), [3, 4]);
    assert_eq!(data_url("data:image/png;base64,AwQ").unwrap(), [3, 4]);
    assert_eq!(data_url("data:image/png;base64,AA\r\nEC").unwrap(), [0, 1, 2]);
    assert_eq!(data_url("data:;base64,-_-_").unwrap(), [0xfb, 0xff, 0xbf]);

    assert_eq!(failure(data_url("https://example.com/a.png")), "images are read from data: URLs only");
    assert_eq!(failure(data_url("data:image/png;base64")), "a data: URL without a comma");
    assert_eq!(failure(data_url("data:image/png,AAEC")), "a data: URL that is not base64");
    assert_eq!(failure(data_url("data:image/png;base64,AA*C")), "a data: URL that is not valid base64");
}

#[test]
fn messages_as_mlx_lm_gives_them_to_a_template() {
    let mut messages = json(
        r#"[{"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "now", "arguments": "{\"zone\": \"UTC\", \"at\": 1}"}},
                {"id": "2", "type": "function", "function": {"name": "nothing", "arguments": ""}},
                {"id": "3", "type": "function", "function": {"name": "given", "arguments": {"b": 2, "a": 1}}}]},
            {"role": "tool", "content": "12:00"}]"#,
    );
    template_messages(&mut messages).unwrap();
    // a content of null is the empty string; arguments as a string of JSON are the object, its
    // keys in their order; empty arguments and an object stay as they are
    let expected = json(
        r#"[{"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "now", "arguments": {"zone": "UTC", "at": 1}}},
                {"id": "2", "type": "function", "function": {"name": "nothing", "arguments": ""}},
                {"id": "3", "type": "function", "function": {"name": "given", "arguments": {"b": 2, "a": 1}}}]},
            {"role": "tool", "content": "12:00"}]"#,
    );
    // (`Json` compares objects with their keys in order)
    assert_eq!(messages, expected);
}

#[test]
fn a_key_given_twice_keeps_the_first_place_and_the_last_value() {
    let object = json(r#"{"b": 1, "a": 2, "b": 3}"#);
    assert_eq!(object, Json::Object(vec![("b".into(), json("3")), ("a".into(), json("2"))]));
}

#[test]
fn qwen_s_format_by_hand() {
    assert_eq!(
        qwen35::chat_prompt("  Why is the sky blue?\n"),
        "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}
