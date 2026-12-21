//! Text an engine did not write, on its way into a prompt, and tokens on their way out as text,
//! for programs that put text into a prompt themselves (a scorer, a transcriber, an embedder)
//! and so without the chat template's escaping.
//!
//! - A tokenizer's control markers (`<|im_start|>`, `<tool_call>`), read from a checkpoint's
//!   files ([`markers`]), and text with the markers in it made harmless ([`neutralize`]): text
//!   from outside must not be read as the template's own or as a control token.
//! - The text of each token of a sequence ([`token_texts`]), and a sequence decoded with its
//!   special tokens written out ([`decode_with_specials`], [`special_tokens`]).
//!
//! Nothing here loads a tokenizer: the functions that decode are given the decoder.
//! [`Detokenizer`](crate::Detokenizer) is the same for text sent as it is generated, with stop
//! strings.
use std::fs;
use std::path::Path;

use serde_json::Value;

/// Whether `text` is a marker written with a bar, `<|…>` or `<…|>`: prose does not write such.
pub fn is_piped(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 3 || chars.iter().any(|c| c.is_whitespace()) {
        return false;
    }
    let inner = &chars[1..chars.len() - 1];
    if chars[0] != '<' || chars[chars.len() - 1] != '>' || inner.contains(&'<') || inner.contains(&'>') {
        return false;
    }
    text.starts_with("<|") || text.ends_with("|>")
}

fn object(dir: &Path, name: &str) -> Option<Value> {
    serde_json::from_str::<Value>(&fs::read_to_string(dir.join(name)).ok()?).ok().filter(Value::is_object)
}

/// The `added_tokens` of `tokenizer.json`; for a checkpoint without that file (one of
/// `vocab.json` and `merges.txt`), the `added_tokens_decoder` of `tokenizer_config.json` in the
/// order of the ids. Each is an id and the token's entry; `None` when neither can be read.
fn added_tokens(dir: &Path) -> Option<Vec<(Option<u64>, Value)>> {
    if let Some(Value::Array(listed)) =
        object(dir, "tokenizer.json").and_then(|mut file| file.get_mut("added_tokens").map(Value::take))
    {
        return Some(listed.into_iter().map(|token| (token.get("id").and_then(Value::as_u64), token)).collect());
    }
    let Some(Value::Object(decoder)) =
        object(dir, "tokenizer_config.json").and_then(|mut file| file.get_mut("added_tokens_decoder").map(Value::take))
    else {
        return None;
    };
    let mut listed: Vec<(u64, Value)> =
        decoder.into_iter().map(|(id, token)| (id.parse::<u64>().unwrap_or(0), token)).collect();
    listed.sort_by_key(|(id, _)| *id);
    Some(listed.into_iter().map(|(id, token)| (Some(id), token)).collect())
}

/// The markers of the tokenizer in the checkpoint directory `dir` that text from outside must not
/// write: its added tokens that are marked special, those that are not but that the chat template
/// uses, and those written with a bar ([`is_piped`]). `<unusedN>` placeholders are left out. None
/// when the files cannot be read.
pub fn markers(dir: &Path) -> Vec<String> {
    let Some(added) = added_tokens(dir) else { return Vec::new() };
    let mut template = fs::read_to_string(dir.join("chat_template.jinja")).unwrap_or_default();
    match object(dir, "tokenizer_config.json").as_ref().and_then(|config| config.get("chat_template")) {
        Some(Value::String(text)) => template.push_str(text),
        Some(Value::Null) | None => {}
        Some(other) => template.push_str(&other.to_string()),
    }
    let mut out = Vec::new();
    for (_, token) in &added {
        let Some(content) = token.get("content").and_then(Value::as_str) else { continue };
        if content.chars().count() < 2 || content.trim().is_empty() || content.starts_with("<unused") {
            continue;
        }
        let special = token.get("special").and_then(Value::as_bool).unwrap_or(false);
        let in_template = (content.starts_with('<') || content.starts_with('[')) && template.contains(content);
        if special || is_piped(content) || in_template {
            out.push(content.to_string());
        }
    }
    out
}

/// The added tokens of the tokenizer in `dir` that are marked special: their ids and how they are
/// written. A tokenizer leaves them out of what it decodes; [`decode_with_specials`] writes them
/// from this list.
pub fn special_tokens(dir: &Path) -> Vec<(u32, String)> {
    let special = |token: &Value| token.get("special").and_then(Value::as_bool).unwrap_or(false);
    added_tokens(dir)
        .unwrap_or_default()
        .into_iter()
        .filter(|(_, token)| special(token))
        .filter_map(|(id, token)| Some((u32::try_from(id?).ok()?, token.get("content")?.as_str()?.to_string())))
        .collect()
}

/// `tokens` as text with the special tokens written out, which `decode` leaves out: the runs
/// between the special tokens are decoded each by itself, and a special token is written as
/// `specials` has it.
pub fn decode_with_specials(decode: impl Fn(&[u32]) -> String, specials: &[(u32, String)], tokens: &[u32]) -> String {
    let written = |token: u32| specials.iter().find(|(id, _)| *id == token).map(|(_, text)| text.as_str());
    let (mut out, mut from) = (String::new(), 0);
    for (at, &token) in tokens.iter().enumerate() {
        if let Some(text) = written(token) {
            if at > from {
                out.push_str(&decode(&tokens[from..at]));
            }
            out.push_str(text);
            from = at + 1;
        }
    }
    if from < tokens.len() {
        out.push_str(&decode(&tokens[from..]));
    }
    out
}

/// `text` with every marker in it broken by a zero-width space after its first character, so
/// that it is no longer tokenized as the marker. The longest markers are replaced first.
pub fn neutralize(text: &str, markers: &[String]) -> String {
    let mut sorted: Vec<&str> = markers.iter().map(String::as_str).filter(|marker| !marker.is_empty()).collect();
    sorted.sort_unstable();
    sorted.dedup();
    // a stable sort: markers of one length stay in dictionary order, whatever order the list had
    sorted.sort_by_key(|marker| std::cmp::Reverse(marker.chars().count()));
    let mut text = text.to_string();
    for marker in sorted {
        if !text.contains(marker) {
            continue;
        }
        let mut broken = String::with_capacity(marker.len() + 3);
        for (i, c) in marker.chars().enumerate() {
            broken.push(c);
            if i == 0 {
                broken.push('\u{200B}');
            }
        }
        text = text.replace(marker, &broken);
    }
    text
}

/// The text of each token of a sequence: what decoding the tokens up to and with it adds to
/// decoding those before it. Where a character is cut into several tokens the first ones have no
/// text and the one that completes it has the character.
pub fn token_texts(decode: impl Fn(&[u32]) -> String, tokens: &[u32]) -> Vec<String> {
    let (mut out, mut before) = (Vec::with_capacity(tokens.len()), String::new());
    for end in 1..=tokens.len() {
        let now = decode(&tokens[..end]).replace('\u{FFFD}', "");
        out.push(match now.strip_prefix(before.as_str()) {
            Some(more) => more.to_string(),
            None => now.clone(),
        });
        before = now;
    }
    out
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// A directory for one test, removed when dropped.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(label: &str) -> Scratch {
            let dir = std::env::temp_dir().join(format!("mlx-rt-chat-{label}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn piped_markers() {
        assert!(is_piped("<|endoftext|>"));
        assert!(is_piped("<start|>"));
        assert!(!is_piped("<think>"));
        assert!(!is_piped("<| a |>"));
        assert!(!is_piped("<|a<b|>"));
    }

    #[test]
    fn neutralize_breaks_markers_longest_first() {
        let markers = ["<|im|>".to_string(), "<|im_start|>".to_string(), String::new()];
        assert_eq!(neutralize("a<|im_start|>b<|im|>", &markers), "a<\u{200B}|im_start|>b<\u{200B}|im|>");
        assert_eq!(neutralize("no marker here", &["<|x|>".to_string()]), "no marker here");
    }

    #[test]
    fn markers_come_from_the_tokenizer_files() {
        let dir = Scratch::new("markers");
        let tokenizer = r#"{"added_tokens": [
          {"id": 7, "content": "<|endoftext|>", "special": true},
          {"id": 8, "content": "<think>", "special": false},
          {"id": 9, "content": "<tool_call>", "special": false},
          {"id": 10, "content": "<unused3>", "special": true},
          {"id": 11, "content": "<|box|>", "special": false},
          {"id": 12, "content": " ", "special": true}
        ]}"#;
        fs::write(dir.0.join("tokenizer.json"), tokenizer).unwrap();
        fs::write(dir.0.join("tokenizer_config.json"), r#"{"chat_template": "x <tool_call> y"}"#).unwrap();
        assert_eq!(markers(&dir.0), ["<|endoftext|>", "<tool_call>", "<|box|>"]);
        assert!(markers(&dir.0.join("none")).is_empty());
        assert_eq!(
            special_tokens(&dir.0),
            [(7, "<|endoftext|>".to_string()), (10, "<unused3>".to_string()), (12, " ".to_string())]
        );
    }

    /// A directory without `tokenizer.json`: the markers are in the `added_tokens_decoder` of
    /// `tokenizer_config.json`, in the order of their ids.
    #[test]
    fn markers_come_from_the_added_tokens_decoder_without_a_tokenizer_json() {
        let dir = Scratch::new("markers-decoder");
        let config = r#"{"added_tokens_decoder": {"10": {"content": "<|b|>", "special": false}, "9": {"content": "<a>", "special": true}},
                         "chat_template": [{"name": "default", "template": "[INST]"}]}"#;
        fs::write(dir.0.join("tokenizer_config.json"), config).unwrap();
        assert_eq!(markers(&dir.0), ["<a>", "<|b|>"]);
        assert_eq!(special_tokens(&dir.0), [(9, "<a>".to_string())]);
    }

    /// Tokens 2 and 3 are one character together: alone, 2 is half of one.
    fn decode(ids: &[u32]) -> String {
        let (mut text, mut i) = (String::new(), 0);
        while i < ids.len() {
            if ids[i] == 2 {
                if ids.get(i + 1) == Some(&3) {
                    text.push('好');
                    i += 2;
                    continue;
                }
                text.push('\u{FFFD}');
            } else {
                text.push_str(["你", "", "", "", "！"][ids[i] as usize]);
            }
            i += 1;
        }
        text
    }

    #[test]
    fn token_texts_give_what_each_token_adds() {
        assert_eq!(token_texts(decode, &[0, 2, 3, 4]), ["你", "", "好", "！"]);
        assert!(token_texts(decode, &[]).is_empty());
    }

    /// A special token is written out, and the text before and after it is decoded by itself.
    #[test]
    fn special_tokens_keep_their_text_when_decoded() {
        let specials = [(9u32, "<|end|>".to_string())];
        assert_eq!(decode_with_specials(decode, &specials, &[0, 9, 2, 3, 9]), "你<|end|>好<|end|>");
        assert_eq!(decode_with_specials(decode, &specials, &[0, 4]), "你！");
        assert_eq!(decode_with_specials(decode, &specials, &[]), "");
    }
}
