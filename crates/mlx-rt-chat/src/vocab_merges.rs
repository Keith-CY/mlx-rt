//! The tokenizer of a checkpoint that has `vocab.json` and `merges.txt` and no `tokenizer.json`:
//! the files of a byte-level byte-pair tokenizer written before `tokenizer.json` existed, with
//! the added tokens in `tokenizer_config.json` (`added_tokens_decoder`). Hugging Face
//! transformers builds a tokenizer from them by the class `tokenizer_config.json` names; this
//! writes the `tokenizer.json` that tokenizer would save, and the reader of `tokenizer.json`
//! takes it from there.
//!
//! The classes read are Qwen2's (`Qwen2Tokenizer`: NFC, Qwen's pattern, bytes) and GPT-2's
//! (`GPT2Tokenizer`: GPT-2's pattern, bytes), each with its name ending in `Fast` too.
use std::path::Path;

use serde_json::{json, Map, Value};
use tokenizers::Tokenizer;

use crate::text::Failure;

/// What Qwen2's tokenizer cuts a text with before merging bytes (`tokenization_qwen2.py`).
const QWEN2_PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pairs of a `merges.txt` in their order: a line is two tokens with a space between them;
/// empty lines and lines that start with `#` (the first one, `#version: 0.2`) are not merges.
fn merges(file: &str) -> Result<Vec<Value>, Failure> {
    let mut pairs = Vec::new();
    for (number, line) in file.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        match (parts.next(), parts.next(), parts.next()) {
            (Some(left), Some(right), None) => pairs.push(json!([left, right])),
            _ => return Err(format!("line {}: not two tokens", number + 1).into()),
        }
    }
    Ok(pairs)
}

/// The added tokens of `tokenizer_config.json` by id: `(id, content, flags)`.
fn added_tokens(config: &Value) -> Result<Vec<(u32, String, Value)>, Failure> {
    let mut tokens = Vec::new();
    if let Some(Value::Object(added)) = config.get("added_tokens_decoder") {
        for (id, token) in added {
            let id: u32 = id.parse().map_err(|_| format!("the added token {id:?}: its key is not an id"))?;
            let content = match token {
                Value::String(text) => text.as_str(),
                other => other.get("content").and_then(Value::as_str).ok_or("an added token without content")?,
            };
            let flag = |name: &str, otherwise: bool| token.get(name).and_then(Value::as_bool).unwrap_or(otherwise);
            let entry = json!({
                "id": id,
                "content": content,
                "single_word": flag("single_word", false),
                "lstrip": flag("lstrip", false),
                "rstrip": flag("rstrip", false),
                "normalized": flag("normalized", false),
                "special": flag("special", true),
            });
            tokens.push((id, content.to_string(), entry));
        }
    }
    tokens.sort_by_key(|(id, _, _)| *id);
    Ok(tokens)
}

/// The tokenizer of `vocab.json` and `merges.txt` in `dir`, as the class that `config`
/// (`tokenizer_config.json`) names builds it.
pub(crate) fn from_dir(dir: &Path, config: &Value) -> Result<Tokenizer, Failure> {
    let class = config
        .get("tokenizer_class")
        .and_then(Value::as_str)
        .ok_or("vocab.json and merges.txt without a tokenizer.json: tokenizer_config.json must name the tokenizer_class that reads them, and names none")?;
    let prefix_space = config.get("add_prefix_space").and_then(Value::as_bool).unwrap_or(false);
    let bytes = |use_regex: bool| json!({"type": "ByteLevel", "add_prefix_space": prefix_space, "trim_offsets": true, "use_regex": use_regex});
    let (normalizer, pre_tokenizer) = match class.strip_suffix("Fast").unwrap_or(class) {
        "Qwen2Tokenizer" => (
            json!({"type": "NFC"}),
            json!({"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": QWEN2_PATTERN}, "behavior": "Isolated", "invert": false},
                bytes(false),
            ]}),
        ),
        "GPT2Tokenizer" => (Value::Null, bytes(true)),
        _ => {
            return Err(format!(
                "vocab.json and merges.txt without a tokenizer.json: the tokenizer class {class} is not one this reads (Qwen2Tokenizer, GPT2Tokenizer)"
            )
            .into())
        }
    };
    let read = |name: &str| -> Result<String, Failure> {
        let path = dir.join(name);
        std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()).into())
    };
    let vocab: Map<String, Value> =
        serde_json::from_str(&read("vocab.json")?).map_err(|e| format!("{}: {e}", dir.join("vocab.json").display()))?;
    let merges = merges(&read("merges.txt")?).map_err(|e| format!("{}: {e}", dir.join("merges.txt").display()))?;
    let added = added_tokens(config)?;
    let document = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added.iter().map(|(_, _, entry)| entry).collect::<Vec<_>>(),
        "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merges,
        },
    });
    let tokenizer = tokenizers::from_str(&document.to_string())
        .map_err(|e| format!("{}: vocab.json and merges.txt as a {class}: {e}", dir.display()))?;
    // an added token the vocabulary lacks is numbered after the ones before it, whatever id
    // the file gives it: a file whose ids leave a gap would be read with other ids
    for (id, content, _) in &added {
        if tokenizer.token_to_id(content) != Some(*id) {
            return Err(format!(
                "{}: the added token {content:?} has the id {id} in tokenizer_config.json and {:?} after the {} tokens of vocab.json: the added tokens must count up from there",
                dir.display(),
                tokenizer.token_to_id(content),
                tokenizer.get_vocab_size(false),
            )
            .into());
        }
    }
    Ok(tokenizer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lines_of_a_merges_file() {
        let pairs = merges("#version: 0.2\n\u{120} t\r\n\u{120}t h\n\nh e\n").unwrap();
        assert_eq!(pairs, [json!(["\u{120}", "t"]), json!(["\u{120}t", "h"]), json!(["h", "e"])]);
        let error = merges("a b\nabc\n").unwrap_err().to_string();
        assert!(error.contains("line 2"), "{error}");
    }

    #[test]
    fn added_tokens_come_by_id_with_their_flags() {
        let config = json!({"added_tokens_decoder": {
            "11": {"content": "<b>", "special": false, "lstrip": true},
            "9": {"content": "<a>", "lstrip": false, "normalized": false, "rstrip": true, "single_word": false, "special": true},
        }});
        let tokens = added_tokens(&config).unwrap();
        assert_eq!(
            tokens.iter().map(|(id, content, _)| (*id, content.as_str())).collect::<Vec<_>>(),
            [(9, "<a>"), (11, "<b>")]
        );
        assert_eq!(tokens[0].2["rstrip"], true);
        assert_eq!(
            (&tokens[1].2["special"], &tokens[1].2["lstrip"], &tokens[1].2["rstrip"]),
            (&json!(false), &json!(true), &json!(false))
        );
        assert!(added_tokens(&json!({})).unwrap().is_empty());
    }
}
