//! Text: the tokenizer, the chat template, stop strings and text that arrives token by token.
//!
//! Chat templates are rendered as Hugging Face transformers renders them (its
//! `chat_template_utils.py`), which is what mlx-lm's server calls: blocks trimmed
//! (`trim_blocks`, `lstrip_blocks`), `tojson` as Python's `json.dumps` writes it (`", "` and
//! `": "` between items, no escaping of non-ASCII or HTML characters, keys in the order given),
//! values written as Python's `str` writes them (`True`, `None`, `1e-05`), and the
//! `{% generation %}` tags that mark the assistant's tokens a block that writes what is inside
//! it. The keys of the request's objects keep their order on the way to the template ([`Json`]).
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error as JinjaError, ErrorKind, Value as JinjaValue};
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use tokenizers::decoders::Decoder;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

use crate::tiktoken::Tiktoken;

pub type Failure = Box<dyn std::error::Error + Send + Sync>;

/// A JSON value whose objects keep the order of their keys: what a chat template is given.
/// (`serde_json::Value` sorts them unless a feature is set for every crate of the build.)
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    pub fn parse(text: &str) -> Result<Json, serde_json::Error> {
        serde_json::from_str(text)
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(entries) => entries.iter().find(|(name, _)| name == key).map(|(_, value)| value),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Json> {
        match self {
            Json::Object(entries) => entries.iter_mut().find(|(name, _)| name == key).map(|(_, value)| value),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(text) => Some(text),
            _ => None,
        }
    }

    pub fn as_array_mut(&mut self) -> Option<&mut Vec<Json>> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Json, D::Error> {
        struct Reader;
        impl<'de> Visitor<'de> for Reader {
            type Value = Json;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_bool<E>(self, v: bool) -> Result<Json, E> {
                Ok(Json::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Json, E> {
                Ok(Json::Number(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Json, E> {
                Ok(Json::Number(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Json, E> {
                Ok(serde_json::Number::from_f64(v).map_or(Json::Null, Json::Number))
            }
            fn visit_str<E>(self, v: &str) -> Result<Json, E> {
                Ok(Json::String(v.to_string()))
            }
            fn visit_string<E>(self, v: String) -> Result<Json, E> {
                Ok(Json::String(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(Json::Array(items))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
                let mut entries: Vec<(String, Json)> = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, Json>()? {
                    // a key given twice: the last value, at the first one's place, as Python's dict
                    match entries.iter_mut().find(|(name, _)| *name == key) {
                        Some(entry) => entry.1 = value,
                        None => entries.push((key, value)),
                    }
                }
                Ok(Json::Object(entries))
            }
        }
        deserializer.deserialize_any(Reader)
    }
}

impl Serialize for Json {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Json::Null => serializer.serialize_unit(),
            Json::Bool(v) => serializer.serialize_bool(*v),
            Json::Number(v) => v.serialize(serializer),
            Json::String(v) => serializer.serialize_str(v),
            Json::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            Json::Object(entries) => {
                let mut map = serializer.serialize_map(Some(entries.len()))?;
                for (key, value) in entries {
                    map.serialize_entry(key, value)?;
                }
                map.end()
            }
        }
    }
}

/// The messages of a chat request as mlx-lm's server gives them to the template
/// (`process_message_content`): a `content` of `null` is the empty string, and the `arguments` of a
/// tool call given as a string of JSON (as the OpenAI interface has them) are the object, so that
/// a template can go through the arguments one by one.
pub fn template_messages(messages: &mut Json) -> Result<(), Failure> {
    for message in messages.as_array_mut().ok_or("`messages` is a list")? {
        if let Some(content) = message.get_mut("content") {
            if *content == Json::Null {
                *content = Json::String(String::new());
            }
        }
        let Some(calls) = message.get_mut("tool_calls").and_then(Json::as_array_mut) else { continue };
        for call in calls {
            let Some(arguments) = call.get_mut("function").and_then(|function| function.get_mut("arguments")) else {
                continue;
            };
            if let Some(text) = arguments.as_str().filter(|text| !text.is_empty()) {
                *arguments =
                    Json::parse(text).map_err(|e| format!("the arguments of a tool call are not JSON: {e}"))?;
            }
        }
    }
    Ok(())
}

/// A float as Python's `repr` writes it: the shortest digits that read back the same, `1.0` for
/// a whole number, an exponent of at least two digits below 1e-4 and from 1e16.
fn python_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..16).contains(&exponent) || value == 0.0 {
        let plain = format!("{value}");
        return if plain.contains('.') { plain } else { format!("{plain}.0") };
    }
    format!("{mantissa}e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs())
}

/// A string as Python's `repr` writes it, for the strings inside a list or a dict.
fn python_repr(text: &str, out: &mut String) {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
}

fn number(value: &JinjaValue) -> Option<String> {
    if value.is_integer() {
        return i128::try_from(value.clone()).ok().map(|n| n.to_string());
    }
    f64::try_from(value.clone()).ok().map(python_float)
}

/// A value as Python's `str` writes it (`inside` a list or a dict, as `repr`).
fn python_str(value: &JinjaValue, inside: bool, out: &mut String) {
    match value.kind() {
        ValueKind::Undefined if !inside => {}
        ValueKind::Undefined | ValueKind::None => out.push_str("None"),
        ValueKind::Bool => out.push_str(if value.is_true() { "True" } else { "False" }),
        ValueKind::Number => out.push_str(&number(value).unwrap_or_else(|| value.to_string())),
        ValueKind::String if inside => python_repr(value.as_str().unwrap_or(""), out),
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            for (i, item) in value.try_iter().into_iter().flatten().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                python_str(&item, true, out);
            }
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            for (i, key) in value.try_iter().into_iter().flatten().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                python_str(&key, true, out);
                out.push_str(": ");
                python_str(&value.get_item(&key).unwrap_or_default(), true, out);
            }
            out.push('}');
        }
        _ => out.push_str(&value.to_string()),
    }
}

/// A string as Python's `json.dumps` writes it.
fn json_string(text: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && !c.is_ascii() => {
                for unit in c.encode_utf16(&mut [0u16; 2]) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// How `tojson` writes: the arguments of Python's `json.dumps` that transformers passes on.
struct Dumps {
    ensure_ascii: bool,
    indent: Option<usize>,
    sort_keys: bool,
}

impl Dumps {
    fn line(&self, depth: usize, out: &mut String) {
        if let Some(indent) = self.indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', indent * depth));
        }
    }

    fn write(&self, value: &JinjaValue, depth: usize, out: &mut String) -> Result<(), JinjaError> {
        let between = if self.indent.is_some() { "," } else { ", " };
        match value.kind() {
            ValueKind::Undefined | ValueKind::None => out.push_str("null"),
            ValueKind::Bool => out.push_str(if value.is_true() { "true" } else { "false" }),
            ValueKind::Number => match number(value) {
                // json.dumps writes these three so
                Some(text) => out.push_str(match text.as_str() {
                    "nan" => "NaN",
                    "inf" => "Infinity",
                    "-inf" => "-Infinity",
                    text => text,
                }),
                None => out.push_str(&value.to_string()),
            },
            ValueKind::String => json_string(value.as_str().unwrap_or(""), self.ensure_ascii, out),
            ValueKind::Seq | ValueKind::Iterable => {
                let items: Vec<JinjaValue> = value.try_iter()?.collect();
                if items.is_empty() {
                    out.push_str("[]");
                    return Ok(());
                }
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(between);
                    }
                    self.line(depth + 1, out);
                    self.write(item, depth + 1, out)?;
                }
                self.line(depth, out);
                out.push(']');
            }
            ValueKind::Map => {
                let mut keys: Vec<JinjaValue> = value.try_iter()?.collect();
                if keys.is_empty() {
                    out.push_str("{}");
                    return Ok(());
                }
                if self.sort_keys {
                    keys.sort();
                }
                out.push('{');
                for (i, key) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push_str(between);
                    }
                    self.line(depth + 1, out);
                    match key.as_str() {
                        Some(name) => json_string(name, self.ensure_ascii, out),
                        None => {
                            let mut name = String::new();
                            python_str(key, false, &mut name);
                            json_string(&name, self.ensure_ascii, out);
                        }
                    }
                    out.push_str(": ");
                    self.write(&value.get_item(key).unwrap_or_default(), depth + 1, out)?;
                }
                self.line(depth, out);
                out.push('}');
            }
            other => {
                return Err(JinjaError::new(ErrorKind::InvalidOperation, format!("tojson of a value of kind {other}")))
            }
        }
        Ok(())
    }
}

/// `json.dumps(value, ensure_ascii=False)`.
pub(crate) fn dumps(value: &JinjaValue) -> Result<String, JinjaError> {
    let mut out = String::new();
    Dumps { ensure_ascii: false, indent: None, sort_keys: false }.write(value, 0, &mut out)?;
    Ok(out)
}

/// The `tojson` filter of transformers' chat templates: `json.dumps(x, ensure_ascii=False,
/// indent=None, sort_keys=False)`, with those three as keyword arguments.
fn tojson(value: JinjaValue, kwargs: Kwargs) -> Result<JinjaValue, JinjaError> {
    let dumps = Dumps {
        ensure_ascii: kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false),
        indent: kwargs.get::<Option<usize>>("indent")?,
        sort_keys: kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false),
    };
    kwargs.assert_all_used()?;
    let mut out = String::new();
    dumps.write(&value, 0, &mut out)?;
    Ok(JinjaValue::from_safe_string(out))
}

/// The tokenizer of a checkpoint, from the file it has.
enum Tokens {
    /// `tokenizer.json`, or `vocab.json` and `merges.txt` read as the `tokenizer.json` their
    /// tokenizer class would write
    Json(Box<Tokenizer>),
    /// `tiktoken.model`, with the special tokens of `tokenizer_config.json`
    Tiktoken(Box<Tiktoken>),
}

/// What Qwen4's tokenizer cuts a text with before merging bytes (`tokenization_qwen4.py`), for a
/// `tokenizer_config.json` that does not give it as `pretokenize_regex`.
const QWEN4_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The special tokens of a Qwen4 tokenizer whose text stays in decoded text: the model writes
/// its reasoning and its tool calls between them.
const QWEN4_SHOWN: [&str; 6] =
    ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"];

/// The tokenizer and chat template of a model.
pub struct Text {
    tokenizer: Tokens,
    /// Whether the chat format is Qwen4's ([`crate::qwen4`]), which has no template
    qwen4: bool,
    template: Option<String>,
    bos: Option<String>,
    eos: Option<String>,
    /// The ids that end a generation unless the request says otherwise
    pub stop_ids: Vec<u32>,
}

/// A string field of `tokenizer_config.json`: a plain string, or `{"content": ...}`.
fn token_field(config: &Value, name: &str) -> Option<String> {
    match config.get(name)? {
        Value::String(text) => Some(text.clone()),
        Value::Object(object) => object.get("content").and_then(Value::as_str).map(str::to_string),
        _ => None,
    }
}

/// The tokenizer of a `tiktoken.model`: the special tokens are those `tokenizer_config.json`
/// names in `added_tokens_decoder`, and `<|reserved_token_{id}|>` for the ids between them up to
/// 276 after the ranked tokens, as Qwen4's tokenizer has them.
fn tiktoken_of(path: &Path, config: &Value) -> Result<Tiktoken, Failure> {
    const RESERVED: u32 = 276;
    let pattern = config.get("pretokenize_regex").and_then(Value::as_str).unwrap_or(QWEN4_PATTERN);
    let mut named: Vec<(String, u32, bool)> = Vec::new();
    if let Some(Value::Object(added)) = config.get("added_tokens_decoder") {
        for (id, token) in added {
            let text = match token {
                Value::String(text) => text.clone(),
                other => {
                    other.get("content").and_then(Value::as_str).ok_or("an added token without content")?.to_string()
                }
            };
            let special = token.get("special").and_then(Value::as_bool).unwrap_or(true);
            let hidden = special && !QWEN4_SHOWN.contains(&text.as_str());
            named.push((text, id.parse()?, hidden));
        }
    }
    let first = named.iter().map(|(_, id, _)| *id).min();
    if let Some(first) = first {
        for id in first..first + RESERVED {
            if !named.iter().any(|(_, known, _)| *known == id) {
                named.push((format!("<|reserved_token_{id}|>"), id, true));
            }
        }
    }
    Tiktoken::from_file(path, pattern, &named)
}

impl Text {
    /// From a model directory: `tokenizer.json`, `tokenizer_config.json` (its `chat_template`
    /// and special tokens), `chat_template.jinja` if there is one, and the end-of-sequence ids
    /// of `generation_config.json` and `config.json`.
    ///
    /// Without a `tokenizer.json`, the tokenizer is that of a `tiktoken.model` if there is one,
    /// and else that of `vocab.json` and `merges.txt`: the byte-level byte-pair tokenizer of the
    /// class `tokenizer_config.json` names (`Qwen2Tokenizer` or `GPT2Tokenizer`), built as
    /// Hugging Face transformers builds it, with the added tokens of `added_tokens_decoder`.
    /// Another class is an error that names it.
    pub fn from_dir(dir: &Path) -> Result<Text, Failure> {
        let read_json = |name: &str| -> Value {
            std::fs::read_to_string(dir.join(name))
                .ok()
                .and_then(|t| serde_json::from_str(&t).ok())
                .unwrap_or(Value::Null)
        };
        let config = read_json("tokenizer_config.json");
        let path = dir.join("tokenizer.json");
        let tiktoken = dir.join("tiktoken.model");
        let slow = dir.join("vocab.json").exists() && dir.join("merges.txt").exists();
        let tokenizer = if path.exists() || !(tiktoken.exists() || slow) {
            Tokens::Json(Box::new(tokenizers::from_file(&path).map_err(|e| format!("{}: {e}", path.display()))?))
        } else if tiktoken.exists() {
            Tokens::Tiktoken(Box::new(tiktoken_of(&tiktoken, &config)?))
        } else {
            Tokens::Json(Box::new(crate::vocab_merges::from_dir(dir, &config)?))
        };
        let qwen4 = matches!(tokenizer, Tokens::Tiktoken(_))
            && config.get("tokenizer_class").and_then(Value::as_str) == Some("Qwen4Tokenizer");
        let template = std::fs::read_to_string(dir.join("chat_template.jinja"))
            .ok()
            .or_else(|| config.get("chat_template").and_then(Value::as_str).map(str::to_string));
        let bos = token_field(&config, "bos_token");
        let eos = token_field(&config, "eos_token");
        let mut stop_ids = Vec::new();
        for source in [read_json("generation_config.json"), read_json("config.json")] {
            let ids = source.get("eos_token_id").or_else(|| source.pointer("/text_config/eos_token_id"));
            match ids {
                Some(Value::Number(n)) => stop_ids.extend(n.as_u64().map(|n| n as u32)),
                Some(Value::Array(list)) => stop_ids.extend(list.iter().filter_map(Value::as_u64).map(|n| n as u32)),
                _ => {}
            }
        }
        let eos_id = eos.as_deref().and_then(|token| match &tokenizer {
            Tokens::Json(tokenizer) => tokenizer.token_to_id(token),
            Tokens::Tiktoken(tokenizer) => tokenizer.special(token),
        });
        if let Some(id) = eos_id {
            stop_ids.push(id);
        }
        stop_ids.sort_unstable();
        stop_ids.dedup();
        Ok(Text { tokenizer, qwen4, template, bos, eos, stop_ids })
    }

    /// The ids of `text`; a special token written in it is its id.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Failure> {
        match &self.tokenizer {
            Tokens::Json(tokenizer) => json_ids(tokenizer, text),
            Tokens::Tiktoken(tokenizer) => tokenizer.encode(text, true),
        }
    }

    /// The ids of `text` as data: with a `tiktoken.model`, a special token written in it is the
    /// characters it is written with (a `tokenizer.json` says itself what it does with them, and
    /// this is [`Text::encode`]).
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>, Failure> {
        match &self.tokenizer {
            Tokens::Json(_) => self.encode(text),
            Tokens::Tiktoken(tokenizer) => tokenizer.encode(text, false),
        }
    }

    /// The text of `ids`, without special tokens.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Failure> {
        match &self.tokenizer {
            Tokens::Json(tokenizer) => Ok(tokenizer.decode(ids, &DecodeOptions::default())?),
            Tokens::Tiktoken(tokenizer) => tokenizer.decode(ids, false),
        }
    }

    /// What each token writes, by id, for [`crate::json::Vocabulary`]: `None` for a special
    /// token. A token of a byte-level `tokenizer.json` has its bytes, part of a character or not;
    /// with another decoder a token has the text it adds after another token, and `None` if that
    /// is not text by itself.
    pub fn token_bytes(&self) -> Vec<Option<Vec<u8>>> {
        match &self.tokenizer {
            Tokens::Json(tokenizer) => json_token_bytes(tokenizer),
            Tokens::Tiktoken(tokenizer) => {
                let (bytes, ranked) = tokenizer.tokens();
                bytes.iter().enumerate().map(|(id, bytes)| (id < ranked).then(|| bytes.clone())).collect()
            }
        }
    }

    /// The id of the token that ends the model's reasoning, where an answer starts with it
    /// ([`Text::opens_reasoning`]).
    pub fn closes_reasoning(&self) -> Option<u32> {
        match (&self.tokenizer, self.qwen4) {
            (Tokens::Tiktoken(tokenizer), true) => tokenizer.special("</think>"),
            _ => None,
        }
    }

    /// Whether the chat format is Qwen4's, built by [`crate::qwen4::segments`] and not by a
    /// template.
    pub fn is_qwen4(&self) -> bool {
        self.qwen4
    }

    /// Whether an answer to `prompt` starts with the model's reasoning: Qwen4's chat format
    /// ends the prompt with `<think>` then, and the reasoning runs up to `</think>`
    /// ([`crate::qwen4::Reasoning`] splits it off).
    pub fn opens_reasoning(&self, prompt: &[u32]) -> bool {
        match (&self.tokenizer, self.qwen4) {
            (Tokens::Tiktoken(tokenizer), true) => {
                prompt.last().is_some_and(|&last| tokenizer.special("<think>") == Some(last))
            }
            _ => false,
        }
    }

    /// The prompt of a conversation as token ids, up to where the answer starts: the chat
    /// template's text encoded, or for Qwen4 its segments, each encoded on its own, the control
    /// tokens being tokens in the scaffolding only. `extra` are the request's
    /// `chat_template_kwargs`.
    pub fn chat_tokens(
        &self,
        messages: &Json,
        tools: Option<&Json>,
        extra: Option<&Json>,
    ) -> Result<Vec<u32>, Failure> {
        if !self.qwen4 {
            return self.encode(&self.chat_prompt(messages, tools, extra)?);
        }
        let options = crate::qwen4::Options::from_kwargs(extra)?;
        let mut ids = Vec::new();
        for segment in crate::qwen4::segments(messages, tools, &options)? {
            ids.extend(match segment.special {
                true => self.encode(&segment.text)?,
                false => self.encode_plain(&segment.text)?,
            });
        }
        Ok(ids)
    }

    /// The prompt of a conversation, with the model's chat template, up to where the answer
    /// starts. `extra` are the request's `chat_template_kwargs` (such as `enable_thinking`).
    pub fn chat_prompt(&self, messages: &Json, tools: Option<&Json>, extra: Option<&Json>) -> Result<String, Failure> {
        if self.qwen4 {
            let options = crate::qwen4::Options::from_kwargs(extra)?;
            return Ok(crate::qwen4::segments(messages, tools, &options)?.into_iter().map(|s| s.text).collect());
        }
        let template = self.template.as_deref().ok_or("the model has no chat template")?;
        let mut env = Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // as transformers compiles chat templates
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.add_function("raise_exception", |message: String| -> Result<JinjaValue, JinjaError> {
            Err(JinjaError::new(ErrorKind::InvalidOperation, message))
        });
        env.add_function("strftime_now", |_format: String| -> String { String::new() });
        env.add_filter("tojson", tojson);
        // values written as Python writes them: `True`, `None`, `1e-05`, `['a']`
        env.add_filter("string", |value: JinjaValue| -> JinjaValue {
            if value.kind() == ValueKind::String {
                return value;
            }
            let mut out = String::new();
            python_str(&value, false, &mut out);
            JinjaValue::from(out)
        });
        env.set_formatter(|out, state, value| match value.kind() {
            ValueKind::None | ValueKind::Bool | ValueKind::Number | ValueKind::Seq | ValueKind::Map => {
                let mut text = String::new();
                python_str(value, false, &mut text);
                out.write_str(&text).map_err(|_| JinjaError::new(ErrorKind::WriteFailure, "formatting failed"))
            }
            _ => minijinja::escape_formatter(out, state, value),
        });
        let template = without_generation_tags(template);
        env.add_template("chat", &template)?;
        let mut context = std::collections::BTreeMap::new();
        context.insert("messages".to_string(), JinjaValue::from_serialize(messages));
        context.insert("add_generation_prompt".to_string(), JinjaValue::from(true));
        if let Some(tools) = tools.filter(|tools| **tools != Json::Null) {
            context.insert("tools".to_string(), JinjaValue::from_serialize(tools));
        }
        if let Some(bos) = &self.bos {
            context.insert("bos_token".to_string(), JinjaValue::from(bos.as_str()));
        }
        if let Some(eos) = &self.eos {
            context.insert("eos_token".to_string(), JinjaValue::from(eos.as_str()));
        }
        if let Some(Json::Object(extra)) = extra {
            for (key, value) in extra {
                context.insert(key.clone(), JinjaValue::from_serialize(value));
            }
        }
        Ok(env.get_template("chat")?.render(JinjaValue::from_serialize(&context))?)
    }
}

/// A chat template with its `{% generation %}` and `{% endgeneration %}` tags as a block that
/// writes what is inside it, which is what transformers renders for them: there the tags mark
/// the assistant's tokens for a mask and add nothing to the text. Each becomes `{% if true %}`
/// and `{% endif %}` with the tag's own whitespace control, so the text around it is trimmed as
/// before and a variable set inside is still set after it.
fn without_generation_tags(template: &str) -> std::borrow::Cow<'_, str> {
    if !template.contains("generation") {
        return template.into();
    }
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(at) = rest.find("{%") {
        let (before, tag) = rest.split_at(at);
        let Some(end) = tag.find("%}") else { break };
        out.push_str(before);
        let (tag, after) = tag.split_at(end + 2);
        let inside = &tag[2..tag.len() - 2];
        let name = inside.trim_start_matches(['-', '+']).trim_end_matches(['-', '+']).trim();
        match name {
            "generation" | "endgeneration" => {
                out.push_str(&tag.replace(name, if name == "generation" { "if true" } else { "endif" }));
            }
            _ => out.push_str(tag),
        }
        rest = after;
        // what is inside `{% raw %}` is text
        if name == "raw" {
            let end = rest.find("endraw").unwrap_or(rest.len());
            out.push_str(&rest[..end]);
            rest = &rest[end..];
        }
    }
    out.push_str(rest);
    out.into()
}

/// The ids of `text` with a `tokenizer.json`: nothing added at either end.
fn json_ids(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, Failure> {
    let mut options = EncodeOptions::default();
    options.add_special_tokens = false;
    let encoded = tokenizer.encode(text, &options).wait()?;
    Ok(encoded.iter().flat_map(|encoding| encoding.ids()).copied().collect())
}

/// What each token of a `tokenizer.json` writes ([`Text::token_bytes`]).
fn json_token_bytes(tokenizer: &Tokenizer) -> Vec<Option<Vec<u8>>> {
    let count = tokenizer.get_vocab_size(true) as u32;
    let added: HashMap<u32, bool> =
        tokenizer.get_added_vocabulary().get_added_tokens_decoder().map(|(id, token)| (id, token.special)).collect();
    let special = |id: u32| added.get(&id).copied().unwrap_or(false);
    let skip = DecodeOptions::default();
    if matches!(tokenizer.get_decoder(), Some(Decoder::ByteLevel(_))) {
        // a byte-level token is written with a character per byte: the byte's own where that
        // can be printed, and the characters from U+0100 on for the others, in their order
        let mut byte_of = HashMap::new();
        let mut moved = 0u32;
        for byte in 0..=255u8 {
            let code = match byte {
                0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => u32::from(byte),
                _ => {
                    moved += 1;
                    255 + moved
                }
            };
            if let Some(character) = char::from_u32(code) {
                byte_of.insert(character, byte);
            }
        }
        return (0..count)
            .map(|id| {
                let token = tokenizer.id_to_token(id).filter(|token| !token.is_empty() && !special(id))?;
                // as the decoder has it: a token with any other character is its own text
                let bytes: Option<Vec<u8>> = token.chars().map(|character| byte_of.get(&character).copied()).collect();
                Some(bytes.unwrap_or_else(|| token.into_bytes()))
            })
            .collect();
    }
    // what a token adds after another one: alone, a decoder may drop the space it starts with
    let before = tokenizer.token_to_id("a").filter(|&a| tokenizer.decode(&[a], &skip).is_ok_and(|text| text == "a"));
    (0..count)
        .map(|id| {
            if special(id) {
                return None;
            }
            let text = match before {
                Some(a) => tokenizer.decode(&[a, id], &skip).ok()?.strip_prefix('a')?.to_string(),
                None => tokenizer.decode(&[id], &skip).ok()?,
            };
            (!text.is_empty() && !text.contains('\u{fffd}')).then(|| text.into_bytes())
        })
        .collect()
}

/// Text as it is generated: decodes the new tokens (with a few before them, for tokenizers whose
/// text depends on the previous token) and hands out what is new, holding back what could still
/// change (an unfinished UTF-8 sequence) or could be the start of a stop string.
pub struct Detokenizer {
    ids: Vec<u32>,
    /// The tokens from `prefix` to `read` have been turned into text
    prefix: usize,
    read: usize,
    /// Text decoded and not sent yet
    buffer: String,
    stops: Vec<String>,
    /// Whether a stop string ended the text
    pub stopped: bool,
}

impl Detokenizer {
    pub fn new(stops: Vec<String>) -> Detokenizer {
        Detokenizer {
            ids: Vec::new(),
            prefix: 0,
            read: 0,
            buffer: String::new(),
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            stopped: false,
        }
    }

    /// Adds a token; the text that can be sent now.
    pub fn push(&mut self, text: &Text, id: u32) -> Result<String, Failure> {
        if self.stopped {
            return Ok(String::new());
        }
        self.ids.push(id);
        let before = text.decode(&self.ids[self.prefix..self.read])?;
        let after = text.decode(&self.ids[self.prefix..])?;
        // a replacement character at the end is half a character: wait for the rest
        if after.len() > before.len() && !after.ends_with('\u{fffd}') && after.is_char_boundary(before.len()) {
            self.buffer.push_str(&after[before.len()..]);
            self.prefix = self.read;
            self.read = self.ids.len();
        }
        if let Some(at) = self.stops.iter().filter_map(|s| self.buffer.find(s.as_str())).min() {
            self.stopped = true;
            let out = self.buffer[..at].to_string();
            self.buffer.clear();
            return Ok(out);
        }
        // the longest end of the buffer that begins a stop string stays
        let held = self
            .stops
            .iter()
            .flat_map(|stop| (1..stop.len()).filter(|&n| stop.is_char_boundary(n)).map(move |n| &stop[..n]))
            .filter(|start| self.buffer.ends_with(start))
            .map(str::len)
            .max()
            .unwrap_or(0);
        let send = self.buffer.len() - held;
        let out = self.buffer[..send].to_string();
        self.buffer.drain(..send);
        Ok(out)
    }

    /// What was held back, at the end of the generation.
    pub fn finish(&mut self, text: &Text) -> Result<String, Failure> {
        if self.stopped {
            return Ok(String::new());
        }
        let before = text.decode(&self.ids[self.prefix..self.read])?;
        let after = text.decode(&self.ids[self.prefix..])?;
        if after.len() > before.len() && after.is_char_boundary(before.len()) {
            self.buffer.push_str(&after[before.len()..]);
        }
        self.read = self.ids.len();
        Ok(std::mem::take(&mut self.buffer))
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    /// Byte-level tokens have their bytes, those that are part of a character too.
    #[test]
    fn the_bytes_of_byte_level_tokens() {
        let text = Text::from_dir(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tiny-tools"))).unwrap();
        let tokens = text.token_bytes();
        for byte in 0..=255u8 {
            assert_eq!(tokens[byte as usize].as_deref(), Some(&[byte][..]), "token {byte}");
        }
        let said = "{\"a\": \"好\"}";
        let ids = text.encode_plain(said).unwrap();
        let written: Vec<u8> = ids.iter().flat_map(|&id| tokens[id as usize].clone().unwrap()).collect();
        assert_eq!(written, said.as_bytes());
    }

    /// The tags that mark the assistant's tokens are a block that writes what is inside it.
    #[test]
    fn the_generation_tags_of_a_template() {
        let template = "a\n  {%- generation -%}\n  b{% set x = 1 %}\n{% endgeneration %}\n{{ x }}{% raw %}{% generation %}{% endraw %}";
        assert_eq!(
            without_generation_tags(template),
            "a\n  {%- if true -%}\n  b{% set x = 1 %}\n{% endif %}\n{{ x }}{% raw %}{% generation %}{% endraw %}"
        );
        assert_eq!(without_generation_tags("{%+ generation +%}{%endgeneration%}"), "{%+ if true +%}{%endif%}");
        // other tags and text are as they were
        let plain = "{% if add_generation_prompt %}generation{% endif %}{{ generation }}{% unfinished";
        assert_eq!(without_generation_tags(plain), plain);
    }

    /// With a decoder that writes a space for a mark at the start of a token, a token has the
    /// text it adds inside a sequence, its space included, and a special token has none.
    #[test]
    fn the_text_of_tokens_that_start_with_a_space() {
        let tokenizer = tokenizers::from_str(
            r#"{"version": "1.0", "truncation": null, "padding": null,
                "added_tokens": [{"id": 5, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false,
                    "normalized": false, "special": true}],
                "normalizer": null,
                "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": true},
                "post_processor": null,
                "decoder": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": true},
                "model": {"type": "WordLevel", "unk_token": "<s>",
                    "vocab": {"a": 0, "\u25811": 1, "1": 2, "\u2581": 3, "\u2581\"x\"": 4, "<s>": 5}}}"#,
        )
        .unwrap();
        let tokens = json_token_bytes(&tokenizer);
        let text = |id: usize| tokens[id].as_deref().map(|bytes| std::str::from_utf8(bytes).unwrap());
        assert_eq!(
            (0..6).map(text).collect::<Vec<_>>(),
            [Some("a"), Some(" 1"), Some("1"), Some(" "), Some(" \"x\""), None]
        );
        // what the tokens write one by one is what the sequence decodes to
        let ids = [2u32, 1, 3, 4, 0];
        let written: String = ids.iter().map(|&id| text(id as usize).unwrap()).collect();
        assert_eq!(written, tokenizer.decode(&ids, &DecodeOptions::default()).unwrap());
    }
}
