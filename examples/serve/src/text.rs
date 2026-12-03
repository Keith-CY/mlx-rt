//! Text: the tokenizer, the chat template, stop strings and text that arrives token by token.
use std::path::Path;

use minijinja::{Environment, Error as JinjaError, ErrorKind, Value as JinjaValue};
use serde_json::Value;
use tokenizers::Tokenizer;

pub type Failure = Box<dyn std::error::Error + Send + Sync>;

/// The tokenizer and chat template of a model.
pub struct Text {
    tokenizer: Tokenizer,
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

impl Text {
    /// From a model directory: `tokenizer.json`, `tokenizer_config.json` (its `chat_template`
    /// and special tokens), `chat_template.jinja` if there is one, and the end-of-sequence ids
    /// of `generation_config.json` and `config.json`.
    pub fn from_dir(dir: &Path) -> Result<Text, Failure> {
        let read_json = |name: &str| -> Value {
            std::fs::read_to_string(dir.join(name))
                .ok()
                .and_then(|t| serde_json::from_str(&t).ok())
                .unwrap_or(Value::Null)
        };
        let path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let config = read_json("tokenizer_config.json");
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
        if let Some(id) = eos.as_deref().and_then(|t| tokenizer.token_to_id(t)) {
            stop_ids.push(id);
        }
        stop_ids.sort_unstable();
        stop_ids.dedup();
        Ok(Text { tokenizer, template, bos, eos, stop_ids })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Failure> {
        Ok(self.tokenizer.encode(text, false)?.get_ids().to_vec())
    }

    /// The text of `ids`, without special tokens.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Failure> {
        self.tokenizer.decode(ids, true)
    }

    /// The prompt of a conversation, with the model's chat template, up to where the answer
    /// starts. `extra` are the request's `chat_template_kwargs` (such as `enable_thinking`).
    pub fn chat_prompt(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        extra: Option<&Value>,
    ) -> Result<String, Failure> {
        let template = self.template.as_deref().ok_or("the model has no chat template")?;
        let mut env = Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |message: String| -> Result<JinjaValue, JinjaError> {
            Err(JinjaError::new(ErrorKind::InvalidOperation, message))
        });
        env.add_function("strftime_now", |_format: String| -> String { String::new() });
        env.add_template("chat", template)?;
        let mut context = serde_json::Map::new();
        context.insert("messages".into(), messages.clone());
        context.insert("add_generation_prompt".into(), Value::Bool(true));
        if let Some(tools) = tools {
            context.insert("tools".into(), tools.clone());
        }
        if let Some(bos) = &self.bos {
            context.insert("bos_token".into(), Value::String(bos.clone()));
        }
        if let Some(eos) = &self.eos {
            context.insert("eos_token".into(), Value::String(eos.clone()));
        }
        if let Some(Value::Object(extra)) = extra {
            for (key, value) in extra {
                context.insert(key.clone(), value.clone());
            }
        }
        Ok(env.get_template("chat")?.render(JinjaValue::from_serialize(&context))?)
    }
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
