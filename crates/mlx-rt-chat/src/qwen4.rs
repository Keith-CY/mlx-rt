//! Qwen4's chat format. A Qwen4 checkpoint has no chat template: its tokenizer's Python
//! (`encoding_qwen4.py`) builds the prompt as a list of segments, each either scaffolding, in
//! which the control tokens (`<|im_start|>`, `<think>`, `<tool_call>` ...) are tokens, or data
//! (what a user, a tool or the model wrote), in which they are the characters they are written
//! with, so that no message can write a control token. This is that program's `encode`, for
//! prompts: messages and tools as the OpenAI interface has them to segments.
//!
//! What it does, in the order the prompt is built:
//! - a `developer` message is a `system` message; `reasoning` is read as `reasoning_content`;
//! - without `preserve_thinking`, the reasoning of assistant turns before the last user message
//!   is dropped;
//! - a run of `tool` messages is put in the order of the calls of the assistant message before
//!   it, when every one of them names a call of it;
//! - a system message "Reasoning effort is set to {effort}." goes first, the effort from
//!   `enable_thinking` and `reasoning_effort` (high unless told otherwise; combinations that
//!   contradict each other are refused);
//! - the tools go at the end of the first system message, which is made if there is none;
//! - an assistant turn is `<think>` reasoning `</think>` content and calls, the reasoning and
//!   the outer edges of the content trimmed; the generation prompt ends with `<think>`, and with
//!   `</think>` after it when the effort is off.
use minijinja::Value as JinjaValue;

use crate::text::{dumps, Failure, Json};

/// A piece of a prompt: `special` says whether control tokens written in it are tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub special: bool,
}

/// What a request can set beside its messages and tools.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// Whether the prompt ends where the assistant's answer starts
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    /// `xhigh`, `high`, `low` or `off`
    pub reasoning_effort: Option<String>,
    /// Whether earlier assistant turns keep their reasoning (they do unless this is `false`)
    pub preserve_thinking: Option<bool>,
}

impl Default for Options {
    fn default() -> Options {
        Options { add_generation_prompt: true, enable_thinking: None, reasoning_effort: None, preserve_thinking: None }
    }
}

impl Options {
    /// From a request's `chat_template_kwargs`: `enable_thinking`, `reasoning_effort`,
    /// `preserve_thinking` and `add_generation_prompt`; other keys are ignored, as the
    /// checkpoint's tokenizer ignores them.
    pub fn from_kwargs(kwargs: Option<&Json>) -> Result<Options, Failure> {
        let mut options = Options::default();
        let flag = |name: &str| -> Result<Option<bool>, Failure> {
            match kwargs.and_then(|kwargs| kwargs.get(name)) {
                None | Some(Json::Null) => Ok(None),
                Some(Json::Bool(value)) => Ok(Some(*value)),
                Some(other) => {
                    Err(format!("unsupported {name} value: {other:?}, expected true, false, or null").into())
                }
            }
        };
        options.enable_thinking = flag("enable_thinking")?;
        options.preserve_thinking = flag("preserve_thinking")?;
        if let Some(add) = flag("add_generation_prompt")? {
            options.add_generation_prompt = add;
        }
        options.reasoning_effort = match kwargs.and_then(|kwargs| kwargs.get("reasoning_effort")) {
            None | Some(Json::Null) => None,
            Some(Json::String(effort)) => Some(effort.clone()),
            Some(other) => return Err(format!("unsupported reasoning_effort value: {other:?}").into()),
        };
        Ok(options)
    }

    /// The effort the prompt states.
    fn effort(&self) -> Result<&'static str, Failure> {
        let asked = match self.reasoning_effort.as_deref() {
            None => None,
            Some("xhigh") => Some("xhigh"),
            Some("high") => Some("high"),
            Some("low") => Some("low"),
            Some("off") => Some("off"),
            Some(other) => {
                return Err(
                    format!("unsupported reasoning_effort value: {other:?}, expected xhigh, high, low or off").into()
                )
            }
        };
        match (self.enable_thinking, asked) {
            (None | Some(true), None) => Ok("high"),
            (Some(false), None) => Ok("off"),
            (Some(false), Some("off")) => Ok("off"),
            (Some(true), Some("off")) | (Some(false), Some(_)) => Err(format!(
                "conflict thinking settings: enable_thinking={:?} reasoning_effort={:?}",
                self.enable_thinking, self.reasoning_effort
            )
            .into()),
            (_, Some(effort)) => Ok(effort),
        }
    }
}

const ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

/// What Python's `str.strip` takes off: Unicode's white space and the four separators before the
/// space, which Python counts and Unicode does not.
fn python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn special(out: &mut Vec<Segment>, text: &str) {
    if !text.is_empty() {
        out.push(Segment { text: text.to_string(), special: true });
    }
}

fn data(out: &mut Vec<Segment>, text: &str) {
    if !text.is_empty() {
        out.push(Segment { text: text.to_string(), special: false });
    }
}

/// A value as text: a string as it is, anything else as `json.dumps(value, ensure_ascii=False)`.
fn as_text(value: &Json) -> Result<String, Failure> {
    match value {
        Json::String(text) => Ok(text.clone()),
        other => Ok(dumps(&JinjaValue::from_serialize(other))?),
    }
}

fn role(message: &Json) -> Result<&str, Failure> {
    match message.get("role").and_then(Json::as_str) {
        Some("developer") => Ok("system"),
        Some(role) if ROLES.contains(&role) => Ok(role),
        other => Err(format!("unsupported message role: {other:?}, expected one of {ROLES:?}").into()),
    }
}

fn content(out: &mut Vec<Segment>, content: Option<&Json>) -> Result<(), Failure> {
    match content {
        None | Some(Json::Null) => {}
        Some(Json::String(text)) => data(out, text),
        Some(Json::Array(parts)) => {
            for part in parts {
                if let Json::String(text) = part {
                    data(out, text);
                    continue;
                }
                match part.get("type").and_then(Json::as_str) {
                    Some("text") => data(out, part.get("text").and_then(Json::as_str).unwrap_or("")),
                    Some("image" | "image_url") => special(out, "<|vision_start|><|image_pad|><|vision_end|>"),
                    Some("video" | "video_url") => special(out, "<|vision_start|><|video_pad|><|vision_end|>"),
                    Some("audio" | "audio_url") => special(out, "<|audio_start|><|audio_pad|><|audio_end|>"),
                    other => return Err(format!("unsupported content part type: {other:?}").into()),
                }
            }
        }
        Some(other) => data(out, &as_text(other)?),
    }
    Ok(())
}

/// The reasoning of an assistant message as the text of its think block.
fn reasoning(message: &Json) -> Result<String, Failure> {
    let value = message.get("reasoning_content").or_else(|| message.get("reasoning"));
    match value {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::String(text)) => Ok(text.clone()),
        Some(Json::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Json::String(text) => out.push_str(text),
                    Json::Object(_)
                        if matches!(part.get("type"), None | Some(Json::Null))
                            || part.get("type").and_then(Json::as_str) == Some("text") =>
                    {
                        out.push_str(part.get("text").and_then(Json::as_str).unwrap_or(""))
                    }
                    other => out.push_str(&as_text(other)?),
                }
            }
            Ok(out)
        }
        Some(other) => as_text(other),
    }
}

/// The tools as `{"type": "function", "function": ...}` entries.
fn normalize_tools(tools: Option<&Json>) -> Result<Vec<Json>, Failure> {
    let Some(Json::Array(tools)) = tools else { return Ok(Vec::new()) };
    let wrap = |function: &Json| {
        Json::Object(vec![
            ("type".to_string(), Json::String("function".to_string())),
            ("function".to_string(), function.clone()),
        ])
    };
    tools
        .iter()
        .map(|tool| match tool {
            Json::Object(_) => Ok(match tool.get("function") {
                Some(_) if tool.get("type").and_then(Json::as_str) == Some("function") => tool.clone(),
                Some(function) => wrap(function),
                None => wrap(tool),
            }),
            other => Err(format!("unsupported tool spec: {other:?}").into()),
        })
        .collect()
}

fn tools_block(out: &mut Vec<Segment>, tools: &[Json]) -> Result<(), Failure> {
    special(
        out,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        data(out, &dumps(&JinjaValue::from_serialize(tool))?);
        special(out, "\n");
    }
    special(out, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    special(out, "<tool_call>\n");
    data(
        out,
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
    );
    special(out, "</tool_call>");
    Ok(())
}

/// A call's arguments as pairs in their order: an object, a string of JSON of one, or a list of
/// objects.
fn arguments(value: Option<&Json>) -> Result<Vec<(String, Json)>, Failure> {
    let parsed;
    let value = match value {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(Json::String(text)) => {
            let text = text.trim_matches(python_space);
            if text.is_empty() {
                return Ok(Vec::new());
            }
            parsed = Json::parse(text).map_err(|_| format!("tool arguments not valid JSON: {text:?}"))?;
            &parsed
        }
        Some(other) => other,
    };
    match value {
        Json::Object(entries) => Ok(entries.clone()),
        Json::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                match item {
                    Json::Object(entries) => pairs.extend(entries.iter().cloned()),
                    other => return Err(format!("list argument element must be an object, got {other:?}").into()),
                }
            }
            Ok(pairs)
        }
        other => Err(format!("unsupported arguments type: {other:?}").into()),
    }
}

/// A call's function, or the call itself where it has the name and the arguments.
fn function(call: &Json) -> &Json {
    match call.get("function") {
        Some(function @ Json::Object(_)) => function,
        _ => call,
    }
}

fn tool_call(out: &mut Vec<Segment>, call: &Json) -> Result<(), Failure> {
    let function = function(call);
    let name = match function.get("name") {
        None => "",
        Some(Json::String(name)) => name,
        Some(other) => return Err(format!("a tool call's name is a string, not {other:?}").into()),
    };
    // one data segment between the two control tokens: its tokens are those of the text read
    // in one piece
    let mut body = format!("<function={name}>\n");
    for (key, value) in arguments(function.get("arguments"))? {
        body.push_str(&format!("<parameter={key}>\n{}\n</parameter>\n", as_text(&value)?));
    }
    body.push_str("</function>\n");
    special(out, "<tool_call>\n");
    data(out, &body);
    special(out, "</tool_call>");
    Ok(())
}

fn assistant(out: &mut Vec<Segment>, message: &Json, keep_reasoning: bool) -> Result<(), Failure> {
    special(out, "<|im_start|>assistant\n");
    let mut body = Vec::new();
    content(&mut body, message.get("content"))?;
    // the outer edges of the content, up to the first segment that is not text: an answer
    // generated with a blank before or after it reads back as the same tokens
    for segment in body.iter_mut() {
        if segment.text.is_empty() {
            continue;
        }
        if segment.special {
            break;
        }
        segment.text = segment.text.trim_start_matches(python_space).to_string();
        if !segment.text.is_empty() {
            break;
        }
    }
    for segment in body.iter_mut().rev() {
        if segment.text.is_empty() {
            continue;
        }
        if segment.special {
            break;
        }
        segment.text = segment.text.trim_end_matches(python_space).to_string();
        if !segment.text.is_empty() {
            break;
        }
    }
    let thought = if keep_reasoning { reasoning(message)? } else { String::new() };
    special(out, "<think>");
    data(out, thought.trim_matches(python_space));
    special(out, "</think>");
    out.extend(body.into_iter().filter(|segment| !segment.text.is_empty()));
    if let Some(Json::Array(calls)) = message.get("tool_calls") {
        for call in calls {
            tool_call(out, call)?;
        }
    }
    special(out, "<|im_end|>");
    special(out, "\n");
    Ok(())
}

/// The id of a call or of a tool message as text.
fn id_text(value: &Json) -> String {
    match value {
        Json::String(text) => text.clone(),
        Json::Bool(true) => "True".to_string(),
        Json::Bool(false) => "False".to_string(),
        other => as_text(other).unwrap_or_default(),
    }
}

/// The messages with each run of tool messages in the order of the calls before it, when every
/// message of the run names one of them.
fn reorder_tool_results(messages: &[Json]) -> Vec<&Json> {
    let mut out = Vec::with_capacity(messages.len());
    // the ids of the last assistant message's calls, with their place among the calls
    let mut calls: Vec<(String, usize)> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let message = &messages[i];
        match message.get("role").and_then(Json::as_str) {
            Some("assistant") => {
                calls.clear();
                if let Some(Json::Array(list)) = message.get("tool_calls") {
                    for (place, call) in list.iter().enumerate() {
                        let id = match call {
                            Json::Object(_) => call.get("id").filter(|id| **id != Json::Null).map(id_text),
                            _ => None,
                        };
                        if let Some(id) = id.filter(|id| !calls.iter().any(|(known, _)| known == id)) {
                            calls.push((id, place));
                        }
                    }
                }
                out.push(message);
                i += 1;
            }
            Some("tool") => {
                let mut run: Vec<(Option<usize>, &Json)> = Vec::new();
                while i < messages.len() && messages[i].get("role").and_then(Json::as_str) == Some("tool") {
                    let id = messages[i]
                        .get("tool_call_id")
                        .or_else(|| messages[i].get("id"))
                        .filter(|id| **id != Json::Null);
                    let place = id
                        .map(id_text)
                        .and_then(|id| calls.iter().find(|(known, _)| *known == id).map(|(_, place)| *place));
                    run.push((place, &messages[i]));
                    i += 1;
                }
                if run.iter().all(|(place, _)| place.is_some()) {
                    run.sort_by_key(|(place, _)| *place); // stable: equal places keep their order
                }
                out.extend(run.into_iter().map(|(_, message)| message));
            }
            _ => {
                out.push(message);
                i += 1;
            }
        }
    }
    out
}

/// The prompt of a conversation as segments. `messages` is the request's list of messages,
/// `tools` its list of tools, if it has one.
pub fn segments(messages: &Json, tools: Option<&Json>, options: &Options) -> Result<Vec<Segment>, Failure> {
    let effort = options.effort()?;
    let Json::Array(messages) = messages else { return Err("`messages` is a list".into()) };
    for message in messages {
        role(message)?;
    }
    let preserve = options.preserve_thinking.unwrap_or(true);
    let ordered = reorder_tool_results(messages);
    // reasoning is dropped before the last user message; the order of tool messages does not
    // move a user message, so its place among `ordered` is its place among `messages`
    let last_user = ordered.iter().rposition(|message| message.get("role").and_then(Json::as_str) == Some("user"));
    let tools = normalize_tools(tools)?;
    let mut out = Vec::new();
    let system = |out: &mut Vec<Segment>, body: Option<&Json>, tools: &[Json]| -> Result<(), Failure> {
        special(out, "<|im_start|>system\n");
        let before = out.len();
        content(out, body)?;
        if !tools.is_empty() {
            if out.len() > before {
                special(out, "\n\n");
            }
            tools_block(out, tools)?;
        }
        special(out, "<|im_end|>\n");
        Ok(())
    };
    // the effort's message is the first system message, and so the one the tools go in
    let stated = Json::String(format!("Reasoning effort is set to {effort}."));
    system(&mut out, Some(&stated), &tools)?;
    for (i, message) in ordered.iter().enumerate() {
        match role(message)? {
            "system" => system(&mut out, message.get("content"), &[])?,
            "user" => {
                special(&mut out, "<|im_start|>user\n");
                content(&mut out, message.get("content"))?;
                special(&mut out, "<|im_end|>\n");
            }
            "assistant" => assistant(&mut out, message, preserve || last_user.is_none_or(|last| i >= last))?,
            _ => {
                special(&mut out, "<|im_start|>tool\n");
                content(&mut out, message.get("content"))?;
                special(&mut out, "\n<|im_end|>\n");
            }
        }
    }
    if options.add_generation_prompt {
        special(&mut out, "<|im_start|>assistant\n");
        special(&mut out, "<think>");
        if effort == "off" {
            special(&mut out, "</think>");
        }
    }
    Ok(out)
}

/// The tag that ends an answer's reasoning.
const THINK_END: &str = "</think>";

/// An answer split, as its text comes, into its reasoning and what follows it: the model writes
/// its reasoning first, up to `</think>`, when the prompt ended with `<think>`
/// ([`Text::opens_reasoning`](crate::Text::opens_reasoning)). Both parts are trimmed at their
/// edges, as the chat format trims them when the answer comes back as an earlier turn; the tag
/// is in neither.
pub struct Reasoning {
    /// Whether the text is still reasoning
    thinking: bool,
    /// Text of the current part not handed out yet: white space that may be the part's end, or
    /// the start of the tag
    held: String,
    /// Whether the current part has handed out text: white space before it is dropped
    begun: bool,
}

impl Reasoning {
    /// `thinking` is whether the answer starts with its reasoning.
    pub fn new(thinking: bool) -> Reasoning {
        Reasoning { thinking, held: String::new(), begun: false }
    }

    /// Adds a piece of the answer's text; the reasoning and the content that can be sent now.
    pub fn push(&mut self, piece: &str) -> (String, String) {
        self.held.push_str(piece);
        let mut reasoning = String::new();
        if self.thinking {
            match self.held.find(THINK_END) {
                Some(at) => {
                    reasoning = self.part(at, true);
                    self.held.drain(..THINK_END.len());
                    self.thinking = false;
                    self.begun = false;
                }
                None => {
                    // the longest end of the text that begins the tag stays
                    let kept = (1..THINK_END.len()).rev().find(|&n| self.held.ends_with(&THINK_END[..n])).unwrap_or(0);
                    return (self.part(self.held.len() - kept, false), String::new());
                }
            }
        }
        let content = self.part(self.held.len(), false);
        (reasoning, content)
    }

    /// What was held back, at the end of the answer: reasoning and content.
    pub fn finish(&mut self) -> (String, String) {
        let rest = self.part(self.held.len(), true);
        self.held.clear();
        match self.thinking {
            true => (rest, String::new()),
            false => (String::new(), rest),
        }
    }

    /// Takes the first `end` bytes of the held text out of it and returns what of them can be
    /// sent: without the white space before the part's first text, and without the white space
    /// at their end, which stays held unless the part ends there (`last`), where it is dropped.
    fn part(&mut self, end: usize, last: bool) -> String {
        let text = &self.held[..end];
        let text = if self.begun { text } else { text.trim_start() };
        let sent = text.trim_end();
        let out = sent.to_string();
        // the white space after the text sent stays, unless the part ends here
        let dropped = if last { end } else { end - (text.len() - sent.len()) };
        self.begun |= !out.is_empty();
        self.held.drain(..dropped);
        out
    }
}

/// The tags around a call the model writes.
const CALL_START: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";

/// A call of a tool as the model wrote it: the function's name and its arguments, an object as
/// a string of JSON, the way the OpenAI interface has a call's `arguments`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

/// An answer's content split, as its text comes, into the text and the calls of tools the model
/// wrote in it: `<tool_call>`, `<function=name>`, a `<parameter=key>` ... `</parameter>` per
/// argument, `</function>`, `</tool_call>`, the format the prompt shows the model
/// ([`segments`]). A call is given once it is complete; the text around the calls is trimmed at
/// its edges, as the chat format trims it when the answer comes back as an earlier turn.
///
/// An argument's text is the value itself where the tool's schema says the parameter is a
/// string, and JSON otherwise where it reads as JSON (a number, a boolean, a list, an object,
/// null), as the prompt writes the arguments of earlier calls; a string where it does not.
/// Where the schema says the parameter is a boolean, `True` and `False` in any case are the
/// boolean too: the model writes them so as often as it writes JSON's; and where it says an
/// object or a list, `True`, `False` and `None` outside the strings inside are read as JSON's
/// `true`, `false` and `null` when the text is not JSON as it stands.
/// What stands between the tags and is no call stays text, tags included, and so does a call
/// the answer ends inside.
pub struct ToolCalls {
    /// The parameters that are strings, by function and parameter
    strings: Vec<(String, String)>,
    /// The parameters whose schema names a type, by function and parameter
    typed: Vec<(String, String)>,
    /// The parameters that may be booleans, by function and parameter
    booleans: Vec<(String, String)>,
    /// The parameters that may be objects or lists, by function and parameter
    nested: Vec<(String, String)>,
    /// Text not handed out yet: white space that may be the text's end, the start of a tag, or
    /// a call not complete
    held: String,
    /// Whether text was handed out since the last call: white space before it is dropped
    begun: bool,
}

impl ToolCalls {
    /// `tools` is the request's `tools`, as the OpenAI interface has them.
    pub fn new(tools: Option<&Json>) -> ToolCalls {
        let (mut strings, mut typed, mut booleans, mut nested) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        if let Some(Json::Array(tools)) = tools {
            for tool in tools {
                let function = function(tool);
                let Some(Json::String(name)) = function.get("name") else { continue };
                let Some(Json::Object(properties)) = function.get("parameters").and_then(|p| p.get("properties"))
                else {
                    continue;
                };
                for (key, schema) in properties {
                    let kind = schema.get("type");
                    let is = |name: &str| match kind {
                        Some(Json::String(kind)) => kind == name,
                        // a list of types, as JSON Schema allows: `["boolean", "null"]`
                        Some(Json::Array(kinds)) => {
                            kinds.iter().any(|kind| matches!(kind, Json::String(kind) if kind == name))
                        }
                        _ => false,
                    };
                    if is("boolean") {
                        booleans.push((name.clone(), key.clone()));
                    }
                    if is("object") || is("array") {
                        nested.push((name.clone(), key.clone()));
                    }
                    match kind {
                        Some(Json::String(kind)) if kind == "string" => strings.push((name.clone(), key.clone())),
                        Some(_) => typed.push((name.clone(), key.clone())),
                        None => {}
                    }
                }
            }
        }
        ToolCalls { strings, typed, booleans, nested, held: String::new(), begun: false }
    }

    /// Adds a piece of the answer's content; the text that can be sent now and the calls that
    /// are complete.
    pub fn push(&mut self, piece: &str) -> (String, Vec<ToolCall>) {
        self.held.push_str(piece);
        self.take(false)
    }

    /// What was held back, at the end of the answer.
    pub fn finish(&mut self) -> (String, Vec<ToolCall>) {
        self.take(true)
    }

    fn take(&mut self, last: bool) -> (String, Vec<ToolCall>) {
        let (mut text, mut calls) = (String::new(), Vec::new());
        while let Some(start) = self.held.find(CALL_START) {
            let body = start + CALL_START.len();
            let Some(end) = self.held[body..].find(CALL_END).map(|at| body + at) else {
                if last {
                    break;
                }
                // the text before the call goes; the call waits for its end
                text.push_str(&self.part(start, false));
                return (text, calls);
            };
            match self.call(&self.held[body..end]) {
                Some(call) => {
                    text.push_str(&self.part(start, true));
                    self.held.drain(..end - start + CALL_END.len());
                    self.begun = false;
                    calls.push(call);
                }
                // no call: text, with its tags
                None => text.push_str(&self.part(end + CALL_END.len(), false)),
            }
        }
        if last {
            text.push_str(&self.part(self.held.len(), true));
            self.held.clear();
        } else {
            // the longest end of the text that begins the tag stays
            let kept = (1..CALL_START.len()).rev().find(|&n| self.held.ends_with(&CALL_START[..n])).unwrap_or(0);
            text.push_str(&self.part(self.held.len() - kept, false));
        }
        (text, calls)
    }

    /// The call written between the two tags, if it is one.
    fn call(&self, body: &str) -> Option<ToolCall> {
        let rest = body.trim().strip_prefix("<function=")?;
        let (name, rest) = rest.split_once('>')?;
        let mut rest = rest.strip_suffix("</function>")?;
        let name = name.trim().to_string();
        let mut arguments = Vec::new();
        loop {
            rest = rest.trim_start();
            if rest.is_empty() {
                break;
            }
            let (key, after) = rest.strip_prefix("<parameter=")?.split_once('>')?;
            let (value, after) = after.split_once("</parameter>")?;
            // the value stands on lines of its own
            let value = value.strip_prefix('\n').unwrap_or(value);
            let value = value.strip_suffix('\n').unwrap_or(value);
            let key = key.trim().to_string();
            let named = |list: &[(String, String)]| list.iter().any(|(f, k)| *f == name && *k == key);
            let read = match named(&self.strings) {
                true => Json::String(value.to_string()),
                false => match Json::parse(value) {
                    // without a schema, a text that reads as a string in quotes is the text
                    Ok(Json::String(_)) if !named(&self.typed) => Json::String(value.to_string()),
                    Ok(read) => read,
                    Err(_) if named(&self.booleans) && value.trim().eq_ignore_ascii_case("true") => Json::Bool(true),
                    Err(_) if named(&self.booleans) && value.trim().eq_ignore_ascii_case("false") => Json::Bool(false),
                    Err(_) if named(&self.nested) => match Json::parse(&capitals_as_json(value)) {
                        Ok(read @ (Json::Object(_) | Json::Array(_))) => read,
                        _ => Json::String(value.to_string()),
                    },
                    Err(_) => Json::String(value.to_string()),
                },
            };
            arguments.push((key, read));
            rest = after;
        }
        let arguments = serde_json::to_string(&Json::Object(arguments)).ok()?;
        Some(ToolCall { name, arguments })
    }

    /// Takes the first `end` bytes of the held text out of it and returns what of them can be
    /// sent: without the white space before the text's first characters, and without the white
    /// space at their end, which stays held unless the text ends there (`last`), where it is
    /// dropped.
    fn part(&mut self, end: usize, last: bool) -> String {
        let text = &self.held[..end];
        let text = if self.begun { text } else { text.trim_start() };
        let sent = text.trim_end();
        let out = sent.to_string();
        let dropped = if last { end } else { end - (text.len() - sent.len()) };
        self.begun |= !out.is_empty();
        self.held.drain(..dropped);
        out
    }
}

/// `text` with the words `True`, `False` and `None` that stand outside its strings in double
/// quotes written as JSON's `true`, `false` and `null`.
fn capitals_as_json(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let (mut quoted, mut escaped) = (false, false);
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if quoted {
            (quoted, escaped) = (escaped || c != '"', !escaped && c == '\\');
        } else if c == '"' {
            quoted = true;
        } else if c.is_ascii_alphabetic() {
            let word = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').map_or(rest, |end| &rest[..end]);
            out.push_str(match word {
                "True" => "true",
                "False" => "false",
                "None" => "null",
                word => word,
            });
            rest = &rest[word.len()..];
            continue;
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

#[cfg(test)]
mod tool_call_tests {
    use super::{Json, ToolCall, ToolCalls};

    const TOOLS: &str = r#"[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": "array"},
        "metric": {"type": "boolean"}, "maybe": {"type": ["boolean", "null"]}}}}}]"#;

    /// The text and the calls of `pieces`, pushed one at a time.
    fn split(tools: Option<&str>, pieces: &[&str]) -> (String, Vec<ToolCall>) {
        let tools = tools.map(|tools| Json::parse(tools).unwrap());
        let mut calls = ToolCalls::new(tools.as_ref());
        let (mut text, mut found) = (String::new(), Vec::new());
        for piece in pieces {
            let (said, called) = calls.push(piece);
            text.push_str(&said);
            found.extend(called);
        }
        let (said, called) = calls.finish();
        text.push_str(&said);
        found.extend(called);
        (text, found)
    }

    fn call(name: &str, arguments: &str) -> ToolCall {
        ToolCall { name: name.to_string(), arguments: arguments.to_string() }
    }

    const ANSWER: &str = "I will look.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
        <parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";

    #[test]
    fn a_call_after_text() {
        let expected = ("I will look.".to_string(), vec![call("get_weather", r#"{"city":"Paris","days":3}"#)]);
        assert_eq!(split(Some(TOOLS), &[ANSWER]), expected);
        // cut anywhere, the answer is the same
        for at in 1..ANSWER.len() {
            assert_eq!(split(Some(TOOLS), &[&ANSWER[..at], &ANSWER[at..]]), expected, "cut at {at}");
        }
        let characters: Vec<String> = ANSWER.chars().map(String::from).collect();
        assert_eq!(split(Some(TOOLS), &characters.iter().map(String::as_str).collect::<Vec<_>>()), expected);
    }

    #[test]
    fn several_calls_and_the_text_around_them() {
        let one = "<tool_call>\n<function=a>\n</function>\n</tool_call>";
        let two = "<tool_call>\n<function=b>\n<parameter=x>\n[1, 2]\n</parameter>\n</function>\n</tool_call>";
        let (text, calls) = split(None, &[one, "\n", two, "\n\nDone.\n"]);
        assert_eq!(text, "Done.");
        assert_eq!(calls, vec![call("a", "{}"), call("b", r#"{"x":[1,2]}"#)]);
        let (text, calls) = split(None, &[" before ", one, " between ", two]);
        assert_eq!(text, "beforebetween");
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn values_by_the_schema_or_as_they_read() {
        let answer = |value: &str, key: &str| {
            format!("<tool_call>\n<function=get_weather>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call>")
        };
        let arguments =
            |tools: Option<&str>, key: &str, value: &str| split(tools, &[&answer(value, key)]).1[0].arguments.clone();
        // a string by its schema stays the text, whatever it reads as
        assert_eq!(arguments(Some(TOOLS), "city", "75001"), r#"{"city":"75001"}"#);
        assert_eq!(arguments(Some(TOOLS), "city", "\"Paris\""), r#"{"city":"\"Paris\""}"#);
        assert_eq!(arguments(Some(TOOLS), "city", "two\nlines"), r#"{"city":"two\nlines"}"#);
        // another type is read as JSON, and is the text where it is none
        assert_eq!(arguments(Some(TOOLS), "days", "3"), r#"{"days":3}"#);
        assert_eq!(arguments(Some(TOOLS), "days", "three"), r#"{"days":"three"}"#);
        assert_eq!(arguments(Some(TOOLS), "units", "[\"c\", \"f\"]"), r#"{"units":["c","f"]}"#);
        // a boolean by its schema is one however its case is written; nothing else is
        assert_eq!(arguments(Some(TOOLS), "metric", "true"), r#"{"metric":true}"#);
        assert_eq!(arguments(Some(TOOLS), "metric", "True"), r#"{"metric":true}"#);
        assert_eq!(arguments(Some(TOOLS), "metric", "False"), r#"{"metric":false}"#);
        assert_eq!(arguments(Some(TOOLS), "metric", "FALSE"), r#"{"metric":false}"#);
        assert_eq!(arguments(Some(TOOLS), "maybe", "True"), r#"{"maybe":true}"#);
        assert_eq!(arguments(Some(TOOLS), "metric", "yes"), r#"{"metric":"yes"}"#);
        assert_eq!(arguments(Some(TOOLS), "days", "True"), r#"{"days":"True"}"#);
        assert_eq!(arguments(Some(TOOLS), "city", "True"), r#"{"city":"True"}"#);
        assert_eq!(arguments(None, "n", "True"), r#"{"n":"True"}"#);
        // inside a list or an object by its schema, outside the strings in them
        assert_eq!(arguments(Some(TOOLS), "units", "[True, \"True\", None]"), r#"{"units":[true,"True",null]}"#);
        assert_eq!(
            arguments(Some(TOOLS), "units", r#"[{"on": False, "note": "say \"None\" or True"}]"#),
            r#"{"units":[{"on":false,"note":"say \"None\" or True"}]}"#
        );
        assert_eq!(arguments(Some(TOOLS), "units", "[Truely]"), r#"{"units":"[Truely]"}"#);
        assert_eq!(arguments(Some(TOOLS), "units", "True"), r#"{"units":"True"}"#);
        // without a schema: JSON where it reads as JSON, but text in quotes is the text
        assert_eq!(arguments(None, "n", "3"), r#"{"n":3}"#);
        assert_eq!(arguments(None, "n", "true"), r#"{"n":true}"#);
        assert_eq!(arguments(None, "n", "{\"a\": 1}"), r#"{"n":{"a":1}}"#);
        assert_eq!(arguments(None, "n", "Paris"), r#"{"n":"Paris"}"#);
        assert_eq!(arguments(None, "n", "\"Paris\""), r#"{"n":"\"Paris\""}"#);
    }

    #[test]
    fn what_is_no_call_stays_text() {
        // the answer ends inside a call
        let open = "Wait.\n<tool_call>\n<function=a>\n<parameter=x>\n1";
        assert_eq!(split(None, &[open]), (open.to_string(), Vec::new()));
        // tags around something else
        let other = "<tool_call>\n{\"name\": \"a\"}\n</tool_call>";
        assert_eq!(split(None, &[other, " and more"]), (format!("{other} and more"), Vec::new()));
        // a tag begun and not finished
        assert_eq!(split(None, &["a <tool", "box> b"]), ("a <toolbox> b".to_string(), Vec::new()));
        assert_eq!(split(None, &["plain text"]), ("plain text".to_string(), Vec::new()));
    }
}

#[cfg(test)]
mod reasoning_tests {
    use super::Reasoning;

    /// The reasoning and the content of `pieces`, pushed one at a time.
    fn split(thinking: bool, pieces: &[&str]) -> (String, String) {
        let mut reasoning = Reasoning::new(thinking);
        let (mut thought, mut content) = (String::new(), String::new());
        for piece in pieces {
            let (a, b) = reasoning.push(piece);
            thought.push_str(&a);
            content.push_str(&b);
        }
        let (a, b) = reasoning.finish();
        (thought + &a, content + &b)
    }

    #[test]
    fn reasoning_and_content_are_split_at_the_tag_however_the_text_is_cut() {
        let text = "\n  First, a plan.\n\nThen more. \n</think>\n\nThe answer: 4 < 5.\n";
        let expected = ("First, a plan.\n\nThen more.".to_string(), "The answer: 4 < 5.".to_string());
        assert_eq!(split(true, &[text]), expected);
        for size in 1..12 {
            let chars: Vec<char> = text.chars().collect();
            let pieces: Vec<String> = chars.chunks(size).map(|piece| piece.iter().collect()).collect();
            let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
            assert_eq!(split(true, &pieces), expected, "pieces of {size}");
        }
    }

    #[test]
    fn text_that_looks_like_the_start_of_the_tag_is_kept() {
        assert_eq!(split(true, &["a </th", "ing> b </", "think> c"]), ("a </thing> b".to_string(), "c".to_string()));
        assert_eq!(split(true, &["never closed </thi"]), ("never closed </thi".to_string(), String::new()));
    }

    #[test]
    fn without_reasoning_everything_is_content() {
        assert_eq!(
            split(false, &[" an answer ", "with </think> in it "]),
            (String::new(), "an answer with </think> in it".to_string())
        );
        assert_eq!(split(true, &["</think>", "\n\nonly content"]), (String::new(), "only content".to_string()));
    }
}
