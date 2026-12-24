//! A request on its way out: generated tokens to the chunks of a stream or to one body, with
//! the content, the reasoning and the calls of tools apart, the finish reason and the usage.
use std::sync::Arc;

use mlx_rt::serve::Finish;
use mlx_rt_chat::held::{Drafted, Hold};
use mlx_rt_chat::qwen4::{Reasoning, ToolCall, ToolCalls};
use mlx_rt_chat::{Detokenizer, Failure, Text};
use serde_json::{json, Map, Value};

use crate::engine::{Policy, Shape};
use crate::now;
use crate::request::{Kind, Prepared};

/// The `usage` of a response: the tokens of the prompt, those generated, and of the prompt's
/// those that were not read again because a cached prefix had them.
pub fn usage(prompt: usize, completion: usize, cached: usize) -> Value {
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
    })
}

/// What one token added to an answer ([`Answer::take`]), or what was held back until its end
/// ([`Answer::rest`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Piece {
    /// The text as the model wrote it, before it is told apart: with the markers of its
    /// reasoning and of its calls of tools
    pub text: String,
    /// The part that is the model's reasoning, where it writes one before its answer
    pub reasoning: String,
    /// The part that is the answer's content
    pub content: String,
    /// The calls of tools completed, each with its index among the answer's calls
    pub calls: Vec<(usize, ToolCall)>,
}

impl Piece {
    /// Whether there is nothing in it for a client.
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.calls.is_empty()
    }
}

/// How an answer ended ([`Answer::close`]).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Closing {
    /// `stop`, `length` or `tool_calls`
    pub finish_reason: &'static str,
    /// The `usage` of the response: the counts of tokens and the fields of [`Prepared::usage`]
    pub usage: Value,
}

/// Stop strings matched in what a caller sends, for a caller that sends an answer's content
/// changed, or that keeps the stop string in it: the strings are taken out of
/// [`Prepared::stops`] before the request is submitted, each piece of content goes through
/// [`Stops::push`] after the caller's changes, and what comes back is what may be sent. A tail
/// that may be the start of a stop string is held back until more is known.
#[derive(Clone, Debug, Default)]
pub struct Stops {
    stops: Vec<String>,
    keep: bool,
    held: String,
    stopped: bool,
}

impl Stops {
    /// The content ends before the first of `stops` it has, as the OpenAI interface has it.
    pub fn new(stops: Vec<String>) -> Stops {
        Stops { stops: stops.into_iter().filter(|stop| !stop.is_empty()).collect(), ..Stops::default() }
    }

    /// Whether the content ends after the stop string, with it, and not before.
    pub fn keeping(mut self, keep: bool) -> Stops {
        self.keep = keep;
        self
    }

    /// More content: what of it, and of what was held back, may be sent now.
    pub fn push(&mut self, content: &str) -> String {
        if self.stopped {
            return String::new();
        }
        if self.stops.is_empty() {
            return content.to_string();
        }
        self.held.push_str(content);
        let found = self.stops.iter().filter_map(|stop| self.held.find(stop.as_str()).map(|at| (at + stop.len(), at)));
        // the stop string that ends first
        if let Some((end, start)) = found.min() {
            self.stopped = true;
            self.held.truncate(if self.keep { end } else { start });
            return std::mem::take(&mut self.held);
        }
        let keep = self
            .stops
            .iter()
            .flat_map(|stop| (1..stop.len()).filter(|&n| stop.is_char_boundary(n)).map(move |n| &stop[..n]))
            .filter(|start| self.held.ends_with(start))
            .map(str::len)
            .max()
            .unwrap_or(0);
        let send = self.held.len() - keep;
        let out = self.held[..send].to_string();
        self.held.drain(..send);
        out
    }

    /// What is still held back, at the end of an answer that wrote no stop string.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// Whether a stop string was written: the answer is over ([`Answer::end`]).
    pub fn stopped(&self) -> bool {
        self.stopped
    }
}

/// The answer to one request as its tokens come ([`Engine::submit`](crate::Engine::submit)
/// makes it with the generation whose tokens it is given).
///
/// ```text
/// answer.opening()               the first chunk of a streamed chat answer
/// for each token:
///     answer.push(text, token)?  a chunk to send, when streaming
///     if answer.done() { break } a stop string, or the end of what the format allows
/// answer.finish(text, ..)        the last chunks of a stream, or the whole body
/// ```
///
/// A streamed answer has a chunk per token, even an empty one, so that clients count tokens as
/// they come. Where the model writes its reasoning before its answer, the reasoning goes in
/// `reasoning_content`; where its calls of tools are read out of its answer, they go in
/// `tool_calls` (in a stream each call whole in one delta) and the finish reason is
/// `tool_calls`. An answer held to a `response_format` stays held until this is dropped. The
/// `usage` has the counts of tokens and the fields of [`Prepared::usage`].
///
/// A caller that shapes its own chunks, counts what the model wrote, changes the content before
/// it is sent or matches stop strings its own way takes the answer in its parts instead, which
/// `push` and `finish` are made of:
///
/// ```text
/// for each token:
///     answer.take(text, token)?  the token's Piece: reasoning, content, calls of tools
///     if answer.done() { break }
///     if the caller ends the answer { answer.end(); break }
/// answer.rest(text)              the Piece held back, unless the caller ended the answer
/// answer.close(..)               the finish reason and the usage
/// ```
pub struct Answer {
    kind: Kind,
    stream: bool,
    usage_chunk: bool,
    model: String,
    id: String,
    /// When the answer was started: every chunk of a stream has the same time
    created: u64,
    prompt_tokens: usize,
    stop_ids: Vec<u32>,
    detok: Detokenizer,
    completion: usize,
    /// The answer's reasoning apart from its content, where the model writes one
    split: Option<Reasoning>,
    /// The calls of tools the model writes in its content, apart from the content
    tools: Option<ToolCalls>,
    called: usize,
    any_calls: bool,
    hold: Option<Hold>,
    /// An answer held to a format, ended where nothing can follow it
    ended: bool,
    /// What an answer that is not streamed has so far
    thought: String,
    out: String,
    calls: Vec<(usize, ToolCall)>,
    /// More fields of the `usage` ([`Prepared::usage`])
    more_usage: Map<String, Value>,
    /// The finish reason, once the answer is finished
    finished: Option<&'static str>,
    policy: Arc<dyn Policy>,
}

impl Answer {
    /// For `prepared`, whose generation has the number `generation` among the batcher's
    /// ([`Generation::id`](mlx_rt::serve::Generation::id)): the response's id is made of it.
    /// `hold` is what [`Constraints::submit`](mlx_rt_chat::held::Constraints::submit) gave for a
    /// request held to a format.
    pub fn new(prepared: &mut Prepared, generation: u64, hold: Option<Hold>, policy: Arc<dyn Policy>) -> Answer {
        let prefix = match prepared.kind {
            Kind::Chat => "chatcmpl",
            Kind::Completion => "cmpl",
        };
        Answer {
            kind: prepared.kind,
            stream: prepared.stream,
            usage_chunk: prepared.usage_chunk,
            model: prepared.model.clone(),
            id: format!("{prefix}-{generation}"),
            created: now(),
            prompt_tokens: prepared.prompt.len(),
            stop_ids: prepared.stop_ids.clone(),
            detok: Detokenizer::new(prepared.stops.clone()),
            completion: 0,
            split: prepared.reasoning.map(Reasoning::new),
            tools: prepared.tools.take().map(|tools| ToolCalls::new(tools.as_ref())),
            called: 0,
            any_calls: false,
            hold,
            ended: false,
            thought: String::new(),
            out: String::new(),
            calls: Vec::new(),
            more_usage: std::mem::take(&mut prepared.usage),
            finished: None,
            policy,
        }
    }

    /// The response's id: `chatcmpl-<n>` or `cmpl-<n>`.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The name the request chose its model by.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Whether the answer is a stream of chunks.
    pub fn streams(&self) -> bool {
        self.stream
    }

    /// The tokens of the prompt, as the usage counts them.
    pub fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// The tokens generated so far, as the usage counts them.
    pub fn completion_tokens(&self) -> usize {
        self.completion
    }

    /// The finish reason [`Answer::finish`] gave: `stop`, `length` or `tool_calls`. `None` for
    /// an answer that is not finished.
    pub fn finish_reason(&self) -> Option<&'static str> {
        self.finished
    }

    /// For an answer held to a format of a task: what the tokens expected from the task's
    /// answers before did for this one ([`Hold::drafted`]).
    pub fn drafted(&self) -> Option<&Arc<Drafted>> {
        self.hold.as_ref().and_then(|hold| hold.drafted.as_ref())
    }

    /// When the answer was started, in seconds since 1970: `created` of its chunks.
    pub fn created(&self) -> u64 {
        self.created
    }

    /// The chunk a streamed chat answer starts with: the role and no content.
    pub fn opening(&self) -> Option<Value> {
        (self.stream && self.kind == Kind::Chat).then(|| self.shaped(("", ""), &[], None, None, true))
    }

    /// A piece of text split into reasoning, content and the calls of tools completed in it.
    fn cut(&mut self, piece: String, last: bool) -> (String, String, Vec<(usize, ToolCall)>) {
        let (mut reasoning, mut content) = match self.split.as_mut() {
            Some(split) => split.push(&piece),
            None => (String::new(), piece),
        };
        if let (Some(split), true) = (self.split.as_mut(), last) {
            let rest = split.finish();
            reasoning.push_str(&rest.0);
            content.push_str(&rest.1);
        }
        let Some(tools) = self.tools.as_mut() else { return (reasoning, content, Vec::new()) };
        let (mut text, mut calls) = tools.push(&content);
        if last {
            let rest = tools.finish();
            text.push_str(&rest.0);
            calls.extend(rest.1);
        }
        let called = self.called;
        let calls: Vec<(usize, ToolCall)> = calls.into_iter().enumerate().map(|(i, call)| (called + i, call)).collect();
        self.called += calls.len();
        (reasoning, text, calls)
    }

    /// The next token of the generation, as what it adds to the answer, streamed or not:
    /// nothing is kept of it here. `None` for a token that adds nothing: an end-of-sequence
    /// token, or a token after the end of what the answer's format allows ([`Answer::done`]).
    /// An error is the detokenizer's: the answer has failed.
    pub fn take(&mut self, text: &Text, token: u32) -> Result<Option<Piece>, Failure> {
        if self.hold.as_mut().is_some_and(|hold| hold.ended_before(token)) {
            self.ended = true;
            return Ok(None);
        }
        self.completion += 1;
        if self.stop_ids.contains(&token) {
            return Ok(None);
        }
        let written = self.detok.push(text, token)?;
        Ok(Some(self.piece(written, false)))
    }

    /// What was held back of the answer until its end: the text that could have been the start
    /// of a stop string or of a marker. Not asked for by a caller that ended the answer itself
    /// ([`Answer::end`]).
    pub fn rest(&mut self, text: &Text) -> Piece {
        let written = self.detok.finish(text).unwrap_or_default();
        self.piece(written, true)
    }

    fn piece(&mut self, text: String, last: bool) -> Piece {
        let (reasoning, content, calls) = self.cut(text.clone(), last);
        self.any_calls |= !calls.is_empty();
        Piece { text, reasoning, content, calls }
    }

    /// The caller ends the answer here, for a stop of its own ([`Stops`]): the answer is
    /// [`Answer::done`] and its finish reason is `stop`, or `tool_calls` after a call.
    pub fn end(&mut self) {
        self.ended = true;
    }

    /// The end of the answer in values: its finish reason and its usage. `finish` and `cached`
    /// are the generation's ([`Generation::finish`](mlx_rt::serve::Generation::finish),
    /// [`Generation::cached`](mlx_rt::serve::Generation::cached)).
    pub fn close(&mut self, finish: Option<&Finish>, cached: usize) -> Closing {
        let stopped = self.ended || self.detok.stopped || finish == Some(&Finish::Stop);
        let finish_reason = match (stopped, self.any_calls) {
            (true, true) => "tool_calls",
            (true, false) => "stop",
            (false, _) => "length",
        };
        self.finished = Some(finish_reason);
        let mut usage = usage(self.prompt_tokens, self.completion, cached);
        if let Some(fields) = usage.as_object_mut() {
            fields.extend(std::mem::take(&mut self.more_usage));
        }
        Closing { finish_reason, usage }
    }

    /// The chunk of a streamed answer for `piece`, as [`Answer::push`] makes it.
    pub fn chunk(&self, piece: &Piece) -> Value {
        self.shaped((&piece.reasoning, &piece.content), &piece.calls, None, None, true)
    }

    /// The next token of the generation. When streaming, the chunk to send for it, if there is
    /// one: an end-of-sequence token has none. An error is the detokenizer's: the answer has
    /// failed.
    pub fn push(&mut self, text: &Text, token: u32) -> Result<Option<Value>, Failure> {
        let Some(piece) = self.take(text, token)? else { return Ok(None) };
        if self.stream {
            return Ok(Some(self.chunk(&piece)));
        }
        self.thought.push_str(&piece.reasoning);
        self.out.push_str(&piece.content);
        self.calls.extend(piece.calls);
        Ok(None)
    }

    /// Whether the answer is over before the generation is: it wrote a stop string, it is held
    /// to a format that nothing can follow, or the caller ended it. The tokens after are not
    /// for it.
    pub fn done(&self) -> bool {
        self.ended || self.detok.stopped
    }

    /// The end of the answer. `finish` and `cached` are the generation's
    /// ([`Generation::finish`](mlx_rt::serve::Generation::finish),
    /// [`Generation::cached`](mlx_rt::serve::Generation::cached)). For a stream, the chunk with
    /// the text that was held back, the finish reason and the usage, or with
    /// [`Params::usage_chunk`](crate::Params::usage_chunk) two chunks, the second with the usage
    /// and no choices; `data: [DONE]` is the caller's to write. Otherwise the whole body.
    pub fn finish(&mut self, text: &Text, finish: Option<&Finish>, cached: usize) -> Vec<Value> {
        let Piece { reasoning, content: rest, calls, .. } = self.rest(text);
        let Closing { finish_reason: reason, usage } = self.close(finish, cached);
        if !self.stream {
            self.thought.push_str(&reasoning);
            self.out.push_str(&rest);
            self.calls.extend(calls);
            return vec![self.shaped((&self.thought, &self.out), &self.calls, Some(reason), Some(usage), false)];
        }
        let rest = (reasoning.as_str(), rest.as_str());
        if self.usage_chunk {
            // as the OpenAI interface has it with `include_usage`: the usage alone, with no choices
            let mut alone = self.shape(("", ""), &[], None, Some(usage), true);
            alone["choices"] = json!([]);
            // the policy sees the chunk as it is sent
            self.policy.extend(Shape::Chunk, &mut alone);
            vec![self.shaped(rest, &calls, Some(reason), None, true), alone]
        } else {
            vec![self.shaped(rest, &calls, Some(reason), Some(usage), true)]
        }
    }

    /// One piece of output in the shape of the endpoint, with the fields of the policy: a chunk
    /// when streaming, the whole answer otherwise.
    fn shaped(
        &self,
        said: (&str, &str),
        calls: &[(usize, ToolCall)],
        finish: Option<&str>,
        usage: Option<Value>,
        stream: bool,
    ) -> Value {
        let mut value = self.shape(said, calls, finish, usage, stream);
        self.policy.extend(if stream { Shape::Chunk } else { Shape::Answer }, &mut value);
        value
    }

    /// One piece of output in the shape of the endpoint, before the policy's fields.
    fn shape(
        &self,
        (reasoning, piece): (&str, &str),
        calls: &[(usize, ToolCall)],
        finish: Option<&str>,
        usage: Option<Value>,
        stream: bool,
    ) -> Value {
        let id = &self.id;
        let created = self.created;
        let mut said = json!({"role": "assistant", "content": piece});
        if !reasoning.is_empty() {
            said["reasoning_content"] = json!(reasoning);
        }
        if !calls.is_empty() {
            // as the OpenAI interface has them: whole in a message, and in a stream each call whole
            // in one delta, with its index among the answer's calls
            let calls: Vec<Value> = calls
                .iter()
                .map(|(index, call)| {
                    let mut value = json!({
                        "id": format!("call_{id}_{index}"),
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    });
                    if stream {
                        value["index"] = json!(index);
                    }
                    value
                })
                .collect();
            said["tool_calls"] = json!(calls);
            if !stream && piece.is_empty() {
                said["content"] = Value::Null;
            }
        }
        let chat = self.kind == Kind::Chat;
        let choice = match (chat, stream) {
            (true, true) => json!({"index": 0, "delta": said, "finish_reason": finish}),
            (true, false) => json!({"index": 0, "message": said, "finish_reason": finish}),
            (false, _) => json!({"index": 0, "text": piece, "finish_reason": finish, "logprobs": null}),
        };
        let object = match (chat, stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            (false, _) => "text_completion",
        };
        let mut value =
            json!({"id": id, "object": object, "created": created, "model": self.model, "choices": [choice]});
        if let Some(usage) = usage {
            value["usage"] = usage;
        }
        value
    }
}
