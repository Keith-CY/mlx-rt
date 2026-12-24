//! A request on its way in: what it sets ([`Params`]), its prompt ([`Prompt`]), and the two
//! together, checked and ready for the batcher ([`Prepared`]).
use mlx_rt::lora::AdapterRef;
use mlx_rt::serve::{Media, Request, Sampling};
use mlx_rt::Priority;
use mlx_rt_chat::held::Format;
use mlx_rt_chat::{Failure, Json, Text};
use mlx_rt_models::{ImageTokens, PreparedImage};
use serde_json::{Map, Value};

use crate::now;

/// Which of the two generation endpoints a request is for: it decides how the prompt is made and
/// the shape of the answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `/v1/chat/completions`: `messages` through the chat template; `chat.completion` objects
    Chat,
    /// `/v1/completions`: a `prompt`; `text_completion` objects
    Completion,
}

impl Kind {
    /// The path of the endpoint in the OpenAI interface.
    pub fn endpoint(self) -> &'static str {
        match self {
            Kind::Chat => "/v1/chat/completions",
            Kind::Completion => "/v1/completions",
        }
    }
}

/// What a server allows. Made with [`Limits::new`] and its fields set after, or with the
/// methods: fields may be added.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Limits {
    /// The most bytes of a request's body the HTTP layer reads: a longer one is answered 413.
    /// `None` (the default) for no limit
    pub max_body_bytes: Option<usize>,
    /// The most tokens of a prompt: a longer one is refused. `None` (the default) for no limit
    pub max_prompt_tokens: Option<usize>,
    /// The most a request may ask for as `max_tokens`; 1000000 by default
    pub max_tokens: u32,
    /// `max_tokens` of a request that names none; 256 by default
    pub default_max_tokens: u32,
    /// A request that asks for more than `max_tokens` is given `max_tokens`; refused by default
    pub clamp_max_tokens: bool,
    /// `n` is not looked at; by default a request with an `n` other than 1 is refused
    pub ignore_n: bool,
    /// What a request sets is checked: a value of the wrong type or out of its range is refused
    /// ([`Invalid::Field`]). By default (`false`) such a value is read as if the request did not
    /// have it. Checked are `max_tokens`, `max_completion_tokens` (numbers of at least 1),
    /// `temperature` (at least 0), `top_p`, `min_p` (0 to 1), `top_k` (an integer of at least
    /// -1; -1 and 0 for no limit), `repetition_penalty` (at least 0), `presence_penalty`,
    /// `frequency_penalty` (finite numbers) and `stop` (strings); `null` is no value
    pub strict: bool,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_body_bytes: None,
            max_prompt_tokens: None,
            max_tokens: 1_000_000,
            default_max_tokens: 256,
            clamp_max_tokens: false,
            ignore_n: false,
            strict: false,
        }
    }
}

impl Limits {
    pub fn new() -> Limits {
        Limits::default()
    }

    pub fn max_body_bytes(mut self, bytes: Option<usize>) -> Limits {
        self.max_body_bytes = bytes;
        self
    }

    pub fn max_prompt_tokens(mut self, tokens: Option<usize>) -> Limits {
        self.max_prompt_tokens = tokens;
        self
    }

    pub fn max_tokens(mut self, tokens: u32) -> Limits {
        self.max_tokens = tokens;
        self
    }

    pub fn default_max_tokens(mut self, tokens: u32) -> Limits {
        self.default_max_tokens = tokens;
        self
    }

    pub fn clamp_max_tokens(mut self, clamp: bool) -> Limits {
        self.clamp_max_tokens = clamp;
        self
    }

    pub fn ignore_n(mut self, ignore: bool) -> Limits {
        self.ignore_n = ignore;
        self
    }

    pub fn strict(mut self, strict: bool) -> Limits {
        self.strict = strict;
        self
    }
}

/// Why a request is refused as it is read, where a caller may want to tell: the error of
/// [`Params::parse`], [`Engine::prompt_within`](crate::Engine::prompt_within) and
/// [`place_images`] is one of these inside the [`Failure`] ([`Invalid::of`]), and an engine with
/// error codes of its own maps it to them. Written out, it is the message for the client.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Invalid {
    /// A field of the body has a value of the wrong type or out of its range
    Field { name: &'static str, message: String },
    /// The prompt has more tokens than the limit, and nothing was to be left out of it or
    /// nothing that may be left out is enough
    TooLong { tokens: usize, limit: usize },
    /// The images given and the places the prompt has for them do not match
    Images { message: String },
}

impl Invalid {
    /// The refusal inside `failure`, if it is one of these.
    pub fn of(failure: &Failure) -> Option<&Invalid> {
        failure.downcast_ref()
    }

    fn field(name: &'static str, message: String) -> Failure {
        Invalid::Field { name, message }.into()
    }
}

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Invalid::Field { message, .. } | Invalid::Images { message } => f.write_str(message),
            Invalid::TooLong { tokens, limit } => {
                write!(f, "the prompt has {tokens} tokens, and at most {limit} are served")
            }
        }
    }
}

impl std::error::Error for Invalid {}

/// A request's `response_format`, where it holds the answer to something.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ResponseFormat {
    /// `{"type": "json_object"}`: any JSON object
    JsonObject,
    /// `{"type": "json_schema", "json_schema": {"schema": ...}}`: what the schema accepts
    JsonSchema(Value),
}

/// What a request sets beside its prompt. Read from a body in the OpenAI interface's shape with
/// [`Params::parse`], or made with [`Params::new`] and its fields set after by an engine whose
/// requests have another shape: fields may be added.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Params {
    /// The answer as server-sent events
    pub stream: bool,
    /// `stream_options.include_usage`: the usage on a chunk of its own, after the one with the
    /// finish reason
    pub usage_chunk: bool,
    pub max_tokens: u32,
    /// Strings that end the answer, left out of it
    pub stops: Vec<String>,
    /// Its seed is the request's `seed`, or the time in seconds for a request that names none
    pub sampling: Sampling,
    /// `frequency_penalty`: what a token's score loses each time the token stands among the
    /// last tokens of its sequence. It is applied by an engine that has the hook for it
    /// ([`Engine::with_frequency_penalty`](crate::Engine::with_frequency_penalty)) and by no
    /// other
    pub frequency_penalty: Option<f32>,
    /// The answer does not end at the model's end-of-sequence tokens
    pub ignore_eos: bool,
    /// The most tokens proposed for the request at a step, where the request says: never more
    /// than the server's ([`Engine::num_draft_tokens`](crate::Engine::num_draft_tokens))
    pub num_draft_tokens: Option<u32>,
    pub response_format: Option<ResponseFormat>,
}

impl Default for Params {
    fn default() -> Params {
        Params::new()
    }
}

impl Params {
    /// Of a request that sets nothing: not streamed, 256 tokens, temperature 1, no stop strings.
    pub fn new() -> Params {
        Params {
            stream: false,
            usage_chunk: false,
            max_tokens: Limits::default().default_max_tokens,
            stops: Vec::new(),
            sampling: Sampling {
                temperature: 1.0,
                top_k: None,
                top_p: None,
                min_p: None,
                repetition_penalty: None,
                presence_penalty: None,
                seed: now(),
            },
            frequency_penalty: None,
            ignore_eos: false,
            num_draft_tokens: None,
            response_format: None,
        }
    }

    /// Of the body of a request to `/v1/completions` or `/v1/chat/completions`: `max_tokens` (or
    /// `max_completion_tokens`), `n` (1 only), `stop`, `temperature`, `top_p`, `top_k`, `min_p`,
    /// `seed`, `presence_penalty`, `repetition_penalty`, `frequency_penalty`, `ignore_eos`,
    /// `num_draft_tokens`,
    /// `response_format`, `stream` and `stream_options.include_usage`. The error says what the
    /// request has wrong, for its client; for a field's value it is an [`Invalid::Field`]. What
    /// is checked, and what is done with too many `max_tokens` and with `n`, is the limits'
    /// ([`Limits::strict`], [`Limits::clamp_max_tokens`], [`Limits::ignore_n`]).
    pub fn parse(body: &Value, limits: &Limits) -> Result<Params, Failure> {
        let strict = limits.strict;
        // a number of the body: with `strict`, one that is no number or not `within` is refused
        let number = |key: &'static str, within: &dyn Fn(f64) -> bool| -> Result<Option<f64>, Failure> {
            match body.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(value) => match value.as_f64() {
                    Some(n) if !strict || (n.is_finite() && within(n)) => Ok(Some(n)),
                    Some(_) => Err(Invalid::field(key, format!("`{key}` is out of range"))),
                    None if strict => Err(Invalid::field(key, format!("`{key}` is a number"))),
                    None => Ok(None),
                },
            }
        };
        let any = |_: f64| true;
        let unit = |p: f64| (0.0..=1.0).contains(&p);
        let (first, second) = (number("max_completion_tokens", &|n| n >= 1.0)?, number("max_tokens", &|n| n >= 1.0)?);
        let mut max_tokens = first.or(second).unwrap_or(limits.default_max_tokens as f64);
        if limits.clamp_max_tokens && max_tokens > limits.max_tokens as f64 {
            max_tokens = limits.max_tokens as f64;
        }
        if !(1.0..=limits.max_tokens as f64).contains(&max_tokens) {
            let message = format!("`max_tokens` is between 1 and {}", limits.max_tokens);
            return Err(Invalid::field("max_tokens", message));
        }
        if !limits.ignore_n && body.get("n").and_then(Value::as_u64).is_some_and(|n| n != 1) {
            return Err(Invalid::field("n", "only `n` = 1 is served".to_string()));
        }
        let stops = match body.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(list)) if !strict || list.iter().all(Value::is_string) => {
                list.iter().filter_map(Value::as_str).map(str::to_string).collect()
            }
            _ => return Err(Invalid::field("stop", "`stop` is a string or a list of strings".to_string())),
        };
        let top_k = match body.get("top_k") {
            Some(Value::Null) | None => None,
            Some(value) if strict && !value.as_i64().is_some_and(|k| k >= -1) => {
                return Err(Invalid::field("top_k", "`top_k` is an integer of at least -1".to_string()));
            }
            Some(value) => value.as_u64().filter(|&k| k > 0).map(|k| k as u32),
        };
        let temperature = number("temperature", &|t| t >= 0.0)?.unwrap_or(1.0) as f32;
        let sampling = Sampling {
            temperature,
            top_k,
            top_p: number("top_p", &unit)?.filter(|&p| p < 1.0).map(|p| p as f32),
            min_p: number("min_p", &unit)?.filter(|&p| p > 0.0).map(|p| p as f32),
            repetition_penalty: number("repetition_penalty", &|p| p >= 0.0)?.filter(|&p| p != 1.0).map(|p| p as f32),
            presence_penalty: number("presence_penalty", &any)?.filter(|&p| p != 0.0).map(|p| p as f32),
            seed: body.get("seed").and_then(Value::as_u64).unwrap_or_else(now),
        };
        let frequency_penalty = number("frequency_penalty", &any)?.filter(|&p| p != 0.0).map(|p| p as f32);
        let response_format = match body.get("response_format") {
            None | Some(Value::Null) => None,
            Some(format) => match format.get("type").and_then(Value::as_str) {
                Some("text") => None,
                Some("json_object") => Some(ResponseFormat::JsonObject),
                Some("json_schema") => {
                    let schema = format
                        .pointer("/json_schema/schema")
                        .ok_or("`response_format.json_schema.schema` is missing")?;
                    Some(ResponseFormat::JsonSchema(schema.clone()))
                }
                _ => return Err("`response_format.type` is `text`, `json_object` or `json_schema`".into()),
            },
        };
        Ok(Params {
            stream: body.get("stream").and_then(Value::as_bool).unwrap_or(false),
            usage_chunk: body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false),
            max_tokens: max_tokens as u32,
            stops,
            sampling,
            frequency_penalty,
            ignore_eos: body.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false),
            num_draft_tokens: body.get("num_draft_tokens").and_then(Value::as_u64).map(|n| n as u32),
            response_format,
        })
    }
}

/// Where a request's prompt comes from.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Source<'a> {
    /// A chat request, read with the keys of its objects in their order
    /// ([`Json::parse`]): its `messages`, `tools` and `chat_template_kwargs` go to the chat
    /// template ([`mlx_rt_chat::Text::request_prompt`])
    Chat(&'a Json),
    /// Text, encoded as the tokenizer encodes it
    Text(&'a str),
    /// Token ids as they are
    Tokens(Vec<u32>),
}

impl<'a> Source<'a> {
    /// The `prompt` of a request to `/v1/completions`: a string, a list of token ids, or a list
    /// of one string.
    pub fn completion(body: &'a Value) -> Result<Source<'a>, Failure> {
        match body.get("prompt") {
            Some(Value::String(prompt)) => Ok(Source::Text(prompt)),
            Some(Value::Array(ids)) if ids.iter().all(Value::is_u64) => {
                Ok(Source::Tokens(ids.iter().map(|v| v.as_u64().unwrap() as u32).collect()))
            }
            Some(Value::Array(list)) if list.len() == 1 && list[0].is_string() => {
                Ok(Source::Text(list[0].as_str().unwrap()))
            }
            _ => Err("`prompt` is a string or a list of token ids".into()),
        }
    }
}

/// Images, each with the index in the prompt of its first soft token.
pub type Placed = Vec<(usize, PreparedImage)>;

/// A request's prompt ([`Engine::prompt`](crate::Engine::prompt)).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Prompt {
    pub kind: Kind,
    pub tokens: Vec<u32>,
    /// Positions of the prompt at which the batcher keeps a snapshot
    /// ([`Policy::snapshot_points`](crate::Policy::snapshot_points))
    pub points: Vec<u32>,
    /// The prompt's images, each where its soft tokens start
    pub images: Placed,
    /// For a chat request whose answer starts with the model's reasoning or may: whether it
    /// does; the answer's reasoning then goes in `reasoning_content`, apart from its content
    pub reasoning: Option<bool>,
    /// For a chat request of a model whose calls of tools are read out of its answer: the
    /// request's `tools`
    pub tools: Option<Option<Json>>,
}

impl Prompt {
    /// A prompt of tokens alone, for a completion: no points, no images, an answer that is text.
    pub fn new(tokens: Vec<u32>) -> Prompt {
        Prompt { kind: Kind::Completion, tokens, points: Vec::new(), images: Vec::new(), reasoning: None, tools: None }
    }
}

/// A request read and checked, ready to be submitted
/// ([`Engine::prepare`](crate::Engine::prepare), [`Engine::submit`](crate::Engine::submit)).
/// Its fields may be changed before it is submitted
/// ([`Policy::review`](crate::Policy::review)); fields may be added.
#[non_exhaustive]
pub struct Prepared {
    pub kind: Kind,
    /// For a chat request whose answer starts with the model's reasoning or may: whether it does
    pub reasoning: Option<bool>,
    /// For a chat request of a model whose calls of tools are read out of its answer: the
    /// request's `tools`
    pub tools: Option<Option<Json>>,
    pub stream: bool,
    /// The usage on a chunk of its own, after the one with the finish reason
    pub usage_chunk: bool,
    pub prompt: Vec<u32>,
    /// Positions of the prompt at which the batcher keeps a snapshot
    pub points: Vec<u32>,
    pub max_tokens: u32,
    pub stops: Vec<String>,
    pub sampling: Sampling,
    /// What a token's score loses each time the token stands among the last tokens of its
    /// sequence ([`Engine::with_frequency_penalty`](crate::Engine::with_frequency_penalty))
    pub frequency_penalty: Option<f32>,
    /// The tokens that end the answer: the model's end-of-sequence tokens, or none
    pub stop_ids: Vec<u32>,
    pub images: Placed,
    /// Embeddings the caller made itself for placeholder tokens of the prompt (with an image
    /// pipeline or a cache of its own): given to the batcher as they are, beside those of
    /// `images`
    pub media: Vec<Media>,
    /// Tokens proposed for it at a step
    pub num_draft_tokens: u32,
    /// The name the request chose its model by, and the adapter if it is one's
    pub model: String,
    pub adapter: Option<AdapterRef>,
    /// What the answer is held to: the request's `response_format`
    pub format: Option<Format>,
    pub priority: Priority,
    /// Hashed into the names of the request's blocks ([`Request::cache_salt`])
    pub cache_salt: Option<[u8; 16]>,
    /// More fields of the answer's `usage`, beside the counts of tokens: what a product reports
    /// of this request (set where the request is read, or in
    /// [`Policy::review`](crate::Policy::review))
    pub usage: Map<String, Value>,
}

impl Prepared {
    /// A request for `prompt` that sets nothing: greedy, not streamed, no stop strings, the
    /// model named `model` without adapters, an answer that is text. What
    /// [`Engine::prepare`](crate::Engine::prepare) makes of a body in the OpenAI interface's
    /// shape, an engine whose requests have another shape makes with this and the fields.
    pub fn new(kind: Kind, model: impl Into<String>, prompt: Vec<u32>, max_tokens: u32) -> Prepared {
        Prepared {
            kind,
            reasoning: None,
            tools: None,
            stream: false,
            usage_chunk: false,
            prompt,
            points: Vec::new(),
            max_tokens,
            stops: Vec::new(),
            sampling: Sampling::greedy(),
            frequency_penalty: None,
            stop_ids: Vec::new(),
            images: Vec::new(),
            media: Vec::new(),
            num_draft_tokens: 0,
            model: model.into(),
            adapter: None,
            format: None,
            priority: Priority::Normal,
            cache_salt: None,
            usage: Map::new(),
        }
    }

    /// What the batcher takes for it, without its images and its media: the embeddings of the
    /// images are made when it is submitted ([`Engine::submit`](crate::Engine::submit)).
    pub fn request(&self) -> Request {
        let mut submit = Request::new(self.prompt.clone(), self.max_tokens);
        submit.sampling = self.sampling.clone();
        submit.stop = self.stop_ids.iter().map(|&id| vec![id]).collect();
        submit.priority = self.priority;
        submit.cache_salt = self.cache_salt;
        submit.speculate = self.num_draft_tokens;
        submit.adapter = self.adapter.clone();
        submit.snapshots = self.points.clone();
        submit
    }
}

/// The prompt with each image's placeholder replaced by its soft tokens between the begin and end
/// tokens, and each image with the index of its first soft token.
pub fn expand_images(
    prompt: Vec<u32>,
    images: Vec<PreparedImage>,
    tokens: ImageTokens,
) -> Result<(Vec<u32>, Placed), Failure> {
    let counts: Vec<usize> = images.iter().map(|image| image.soft_tokens).collect();
    let (expanded, starts) = place_images(prompt, &counts, tokens)?;
    Ok((expanded, starts.into_iter().zip(images).collect()))
}

/// [`expand_images`] from the tokens each image takes alone, for images that are not read again
/// (their embeddings are kept): the prompt with each placeholder replaced by so many soft tokens
/// between the begin and end tokens, and the index of each image's first soft token. An
/// [`Invalid::Images`] when the placeholders and `counts` are not as many.
pub fn place_images(
    prompt: Vec<u32>,
    counts: &[usize],
    tokens: ImageTokens,
) -> Result<(Vec<u32>, Vec<usize>), Failure> {
    let placeholders = prompt.iter().filter(|&&id| id == tokens.image).count();
    if placeholders != counts.len() {
        let message = format!("{} images and {placeholders} places for them in the prompt", counts.len());
        return Err(Invalid::Images { message }.into());
    }
    let mut counts = counts.iter();
    let mut expanded = Vec::with_capacity(prompt.len());
    let mut starts = Vec::new();
    let mut rest = prompt.into_iter().peekable();
    while let Some(id) = rest.next() {
        if id != tokens.image {
            expanded.push(id);
            continue;
        }
        let soft_tokens = *counts.next().ok_or("more places than images")?;
        // a template may have written the begin and end tokens itself
        if expanded.last() != Some(&tokens.begin) {
            expanded.push(tokens.begin);
        }
        starts.push(expanded.len());
        expanded.extend(std::iter::repeat_n(tokens.image, soft_tokens));
        if rest.peek() != Some(&tokens.end) {
            expanded.push(tokens.end);
        }
    }
    Ok((expanded, starts))
}

/// What [`Engine::prompt_within`](crate::Engine::prompt_within) holds a chat request's prompt
/// to. Made with [`Within::new`] and the methods: fields may be added.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct Within<'a> {
    /// The most tokens of the prompt; 0 for no limit
    pub limit: usize,
    /// Whether a conversation over the limit loses its oldest turns
    /// ([`mlx_rt_chat::trim`]); `false` for a refusal
    pub trim: bool,
    /// The images of a caller that reads them itself: the tokens that stand for an image, and
    /// for each message of the request the tokens each of its images takes. `None` for the
    /// engine's own ([`Engine::with_images`](crate::Engine::with_images))
    pub images: Option<(ImageTokens, &'a [Vec<usize>])>,
}

impl<'a> Within<'a> {
    /// At most `limit` tokens (0 for no limit), nothing left out, the engine's own images.
    pub fn new(limit: usize) -> Within<'a> {
        Within { limit, trim: false, images: None }
    }

    pub fn trim(mut self, trim: bool) -> Within<'a> {
        self.trim = trim;
        self
    }

    pub fn images(mut self, tokens: ImageTokens, counts: &'a [Vec<usize>]) -> Within<'a> {
        self.images = Some((tokens, counts));
        self
    }
}

/// A chat request's prompt held to a limit ([`Engine::prompt_within`](crate::Engine::prompt_within)).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Fitted {
    pub prompt: Prompt,
    /// Where the soft tokens of each image start in the prompt, for the images of the messages
    /// kept, in order
    pub starts: Vec<usize>,
    /// The messages kept, by their places in the request, when some were left out
    pub kept: Option<Vec<usize>>,
    /// How many messages were left out
    pub dropped: usize,
}

/// A chat request's prompt held to a limit, before its points are found.
pub(crate) struct Cut {
    pub tokens: Vec<u32>,
    pub starts: Vec<usize>,
    pub kept: Option<Vec<usize>>,
    pub dropped: usize,
}

/// `request` with the messages `kept` alone, named by their places.
pub(crate) fn only(request: &Json, kept: &[usize]) -> Json {
    let mut cut = request.clone();
    if let Some(Json::Array(list)) = cut.get_mut("messages") {
        *list = kept.iter().filter_map(|&i| list.get(i).cloned()).collect();
    }
    cut
}

/// `tokens`, the prompt of `request` as the template wrote it, with its images placed (`image`
/// stands for one; `counts` has the tokens each image of each message takes) and held to
/// `within`: refused when it is over the limit, or with its oldest turns left out.
pub(crate) fn cut(
    text: &Text,
    request: &Json,
    tokens: Vec<u32>,
    within: &Within<'_>,
    image: Option<ImageTokens>,
    counts: &[Vec<usize>],
) -> Result<Cut, Failure> {
    let Some(Json::Array(messages)) = request.get("messages") else { return Err("`messages` is a list".into()) };
    let flat = |kept: &[usize]| -> Vec<usize> {
        kept.iter().flat_map(|&i| counts.get(i).into_iter().flatten().copied()).collect()
    };
    let place = |tokens: Vec<u32>, counts: &[usize]| -> Result<(Vec<u32>, Vec<usize>), Failure> {
        match image {
            Some(image) => place_images(tokens, counts, image),
            None => Ok((tokens, Vec::new())),
        }
    };
    let all: Vec<usize> = (0..messages.len()).collect();
    let (tokens, starts) = place(tokens, &flat(&all))?;
    let limit = within.limit;
    if limit == 0 || tokens.len() <= limit {
        return Ok(Cut { tokens, starts, kept: None, dropped: 0 });
    }
    if !within.trim {
        return Err(Invalid::TooLong { tokens: tokens.len(), limit }.into());
    }
    let roles: Vec<&str> =
        messages.iter().map(|message| message.get("role").and_then(Json::as_str).unwrap_or("")).collect();
    let fit = mlx_rt_chat::trim::fit(&roles, tokens.len(), limit, |kept| {
        let (tokens, _) = text.request_prompt(&only(request, kept)).map_err(|e| e.to_string())?;
        place(tokens, &flat(kept)).map(|placed| placed.0).map_err(|e| e.to_string())
    });
    match fit {
        Ok(Some(fit)) => {
            // once more, for where the images of the messages kept start
            let (rendered, _) = text.request_prompt(&only(request, &fit.kept))?;
            let (tokens, starts) = place(rendered, &flat(&fit.kept))?;
            Ok(Cut { tokens, starts, kept: Some(fit.kept), dropped: fit.dropped })
        }
        Ok(None) => Ok(Cut { tokens, starts, kept: None, dropped: 0 }),
        Err(mlx_rt_chat::trim::Unfit::TooLong(tokens)) => Err(Invalid::TooLong { tokens, limit }.into()),
        Err(mlx_rt_chat::trim::Unfit::Render(message)) => Err(message.into()),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    const TOOLS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../mlx-rt-chat/tests/tiny-tools");

    /// A system message, then `turns` turns of a user message and an answer, then a question:
    /// the request, and its prompt on a tokenizer of one token per byte.
    fn conversation(text: &Text, turns: usize) -> (Json, Vec<u32>) {
        let mut messages = vec![r#"{"role": "system", "content": "Be brief."}"#.to_string()];
        for turn in 0..turns {
            messages.push(format!(r#"{{"role": "user", "content": "question {turn} of the conversation"}}"#));
            messages.push(format!(r#"{{"role": "assistant", "content": "answer {turn} of the conversation"}}"#));
        }
        messages.push(r#"{"role": "user", "content": "And now?"}"#.to_string());
        let request = Json::parse(&format!(r#"{{"messages": [{}]}}"#, messages.join(", "))).unwrap();
        let (tokens, _) = text.request_prompt(&request).unwrap();
        (request, tokens)
    }

    #[test]
    fn a_prompt_within_its_limit_is_as_it_was() {
        let text = Text::from_dir(Path::new(TOOLS)).unwrap();
        let (request, tokens) = conversation(&text, 4);
        for within in [Within::new(0), Within::new(tokens.len()), Within::new(tokens.len()).trim(true)] {
            let cut = cut(&text, &request, tokens.clone(), &within, None, &[]).unwrap();
            assert_eq!((cut.tokens, cut.kept, cut.dropped), (tokens.clone(), None, 0));
        }
    }

    #[test]
    fn a_prompt_over_its_limit_is_refused_unless_turns_may_go() {
        let text = Text::from_dir(Path::new(TOOLS)).unwrap();
        let (request, tokens) = conversation(&text, 8);
        let limit = tokens.len() / 2;
        let error = cut(&text, &request, tokens.clone(), &Within::new(limit), None, &[]).err().unwrap();
        assert_eq!(Invalid::of(&error), Some(&Invalid::TooLong { tokens: tokens.len(), limit }));
        assert_eq!(
            error.to_string(),
            format!("the prompt has {} tokens, and at most {limit} are served", tokens.len())
        );

        let cut_ = cut(&text, &request, tokens.clone(), &Within::new(limit).trim(true), None, &[]).unwrap();
        let kept = cut_.kept.expect("messages were left out");
        assert!(cut_.tokens.len() <= limit, "{} of {limit}", cut_.tokens.len());
        // whole turns from the oldest on: the system message and the last message stay
        assert_eq!(cut_.dropped, 18 - kept.len());
        assert!(cut_.dropped >= 2 && cut_.dropped % 2 == 0);
        assert_eq!(kept[0], 0);
        assert_eq!(kept[1..], (1 + cut_.dropped..18).collect::<Vec<_>>()[..]);
        // the prompt is the prompt of the messages kept
        assert_eq!(cut_.tokens, text.request_prompt(&only(&request, &kept)).unwrap().0);

        // nothing that may go is enough: the system message and the last turn alone
        let error = cut(&text, &request, tokens, &Within::new(8).trim(true), None, &[]).err().unwrap();
        assert!(matches!(Invalid::of(&error), Some(Invalid::TooLong { limit: 8, .. })), "{error}");
    }

    #[test]
    fn the_images_of_messages_left_out_go_with_them() {
        let text = Text::from_dir(Path::new(TOOLS)).unwrap();
        let (request, tokens) = conversation(&text, 8);
        // `q` stands for an image: the first user message has one of 40 tokens, the last of 3
        let image = ImageTokens { image: u32::from(b'q'), begin: 1, end: 2 };
        let places = tokens.iter().filter(|&&id| id == image.image).count();
        assert_eq!(places, 8, "a `q` in each question but the last");
        let mut counts = vec![Vec::new(); 18];
        for turn in 0..8 {
            counts[1 + 2 * turn] = vec![if turn == 0 { 40 } else { 3 }];
        }
        let whole = cut(&text, &request, tokens.clone(), &Within::new(0), Some(image), &counts).unwrap();
        assert_eq!(whole.tokens.len(), tokens.len() + 8 * 2 + 39 + 7 * 2);
        assert_eq!(whole.starts.len(), 8);
        assert!(whole.starts.iter().all(|&start| whole.tokens[start] == image.image && whole.tokens[start - 1] == 1));
        let within = Within::new(whole.tokens.len() - 10).trim(true);
        let cut = cut(&text, &request, tokens, &within, Some(image), &counts).unwrap();
        let kept = cut.kept.unwrap();
        assert!(!kept.contains(&1) && cut.tokens.len() <= within.limit);
        // an image for each question kept, and the long one is gone
        assert_eq!(cut.starts.len(), kept.iter().filter(|&&i| i % 2 == 1 && i < 17).count());
        let run = |start: usize| cut.tokens[start..].iter().take_while(|&&id| id == image.image).count();
        assert!(cut.starts.iter().all(|&start| run(start) == 3));
    }
}
