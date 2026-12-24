//! A request on its way in: what it sets ([`Params`]), its prompt ([`Prompt`]), and the two
//! together, checked and ready for the batcher ([`Prepared`]).
use mlx_rt::lora::AdapterRef;
use mlx_rt::serve::{Media, Request, Sampling};
use mlx_rt::Priority;
use mlx_rt_chat::held::Format;
use mlx_rt_chat::{Failure, Json};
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
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { max_body_bytes: None, max_prompt_tokens: None, max_tokens: 1_000_000, default_max_tokens: 256 }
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
}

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
    /// request has wrong, for its client.
    pub fn parse(body: &Value, limits: &Limits) -> Result<Params, Failure> {
        let number = |key: &str| body.get(key).and_then(Value::as_f64);
        let max_tokens =
            number("max_completion_tokens").or(number("max_tokens")).unwrap_or(limits.default_max_tokens as f64);
        if !(1.0..=limits.max_tokens as f64).contains(&max_tokens) {
            return Err(format!("`max_tokens` is between 1 and {}", limits.max_tokens).into());
        }
        if body.get("n").and_then(Value::as_u64).is_some_and(|n| n != 1) {
            return Err("only `n` = 1 is served".into());
        }
        let stops = match body.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(list)) => list.iter().filter_map(Value::as_str).map(str::to_string).collect(),
            _ => return Err("`stop` is a string or a list of strings".into()),
        };
        let temperature = number("temperature").unwrap_or(1.0) as f32;
        let sampling = Sampling {
            temperature,
            top_k: body.get("top_k").and_then(Value::as_u64).filter(|&k| k > 0).map(|k| k as u32),
            top_p: number("top_p").filter(|&p| p < 1.0).map(|p| p as f32),
            min_p: number("min_p").filter(|&p| p > 0.0).map(|p| p as f32),
            repetition_penalty: number("repetition_penalty").filter(|&p| p != 1.0).map(|p| p as f32),
            presence_penalty: number("presence_penalty").filter(|&p| p != 0.0).map(|p| p as f32),
            seed: body.get("seed").and_then(Value::as_u64).unwrap_or_else(now),
        };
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
            frequency_penalty: number("frequency_penalty").filter(|&p| p != 0.0).map(|p| p as f32),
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
    let placeholders = prompt.iter().filter(|&&id| id == tokens.image).count();
    if placeholders != images.len() {
        return Err(format!("{} images and {placeholders} places for them in the prompt", images.len()).into());
    }
    let mut images = images.into_iter();
    let mut expanded = Vec::with_capacity(prompt.len());
    let mut placed = Vec::new();
    let mut rest = prompt.into_iter().peekable();
    while let Some(id) = rest.next() {
        if id != tokens.image {
            expanded.push(id);
            continue;
        }
        let image = images.next().ok_or("more places than images")?;
        // a template may have written the begin and end tokens itself
        if expanded.last() != Some(&tokens.begin) {
            expanded.push(tokens.begin);
        }
        let soft_tokens = image.soft_tokens;
        placed.push((expanded.len(), image));
        expanded.extend(std::iter::repeat_n(tokens.image, soft_tokens));
        if rest.peek() != Some(&tokens.end) {
            expanded.push(tokens.end);
        }
    }
    Ok((expanded, placed))
}
