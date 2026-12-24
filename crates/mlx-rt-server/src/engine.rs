//! The model behind the endpoints: its batcher, its text files, its name and what a product
//! changes about how requests are served ([`Policy`]).
use std::fmt;
use std::sync::Arc;

use mlx_rt::lora::AdapterRef;
use mlx_rt::serve::{BatchHandle, FrequencyPenalty, Generation};
use mlx_rt::Priority;
use mlx_rt_chat::held::{Constraints, Format};
use mlx_rt_chat::json::Grammar;
use mlx_rt_chat::{Failure, Json, Text, TurnImages, TurnMemo};
use mlx_rt_models::NamedAdapter;
use serde_json::{json, Value};

use crate::answer::Answer;
use crate::images::Images;
use crate::now;
use crate::request::{
    cut, only, place_images, Cut, Fitted, Invalid, Kind, Limits, Params, Prepared, Prompt, ResponseFormat, Source,
    Within,
};

/// The body of an answer that is an error, as the OpenAI interface has it.
pub fn error_body(message: &str, kind: &str) -> Value {
    json!({"error": {"message": message, "type": kind}})
}

/// An answer that is an error: its status and its body.
#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub status: u16,
    pub body: Value,
}

impl Refusal {
    /// `kind` is the error's `type`: `invalid_request_error`, `server_error`, ...
    pub fn new(status: u16, message: &str, kind: &str) -> Refusal {
        Refusal { status, body: error_body(message, kind) }
    }

    /// 400: the request is refused for what it asks.
    pub fn invalid(message: &str) -> Refusal {
        Refusal::new(400, message, "invalid_request_error")
    }

    /// A 5xx: the server failed.
    pub fn server(status: u16, message: &str) -> Refusal {
        Refusal::new(status, message, "server_error")
    }

    /// The body's `error.message`.
    pub fn message(&self) -> &str {
        self.body.pointer("/error/message").and_then(Value::as_str).unwrap_or("")
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.status, self.message())
    }
}

impl std::error::Error for Refusal {}

/// What [`Policy::extend`] is given to add fields to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Shape {
    /// The body of `GET /health`
    Health,
    /// The body of `GET /v1/models`
    Models,
    /// A chunk of a streamed answer
    Chunk,
    /// The body of an answer that is not streamed
    Answer,
}

/// What a product changes about how requests are served, without changing the server. Every
/// method has a default: `()` is the policy that changes nothing.
pub trait Policy: Send + Sync {
    /// Whether a request to `path` may be served. `authorization` is the value of its
    /// `Authorization` header (the HTTP layer asks once per such header and serves the request
    /// if one is accepted; `None` for a request without). A request that may not is answered
    /// 401. [`bearer`] checks a key.
    fn authorized(&self, path: &str, authorization: Option<&str>) -> bool {
        let _ = (path, authorization);
        true
    }

    /// The positions of a chat request's prompt at which the batcher keeps a snapshot of the
    /// state ([`mlx_rt::serve::Request::snapshots`]). By default where the requests of its
    /// conversation part ([`Text::turn_points`]). Not asked for a request with images, nor by
    /// an engine that remembers the points ([`Engine::with_point_memo`]): those are found by
    /// [`Text::turn_points_with`].
    fn snapshot_points(&self, text: &Text, request: &Json, prompt: &[u32]) -> Vec<u32> {
        text.turn_points(request, prompt)
    }

    /// The request before it is submitted, with the body it was read from: changed here
    /// (its `max_tokens`, its priority, its `cache_salt`, ...) or refused, with the answer its
    /// client gets.
    fn review(&self, prepared: &mut Prepared, body: &Value) -> Result<(), Refusal> {
        let _ = (prepared, body);
        Ok(())
    }

    /// Fields of the product's own in what the server answers.
    fn extend(&self, shape: Shape, value: &mut Value) {
        let _ = (shape, value);
    }

    /// An answer the server failed with: a 5xx (`status` is its number), or `stream` for a
    /// stream that ended with an error after its status line. The endpoint, the model the
    /// request chose and the error as MLX or the batcher gave it; never the prompt, the messages
    /// or the output. By default nothing is done with it.
    fn failed(&self, endpoint: &str, status: &str, model: &str, message: &str) {
        let _ = (endpoint, status, model, message);
    }

    /// The answer for an error of MLX or of the batcher, where the product has one of its own
    /// for it: a status and a body for a request that does not fit in the memory it is allowed
    /// ([`mlx_rt::Error::is_no_room`]), say. `None` (the default) for the server's: 503 for a
    /// request the batcher did not take, 500 otherwise. In a stream that has started, the body
    /// is the event the stream ends with.
    fn error(&self, error: &mlx_rt::Error) -> Option<Refusal> {
        let _ = error;
        None
    }
}

impl Policy for () {}

/// Whether `authorization`, the value of an `Authorization` header, is `Bearer <key>`.
pub fn bearer(authorization: Option<&str>, key: &str) -> bool {
    authorization.and_then(|value| value.strip_prefix("Bearer ")).is_some_and(|given| given.trim() == key)
}

/// A model on a batcher with what it takes to answer requests in the OpenAI interface's shape.
/// Made with [`Engine::new`] and the methods that follow it.
pub struct Engine {
    batcher: BatchHandle,
    text: Text,
    name: String,
    owned_by: String,
    created: u64,
    images: Option<Images>,
    adapters: Vec<NamedAdapter>,
    constraints: Option<Constraints>,
    frequency: Option<FrequencyPenalty>,
    num_draft_tokens: u32,
    limits: Limits,
    memo: Option<TurnMemo>,
    policy: Arc<dyn Policy>,
}

impl Engine {
    /// `name` is the id `/v1/models` lists and responses carry. No images, no adapters, no
    /// `response_format`, nothing proposed, the default limits and the policy that changes
    /// nothing.
    pub fn new(batcher: BatchHandle, text: Text, name: impl Into<String>) -> Engine {
        Engine {
            batcher,
            text,
            name: name.into(),
            owned_by: "mlx-rt".into(),
            created: now(),
            images: None,
            adapters: Vec::new(),
            constraints: None,
            frequency: None,
            num_draft_tokens: 0,
            limits: Limits::default(),
            memo: None,
            policy: Arc::new(()),
        }
    }

    /// `owned_by` of the models `/v1/models` lists; `mlx-rt` by default.
    pub fn with_owner(mut self, owner: impl Into<String>) -> Engine {
        self.owned_by = owner.into();
        self
    }

    /// The model's vision tower: chat requests may have images.
    pub fn with_images(mut self, images: Option<Images>) -> Engine {
        self.images = images;
        self
    }

    /// Adapters loaded beside the model: each is a model of `/v1/models` with the base model as
    /// its `parent`, and a request chooses it by its name in `model`.
    pub fn with_adapters(mut self, adapters: Vec<NamedAdapter>) -> Engine {
        self.adapters = adapters;
        self
    }

    /// The hook that holds answers to a `response_format`: the one the batcher was started with
    /// ([`mlx_rt::serve::BatcherOptions::hook`]). Without it a request with a `response_format`
    /// other than `text` is refused.
    pub fn with_constraints(mut self, constraints: Constraints) -> Engine {
        self.constraints = Some(constraints);
        self
    }

    /// The hook that applies a request's `frequency_penalty`: the one the batcher was started
    /// with, or the one inside its hook ([`mlx_rt::serve::BatcherOptions::hook`]). Without it a
    /// request's `frequency_penalty` changes nothing.
    pub fn with_frequency_penalty(mut self, frequency: FrequencyPenalty) -> Engine {
        self.frequency = Some(frequency);
        self
    }

    /// Tokens proposed for a request at a step, unless it asks for fewer; 0 (the default) on a
    /// batcher without speculation.
    pub fn with_num_draft_tokens(mut self, tokens: u32) -> Engine {
        self.num_draft_tokens = tokens;
        self
    }

    pub fn with_limits(mut self, limits: Limits) -> Engine {
        self.limits = limits;
        self
    }

    /// The snapshot points of chat requests are remembered ([`TurnMemo`]): the next request of
    /// a conversation is rendered once more for each point its new messages add, and not for
    /// every assistant message it has. [`Policy::snapshot_points`] is then not asked.
    pub fn with_point_memo(mut self) -> Engine {
        self.memo = Some(TurnMemo::new());
        self
    }

    pub fn with_policy(mut self, policy: impl Policy + 'static) -> Engine {
        self.policy = Arc::new(policy);
        self
    }

    pub fn batcher(&self) -> &BatchHandle {
        &self.batcher
    }

    pub fn text(&self) -> &Text {
        &self.text
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn adapters(&self) -> &[NamedAdapter] {
        &self.adapters
    }

    pub fn constraints(&self) -> Option<&Constraints> {
        self.constraints.as_ref()
    }

    pub fn limits(&self) -> &Limits {
        &self.limits
    }

    pub fn policy(&self) -> &Arc<dyn Policy> {
        &self.policy
    }

    /// Tokens proposed for a request at a step, unless it asks for fewer.
    pub fn num_draft_tokens(&self) -> u32 {
        self.num_draft_tokens
    }

    /// The model a request names, and its adapter if it names one. With adapters loaded, a name
    /// that is neither the model's nor an adapter's is refused: 404. Without, `model` is not
    /// looked at, since one model is served.
    pub fn chosen(&self, body: &Value) -> Result<(String, Option<AdapterRef>), Refusal> {
        let asked = match body.get("model").and_then(Value::as_str) {
            Some(asked) if !self.adapters.is_empty() && asked != self.name => asked,
            _ => return Ok((self.name.clone(), None)),
        };
        match self.adapters.iter().find(|adapter| adapter.name == asked) {
            Some(adapter) => Ok((adapter.name.clone(), Some(adapter.adapter.clone()))),
            None => Err(Refusal {
                status: 404,
                body: json!({"error": {
                    "message": format!("The model `{asked}` does not exist."),
                    "type": "NotFoundError", "param": "model", "code": 404,
                }}),
            }),
        }
    }

    /// The body of `GET /v1/models`: the model, and every adapter as a model whose parent it is.
    pub fn models(&self) -> Value {
        let mut models =
            vec![json!({"id": self.name, "object": "model", "created": self.created, "owned_by": self.owned_by})];
        models.extend(self.adapters.iter().map(|adapter| {
            json!({
                "id": adapter.name, "object": "model", "created": self.created, "owned_by": self.owned_by,
                "root": adapter.dir.to_string_lossy(), "parent": self.name,
            })
        }));
        let mut body = json!({"object": "list", "data": models});
        self.policy.extend(Shape::Models, &mut body);
        body
    }

    /// The prompt of a request: of a chat request through the chat template, with its images
    /// read and placed and its snapshot points named; of text encoded; of token ids as they
    /// are. An empty prompt and one longer than [`Limits::max_prompt_tokens`] are refused.
    pub fn prompt(&self, source: Source<'_>) -> Result<Prompt, Failure> {
        let prompt = match source {
            Source::Chat(request) => {
                let tools = self.text.is_qwen4().then(|| request.get("tools").cloned());
                let (tokens, urls) = self.text.request_prompt(request)?;
                let mut prompt = if urls.is_empty() {
                    Prompt { points: self.points(request, &tokens), ..Prompt::new(tokens) }
                } else {
                    let images = self.images.as_ref().ok_or("the model reads no images")?;
                    let (tokens, placed) = images.place(tokens, &urls)?;
                    Prompt { images: placed, ..Prompt::new(tokens) }
                };
                prompt.kind = Kind::Chat;
                prompt.tools = tools;
                prompt
            }
            Source::Text(text) => Prompt::new(self.text.encode(text)?),
            Source::Tokens(tokens) => Prompt::new(tokens),
        };
        self.checked(prompt)
    }

    /// The positions at which the batcher keeps a snapshot for `prompt`, the prompt of the chat
    /// request `request` without images: the policy's, or the ones remembered
    /// ([`Engine::with_point_memo`]). For a caller that makes such a prompt itself.
    pub fn points(&self, request: &Json, prompt: &[u32]) -> Vec<u32> {
        match &self.memo {
            Some(memo) => self.text.turn_points_with(request, prompt, None, Some(memo)),
            None => self.policy.snapshot_points(&self.text, request, prompt),
        }
    }

    /// A prompt that is not empty and within [`Limits::max_prompt_tokens`], with whether its
    /// answer starts with the model's reasoning.
    fn checked(&self, mut prompt: Prompt) -> Result<Prompt, Failure> {
        if prompt.tokens.is_empty() {
            return Err("the prompt is empty".into());
        }
        if let Some(limit) = self.limits.max_prompt_tokens.filter(|&most| prompt.tokens.len() > most) {
            return Err(Invalid::TooLong { tokens: prompt.tokens.len(), limit }.into());
        }
        if prompt.kind == Kind::Chat && self.text.is_qwen4() {
            prompt.reasoning = Some(self.text.opens_reasoning(&prompt.tokens));
        }
        Ok(prompt)
    }

    /// The prompt of a chat request held to a number of tokens ([`Within`]): as
    /// [`Engine::prompt`] makes it when it is within the limit; refused when it is over
    /// ([`Invalid::TooLong`]), or, where the caller asks for it, with the oldest turns of the
    /// conversation left out ([`mlx_rt_chat::trim`]: the system messages and the last turn
    /// stay, and what goes is a whole number of quarters of the limit, so that the cut holds
    /// still from request to request). The answer says which messages were kept and how many
    /// were left out.
    ///
    /// The images are the engine's own, read here, or the caller's, given as the tokens each
    /// takes ([`Within::images`]): the request then has an `image` part where each goes, and
    /// the caller gives their embeddings as [`Prepared::media`], each from where
    /// [`Fitted::starts`] says. The images of messages left out go with them. Unlike
    /// [`Engine::prompt`], a request with images has its snapshot points.
    pub fn prompt_within(&self, request: &Json, within: Within<'_>) -> Result<Fitted, Failure> {
        let Some(Json::Array(messages)) = request.get("messages") else { return Err("`messages` is a list".into()) };
        let (tokens, urls) = self.text.request_prompt(request)?;
        // the tokens that stand for an image, the tokens each image of each message takes, and
        // the images read here
        let (image, counts, mut read) = match within.images {
            Some((image, counts)) => (Some(image), counts.to_vec(), Vec::new()),
            None if urls.is_empty() => (None, Vec::new(), Vec::new()),
            None => {
                let images = self.images.as_ref().ok_or("the model reads no images")?;
                let read = images.read(&urls)?;
                let mut left = read.iter().map(|image| image.soft_tokens);
                let parts = |message: &Json| match message.get("content") {
                    Some(Json::Array(parts)) => {
                        parts.iter().filter(|part| part.get("type").and_then(Json::as_str) == Some("image_url")).count()
                    }
                    _ => 0,
                };
                let counts = messages.iter().map(|message| left.by_ref().take(parts(message)).collect()).collect();
                (Some(images.reader().tokens()), counts, read)
            }
        };
        let Cut { tokens, starts, kept, dropped } = cut(&self.text, request, tokens, &within, image, &counts)?;
        let all: Vec<usize> = (0..messages.len()).collect();
        let of = kept.as_deref().unwrap_or(&all);
        let only = kept.as_deref().map(|kept| only(request, kept));
        let request = only.as_ref().unwrap_or(request);
        let points = match image {
            None => self.points(request, &tokens),
            Some(image) => {
                let counts: Vec<Vec<usize>> = of.iter().map(|&i| counts.get(i).cloned().unwrap_or_default()).collect();
                let place = |tokens: Vec<u32>, counts: &[usize]| {
                    place_images(tokens, counts, image).ok().map(|placed| placed.0)
                };
                let images = TurnImages { counts: &counts, place: &place };
                self.text.turn_points_with(request, &tokens, Some(&images), self.memo.as_ref())
            }
        };
        // the images read here, of the messages kept
        if !read.is_empty() && kept.is_some() {
            let keep: Vec<bool> = (counts.iter().enumerate())
                .flat_map(|(i, of_message)| std::iter::repeat_n(of.contains(&i), of_message.len()))
                .collect();
            let mut keep = keep.into_iter();
            read.retain(|_| keep.next().unwrap_or(false));
        }
        let mut prompt = Prompt { points, ..Prompt::new(tokens) };
        prompt.kind = Kind::Chat;
        prompt.tools = self.text.is_qwen4().then(|| request.get("tools").cloned());
        prompt.images = starts.iter().copied().zip(read).collect();
        Ok(Fitted { prompt: self.checked(prompt)?, starts, kept, dropped })
    }

    /// A prompt and what its request sets, as one request ready to be submitted, for the model
    /// without adapters. A `response_format` is built here, once for the requests that ask for
    /// the same.
    pub fn prepare(&self, prompt: Prompt, params: Params) -> Result<Prepared, Failure> {
        let stop_ids = if params.ignore_eos { Vec::new() } else { self.text.stop_ids.clone() };
        let reasoning = prompt.reasoning;
        let schema = match &params.response_format {
            None => None,
            Some(format) => {
                let constraints =
                    self.constraints.as_ref().ok_or("`response_format`: the server holds no answer to a format")?;
                match format {
                    ResponseFormat::JsonObject => {
                        let built = constraints.schema("object", || Ok::<_, String>(Grammar::object()))?;
                        Some((constraints, "object".to_string(), built))
                    }
                    ResponseFormat::JsonSchema(schema) => {
                        let build = || Grammar::from_schema(schema).map_err(|e| format!("`response_format`: {e}"));
                        let key = format!("schema {schema}");
                        let built = constraints.schema(&key, build)?;
                        Some((constraints, key, built))
                    }
                }
            }
        };
        let format = schema.map(|(constraints, key, schema)| Format {
            schema,
            after: self.text.closes_reasoning().filter(|_| reasoning == Some(true)),
            stops: stop_ids.clone(),
            compact: false,
            // the answers to one format tell the next what stands between its values
            task: constraints.task(&key),
        });
        Ok(Prepared {
            kind: prompt.kind,
            reasoning,
            tools: prompt.tools,
            stream: params.stream,
            usage_chunk: params.usage_chunk,
            prompt: prompt.tokens,
            points: prompt.points,
            max_tokens: params.max_tokens,
            stops: params.stops,
            sampling: params.sampling,
            frequency_penalty: params.frequency_penalty,
            stop_ids,
            images: prompt.images,
            media: Vec::new(),
            num_draft_tokens: params.num_draft_tokens.map_or(self.num_draft_tokens, |n| n.min(self.num_draft_tokens)),
            model: self.name.clone(),
            adapter: None,
            format,
            priority: Priority::Normal,
            cache_salt: None,
            usage: serde_json::Map::new(),
        })
    }

    /// A request's body to a request ready to be submitted: [`Engine::prompt`],
    /// [`Params::parse`] and [`Engine::prepare`]. `body` is the body read as JSON and `text` the
    /// body as it came: what goes to the chat template is read from it again with the keys of
    /// its objects in their order. The error says what the request has wrong, for its client
    /// (400).
    pub fn read(&self, body: &Value, text: &str, kind: Kind) -> Result<Prepared, Failure> {
        let prompt = match kind {
            Kind::Chat => self.prompt(Source::Chat(&Json::parse(text)?))?,
            Kind::Completion => self.prompt(Source::completion(body)?)?,
        };
        self.prepare(prompt, Params::parse(body, &self.limits)?)
    }

    /// Submits a request: the embeddings of its images are made, and its answer is held to its
    /// format if it has one. The generation gives the tokens; the [`Answer`] makes the response
    /// of them. A failure here is the server's: 500 for an image, 503 for the batcher, or what
    /// [`Policy::error`] answers for it.
    pub fn submit(&self, mut prepared: Prepared) -> Result<(Generation, Answer), Refusal> {
        let refused = |status: u16, error: mlx_rt::Error| {
            self.policy.error(&error).unwrap_or_else(|| Refusal::server(status, &error.to_string()))
        };
        let mut submit = prepared.request();
        submit.media = std::mem::take(&mut prepared.media);
        for (start, image) in std::mem::take(&mut prepared.images) {
            let images = self.images.as_ref().ok_or_else(|| Refusal::server(500, "the model reads no images"))?;
            submit.media.push(images.media(start, image).map_err(|e| refused(500, e))?);
        }
        submit.media.sort_by_key(|media| media.start);
        let format = prepared.format.take();
        let held = || match (format, &self.constraints) {
            (Some(format), Some(constraints)) => {
                constraints.submit(&self.batcher, submit, Some(format), || self.text.token_bytes())
            }
            _ => self.batcher.submit(submit).map(|generation| (generation, None)),
        };
        let submitted = match (&self.frequency, prepared.frequency_penalty) {
            (Some(frequency), Some(penalty)) => frequency.submit(Some(penalty), held),
            _ => held(),
        };
        let (generation, hold) = submitted.map_err(|e| refused(503, e))?;
        let answer = Answer::new(&mut prepared, generation.id(), hold, self.policy.clone());
        Ok((generation, answer))
    }
}
