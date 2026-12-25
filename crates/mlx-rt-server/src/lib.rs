//! An OpenAI-compatible server on [mlx-rt](https://docs.rs/mlx-rt)'s batcher, as a library: what
//! an engine built on mlx-rt needs between a request in the OpenAI interface's shape and the
//! batcher, in layers that are taken separately.
//!
//! 1. **Requests and answers, without I/O.** [`Params::parse`] reads what a request sets
//!    (`max_tokens`, the sampling, `stop`, `response_format`, `stream` ...); [`Engine::prompt`]
//!    makes its prompt, a chat request's through the checkpoint's chat template
//!    ([mlx-rt-chat](https://docs.rs/mlx-rt-chat)) with its images placed and the positions
//!    named where the batcher keeps snapshots; [`Engine::prepare`] makes of both a [`Prepared`]
//!    request, [`Engine::submit`] submits it, and the [`Answer`] turns the generation's tokens
//!    into the chunks of a stream or one body: content, `reasoning_content`, `tool_calls`, the
//!    finish reason, `usage`. [`Refusal`] and [`error_body`] are the answers that are errors.
//!    An engine with an HTTP stack of its own, or with requests of another shape, uses this
//!    layer alone: it fills a [`Params`] itself and writes the chunks where it wants them, or
//!    takes the answer in its parts ([`Answer::take`], [`Piece`], [`Answer::close`]) and shapes
//!    its own, with stop strings matched in what it sends ([`Stops`]). Images it reads itself
//!    are placed by the tokens they take ([`place_images`], [`Within::images`]) and given as
//!    [`Prepared::media`], named by [`content_hash`]. What a request has wrong is told apart
//!    by an [`Invalid`].
//! 2. **HTTP** (the cargo feature `http`, on by default): [`http::Server`] listens and answers
//!    every request on a thread of its own, [`http::Sse`] writes a streamed answer on the
//!    connection. It is [tiny_http](https://docs.rs/tiny_http); there is no async runtime.
//! 3. **What a product changes**: [`Limits`] (the body's bytes, the prompt's tokens,
//!    `max_tokens`, how strictly a body is read), [`Engine::prompt_within`] for a conversation
//!    held to a number of tokens, refused or with its oldest turns left out, and a [`Policy`]: who may ask, where snapshots are kept, a look at every
//!    request before it is submitted, to change it or to refuse it, fields of its own in the
//!    answers, what is done with a failure and what is answered for an error of the batcher.
//!    Routes of its own are an [`http::Routes`]. The model's name and its adapters' are the
//!    [`Engine`]'s.
//!
//! The model, its batcher and its options are the caller's: this crate loads nothing.
//!
//! ```no_run
//! use mlx_rt::serve::{BatchHandle, BatcherOptions};
//! use mlx_rt_chat::held::Constraints;
//! use mlx_rt_chat::Text;
//! use mlx_rt_server::{Engine, Kind, Limits};
//!
//! # fn batcher(options: BatcherOptions) -> BatchHandle { unimplemented!() }
//! # fn main() -> Result<(), mlx_rt_chat::Failure> {
//! let text = Text::from_dir(std::path::Path::new("model-directory"))?;
//! // the hook that holds answers to a `response_format` is the batcher's
//! let constraints = Constraints::new(true, usize::MAX);
//! let options = BatcherOptions { hook: Some(Box::new(constraints.clone())), ..Default::default() };
//! // `Batcher::spawn` with the model, loaded on a worker
//! let batcher = batcher(options);
//! let engine = Engine::new(batcher, text, "model")
//!     .with_constraints(constraints)
//!     .with_limits(Limits::new().max_prompt_tokens(Some(32768)));
//!
//! let body = r#"{"messages": [{"role": "user", "content": "Why is the sky blue?"}], "stream": true}"#;
//! let prepared = engine.read(&serde_json::from_str(body)?, body, Kind::Chat)?;
//! let (mut generation, mut answer) = engine.submit(prepared)?;
//! let mut chunks: Vec<serde_json::Value> = answer.opening().into_iter().collect();
//! for token in generation.by_ref() {
//!     chunks.extend(answer.push(engine.text(), token?)?);
//!     if answer.done() {
//!         break;
//!     }
//! }
//! chunks.extend(answer.finish(engine.text(), generation.finish(), generation.cached().unwrap_or(0)));
//! # Ok(())
//! # }
//! ```
//!
//! With the HTTP layer, `http::Server` does the same for every request it is sent.
mod answer;
mod engine;
#[cfg(feature = "http")]
pub mod http;
mod images;
mod request;

pub use answer::{usage, Answer, Closing, Piece, Stops};
pub use engine::{bearer, error_body, Engine, Policy, Refusal, Shape};
pub use images::{image_hash, Images};
pub use mlx_rt::serve::content_hash;
pub use request::{
    expand_images, place_images, Fitted, Invalid, Kind, Limits, Params, Placed, Prepared, Prompt, ResponseFormat,
    Source, Within,
};

/// The time in seconds since 1970: `created` of the answers, and the seed of a request that
/// names none.
pub(crate) fn now() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}
