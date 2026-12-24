//! Chat for an inference engine: what goes between a chat request and the model's token ids, both
//! ways. It knows nothing of the model or of MLX; [mlx-rt](https://docs.rs/mlx-rt)'s batcher takes
//! the ids it makes and gives back the ids it reads.
//!
//! - [`Text`]: a checkpoint's text files. `tokenizer.json`; the chat template, from
//!   `chat_template.jinja` or `tokenizer_config.json`, with the special tokens the template is
//!   given; the ids that end a generation, from `generation_config.json` and `config.json`.
//!   [`Text::chat_prompt`] renders the template as Hugging Face transformers renders it: blocks
//!   trimmed, `tojson` as Python's `json.dumps` writes it, values as Python's `str` writes them,
//!   the keys of the request's objects in their order ([`Json`]).
//! - A request's messages on their way to the template, as mlx-lm's server gives them to it
//!   ([`template_messages`]); images taken out of them ([`image_parts`], [`data_url`]); and all
//!   of it at once, request to token ids ([`Text::request_prompt`]).
//! - A checkpoint with a `tiktoken.model` and no `tokenizer.json` is read too: tiktoken's
//!   byte-pair encoding, with the special tokens `tokenizer_config.json` names. [`qwen4`] is the
//!   chat format of Qwen4, which such a checkpoint has in place of a template: the prompt in
//!   segments, so that no message can write a control token ([`Text::chat_tokens`]).
//! - A checkpoint with `vocab.json` and `merges.txt` and neither of those is read as well: the
//!   byte-level byte-pair tokenizer of the class `tokenizer_config.json` names (`Qwen2Tokenizer`,
//!   `GPT2Tokenizer`), with its added tokens, as transformers builds it.
//! - [`Detokenizer`]: generated ids to text as they come, holding back half a character and what
//!   could still be the start of a stop string.
//! - [`json`]: answers held to JSON, any object or what a JSON Schema accepts: which tokens may
//!   come next (a request's `response_format`). With the cargo feature `batcher`, which is the
//!   one thing here that depends on mlx-rt, `held` is the hook that holds the requests of
//!   mlx-rt's batcher to their formats. [`Squeeze`] takes the white space outside the strings out
//!   of an answer written on one line.
//! - [`trim`]: which of a conversation's oldest turns to leave out when it is longer than the
//!   context, with a cut that holds still from request to request.
//! - [`markers`]: a tokenizer's control markers, and text from outside made unable to write
//!   them; the text of each token of a sequence.
//! - [`qwen3_asr`]: Qwen3-ASR's prompt for a sound, with its context and language, and its
//!   answer split into the language it names and the text.
//! - [`qwen35`]: Qwen3.5's chat format written out by hand for one user message, for programs
//!   that measure the model without a template.
//!
//! ```no_run
//! use std::path::Path;
//!
//! use mlx_rt_chat::{Detokenizer, Json, Text};
//!
//! # fn main() -> Result<(), mlx_rt_chat::Failure> {
//! let text = Text::from_dir(Path::new("model-directory"))?;
//! let body = r#"{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}"#;
//! let (prompt, images) = text.request_prompt(&Json::parse(body)?)?;
//! assert!(images.is_empty());
//!
//! // the ids the model gives, one at a time, until one of `text.stop_ids`
//! # let generated: Vec<u32> = prompt;
//! let mut detokenizer = Detokenizer::new(vec!["\n\n".to_string()]);
//! let mut answer = String::new();
//! for id in generated {
//!     answer.push_str(&detokenizer.push(&text, id)?);
//!     if detokenizer.stopped {
//!         break;
//!     }
//! }
//! answer.push_str(&detokenizer.finish(&text)?);
//! # Ok(())
//! # }
//! ```
mod compact;
#[cfg(feature = "batcher")]
pub mod held;
pub mod json;
pub mod markers;
mod messages;
pub mod qwen35;
pub mod qwen3_asr;
pub mod qwen4;
mod text;
mod tiktoken;
pub mod trim;
mod vocab_merges;

pub use compact::{JsonText, Squeeze};
pub use messages::{data_url, image_parts, PlaceImages, TurnImages, TurnMemo};
pub use text::{template_messages, Detokenizer, Failure, Json, Text};
