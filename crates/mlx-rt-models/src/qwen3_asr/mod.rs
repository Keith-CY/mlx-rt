//! Qwen3-ASR on top of `mlx-rt` (`model_type` `qwen3_asr`): speech to text, an audio tower in
//! front of a Qwen3 text decoder. The `qwen3_asr` feature.
//!
//! - [`features`]: samples to Whisper's log-mel features, on the host and on any thread
//!   ([`Extractor`]); and where to cut a long sound ([`features::cut`]).
//! - [`audio`]: the audio tower, features to the rows that stand for the sound in the prompt
//!   ([`Encoder::encode`]), and how many of them a sound has ([`AudioConfig::placeholders`]).
//! - [`model`] and [`served`]: the text decoder as the batcher takes it, so that its cache, stop
//!   sequences and scheduling apply; the tower's rows are a request's
//!   [`Media`](mlx_rt::serve::Media).
//! - [`open`] and [`from_checkpoint`]: both halves of a checkpoint ([`Speech`]). [`load()`] is
//!   what the [`Registry`](crate::Registry) has for the `model_type`: the decoder alone.
//!
//! A request's prompt is `<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n
//! <|audio_start|>`, one `<|audio_pad|>` for each row of the tower, `<|audio_end|><|im_end|>\n
//! <|im_start|>assistant\n`, and after it `language {name}<asr_text>` when the language is given;
//! the model answers `language {name}<asr_text>{text}` when it is not. Writing the prompt and
//! reading the answer need the tokenizer: `mlx_rt_chat::qwen3_asr` has both.
//!
//! One request is one sound, and the tower reads it whole: a long recording is cut by the
//! caller ([`features::cut`]), each piece a request, and the texts joined. Reading files and
//! resampling to 16 kHz are the program's.
//!
//! ```no_run
//! use mlx_rt::serve::{Batcher, BatcherOptions, Media, Request};
//! use mlx_rt::{Priority, Step, Worker};
//! use mlx_rt_models::qwen3_asr;
//!
//! let worker = Worker::spawn("speech")?;
//! // both halves stay on the worker; what makes the features goes where the sound is
//! let (decoder, encoder, extractor, audio) = worker
//!     .spawn_task(Priority::Normal, |cx| {
//!         let speech = qwen3_asr::open("model-directory")?;
//!         let (extractor, audio) = (speech.extractor()?, speech.encoder.config.clone());
//!         Ok(Step::Done((cx.own(speech.decoder), cx.own(speech.encoder), extractor, audio)))
//!     })
//!     .wait()?;
//! let batcher = Batcher::spawn(&worker, decoder, BatcherOptions::default())?;
//!
//! // 16 kHz, one channel: the features on this thread, the tower on the worker
//! # let samples: Vec<i16> = Vec::new();
//! let features = extractor.log_mel_pcm16(&samples)?;
//! let placeholders = audio.placeholders(features.frames);
//! let embeddings = worker
//!     .spawn_task(Priority::Normal, move |cx| {
//!         let rows = cx.with(&encoder, |encoder| encoder.encode(&features))?;
//!         Ok(Step::Done(cx.own(rows)))
//!     })
//!     .wait()?;
//!
//! // the prompt's ids and where its placeholders start come from the tokenizer
//! // (mlx_rt_chat::qwen3_asr::prompt)
//! # let (prompt, start): (Vec<u32>, usize) = (Vec::new(), 0);
//! let mut request = Request::new(prompt, 512);
//! request.stop = vec![vec![151645], vec![151643]];
//! request.media = vec![Media {
//!     hash: [0; 16], // a hash of the samples
//!     start: start as u32,
//!     len: placeholders as u32,
//!     embeddings,
//!     bidirectional: false,
//!     places: None,
//! }];
//! let tokens: Vec<u32> = batcher.submit(request)?.collect::<mlx_rt::Result<_>>()?;
//! # let _ = tokens;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
pub mod audio;
pub mod features;
mod load;
pub mod model;
pub mod served;

pub use audio::{AudioConfig, Encoder};
pub use features::{Extractor, FeatureOptions, Features};
pub use load::{estimate, estimate_speech, from_checkpoint, load, open, Speech, MODEL_TYPES};
pub use model::{Config, Model};
pub use served::Served;
