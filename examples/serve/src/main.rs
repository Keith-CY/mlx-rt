//! An OpenAI-compatible local server on the library's batcher ([`mlx_rt::serve`]): what an engine
//! built on mlx-rt looks like, and the reference engine of the benchmarks (`tools/bench`).
//!
//! ```text
//! mlx-rt-serve --model <directory> [--host 127.0.0.1] [--port 8080] [--name <model id>]
//!              [--api-key <key>] [--max-sequences 16] [--block-size 32]
//!              [--memory-budget <GiB>] [--fit-weights off] [--prefix-cache <GiB>] [--mlx-cache steps]
//!              [--step-reserve off] [--exact-resume off] [--turn-points on|off]
//!              [--point-spacing 0] [--image-cache 0.125]
//!              [--snapshot-every 16] [--snapshot-cache <GiB>] [--step-ms 300]
//!              [--step-tokens <n>] [--alone-step-ms 1000] [--alone-step-tokens <n>]
//!              [--prompt-share even] [--together-ms 20] [--kv-bits 8|4]
//!              [--kv-group-size 64] [--key-bits 8|4] [--disk-cache <directory>]
//!              [--disk-cache-limit 16] [--lora-modules <name>=<directory> ...]
//!              [--prompt-lookup on] [--num-draft-tokens 10] [--prompt-lookup-max 3]
//!              [--prompt-lookup-min 3] [--draft-step-tokens 32]
//!              [--speculation adaptive|always] [--mtp on|off] [--mtp-floor 0]
//!              [--mtp-further-from 0.7] [--mtp-further-among 1]
//!              [--format-proposals on|off]
//!              [--draft-model <directory>] [--drafter mtp|dflash2|both] [--draft-floor 0.15]
//!              [--draft-rest 0.7] [--draft-bits 8|4|0]
//!              [--table-records <file>] [--table-cache-rows 2097152] [--table-file-cache off]
//! ```
//!
//! The model directory is a checkpoint in MLX's format: `config.json`, the `.safetensors` files,
//! `tokenizer.json` and `tokenizer_config.json`. Its `model_type` picks the model among the
//! architectures of `mlx-rt-models` ([`mlx_rt_models::Registry::builtin`]): Qwen3.5
//! (`mlx-community/Qwen3.5-9B-4bit` and its siblings), Gemma 4 (`gemma4`, such as
//! `mlx-community/gemma-4-26b-a4b-it-4bit`, with its vision tower; `processor_config.json` says
//! how images are prepared), or Qwen4 (`qwen4_moe`, the text model; its directory has a
//! `tiktoken.model` in place of `tokenizer.json`, and its chat format is built by
//! [`mlx_rt_chat::qwen4`]). `--model` may instead be one `.safetensors` file whose metadata has
//! the configuration (the small test models of `crates/mlx-rt-models/tests/qwen35/reference` and
//! `crates/mlx-rt-models/tests/gemma4/reference`), with `--tokenizer <directory>` for the text
//! files.
//!
//! Memory: the weights, the KV pools, the cached prefixes and the snapshots of state are counted
//! in a [`MemoryBudget`] of `--memory-budget` GiB, by default the working set the GPU recommends
//! (about two thirds to three quarters of the machine's memory), which follows the system's
//! memory pressure; `off` sets none. Of it, at most `--prefix-cache` GiB (by default a 32nd of
//! the budget) is kept for later requests: blocks of finished requests and snapshots of the
//! state, the least recently used given back first; `off` keeps them until the budget needs
//! them, and `0` keeps nothing: every request reads its prompt from its start.
//! `--snapshot-every` is the batcher's [`BatcherOptions::snapshot_every`]: the blocks
//! between two snapshots of the state inside a prompt, `off` for snapshots at prompt ends only.
//! `--snapshot-cache` bounds the snapshots alone, those of running requests' prompts included
//! ([`BatcherOptions::snapshot_limit`]; a snapshot of Qwen3.5-9B is 50 MiB, and under one, `0`
//! for instance, none are taken); `off`, the default, leaves them to `--prefix-cache`.
//!
//! MLX keeps the buffers of finished computations for the next ones, outside the budget: by
//! default (`--mlx-cache steps`) at most what one of the batcher's steps of the kind being run
//! has needed, a decoding step's between the steps that read prompts
//! ([`BatcherOptions::fit_mlx_cache`]; a 32nd of the budget until a step has run), `--mlx-cache`
//! GiB of them for a fixed limit, `off` for MLX's own limit.
//! Before anything is loaded the server says what the weights will take, told from the
//! checkpoint's configuration and the headers of its files ([`mlx_rt_models::estimate`]), and
//! stops at a checkpoint its loader would not read. Weights estimated over the budget are said
//! too; with `--fit-weights on` the server then stops instead of loading them (off by default:
//! the model is loaded, and its requests are refused for want of room).
//! `--fit-steps off` lets a step read its full share of prompt tokens even when the budget has
//! less room left than it needs ([`BatcherOptions::fit_steps`], on by default).
//! `--step-reserve on` counts the memory the batcher's steps need while they run to the budget
//! as well ([`BatcherOptions::step_reserve`]; `--step-reserve <GiB>` with what a step that reads
//! prompts is taken to need before one has been measured): cached prefixes go earlier to make
//! room for a step, steps are cut to the room there is, and a prompt for which there is none
//! ends with an error instead of running over the limit. Off by default.
//! `--exact-resume on` reads a prompt in the same pieces whenever it is read, from its start or
//! from a snapshot of an earlier request, so that an answer is the same with a prefix in the
//! cache as without ([`BatcherOptions::exact_resume`]); `--step-tokens` and `--alone-step-tokens`
//! of one number keep the pieces the same between requests. Off by default.
//! `--turn-points on` (the default with `--exact-resume on`, off otherwise) names for every chat
//! request without images the positions where the requests of its conversation part
//! ([`Text::turn_points`]: the end of a leading system message, the start of each assistant
//! message, where the answer starts) as the positions of its prompt where the batcher keeps a
//! snapshot of the state ([`Generate::snapshots`]): the next request of the conversation resumes
//! where this one ended, and one with the same instructions where they end.
//! `--point-spacing <blocks>` passes over the points that lie closer than that to the end of the
//! piece before them ([`BatcherOptions::point_spacing`]): fewer passes over a prompt with many
//! turns, and at most that many blocks read again by the request that would have resumed there.
//! When the budget asks
//! for cached memory, the batcher's cached prefixes go before the embeddings of images
//! ([`BatcherOptions::reclaim_order`], [`MediaCache::with_order`]).
//!
//! `--kv-bits 8` keeps the keys and values packed in 8 bits, in groups of `--kv-group-size` (64)
//! with a scale and a bias each, as mlx-lm's `--kv-bits` does: about half the bytes of the KV
//! cache, and answers that are no longer those of the model's own element type
//! ([`BatcherOptions::kv_quantization`]). `--kv-bits 4` packs them in 4 bits, about a quarter
//! of the bytes: 16 levels per group, and answers that move much further. `--key-bits 8` with
//! `--kv-bits 4` keeps the keys in 8 bits and the values in 4
//! ([`BatcherOptions::key_quantization`]). Off by default.
//!
//! `--disk-cache <directory>` gives the prefix cache a second tier on the disk
//! ([`BatcherOptions::disk`]): the blocks and the snapshots that leave memory (for
//! `--prefix-cache`, `--snapshot-cache` or the budget, or taken for another request) are written
//! to files there, and a later request that starts the same way reads them back instead of
//! reading its prompt again, also after a restart with the same model. At most
//! `--disk-cache-limit` GiB of files are kept (16 by default), the least recently used removed
//! first. The files are written by a thread of the tier, never by a step, and at most 1 GiB is on
//! its way to them at once ([`BatcherOptions::spill_limit`]): what leaves memory beyond that is
//! dropped as without the option. What is still in memory when the server is stopped is not
//! written. Off by default: prompts become files, readable by whoever can read the directory.
//!
//! Speculative decoding ([`BatcherOptions::speculation`]), off by default: tokens are proposed
//! for a decoding request and checked by the model in one forward pass, which gives the request
//! every proposed token up to the first that is not the model's own choice. No token is given
//! out that the model did not pick; what changes is how many forward passes an answer takes,
//! and, where two tokens score alike, which of them a step that reads several tokens rounds
//! to: free text can part from the answer without it there (docs/bench.md). `--prompt-lookup
//! on` proposes what followed the last `--prompt-lookup-max` (3) down to `--prompt-lookup-min`
//! (3) tokens where they occurred earlier in the request's own prompt and output, without a
//! second model. `--num-draft-tokens` is how many tokens are proposed for a request at a step
//! (mlx-lm's name; 10 by default, 16 at most), which a request may lower, or set to 0 for none,
//! with `num_draft_tokens` in its body. `--draft-step-tokens` (32) bounds the proposed tokens of
//! one step over all requests. `--speculation adaptive` (the default, but for a model whose own
//! head proposes with no prompt lookup beside it: `always` there) asks for proposals only
//! where they are expected to pay, from the measured cost of steps and the share of each
//! request's proposed tokens accepted lately, and never so that another request's tokens come
//! more slowly ([`Speculation::adaptive`]); `always` asks every step for as many as allowed.
//! A request with an adapter is speculated the same way, its proposed tokens read with its
//! adapter.
//!
//! `--mtp` (Qwen4 checkpoints with a multi-token-prediction head, `mtp.*`), on by default: the
//! head is loaded with the model, about 0.5 GB more for Qwen4-35B-A3B, and proposes one token
//! for every step of a request ([`ModelProposer`]): a step whose proposal holds gives two
//! tokens. With `--prompt-lookup on` as well, a request reads the lookup's tokens where it finds
//! at least two, and the head's otherwise. `--num-draft-tokens` is 2 by default with the head
//! alone. Above 1, the head goes on from its own token to the one after, and so on up to that
//! many, in one evaluation of the head between two steps: every further token holds less often
//! than the one before it, and is a row of the next step whether it holds or not. So the head
//! goes on only from a token it gave a chance of at least `--mtp-further-from <0..1>` (0.7; 0
//! for any), and only while the server holds at most `--mtp-further-among <n>` requests (1; 0
//! for however many): otherwise a step checks the head's one token, as with
//! `--num-draft-tokens 1`. Beside a prompt lookup or a draft model both are 0 unless given.
//! `--mtp-floor <0..1>` (0, for none) ends the head's tokens where its own chance that they all
//! hold falls below it. `--mtp off` leaves the head in the files; a checkpoint without one, and
//! a model of another architecture, is served as with `off`.
//!
//! `--draft-model <directory>` (Qwen4) is a DFlash2 draft model made for the checkpoint: a small
//! model of its own files (about 0.8 GB for Qwen4-35B-A3B's) that guesses the next tokens of a
//! request, 7 at once, from hidden states the model computes anyway; the model checks them in the
//! request's next step. `--drafter` says what proposes: `mtp` (the default without `--draft-model`)
//! the checkpoint's head and no draft model, `dflash2` the draft model alone (the head stays in the
//! files), `both` (the default with `--draft-model`) the draft model, and the head's token where
//! the draft gives fewer than two. `--num-draft-tokens` is 7 by default with a draft model.
//! `--draft-floor <0..1>` (0.15) ends a draft's guesses where its own chance that they all hold
//! falls below it: each guess is a row of the next step, paid for whether it holds or not.
//! `--draft-rest <tokens>` (0.7 beside the head, 0 for never and with the draft model alone) leaves
//! a request without drafts for 2 steps, then 4, up to 32, while its drafts hold fewer than that
//! many guesses beyond the head's token, with one draft between to see: text the draft cannot guess
//! is then read at the head's rate, and text it can at the draft's.
//!
//! Qwen4's n-gram table stays in the checkpoint's files and is read by row. `--table-cache-rows`
//! is how many rows read last are kept in memory (2097152 by default, about 184 MiB when full; 0
//! for none). `--table-records <file>` reads the rows from a file that stores the same table one
//! record per row (`qwen4 --write-table-records` of the examples writes it; it is as
//! large as the table): a row is then one read instead of three, which shortens the first
//! requests after a start. `--table-file-cache off` reads the rows without the system's file
//! cache, so that long prompts do not fill it with the table's pages; rows read again come from
//! the row cache or from the disk. `GET /v1/stats` has the row cache's use in `table_rows`
//! (`cached`, `read`, `cache_bytes`).
//!
//! `--step-ms` is the time a step that reads prompts aims at (the batcher's
//! [`ChunkSize::Target`]): what a decoding sequence waits for its next token while prompts are
//! read beside it. `--alone-step-ms` is the time a step aims at while one request is all there is
//! and it is reading its prompt ([`BatcherOptions::alone`]): what a request that comes during it
//! waits before its own prompt is looked at; 0 for `--step-ms` there too. `--step-tokens` and
//! `--alone-step-tokens` give the two a fixed number of tokens instead of a time
//! ([`ChunkSize::Fixed`]): long steps read a prompt fastest. `--prompt-share` is how
//! the prompt tokens of a step are shared among the prompts waiting together
//! ([`BatcherOptions::prompt_share`]): `even` (the default) or `shortest` (the shortest rest
//! first). `--together-ms` is how close in time prompts submitted together are, to finish together
//! ([`BatcherOptions::together`]; 0 for none).
//!
//! `--name` (or `--served-model-name`) is the id `/v1/models` lists and responses carry. With
//! `--api-key`, every endpoint but `/health` answers 401 unless the request has `Authorization:
//! Bearer <key>`. A line on standard error says when the server listens (`mlx-rt-serve: <name> on
//! http://<host>:<port> ...`): the model is loaded by then. With `--port 0` the system picks a free
//! port, and the line says which. Every answer the server fails with, a 500 or 503 or a stream
//! that ends with an error after its status line, is said there too, in one line: `mlx-rt-serve:
//! <endpoint> <status, or stream> (<model>): <error>`, the error as MLX or the batcher gave it.
//! Never the prompt, the messages or the output. A request refused for what it asks (a 4xx) is
//! not: its client is told why. SIGTERM and SIGINT end the process with status 0; requests that
//! are running are cut off.
//!
//! Adapters (LoRA and DoRA; Qwen3.5): `--lora-modules name=directory`, with as many pairs as there
//! are adapters (the flag may also be repeated), loads each directory beside the weights
//! ([`mlx_rt::lora`]): one as mlx-lm writes it (`adapters.safetensors`, `adapter_config.json`) or
//! as PEFT does (`adapter_model.safetensors`). Each adapter is a model of `GET /v1/models`, with
//! the base model as its `parent`, and a request chooses it by that name in `model`, as with
//! vLLM's flag of the same name; `model` absent or the base model's name (`--name`) is the model
//! without adapters, and responses carry the name the request chose. Requests with different
//! adapters, and with none, share the batcher's steps; a prefix in the cache is found only by
//! requests with the adapter that computed it. With adapters loaded, a `model` that names none of
//! them is answered 404; without, `model` is not looked at, since one model is served.
//!
//! Endpoints: `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, `GET
//! /health`, `POST /tokenize` (the token ids of a `prompt`, or of `messages` through the chat
//! template as a chat request would have them: `{"count", "tokens"}`), `GET /v1/stats` with the
//! batcher's counters (blocks, bytes of the pools) and MLX's (active, cache, peak), and `POST
//! /v1/stats/reset-peak`, which starts MLX's peak again. Both generation endpoints stream with
//! `"stream": true` (server-sent events, ended by `data: [DONE]`); every response, streamed or
//! not, has `usage`: in a stream on the chunk with the finish reason, or, when the request has
//! `"stream_options": {"include_usage": true}`, on a chunk of its own after it with no choices,
//! as the OpenAI interface has it. More requests than `--max-sequences` at once wait their turn;
//! none is refused for that. What a request may set:
//! `max_tokens` (or `max_completion_tokens`), `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
//! `presence_penalty`, `repetition_penalty`, `stop` (strings), `ignore_eos`, `num_draft_tokens`
//! (with speculative decoding), and for chat
//! `chat_template_kwargs` (for Qwen3.5, `{"enable_thinking": false}`). A prompt of
//! `/v1/completions` is a string or a list of token ids. A client of a streamed answer that goes
//! away ends its request, also while its prompt is still being read: after every second without
//! a token the stream is sent a comment line (`: waiting`), which fails once the client is gone.
//! An answer that is not streamed is computed to its end.
//!
//! `response_format` holds the answer to JSON, as the OpenAI interface has it: `{"type":
//! "json_object"}` to any JSON object, `{"type": "json_schema", "json_schema": {"schema": ...}}`
//! to what the schema accepts ([`mlx_rt_chat::json`] says what of JSON Schema is read, the
//! lengths of strings and the bounds of integers among it; a schema with a keyword it does not
//! read is answered 400, not served unheld). At every step only the
//! tokens the answer can go on with are left to pick from, and the end-of-sequence tokens once it
//! is complete, so the content parses unless `max_tokens` cuts it or it nests deeper than is read.
//! Reasoning before the answer is
//! not held; tools are not called by a request that is. Proposed tokens are checked for a held
//! request as for any other, each against the grammar advanced through those before it, and the
//! answer is the one it gets with nothing proposed; where the grammar tells what comes (the
//! one token it leaves; the keys and the punctuation between an answer's values, as an answer
//! to the same format wrote them before) those tokens are read in one step with the token
//! before them, with or without speculative decoding. While a held request runs no step is sent
//! ahead of its tokens; the requests beside it are proposed tokens as without it. `GET
//! /v1/stats` has the hook's counters in `format`. `--format-proposals off` proposes nothing to
//! a held request, the hook's own tokens included: every token of its answer is then picked
//! before the next is read.
//!
//! Chat messages go to the model's own template as mlx-lm's server gives them to it (see
//! `mlx-rt-chat`): system messages, earlier turns, assistant messages with `tool_calls` (their
//! `arguments` a string of JSON, as the OpenAI interface has them, or an object) and `tool`
//! messages, and the request's `tools`. What the model answers is sent as it wrote it: a tool
//! call is text in `content`, in the model's own format; Qwen4's calls are read out of its
//! answer into `tool_calls` of the message (in a stream, each call whole in one delta), with
//! the finish reason `tool_calls` ([`mlx_rt_chat::qwen4::ToolCalls`]). Qwen4's reasoning, which
//! it writes before its answer unless the request turns it off, is sent apart from the content, as
//! `reasoning_content` of the message (of the deltas, in a stream), both trimmed at their edges.
//!
//! Images, for a model with a vision tower: a chat message's `content` may be a list of parts,
//! `{"type": "text", "text": ...}` and `{"type": "image_url", "image_url": {"url": ...}}` with a
//! `data:` URL of a PNG or JPEG file, in the order the template is to show them. Each image is
//! read and resized as mlx-vlm does it (the model's [`mlx_rt_models::ImageReader`]), its
//! placeholder in the prompt becomes the image's soft tokens between the begin and end tokens,
//! and its embeddings, made on the batcher's worker, go with the request: its blocks are named by a hash of its pixels.
//! The embeddings of the images last shown are kept ([`MediaCache`]; `--image-cache` GiB of them, counted to the
//! memory budget and given back when it needs the room, after the cached prefixes, `off` for none), so that a
//! conversation's next turn runs the tower only on its new images.
//! Gemma 4's image tokens see each other; Qwen4's are placed by their rows and columns, and the
//! text after an image goes on from the larger of its sides.
//!
//! What is not here: loading and unloading adapters while the server runs (the library does it:
//! [`mlx_rt::lora::AdapterSet`]); the tool calls of models other than Qwen4 read into `tool_calls` of the
//! response, `tool_choice` and structured output (`tools` and earlier calls are only shown to the model);
//! `n` > 1; log probabilities; images by `http` URL or file path; audio and video.
mod models;

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mlx_rt::lora::AdapterRef;
use mlx_rt::serve::{
    BatchHandle, BatchModel, Batcher, BatcherOptions, DiskTier, Finish, Media, MediaCache, MemoryBudget, ModelProposer,
    Next, PromptLookup, PromptShare, Proposer, Request as Generate, Sampling, Speculation,
};
use mlx_rt::{memory, Array, ChunkSize, Error, Owned, Priority, Quantization, Step, Worker};
use mlx_rt_models::{qwen4, ImageEncoder, ImageReader, ImageTokens, NamedAdapter, PreparedImage};
use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server};

use mlx_rt_chat::json::Grammar;
use mlx_rt_chat::qwen4::{Reasoning, ToolCall, ToolCalls};
use mlx_rt_chat::{data_url, Detokenizer, Failure, Json, Text};

use mlx_rt_chat::held::{Constraints, Format};

struct Options {
    model: PathBuf,
    tokenizer: Option<PathBuf>,
    host: String,
    port: u16,
    name: Option<String>,
    /// What `Authorization: Bearer` must carry; `None` for no check
    api_key: Option<String>,
    max_sequences: usize,
    block_size: i32,
    /// Bytes; `None` for no budget
    memory_budget: Option<usize>,
    /// Bytes; `None` for no limit of its own
    prefix_cache: Option<usize>,
    /// Bytes of image embeddings kept between requests; `None` for none
    image_cache: Option<usize>,
    /// Bytes of MLX's cache of free buffers; `None` for MLX's default (its memory limit)
    mlx_cache: Option<usize>,
    /// MLX's cache bounded by what the batcher's steps need (`--mlx-cache steps`, the default)
    mlx_cache_steps: bool,
    /// A model whose weights are estimated over the budget is not loaded
    fit_weights: bool,
    /// Prompt steps cut to what the budget has left
    fit_steps: bool,
    /// The steps' own memory counted to the budget: the bytes of a prompt step before one was
    /// measured; `None` for not counted
    step_reserve: Option<usize>,
    /// A prompt read in the same pieces whenever it is read
    exact_resume: bool,
    /// Whether a chat request names the positions where its conversation's requests part;
    /// `None` for as `exact_resume`
    turn_points: Option<bool>,
    /// Blocks a snapshot point lies after the piece before it at the least, or it is passed over
    point_spacing: i32,
    /// Blocks between snapshots of the state inside a prompt; `None` for prompt ends only
    snapshot_every: Option<i32>,
    /// Bytes of snapshots of the state; `None` for no limit of their own
    snapshot_cache: Option<usize>,
    step: ChunkSize,
    alone: Option<ChunkSize>,
    prompt_share: PromptShare,
    /// Keys and values packed in 8 or 4 bits
    kv_quantization: Option<Quantization>,
    /// The keys packed in other bits than the values
    key_quantization: Option<Quantization>,
    together: Duration,
    /// The directory of the prefix cache's disk tier; `None` for no tier
    disk_cache: Option<PathBuf>,
    /// Bytes of its files
    disk_cache_limit: usize,
    /// Tokens proposed from the request's own tokens, by its last `max` down to `min` tokens
    prompt_lookup: Option<PromptLookup>,
    /// Tokens proposed for a request at a step
    num_draft_tokens: u32,
    /// Tokens proposed at a step over all requests
    draft_step_tokens: usize,
    /// Proposals only where they pay ([`Speculation::adaptive`]); `None` for the default: every
    /// step when the model's own head alone proposes, where they pay otherwise
    adaptive: Option<bool>,
    /// The checkpoint's multi-token-prediction head proposes tokens, where it has one
    mtp: bool,
    /// `--mtp` was given
    mtp_given: bool,
    /// The chance its tokens all hold below which the head's proposal ends; 0 for no floor
    mtp_floor: f32,
    /// The chance of its own token from which the head goes on to the one after, 0 for any
    /// chance; where it is not given, 0.7 with the head alone and 0 beside a prompt lookup or a
    /// draft model
    mtp_further_from: Option<f32>,
    /// The most requests held at once for the head to go on, 0 for however many; where it is
    /// not given, 1 with the head alone and 0 beside a prompt lookup or a draft model
    mtp_further_among: Option<usize>,
    /// Whether tokens are proposed to the requests held to a `response_format`
    format_proposals: bool,
    /// The directory of a DFlash2 draft model, where one proposes
    draft_model: Option<PathBuf>,
    /// The chance its guesses hold below which a draft model's guesses end
    draft_floor: f32,
    draft_rest: f32,
    /// The bits a draft model's matrices are packed to at load; as stored without
    draft_bits: Option<i32>,
    /// How Qwen4's n-gram table is read
    table: qwen4::TableOptions,
    /// Adapters to load beside the model: the name requests choose each by, and its directory
    adapters: Vec<(String, PathBuf)>,
}

const GIB: f64 = (1u64 << 30) as f64;
/// The most tokens proposed for a request at a step, whatever `--num-draft-tokens` says
const MAX_DRAFT_TOKENS: u32 = 16;
/// The default of `--disk-cache-limit`
const DISK_CACHE_LIMIT: usize = 16 << 30;
/// The default of `--prefix-cache`, and of MLX's cache until a step has been measured, as shares of
/// the memory budget
const PREFIX_CACHE_SHARE: usize = 32;
const MLX_CACHE_SHARE: usize = 32;

/// A size in GiB, or `off`.
/// The default of `--image-cache`: the embeddings of some tens of images.
const IMAGE_CACHE: usize = 128 << 20;

fn gib(flag: &str, value: &str) -> Result<Option<usize>, Failure> {
    if value == "off" {
        return Ok(None);
    }
    match value.parse::<f64>() {
        Ok(gib) if gib > 0.0 && gib.is_finite() => Ok(Some((gib * GIB) as usize)),
        _ => Err(format!("{flag} is a number of GiB above 0, or off").into()),
    }
}

fn options() -> Result<Options, Failure> {
    let mut parsed = Options {
        model: PathBuf::new(),
        tokenizer: None,
        host: "127.0.0.1".into(),
        port: 8080,
        name: None,
        api_key: None,
        max_sequences: BatcherOptions::default().max_sequences,
        block_size: BatcherOptions::default().block_size,
        memory_budget: None,
        prefix_cache: None,
        image_cache: Some(IMAGE_CACHE),
        mlx_cache: None,
        mlx_cache_steps: true,
        fit_weights: false,
        fit_steps: true,
        step_reserve: None,
        exact_resume: false,
        turn_points: None,
        point_spacing: 0,
        snapshot_every: BatcherOptions::default().snapshot_every,
        snapshot_cache: None,
        step: ChunkSize::default(),
        alone: Some(ChunkSize::Target { step: Duration::from_millis(1000), min: 128, max: 2048 }),
        prompt_share: PromptShare::default(),
        kv_quantization: None,
        key_quantization: None,
        together: BatcherOptions::default().together,
        disk_cache: None,
        disk_cache_limit: DISK_CACHE_LIMIT,
        prompt_lookup: None,
        num_draft_tokens: 0,
        draft_step_tokens: 32,
        adaptive: None,
        mtp: true,
        mtp_given: false,
        mtp_floor: 0.0,
        mtp_further_from: None,
        mtp_further_among: None,
        format_proposals: true,
        draft_model: None,
        draft_floor: 0.15,
        draft_rest: 0.7,
        draft_bits: Some(8),
        table: qwen4::TableOptions::default(),
        adapters: Vec::new(),
    };
    let (mut lookup, mut lookup_sizes, mut draft_tokens) = (false, PromptLookup::default(), None);
    let (mut draft_model, mut drafter): (Option<PathBuf>, Option<String>) = (None, None);
    let mut rest_given = false;
    let (mut kv_bits, mut key_bits, mut kv_group_size) = (None, None, 64);
    let (mut budget, mut prefix, mut mlx_cache) = (None, None, None);
    let mut args = std::env::args().skip(1).peekable();
    while let Some(flag) = args.next() {
        if flag == "--lora-modules" {
            // name=directory pairs up to the next flag
            let before = parsed.adapters.len();
            while let Some(pair) = args.next_if(|next| !next.starts_with("--")) {
                let (name, dir) = pair
                    .split_once('=')
                    .filter(|(name, dir)| !name.is_empty() && !dir.is_empty())
                    .ok_or("--lora-modules takes <name>=<directory> pairs")?;
                if parsed.adapters.iter().any(|(other, _)| other == name) {
                    return Err(format!("--lora-modules names {name} twice").into());
                }
                parsed.adapters.push((name.to_string(), PathBuf::from(dir)));
            }
            if parsed.adapters.len() == before {
                return Err("--lora-modules takes <name>=<directory> pairs".into());
            }
            continue;
        }
        let mut value = || args.next().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => parsed.model = PathBuf::from(value()?),
            "--tokenizer" => parsed.tokenizer = Some(PathBuf::from(value()?)),
            "--host" => parsed.host = value()?,
            "--port" => parsed.port = value()?.parse()?,
            "--name" | "--served-model-name" => parsed.name = Some(value()?),
            "--api-key" => parsed.api_key = Some(value()?).filter(|key| !key.is_empty()),
            "--max-sequences" => parsed.max_sequences = value()?.parse()?,
            "--block-size" => parsed.block_size = value()?.parse()?,
            "--memory-budget" => budget = Some(gib(&flag, &value()?)?),
            "--prefix-cache" => {
                prefix = Some(match value()?.as_str() {
                    "0" => Some(0),
                    given => gib(&flag, given)?,
                })
            }
            "--image-cache" => parsed.image_cache = gib(&flag, &value()?)?,
            "--mlx-cache" => match value()?.as_str() {
                // a 32nd of the budget until a step has been measured
                "steps" => parsed.mlx_cache_steps = true,
                given => {
                    parsed.mlx_cache_steps = false;
                    mlx_cache = Some(gib(&flag, given)?);
                }
            },
            "--fit-weights" => {
                parsed.fit_weights = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err("--fit-weights is on or off".into()),
                }
            }
            "--fit-steps" => {
                parsed.fit_steps = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err("--fit-steps is on or off".into()),
                }
            }
            "--step-reserve" => {
                parsed.step_reserve = match value()?.as_str() {
                    "on" => Some(0),
                    given => gib(&flag, given)?,
                }
            }
            "--exact-resume" => {
                parsed.exact_resume = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err("--exact-resume is on or off".into()),
                }
            }
            "--point-spacing" => parsed.point_spacing = value()?.parse()?,
            "--turn-points" => {
                parsed.turn_points = match value()?.as_str() {
                    "on" => Some(true),
                    "off" => Some(false),
                    _ => return Err("--turn-points is on or off".into()),
                }
            }
            "--snapshot-cache" => {
                parsed.snapshot_cache = match value()?.as_str() {
                    "0" => Some(0),
                    given => gib(&flag, given)?,
                }
            }
            "--snapshot-every" => {
                parsed.snapshot_every = match value()?.as_str() {
                    "off" => None,
                    n => Some(
                        n.parse::<i32>()
                            .ok()
                            .filter(|&n| n > 0)
                            .ok_or("--snapshot-every is a number of blocks above 0, or off")?,
                    ),
                }
            }
            "--step-ms" => {
                let ms: u64 = value()?.parse()?;
                // the default's chunks of 128 to 2048 tokens, with another time
                let step = Duration::from_millis(ms.max(1));
                parsed.step = ChunkSize::Target { step, min: 128, max: 2048 };
            }
            "--prompt-share" => {
                parsed.prompt_share = match value()?.as_str() {
                    "even" => PromptShare::Even,
                    "shortest" => PromptShare::ShortestFirst,
                    _ => return Err("--prompt-share is even or shortest".into()),
                }
            }
            "--alone-step-ms" => {
                let millis: u64 = value()?.parse()?;
                parsed.alone = (millis > 0).then(|| ChunkSize::Target {
                    step: Duration::from_millis(millis),
                    min: 128,
                    max: 2048,
                });
            }
            "--step-tokens" => {
                let tokens: usize = value()?.parse()?;
                parsed.step = ChunkSize::Fixed(tokens.max(1));
            }
            "--alone-step-tokens" => {
                let tokens: usize = value()?.parse()?;
                parsed.alone = (tokens > 0).then_some(ChunkSize::Fixed(tokens));
            }
            "--kv-bits" => match value()?.as_str() {
                "8" => kv_bits = Some(8),
                "4" => kv_bits = Some(4),
                "off" => kv_bits = None,
                _ => return Err("--kv-bits is 8, 4, or off".into()),
            },
            "--key-bits" => match value()?.as_str() {
                "8" => key_bits = Some(8),
                "4" => key_bits = Some(4),
                _ => return Err("--key-bits is 8 or 4".into()),
            },
            "--kv-group-size" => {
                kv_group_size = value()?
                    .parse::<i32>()
                    .ok()
                    .filter(|g| [32, 64, 128].contains(g))
                    .ok_or("--kv-group-size is 32, 64 or 128")?
            }
            "--together-ms" => parsed.together = Duration::from_millis(value()?.parse()?),
            "--disk-cache" => parsed.disk_cache = Some(PathBuf::from(value()?)),
            "--prompt-lookup" => match value()?.as_str() {
                "on" => lookup = true,
                "off" => lookup = false,
                _ => return Err("--prompt-lookup is on or off".into()),
            },
            "--prompt-lookup-max" => lookup_sizes.max_ngram = value()?.parse()?,
            "--prompt-lookup-min" => lookup_sizes.min_ngram = value()?.parse()?,
            "--num-draft-tokens" => draft_tokens = Some(value()?.parse::<u32>()?),
            "--draft-step-tokens" => parsed.draft_step_tokens = value()?.parse()?,
            "--speculation" => match value()?.as_str() {
                "adaptive" => parsed.adaptive = Some(true),
                "always" => parsed.adaptive = Some(false),
                _ => return Err("--speculation is adaptive or always".into()),
            },
            "--table-records" => parsed.table.records = Some(PathBuf::from(value()?)),
            "--table-cache-rows" => parsed.table.cache_rows = value()?.parse()?,
            "--table-file-cache" => match value()?.as_str() {
                "on" => parsed.table.file_cache = true,
                "off" => parsed.table.file_cache = false,
                _ => return Err("--table-file-cache is on or off".into()),
            },
            "--mtp" => match value()?.as_str() {
                "on" => (parsed.mtp, parsed.mtp_given) = (true, true),
                "off" => (parsed.mtp, parsed.mtp_given) = (false, true),
                _ => return Err("--mtp is on or off".into()),
            },
            "--mtp-floor" => {
                parsed.mtp_floor = value()?.parse()?;
                if !(0.0..=1.0).contains(&parsed.mtp_floor) {
                    return Err("--mtp-floor is between 0 and 1".into());
                }
            }
            "--mtp-further-from" => {
                let chance: f32 = value()?.parse()?;
                if !(0.0..=1.0).contains(&chance) {
                    return Err("--mtp-further-from is between 0 and 1".into());
                }
                parsed.mtp_further_from = Some(chance);
            }
            "--mtp-further-among" => parsed.mtp_further_among = Some(value()?.parse()?),
            "--format-proposals" => match value()?.as_str() {
                "on" => parsed.format_proposals = true,
                "off" => parsed.format_proposals = false,
                _ => return Err("--format-proposals is on or off".into()),
            },
            "--draft-model" => draft_model = Some(PathBuf::from(value()?)),
            "--draft-floor" => parsed.draft_floor = value()?.parse()?,
            "--draft-rest" => (parsed.draft_rest, rest_given) = (value()?.parse()?, true),
            "--draft-bits" => {
                parsed.draft_bits = match value()?.parse()? {
                    0 => None,
                    bits @ (4 | 8) => Some(bits),
                    _ => return Err("--draft-bits is 4, 8, or 0 for the matrices as stored".into()),
                }
            }
            "--drafter" => match value()?.as_str() {
                name @ ("mtp" | "dflash2" | "both") => drafter = Some(name.to_string()),
                _ => return Err("--drafter is mtp, dflash2 or both".into()),
            },
            "--disk-cache-limit" => {
                parsed.disk_cache_limit =
                    gib(&flag, &value()?)?.ok_or("--disk-cache-limit is a number of GiB above 0")?
            }
            other => return Err(format!("unknown argument {other}; see the top of src/main.rs").into()),
        }
    }
    if parsed.model.as_os_str().is_empty() {
        return Err("--model <directory> is needed".into());
    }
    if key_bits.is_some() && kv_bits.is_none() {
        return Err("--key-bits needs --kv-bits".into());
    }
    match (drafter.as_deref(), draft_model) {
        (Some("dflash2"), Some(dir)) => {
            (parsed.draft_model, parsed.mtp) = (Some(dir), false);
            // with no head to fall back on, a request is not left without drafts unless asked
            if !rest_given {
                parsed.draft_rest = 0.0;
            }
        }
        (Some("both"), Some(dir)) => (parsed.draft_model, parsed.mtp) = (Some(dir), true),
        (Some("dflash2" | "both"), None) => return Err("--drafter dflash2 and both need --draft-model".into()),
        // a draft model given with nothing said: beside the head, which a draft that gives few
        // tokens gives way to
        (None, Some(dir)) => (parsed.draft_model, parsed.mtp) = (Some(dir), true),
        // the head, as without the option; a draft model that is given is not loaded
        _ => {}
    }
    if lookup {
        if lookup_sizes.min_ngram == 0 || lookup_sizes.min_ngram > lookup_sizes.max_ngram {
            return Err("--prompt-lookup-min is between 1 and --prompt-lookup-max".into());
        }
        parsed.prompt_lookup = Some(lookup_sizes);
        parsed.num_draft_tokens = draft_tokens.unwrap_or(10).min(MAX_DRAFT_TOKENS);
    } else if parsed.draft_model.is_some() {
        parsed.num_draft_tokens = draft_tokens.unwrap_or(7).min(MAX_DRAFT_TOKENS);
    } else if parsed.mtp {
        parsed.num_draft_tokens = draft_tokens.unwrap_or(2).min(MAX_DRAFT_TOKENS);
    }
    parsed.kv_quantization = kv_bits.map(|bits| Quantization::Affine { group_size: kv_group_size, bits });
    parsed.key_quantization = key_bits.map(|bits| Quantization::Affine { group_size: kv_group_size, bits });
    parsed.memory_budget = match budget {
        Some(given) => given,
        // no budget on a device that recommends none
        None => memory::recommended_working_set().ok().filter(|&bytes| bytes > 0),
    };
    parsed.prefix_cache = match prefix {
        Some(given) => given,
        None => parsed.memory_budget.map(|budget| budget / PREFIX_CACHE_SHARE),
    };
    parsed.mlx_cache = match mlx_cache {
        Some(given) => given,
        None => parsed.memory_budget.map(|budget| budget / MLX_CACHE_SHARE),
    };
    Ok(parsed)
}

/// The vision tower on the worker, and how images are read elsewhere.
struct Vision {
    eyes: Owned<Box<dyn ImageEncoder>>,
    reader: Arc<dyn ImageReader>,
    /// The embeddings of the images last shown, by the hash of their pixels
    seen: MediaCache<[u8; 16], Owned<Array>>,
}

struct State {
    /// Whether chat requests name their turn points to the batcher (`--turn-points`)
    turn_points: bool,
    /// The tables a model reads by row, for their row caches' use
    tables: qwen4::TableUse,
    batcher: BatchHandle,
    block_size: i32,
    text: Text,
    name: String,
    api_key: Option<String>,
    created: u64,
    budget: Option<MemoryBudget>,
    worker: Worker,
    vision: Option<Vision>,
    disk: Option<DiskTier>,
    /// Tokens proposed for a request at a step, unless it asks for fewer; 0 without speculation
    num_draft_tokens: u32,
    adapters: Vec<NamedAdapter>,
    /// The requests whose answers are held to a `response_format`
    constraints: Constraints,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Set by SIGTERM and SIGINT: the server stops.
static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn stop(_signal: i32) {
    STOP.store(true, Ordering::SeqCst);
}

extern "C" {
    fn signal(signal: i32, handler: extern "C" fn(i32)) -> usize;
    fn _exit(status: i32) -> !;
}

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;

fn main() -> ExitCode {
    // SAFETY: `stop` only stores to an atomic, which a signal handler may do
    unsafe {
        signal(SIGTERM, stop);
        signal(SIGINT, stop);
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("mlx-rt-serve: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Failure> {
    let options = options()?;
    let text_dir = options.tokenizer.clone().unwrap_or_else(|| options.model.clone());
    // the tokenizer's files are read and parsed on a thread of their own while the worker reads
    // the weights: neither waits for the other
    let text = std::thread::Builder::new().name("tokenizer".into()).spawn(move || Text::from_dir(&text_dir))?;
    if let Some(bytes) = options.mlx_cache {
        memory::set_cache_limit(bytes)?;
    }
    let worker = Worker::spawn("serve")?;
    let path = options.model.clone();
    let adapter_dirs = options.adapters.clone();
    let tables = qwen4::TableUse::new();
    let table = qwen4::TableOptions { watch: Some(tables.clone()), ..options.table.clone() };
    let qwen4_options = qwen4::Options::new()
        .mtp(options.mtp)
        .table(table)
        .draft(options.draft_model.clone())
        .draft_floor(options.draft_floor)
        .draft_rest(options.draft_rest)
        .draft_bits(options.draft_bits);
    // what the weights will take, from the headers of the files: said before any of them is
    // read, and a checkpoint the loader would refuse stops the start here
    let estimate = match models::estimate(&path, &adapter_dirs, &qwen4_options) {
        Ok(estimate) => estimate,
        Err(error) => {
            // the tokenizer's failure first, as when the loader was what refused the checkpoint
            text.join().map_err(|_| "the tokenizer's thread panicked")??;
            return Err(error.into());
        }
    };
    eprintln!("mlx-rt-serve: {estimate}");
    if let Some(budget) = options.memory_budget.filter(|&budget| estimate.held_bytes() > budget as u64) {
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        let over = format!(
            "the weights are estimated at {:.2} GiB, over the memory budget of {:.2} GiB",
            gib(estimate.held_bytes()),
            gib(budget as u64)
        );
        if options.fit_weights {
            return Err(format!("{over}: not loaded (--fit-weights on)").into());
        }
        eprintln!("mlx-rt-serve: {over}");
    }
    let loaded = worker
        .spawn_task(Priority::Normal, move |cx| {
            let (served, vision, adapters) = models::load(&path, &adapter_dirs, &qwen4_options)?;
            let vision = vision.map(|vision| (cx.own(vision.encoder), vision.reader));
            let proposes = (served.proposes(), served.drafts());
            Ok(Step::Done((cx.own(served), vision, adapters, proposes)))
        })
        .wait();
    // the tokenizer's failure first, as when it was read first
    let text = text.join().map_err(|_| "the tokenizer's thread panicked")??;
    let (model, vision, adapters, (proposes, drafts)) = loaded?;
    match (drafts, &options.draft_model) {
        (true, _) => eprintln!("mlx-rt-serve: the draft model proposes tokens"),
        (false, Some(_)) => eprintln!("mlx-rt-serve: --draft-model, and the model takes no draft model"),
        (false, None) => {}
    }
    match (proposes, options.mtp && options.mtp_given) {
        (true, _) => eprintln!("mlx-rt-serve: the checkpoint's multi-token-prediction head proposes tokens"),
        (false, true) => eprintln!("mlx-rt-serve: --mtp on, and the checkpoint has no multi-token-prediction head"),
        (false, false) => {}
    }
    // the head alone goes on where that was measured to pay: from a likely token, for one request
    let alone = options.prompt_lookup.is_none() && !drafts;
    let further_from = options.mtp_further_from.unwrap_or(if alone { 0.7 } else { 0.0 });
    let further_among = match options.mtp_further_among.unwrap_or(usize::from(alone)) {
        0 => usize::MAX,
        requests => requests,
    };
    let with_model = |proposer: ModelProposer| {
        proposer.with_floor(options.mtp_floor).with_further_from(further_from).with_further_among(further_among)
    };
    let proposer: Option<Box<dyn Proposer>> = match (options.prompt_lookup.clone(), proposes || drafts) {
        (Some(lookup), true) => Some(Box::new(with_model(ModelProposer::with(lookup)))),
        (None, true) => Some(Box::new(with_model(ModelProposer::new()))),
        (Some(lookup), false) => Some(Box::new(lookup)),
        (None, false) => None,
    };
    // nothing is proposed without a proposer, whatever the head's default asked for
    let num_draft_tokens = match proposer.is_some() {
        true => options.num_draft_tokens,
        false => 0,
    };
    // the model's own head costs a step little and holds most of the time: every step asks it
    let adaptive = options.adaptive.unwrap_or(!((proposes || drafts) && options.prompt_lookup.is_none()));
    let speculation = proposer.map(|proposer| Speculation {
        proposer,
        max_tokens: MAX_DRAFT_TOKENS as usize,
        step_tokens: options.draft_step_tokens,
        adaptive,
    });
    let disk = match &options.disk_cache {
        Some(dir) => Some(DiskTier::open(dir, options.disk_cache_limit as u64)?),
        None => None,
    };
    let budget = options.memory_budget.map(MemoryBudget::new);
    // the budget follows the system's memory pressure for as long as the server runs
    let _pressure = budget.as_ref().map(MemoryBudget::watch_system_pressure).transpose()?;
    let vision = vision.map(|(eyes, reader)| {
        let seen = MediaCache::new(options.image_cache.unwrap_or(0));
        let seen = match &budget {
            // asked for its memory after the batcher's cached prefixes: an image costs the tower
            Some(budget) => seen.with_budget(budget, "image embeddings").with_order(1),
            None => seen,
        };
        Vision { eyes, reader, seen }
    });
    // the hook's own tokens: as many as a step reads
    let constraints = Constraints::new(options.format_proposals, usize::MAX);
    let batcher = Batcher::spawn(
        &worker,
        model,
        BatcherOptions {
            hook: Some(Box::new(constraints.clone())),
            max_sequences: options.max_sequences,
            block_size: options.block_size,
            budget: budget.clone(),
            cache_limit: options.prefix_cache,
            snapshot_every: options.snapshot_every,
            snapshot_limit: options.snapshot_cache,
            step: options.step,
            alone: options.alone,
            prompt_share: options.prompt_share,
            kv_quantization: options.kv_quantization,
            key_quantization: options.key_quantization,
            fit_mlx_cache: options.mlx_cache_steps,
            fit_steps: options.fit_steps,
            step_reserve: options.step_reserve,
            exact_resume: options.exact_resume,
            point_spacing: options.point_spacing,
            together: options.together,
            disk: disk.clone(),
            speculation,
            ..Default::default()
        },
    )?;
    let name = options.name.clone().unwrap_or_else(|| {
        let model = options.model.canonicalize().unwrap_or(options.model.clone());
        // a directory by its whole name (`Qwen3.5-9B-4bit` has no extension), a file without its own
        let name = if model.is_dir() { model.file_name() } else { model.file_stem() };
        name.map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into())
    });
    if adapters.iter().any(|adapter| adapter.name == name) {
        return Err(format!("--lora-modules names an adapter {name}, which is the model's name").into());
    }
    let state = Arc::new(State {
        tables,
        batcher,
        block_size: options.block_size,
        turn_points: options.turn_points.unwrap_or(options.exact_resume),
        text,
        name,
        api_key: options.api_key.clone(),
        created: now(),
        budget,
        worker,
        vision,
        disk,
        num_draft_tokens,
        adapters,
        constraints,
    });
    let server = Server::http((options.host.as_str(), options.port)).map_err(|e| format!("listening: {e}"))?;
    // the port listened on: the one the system picked for `--port 0`
    let port = server.server_addr().to_ip().map_or(options.port, |address| address.port());
    let shown = |bytes: Option<usize>| bytes.map_or("off".to_string(), |b| format!("{:.1} GiB", b as f64 / GIB));
    for adapter in &state.adapters {
        eprintln!(
            "mlx-rt-serve: adapter {} from {} ({:.1} MiB)",
            adapter.name,
            adapter.dir.display(),
            adapter.bytes as f64 / (1 << 20) as f64
        );
    }
    eprintln!(
        "mlx-rt-serve: {} on http://{}:{} (memory budget {}, prefix cache {}, MLX's cache {}{})",
        state.name,
        options.host,
        port,
        shown(options.memory_budget),
        shown(options.prefix_cache),
        match options.mlx_cache_steps {
            true => format!("{} until fitted to the steps", shown(options.mlx_cache)),
            false => shown(options.mlx_cache),
        },
        match &options.disk_cache {
            Some(dir) => format!(", disk cache {} in {}", shown(Some(options.disk_cache_limit)), dir.display()),
            None => String::new(),
        }
    );
    while !STOP.load(Ordering::SeqCst) {
        // a request wakes this at once; the time is how often the signal's flag is looked at
        if let Some(request) = server.recv_timeout(Duration::from_millis(50))? {
            let state = state.clone();
            std::thread::spawn(move || handle(&state, request));
        }
    }
    eprintln!("mlx-rt-serve: stopped by a signal");
    // Without the destructors of the process's statics: the worker and the requests' threads are
    // still running, and MLX's device must not go away under them. The system takes the memory
    // and the socket back.
    // SAFETY: ends the process; nothing after it runs
    unsafe { _exit(0) }
}

fn json_response(status: u16, body: &Value) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_data(body.to_string().into_bytes())
        .with_status_code(status)
        .with_header(Header::from_bytes("Content-Type", "application/json").unwrap())
}

fn error_body(message: &str, kind: &str) -> Value {
    json!({"error": {"message": message, "type": kind}})
}

/// The line on standard error for an answer the server failed with: a 5xx, or `stream` for a
/// stream that ended with an error after its status line. The endpoint, the model (the one the
/// request chose, or the server's) and the error as MLX or the batcher gave it, its line breaks
/// written as `\n` to keep it one line; never the prompt, the messages or the output.
fn failed(endpoint: &str, status: &str, model: &str, message: &str) {
    let message = message.replace('\r', "\\r").replace('\n', "\\n");
    eprintln!("mlx-rt-serve: {endpoint} {status} ({model}): {message}");
}

/// The model a request names, and its adapter if it names one. With adapters loaded, a name that
/// is neither the model's nor an adapter's is answered as vLLM answers it: 404, with this body.
fn chosen(state: &State, body: &Value) -> Result<(String, Option<AdapterRef>), Value> {
    let asked = match body.get("model").and_then(Value::as_str) {
        Some(asked) if !state.adapters.is_empty() && asked != state.name => asked,
        _ => return Ok((state.name.clone(), None)),
    };
    match state.adapters.iter().find(|adapter| adapter.name == asked) {
        Some(adapter) => Ok((adapter.name.clone(), Some(adapter.adapter.clone()))),
        None => Err(json!({"error": {
            "message": format!("The model `{asked}` does not exist."),
            "type": "NotFoundError", "param": "model", "code": 404,
        }})),
    }
}

fn handle(state: &State, mut request: Request) {
    let url = request.url().split('?').next().unwrap_or("").to_string();
    let method = request.method().clone();
    let reply = |request: Request, status: u16, body: Value| {
        let _ = request.respond(json_response(status, &body));
    };
    if url != "/health" && !authorized(state, &request) {
        let body = error_body("a valid API key is needed: Authorization: Bearer <key>", "authentication_error");
        let response = json_response(401, &body).with_header(Header::from_bytes("WWW-Authenticate", "Bearer").unwrap());
        let _ = request.respond(response);
        return;
    }
    match (method, url.as_str()) {
        (Method::Get, "/health") => reply(request, 200, json!({"status": "ok"})),
        // the batcher's counters as of its last step (not an OpenAI endpoint)
        (Method::Get, "/v1/stats") => {
            let stats = state.batcher.stats();
            let held = state.constraints.counts();
            // answers held to a `response_format`: masks built and the time it took, rows
            // masked, the hook's time in all; of the answers' tokens those the grammar left no
            // choice of, in how many runs, and the longest; the tokens the hook proposed (the
            // only one left, one the answers before agreed on), and the proposed tokens the
            // grammar refused
            let format = json!({
                "masks": held.masks.load(Ordering::Relaxed),
                "mask_micros": held.mask_micros.load(Ordering::Relaxed),
                "masked_rows": held.rows.load(Ordering::Relaxed),
                "micros": held.micros.load(Ordering::Relaxed),
                "tokens": held.tokens.load(Ordering::Relaxed),
                "forced_tokens": held.forced.load(Ordering::Relaxed),
                "forced_runs": held.forced_runs.load(Ordering::Relaxed),
                "forced_longest": held.forced_longest.load(Ordering::Relaxed),
                "expected_forced": held.expected_forced.load(Ordering::Relaxed),
                "expected_agreed": held.expected_agreed.load(Ordering::Relaxed),
                "refused": held.refused.load(Ordering::Relaxed),
            });
            let mut counters = json!({
                "steps": stats.steps, "running": stats.running, "waiting": stats.waiting,
                "blocks": stats.blocks, "held_blocks": stats.held, "cached_blocks": stats.cached,
                "cached_tokens": stats.cached_tokens, "preempted": stats.preempted,
                "pool_bytes": stats.bytes, "block_size": state.block_size,
                "snapshots": stats.snapshots, "snapshot_bytes": stats.snapshot_bytes,
                "budget_bytes": state.budget.as_ref().map(MemoryBudget::limit),
                "budget_held_bytes": state.budget.as_ref().map(MemoryBudget::held),
                "mlx_active_bytes": memory::active().ok(), "mlx_cache_bytes": memory::cache().ok(),
                // the batcher starts MLX's peak again at every step it measures, and keeps
                // the largest
                "mlx_peak_bytes": memory::peak().ok().map(|peak| peak.max(stats.mlx_peak)),
                "step_bytes": stats.step_bytes, "prompt_token_bytes": stats.prompt_token_bytes,
                "decode_step_bytes": stats.decode_step_bytes, "checked_step_bytes": stats.checked_step_bytes,
                "prompt_step_bytes": stats.prompt_step_bytes,
                "lone_step_bytes": stats.lone_step_bytes, "mlx_cache_limit_bytes": stats.mlx_cache_limit,
                "fitted_steps": stats.fitted,
                // the adapters loaded beside the weights, and the bytes of their arrays
                // the row caches of a model's tables read by row: rows asked for that were in
                // them, rows read, and their memory when full
                "table_rows": table_use(&state.tables),
                "adapters": state.adapters.len(),
                "adapter_bytes": state.adapters.iter().map(|adapter| adapter.bytes).sum::<usize>(),
                // the disk tier (`--disk-cache`): its files; what was sent to it, dropped
                // unwritten and read back; what is on its way; the worker's time sending
                "disk_files": state.disk.as_ref().map(DiskTier::len),
                "disk_bytes": state.disk.as_ref().map(DiskTier::bytes),
                "disk_read_bytes": state.disk.as_ref().map(DiskTier::bytes_read),
                "spilled_blocks": stats.spilled_blocks, "spilled_snapshots": stats.spilled_snapshots,
                "unspilled": stats.unspilled, "restored_blocks": stats.restored_blocks,
                "spilling_bytes": stats.spilling_bytes,
                "spill_micros": stats.spill_micros, "spill_micros_max": stats.spill_micros_max,
                // speculative decoding: the steps of requests that read proposed tokens,
                // the tokens proposed and those accepted
                "verified": stats.verified, "proposed_tokens": stats.proposed,
                "accepted_tokens": stats.accepted,
            });
            // what the budget was counted for the steps, and what was given back for it
            counters["step_reserved_bytes"] = json!(stats.step_reserved);
            counters["step_reserve_short_bytes"] = json!(stats.step_reserve_short);
            // the steps that read prompts, their tokens and their time
            counters["prompt_steps"] = json!(stats.prompt_steps);
            counters["prompt_tokens"] = json!(stats.prompt_tokens);
            counters["prompt_micros"] = json!(stats.prompt_micros);
            counters["reclaimed_blocks"] = json!(stats.reclaimed_blocks);
            counters["reclaimed_snapshots"] = json!(stats.reclaimed_snapshots);
            counters["reclaimed_bytes"] = json!(stats.reclaimed_bytes);
            counters["format"] = format;
            // the checked steps by how many of their proposed tokens they took, and the time
            // spent asking for proposals
            let proposals = state.batcher.proposal_stats();
            counters["accepted_by"] = json!(proposals.accepted_by);
            counters["proposing_micros"] = json!(proposals.proposing_micros);
            reply(request, 200, counters)
        }
        // MLX's peak of active memory starts again from what is active now (not an OpenAI endpoint)
        (Method::Post, "/v1/stats/reset-peak") => match memory::reset_peak() {
            Ok(()) => {
                state.batcher.reset_peak();
                reply(request, 200, json!({"status": "ok"}))
            }
            Err(e) => {
                failed("/v1/stats/reset-peak", "500", &state.name, &e.to_string());
                reply(request, 500, error_body(&e.to_string(), "server_error"))
            }
        },
        // the model, and every adapter as a model whose parent it is
        (Method::Get, "/v1/models") => {
            let mut models =
                vec![json!({"id": state.name, "object": "model", "created": state.created, "owned_by": "mlx-rt"})];
            models.extend(state.adapters.iter().map(|adapter| {
                json!({
                    "id": adapter.name, "object": "model", "created": state.created, "owned_by": "mlx-rt",
                    "root": adapter.dir.to_string_lossy(), "parent": state.name,
                })
            }));
            reply(request, 200, json!({"object": "list", "data": models}))
        }
        (Method::Post, "/v1/completions") | (Method::Post, "/v1/chat/completions") | (Method::Post, "/tokenize") => {
            let mut text = String::new();
            if let Err(e) = request.as_reader().read_to_string(&mut text) {
                return reply(request, 400, error_body(&format!("reading the body: {e}"), "invalid_request_error"));
            }
            let body: Value = match serde_json::from_str(&text) {
                Ok(v) => v,
                Err(e) => {
                    return reply(
                        request,
                        400,
                        error_body(&format!("the body is not JSON: {e}"), "invalid_request_error"),
                    )
                }
            };
            // the model or adapter a generation names (404 for neither); the tokens of a prompt
            // do not depend on it
            let (model, adapter) = match url.as_str() {
                "/tokenize" => (state.name.clone(), None),
                _ => match chosen(state, &body) {
                    Ok(chosen) => chosen,
                    Err(body) => return reply(request, 404, body),
                },
            };
            // the prompt of a chat request, when it has `messages`; of a completion otherwise
            let chat = match url.as_str() {
                "/tokenize" => body.get("messages").is_some(),
                _ => url.ends_with("chat/completions"),
            };
            match prepare(state, &body, &text, chat) {
                Ok(job) if url == "/tokenize" => {
                    reply(request, 200, json!({"count": job.prompt.len(), "tokens": job.prompt}))
                }
                Ok(job) => generate(state, request, Job { model, adapter, ..job }),
                Err(e) => reply(request, 400, error_body(&e.to_string(), "invalid_request_error")),
            }
        }
        _ => reply(request, 404, error_body("not found", "not_found_error")),
    }
}

/// Whether a request may be served: no key was set, or it carries the key.
fn authorized(state: &State, request: &Request) -> bool {
    let Some(key) = &state.api_key else { return true };
    request.headers().iter().any(|header| {
        header.field.equiv("Authorization")
            && header.value.as_str().strip_prefix("Bearer ").is_some_and(|given| given.trim() == key)
    })
}

/// Images, each with the index in the prompt of its first soft token.
type Placed = Vec<(usize, PreparedImage)>;

/// A request read and checked, ready to be submitted.
struct Job {
    chat: bool,
    /// For a chat request whose answer starts with the model's reasoning or may: whether it
    /// does; the answer's reasoning then goes in `reasoning_content`, apart from its content
    reasoning: Option<bool>,
    /// For a chat request of a model whose calls of tools are read out of its answer: the
    /// request's `tools`
    tools: Option<Option<Json>>,
    stream: bool,
    /// The usage on a chunk of its own, after the one with the finish reason
    usage_chunk: bool,
    prompt: Vec<u32>,
    /// Positions of the prompt at which the batcher keeps a snapshot ([`Text::turn_points`])
    points: Vec<u32>,
    max_tokens: u32,
    stops: Vec<String>,
    sampling: Sampling,
    stop_ids: Vec<u32>,
    images: Placed,
    /// Tokens proposed for it at a step
    num_draft_tokens: u32,
    /// The name the request chose its model by, and the adapter if it is one's
    model: String,
    adapter: Option<AdapterRef>,
    /// What the answer is held to: the request's `response_format`
    format: Option<Format>,
}

/// The prompt with each image's placeholder replaced by its soft tokens between the begin and end
/// tokens, and each image with the index of its first soft token.
fn expand_images(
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

/// `text` is the body as it came: what goes to the chat template is read from it again with the
/// keys of its objects in their order.
fn prepare(state: &State, body: &Value, text: &str, chat: bool) -> Result<Job, Failure> {
    let mut images = Vec::new();
    let mut tools = None;
    let mut points = Vec::new();
    let prompt = if chat {
        let request = Json::parse(text)?;
        if state.text.is_qwen4() {
            tools = Some(request.get("tools").cloned());
        }
        let (prompt, urls) = state.text.request_prompt(&request)?;
        if urls.is_empty() {
            if state.turn_points {
                points = state.text.turn_points(&request, &prompt);
            }
            prompt
        } else {
            let vision = state.vision.as_ref().ok_or("the model reads no images")?;
            let mut read = Vec::with_capacity(urls.len());
            for url in &urls {
                read.push(vision.reader.prepare(&data_url(url)?)?);
            }
            let (prompt, placed) = expand_images(prompt, read, vision.reader.tokens())?;
            images = placed;
            prompt
        }
    } else {
        match body.get("prompt") {
            Some(Value::String(prompt)) => state.text.encode(prompt)?,
            Some(Value::Array(ids)) if ids.iter().all(Value::is_u64) => {
                ids.iter().map(|v| v.as_u64().unwrap() as u32).collect()
            }
            Some(Value::Array(list)) if list.len() == 1 && list[0].is_string() => {
                state.text.encode(list[0].as_str().unwrap())?
            }
            _ => return Err("`prompt` is a string or a list of token ids".into()),
        }
    };
    if prompt.is_empty() {
        return Err("the prompt is empty".into());
    }
    let number = |key: &str| body.get(key).and_then(Value::as_f64);
    let max_tokens = number("max_completion_tokens").or(number("max_tokens")).unwrap_or(256.0);
    if !(1.0..=1e6).contains(&max_tokens) {
        return Err("`max_tokens` is between 1 and 1000000".into());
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
    let ignore_eos = body.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false);
    let stop_ids = if ignore_eos { Vec::new() } else { state.text.stop_ids.clone() };
    let reasoning = (chat && state.text.is_qwen4()).then(|| state.text.opens_reasoning(&prompt));
    // a format is built once for the requests that ask for the same
    let schema = match body.get("response_format") {
        None | Some(Value::Null) => None,
        Some(format) => match format.get("type").and_then(Value::as_str) {
            Some("text") => None,
            Some("json_object") => {
                Some(("object".to_string(), state.constraints.schema("object", || Ok::<_, String>(Grammar::object()))?))
            }
            Some("json_schema") => {
                let schema =
                    format.pointer("/json_schema/schema").ok_or("`response_format.json_schema.schema` is missing")?;
                let build = || Grammar::from_schema(schema).map_err(|e| format!("`response_format`: {e}"));
                let key = format!("schema {schema}");
                let built = state.constraints.schema(&key, build)?;
                Some((key, built))
            }
            _ => return Err("`response_format.type` is `text`, `json_object` or `json_schema`".into()),
        },
    };
    let format = schema.map(|(key, schema)| Format {
        schema,
        after: state.text.closes_reasoning().filter(|_| reasoning == Some(true)),
        stops: stop_ids.clone(),
        compact: false,
        // the answers to one format tell the next what stands between its values
        task: state.constraints.task(&key),
    });
    Ok(Job {
        chat,
        reasoning,
        tools,
        stream: body.get("stream").and_then(Value::as_bool).unwrap_or(false),
        usage_chunk: body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false),
        prompt,
        points,
        max_tokens: max_tokens as u32,
        stops,
        sampling,
        stop_ids,
        images,
        num_draft_tokens: body
            .get("num_draft_tokens")
            .and_then(Value::as_u64)
            .map_or(state.num_draft_tokens, |n| (n as u32).min(state.num_draft_tokens)),
        model: state.name.clone(),
        adapter: None,
        format,
    })
}

fn usage(prompt: usize, completion: usize, cached: usize) -> Value {
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
    })
}

/// The use of the row caches of a model's tables: rows asked for that were in them, rows read,
/// and their memory when full.
fn table_use(tables: &qwen4::TableUse) -> Value {
    let used = tables.get();
    json!({
        "cached": used.iter().map(|used| used.hits).sum::<u64>(),
        "read": used.iter().map(|used| used.misses).sum::<u64>(),
        "cache_bytes": used.iter().map(|used| used.bytes).sum::<usize>(),
    })
}

/// One piece of output in the shape of the endpoint: a chunk when streaming, the whole answer
/// otherwise.
fn shaped(
    job: &Job,
    id: &str,
    (reasoning, piece): (&str, &str),
    calls: &[(usize, ToolCall)],
    finish: Option<&str>,
    usage: Option<Value>,
    stream: bool,
) -> Value {
    let created = now();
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
    let choice = match (job.chat, stream) {
        (true, true) => json!({"index": 0, "delta": said, "finish_reason": finish}),
        (true, false) => json!({"index": 0, "message": said, "finish_reason": finish}),
        (false, _) => json!({"index": 0, "text": piece, "finish_reason": finish, "logprobs": null}),
    };
    let object = match (job.chat, stream) {
        (true, true) => "chat.completion.chunk",
        (true, false) => "chat.completion",
        (false, _) => "text_completion",
    };
    let mut value = json!({"id": id, "object": object, "created": created, "model": job.model, "choices": [choice]});
    if let Some(usage) = usage {
        value["usage"] = usage;
    }
    value
}

/// The embeddings of an image, made on the batcher's worker and kept there, as a request's media.
fn media(state: &State, start: usize, image: PreparedImage) -> mlx_rt::Result<Media> {
    let vision = state.vision.as_ref().ok_or_else(|| Error::new("the model reads no images"))?;
    let hash = models::image_hash(&image);
    let len = image.soft_tokens as u32;
    let (places, bidirectional) = (image.places.clone(), vision.reader.bidirectional());
    let embeddings = match vision.seen.get(&hash) {
        Some(seen) => seen,
        None => {
            let eyes = vision.eyes.clone();
            let mut image = Some(image);
            let (embeddings, bytes) = state
                .worker
                .spawn_task(Priority::Normal, move |cx| {
                    let eyes = cx.borrow(&eyes)?;
                    let image = image.take().ok_or_else(|| Error::new("an image encoded twice"))?;
                    let embeddings = eyes.encode(&image)?;
                    drop(eyes);
                    // computed now: what is kept is the numbers, not a graph that holds the pixels
                    embeddings.eval()?;
                    let bytes = embeddings.len() * embeddings.dtype().map_or(4, |dtype| dtype.size());
                    Ok(Step::Done((cx.own(embeddings), bytes)))
                })
                .wait()?;
            vision.seen.insert(hash, embeddings.clone(), bytes);
            embeddings
        }
    };
    Ok(Media { hash, start: start as u32, len, embeddings, bidirectional, places })
}

/// How long a streamed answer waits for a token before it writes a comment to its client, to
/// find out whether the client is still there.
const STREAM_PROBE: Duration = Duration::from_secs(1);

fn generate(state: &State, request: Request, mut job: Job) {
    let endpoint = if job.chat { "/v1/chat/completions" } else { "/v1/completions" };
    let prompt_tokens = job.prompt.len();
    let mut submit = Generate::new(job.prompt.clone(), job.max_tokens);
    submit.sampling = job.sampling.clone();
    submit.stop = job.stop_ids.iter().map(|&id| vec![id]).collect();
    submit.priority = Priority::Normal;
    submit.speculate = job.num_draft_tokens;
    submit.adapter = job.adapter.clone();
    submit.snapshots = std::mem::take(&mut job.points);
    for (start, image) in std::mem::take(&mut job.images) {
        match media(state, start, image) {
            Ok(media) => submit.media.push(media),
            Err(e) => {
                failed(endpoint, "500", &job.model, &e.to_string());
                let _ = request.respond(json_response(500, &error_body(&e.to_string(), "server_error")));
                return;
            }
        }
    }
    let submitted = state.constraints.submit(&state.batcher, submit, job.format.take(), || state.text.token_bytes());
    // the answer is held to its format until this function returns
    let (mut generation, mut hold) = match submitted {
        Ok(g) => g,
        Err(e) => {
            failed(endpoint, "503", &job.model, &e.to_string());
            let _ = request.respond(json_response(503, &error_body(&e.to_string(), "server_error")));
            return;
        }
    };
    let id = format!("{}-{}", if job.chat { "chatcmpl" } else { "cmpl" }, generation.id());
    let mut detok = Detokenizer::new(job.stops.clone());
    let mut completion = 0usize;
    // the answer's reasoning apart from its content, where the model writes one
    let mut split = job.reasoning.map(Reasoning::new);
    // the calls of tools the model writes in its content, apart from the content
    let mut tools = job.tools.take().map(|tools| ToolCalls::new(tools.as_ref()));
    let mut called = 0usize;
    let mut cut = move |piece: String, last: bool| -> (String, String, Vec<(usize, ToolCall)>) {
        let (mut reasoning, mut content) = match split.as_mut() {
            Some(split) => split.push(&piece),
            None => (String::new(), piece),
        };
        if let (Some(split), true) = (split.as_mut(), last) {
            let rest = split.finish();
            reasoning.push_str(&rest.0);
            content.push_str(&rest.1);
        }
        let Some(tools) = tools.as_mut() else { return (reasoning, content, Vec::new()) };
        let (mut text, mut calls) = tools.push(&content);
        if last {
            let rest = tools.finish();
            text.push_str(&rest.0);
            calls.extend(rest.1);
        }
        let calls: Vec<(usize, ToolCall)> = calls.into_iter().enumerate().map(|(i, call)| (called + i, call)).collect();
        called += calls.len();
        (reasoning, text, calls)
    };

    // an answer held to a format, ended by the server where nothing can follow it
    let mut ended = false;
    if !job.stream {
        let (mut thought, mut out, mut calls) = (String::new(), String::new(), Vec::new());
        let mut add = |(reasoning, content, called): (String, String, Vec<(usize, ToolCall)>)| {
            thought.push_str(&reasoning);
            out.push_str(&content);
            calls.extend(called);
        };
        let mut failure = None;
        for token in generation.by_ref() {
            match token {
                Ok(token) => {
                    if hold.as_mut().is_some_and(|hold| hold.ended_before(token)) {
                        ended = true;
                        break;
                    }
                    completion += 1;
                    if job.stop_ids.contains(&token) {
                        continue;
                    }
                    match detok.push(&state.text, token) {
                        Ok(piece) => add(cut(piece, false)),
                        Err(e) => failure = Some(e.to_string()),
                    }
                    if detok.stopped || failure.is_some() {
                        break;
                    }
                }
                Err(e) => {
                    failure = Some(e.to_string());
                    break;
                }
            }
        }
        if let Some(message) = failure {
            failed(endpoint, "500", &job.model, &message);
            let _ = request.respond(json_response(500, &error_body(&message, "server_error")));
            return;
        }
        add(cut(detok.finish(&state.text).unwrap_or_default(), true));
        let finish =
            if ended || detok.stopped || generation.finish() == Some(&Finish::Stop) { "stop" } else { "length" };
        let finish = if finish == "stop" && !calls.is_empty() { "tool_calls" } else { finish };
        let cached = generation.cached().unwrap_or(0);
        let usage = usage(prompt_tokens, completion, cached);
        let body = shaped(&job, &id, (&thought, &out), &calls, Some(finish), Some(usage), false);
        let _ = request.respond(json_response(200, &body));
        return;
    }

    // Server-sent events, written on the connection itself in chunks (chunked transfer encoding),
    // one per event, flushed at once; a write that fails (the client went away) ends the request
    let writer = std::cell::RefCell::new(request.into_writer());
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    let chunk = |data: &[u8]| -> bool {
        let mut writer = writer.borrow_mut();
        let framed = [format!("{:x}\r\n", data.len()).as_bytes(), data, b"\r\n"].concat();
        writer.write_all(&framed).and_then(|_| writer.flush()).is_ok()
    };
    if writer.borrow_mut().write_all(head.as_bytes()).is_err() || writer.borrow_mut().flush().is_err() {
        return;
    }
    let send = |value: &Value| -> bool { chunk(format!("data: {value}\n\n").as_bytes()) };
    if job.chat && !send(&shaped(&job, &id, ("", ""), &[], None, None, true)) {
        return;
    }
    let mut failure = None;
    let mut any_calls = false;
    loop {
        let token = match generation.next_within(STREAM_PROBE) {
            Ok(Next::Token(token)) => Ok(token),
            Ok(Next::Ended) => break,
            Ok(Next::Pending) => {
                // no token for a while (a long prompt is being read): a comment, which a client
                // of server-sent events skips, tells whether the client is still there
                if !chunk(b": waiting\n\n") {
                    return; // the generation is dropped: the batcher cancels it
                }
                continue;
            }
            Err(e) => Err(e),
        };
        match token {
            Ok(token) => {
                if hold.as_mut().is_some_and(|hold| hold.ended_before(token)) {
                    ended = true;
                    break;
                }
                completion += 1;
                if job.stop_ids.contains(&token) {
                    continue;
                }
                let piece = match detok.push(&state.text, token) {
                    Ok(piece) => piece,
                    Err(e) => {
                        failure = Some(e.to_string());
                        break;
                    }
                };
                // a chunk per token, even an empty one, so that clients count tokens as they come
                let (reasoning, piece, calls) = cut(piece, false);
                any_calls |= !calls.is_empty();
                if !send(&shaped(&job, &id, (&reasoning, &piece), &calls, None, None, true)) {
                    return; // the generation is dropped: the batcher cancels it
                }
                if detok.stopped {
                    break;
                }
            }
            Err(e) => {
                failure = Some(e.to_string());
                break;
            }
        }
    }
    if let Some(message) = failure {
        failed(endpoint, "stream", &job.model, &message);
        if send(&error_body(&message, "server_error")) {
            chunk(b"");
        }
        return;
    }
    let (reasoning, rest, calls) = cut(detok.finish(&state.text).unwrap_or_default(), true);
    any_calls |= !calls.is_empty();
    let rest = (reasoning.as_str(), rest.as_str());
    let finish = if ended || detok.stopped || generation.finish() == Some(&Finish::Stop) { "stop" } else { "length" };
    let finish = if finish == "stop" && any_calls { "tool_calls" } else { finish };
    let cached = generation.cached().unwrap_or(0);
    let usage = usage(prompt_tokens, completion, cached);
    let sent = if job.usage_chunk {
        // as the OpenAI interface has it with `include_usage`: the usage alone, with no choices
        let mut alone = shaped(&job, &id, ("", ""), &[], None, Some(usage), true);
        alone["choices"] = json!([]);
        send(&shaped(&job, &id, rest, &calls, Some(finish), None, true)) && send(&alone)
    } else {
        send(&shaped(&job, &id, rest, &calls, Some(finish), Some(usage), true))
    };
    if sent && chunk(b"data: [DONE]\n\n") {
        // the last chunk: an empty one
        chunk(b"");
    }
}
