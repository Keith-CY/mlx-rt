//! An OpenAI-compatible local server on the library's batcher ([`mlx_rt::serve`]): what an engine
//! built on mlx-rt looks like, and the reference engine of the benchmarks (`tools/bench`).
//!
//! ```text
//! mlx-rt-serve --model <directory> [--host 127.0.0.1] [--port 8080] [--name <model id>]
//!              [--api-key <key>] [--max-sequences 16] [--block-size 32]
//!              [--memory-budget <GiB>] [--prefix-cache <GiB>] [--mlx-cache steps]
//!              [--snapshot-every 16] [--snapshot-cache <GiB>] [--step-ms 300]
//!              [--alone-step-ms 1000] [--prompt-share even] [--together-ms 20] [--kv-bits 8|4]
//!              [--kv-group-size 64] [--key-bits 8|4] [--disk-cache <directory>]
//!              [--disk-cache-limit 16] [--lora-modules <name>=<directory> ...]
//!              [--draft-model <directory>] [--prompt-lookup on] [--num-draft-tokens <n>]
//!              [--prompt-lookup-max 3] [--prompt-lookup-min 3] [--draft-step-tokens 32]
//!              [--speculation adaptive|always]
//! ```
//!
//! The model directory is a checkpoint in MLX's format: `config.json`, the `.safetensors` files,
//! `tokenizer.json` and `tokenizer_config.json`. Its `model_type` picks the model: Qwen3.5
//! (`mlx-community/Qwen3.5-9B-4bit` and its siblings), or Gemma 4 (`gemma4`, such as
//! `mlx-community/gemma-4-26b-a4b-it-4bit`, with its vision tower; `processor_config.json` says
//! how images are prepared). `--model` may instead be one `.safetensors` file whose metadata has
//! the configuration (the small test models of `examples/qwen35/tests/reference` and
//! `examples/gemma4/tests/reference`), with `--tokenizer <directory>` for the text files.
//!
//! Memory: the weights, the KV pools, the cached prefixes and the snapshots of state are counted
//! in a [`MemoryBudget`] of `--memory-budget` GiB, by default the working set the GPU recommends
//! (about two thirds to three quarters of the machine's memory), which follows the system's
//! memory pressure; `off` sets none. Of it, at most `--prefix-cache` GiB (by default a 32nd of
//! the budget) is kept for later requests: blocks of finished requests and snapshots of the
//! state, the least recently used given back first; `off` keeps them until the budget needs
//! them. `--snapshot-every` is the batcher's [`BatcherOptions::snapshot_every`]: the blocks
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
//! `--fit-steps off` lets a step read its full share of prompt tokens even when the budget has
//! less room left than it needs ([`BatcherOptions::fit_steps`], on by default).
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
//! to: free text can part from the answer without it there (docs/bench.md). `--draft-model
//! <directory>` proposes with a second, smaller checkpoint of the same vocabulary, loaded
//! beside the model (mlx-lm's `--draft-model`); `--prompt-lookup on` proposes what followed the
//! last `--prompt-lookup-max` (3) down to `--prompt-lookup-min` (3) tokens where they occurred
//! earlier in the request's own prompt and output, without a second model; one or the other.
//! `--num-draft-tokens` is how many tokens are proposed for a request at a step (mlx-lm's name;
//! 3 by default with a draft model, 10 with prompt lookup, 16 at most), which a request may
//! lower, or set to 0 for none, with `num_draft_tokens` in its body. `--draft-step-tokens` (32)
//! bounds the proposed tokens of one step over all requests. The draft model's forward passes
//! run inside the batcher's steps: every request waits for them. `--speculation adaptive` (the
//! default) asks for proposals only where they are expected to pay, from the measured cost of
//! steps and the share of each request's proposed tokens accepted lately, and never so that
//! another request's tokens come more slowly ([`Speculation::adaptive`]); `always` asks every
//! step for as many as allowed. A request with an adapter is speculated the same way, its
//! proposed tokens read with its adapter; a draft model proposes without one.
//!
//! `--step-ms` is the time a step that reads prompts aims at (the batcher's
//! [`ChunkSize::Target`]): what a decoding sequence waits for its next token while prompts are
//! read beside it. `--alone-step-ms` is the time a step aims at while one request is all there is
//! and it is reading its prompt ([`BatcherOptions::alone`]): what a request that comes during it
//! waits before its own prompt is looked at; 0 for `--step-ms` there too. `--prompt-share` is how
//! the prompt tokens of a step are shared among the prompts waiting together
//! ([`BatcherOptions::prompt_share`]): `even` (the default) or `shortest` (the shortest rest
//! first). `--together-ms` is how close in time prompts submitted together are, to finish together
//! ([`BatcherOptions::together`]; 0 for none).
//!
//! `--name` (or `--served-model-name`) is the id `/v1/models` lists and responses carry. With
//! `--api-key`, every endpoint but `/health` answers 401 unless the request has `Authorization:
//! Bearer <key>`. A line on standard error says when the server listens (`mlx-rt-serve: <name> on
//! http://<host>:<port> ...`): the model is loaded by then. SIGTERM and SIGINT end the process with
//! status 0; requests that are running are cut off.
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
//! `/v1/completions` is a string or a list of token ids. A client that goes away ends its request.
//!
//! Chat messages go to the model's own template as mlx-lm's server gives them to it (see
//! `text.rs`): system messages, earlier turns, assistant messages with `tool_calls` (their
//! `arguments` a string of JSON, as the OpenAI interface has them, or an object) and `tool`
//! messages, and the request's `tools`. What the model answers is sent as it wrote it: a tool
//! call is text in `content`, in the model's own format.
//!
//! Images, for a model with a vision tower: a chat message's `content` may be a list of parts,
//! `{"type": "text", "text": ...}` and `{"type": "image_url", "image_url": {"url": ...}}` with a
//! `data:` URL of a PNG or JPEG file, in the order the template is to show them. Each image is
//! read and resized as mlx-vlm does it ([`gemma4::image`]), its placeholder in the prompt becomes
//! the image's soft tokens between the begin and end tokens, and its embeddings, made on the
//! batcher's worker, go with the request: the image's tokens see each other, and its blocks are
//! named by a hash of its pixels.
//!
//! What is not here: loading and unloading adapters while the server runs (the library does it:
//! [`mlx_rt::lora::AdapterSet`]); the model's tool calls read into `tool_calls` of the response,
//! `tool_choice` and structured output (`tools` and earlier calls are only shown to the model);
//! `n` > 1; log probabilities; images by `http` URL or file path; audio and video.
mod models;
mod text;

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use gemma4::image::{ImageOptions, Prepared};
use gemma4::vision::VisionConfig;
use mlx_rt::lora::AdapterRef;
use mlx_rt::serve::{
    BatchHandle, Batcher, BatcherOptions, DiskTier, Draft, DraftOptions, Finish, Media, MemoryBudget, PromptLookup,
    PromptShare, Request as Generate, Sampling, Speculation,
};
use mlx_rt::{memory, ChunkSize, Error, Owned, Priority, Quantization, Step, Worker};
use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server};

use crate::models::{Eyes, Loaded};
use crate::text::{Detokenizer, Failure, Json, Text};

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
    /// Bytes of MLX's cache of free buffers; `None` for MLX's default (its memory limit)
    mlx_cache: Option<usize>,
    /// MLX's cache bounded by what the batcher's steps need (`--mlx-cache steps`, the default)
    mlx_cache_steps: bool,
    /// Prompt steps cut to what the budget has left
    fit_steps: bool,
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
    /// The checkpoint of a draft model that proposes tokens
    draft_model: Option<PathBuf>,
    /// Tokens proposed from the request's own tokens, by its last `max` down to `min` tokens
    prompt_lookup: Option<PromptLookup>,
    /// Tokens proposed for a request at a step
    num_draft_tokens: u32,
    /// Tokens proposed at a step over all requests
    draft_step_tokens: usize,
    /// Proposals only where they pay ([`Speculation::adaptive`])
    adaptive: bool,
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
        mlx_cache: None,
        mlx_cache_steps: true,
        fit_steps: true,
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
        draft_model: None,
        prompt_lookup: None,
        num_draft_tokens: 0,
        draft_step_tokens: 32,
        adaptive: true,
        adapters: Vec::new(),
    };
    let (mut lookup, mut lookup_sizes, mut draft_tokens) = (false, PromptLookup::default(), None);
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
            "--prefix-cache" => prefix = Some(gib(&flag, &value()?)?),
            "--mlx-cache" => match value()?.as_str() {
                // a 32nd of the budget until a step has been measured
                "steps" => parsed.mlx_cache_steps = true,
                given => {
                    parsed.mlx_cache_steps = false;
                    mlx_cache = Some(gib(&flag, given)?);
                }
            },
            "--fit-steps" => {
                parsed.fit_steps = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err("--fit-steps is on or off".into()),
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
            "--draft-model" => parsed.draft_model = Some(PathBuf::from(value()?)),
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
                "adaptive" => parsed.adaptive = true,
                "always" => parsed.adaptive = false,
                _ => return Err("--speculation is adaptive or always".into()),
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
    if lookup && parsed.draft_model.is_some() {
        return Err("--draft-model and --prompt-lookup on are not combined".into());
    }
    if lookup {
        if lookup_sizes.min_ngram == 0 || lookup_sizes.min_ngram > lookup_sizes.max_ngram {
            return Err("--prompt-lookup-min is between 1 and --prompt-lookup-max".into());
        }
        parsed.prompt_lookup = Some(lookup_sizes);
    }
    // mlx-lm's default with a draft model; the prompt lookup's own
    parsed.num_draft_tokens = draft_tokens.unwrap_or(if lookup { 10 } else { 3 }).min(MAX_DRAFT_TOKENS);
    if !lookup && parsed.draft_model.is_none() {
        parsed.num_draft_tokens = 0;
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

/// The vision tower on the worker, and what is needed of it elsewhere.
struct Vision {
    eyes: Owned<Eyes>,
    config: VisionConfig,
    options: ImageOptions,
}

struct State {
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
    adapters: Vec<Loaded>,
}

/// The size of the vocabulary a checkpoint directory's `config.json` gives, if it does.
fn vocabulary(dir: &std::path::Path) -> Option<u64> {
    let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
    config["text_config"]["vocab_size"].as_u64().or(config["vocab_size"].as_u64())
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
    let loaded = worker
        .spawn_task(Priority::Normal, move |cx| {
            let (served, eyes, adapters) = models::load(&path, &adapter_dirs)?;
            let vision = eyes.map(|eyes| {
                let (config, options) = (eyes.vision.config.clone(), eyes.options.clone());
                Vision { eyes: cx.own(eyes), config, options }
            });
            Ok(Step::Done((cx.own(served), vision, adapters)))
        })
        .wait();
    // the tokenizer's failure first, as when it was read first
    let text = text.join().map_err(|_| "the tokenizer's thread panicked")??;
    let (model, vision, adapters) = loaded?;
    let budget = options.memory_budget.map(MemoryBudget::new);
    let speculation = match (&options.draft_model, &options.prompt_lookup) {
        (Some(dir), _) => {
            // a draft model picks tokens of its own vocabulary: it has to be the model's
            if let (Some(model), Some(draft)) = (vocabulary(&options.model), vocabulary(dir)) {
                if model != draft {
                    return Err(format!("the draft model has a vocabulary of {draft} tokens, the model {model}").into());
                }
            }
            let path = dir.clone();
            let draft = worker
                .spawn_task(Priority::Normal, move |cx| Ok(Step::Done(cx.own(models::load(&path, &[])?.0))))
                .wait()?;
            let draft_options = DraftOptions {
                block_size: options.block_size,
                max_sequences: options.max_sequences,
                budget: budget.clone(),
                ..DraftOptions::default()
            };
            Some(Speculation::new(Draft::new(draft, draft_options)))
        }
        (None, Some(lookup)) => Some(Speculation::new(lookup.clone())),
        (None, None) => None,
    }
    .map(|speculation| Speculation {
        max_tokens: MAX_DRAFT_TOKENS as usize,
        step_tokens: options.draft_step_tokens,
        adaptive: options.adaptive,
        ..speculation
    });
    let disk = match &options.disk_cache {
        Some(dir) => Some(DiskTier::open(dir, options.disk_cache_limit as u64)?),
        None => None,
    };
    // the budget follows the system's memory pressure for as long as the server runs
    let _pressure = budget.as_ref().map(MemoryBudget::watch_system_pressure).transpose()?;
    let batcher = Batcher::spawn(
        &worker,
        model,
        BatcherOptions {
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
        batcher,
        block_size: options.block_size,
        text,
        name,
        api_key: options.api_key.clone(),
        created: now(),
        budget,
        worker,
        vision,
        disk,
        num_draft_tokens: options.num_draft_tokens,
        adapters,
    });
    let server = Server::http((options.host.as_str(), options.port)).map_err(|e| format!("listening: {e}"))?;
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
        options.port,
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
            reply(
                request,
                200,
                json!({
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
                    "decode_step_bytes": stats.decode_step_bytes, "prompt_step_bytes": stats.prompt_step_bytes,
                    "lone_step_bytes": stats.lone_step_bytes, "mlx_cache_limit_bytes": stats.mlx_cache_limit,
                    "fitted_steps": stats.fitted,
                    // the adapters loaded beside the weights, and the bytes of their arrays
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
                }),
            )
        }
        // MLX's peak of active memory starts again from what is active now (not an OpenAI endpoint)
        (Method::Post, "/v1/stats/reset-peak") => match memory::reset_peak() {
            Ok(()) => {
                state.batcher.reset_peak();
                reply(request, 200, json!({"status": "ok"}))
            }
            Err(e) => reply(request, 500, error_body(&e.to_string(), "server_error")),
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
type Placed = Vec<(usize, Prepared)>;

/// A request read and checked, ready to be submitted.
struct Job {
    chat: bool,
    stream: bool,
    /// The usage on a chunk of its own, after the one with the finish reason
    usage_chunk: bool,
    prompt: Vec<u32>,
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
}

/// The messages with every `image_url` part made an `image` part, as chat templates take them,
/// and the URLs of the images in order.
fn image_parts(messages: &Json) -> Result<(Json, Vec<String>), Failure> {
    let mut urls = Vec::new();
    let mut messages = messages.clone();
    for message in messages.as_array_mut().ok_or("`messages` is a list")? {
        let Some(parts) = message.get_mut("content").and_then(Json::as_array_mut) else { continue };
        for part in parts {
            match part.get("type").and_then(Json::as_str) {
                Some("text") | Some("image") => {}
                Some("image_url") => {
                    let url = match part.get("image_url") {
                        Some(Json::String(url)) => Some(url.as_str()),
                        Some(entry) => entry.get("url").and_then(Json::as_str),
                        None => None,
                    };
                    urls.push(url.ok_or("an `image_url` part without a URL")?.to_string());
                    *part = Json::Object(vec![("type".to_string(), Json::String("image".to_string()))]);
                }
                other => return Err(format!("a content part of type {other:?}: text and image_url are read").into()),
            }
        }
    }
    Ok((messages, urls))
}

/// The bytes of a `data:` URL.
fn data_url(url: &str) -> Result<Vec<u8>, Failure> {
    let rest = url.strip_prefix("data:").ok_or("images are read from data: URLs only")?;
    let (kind, data) = rest.split_once(',').ok_or("a data: URL without a comma")?;
    if !kind.ends_with(";base64") {
        return Err("a data: URL that is not base64".into());
    }
    base64(data).ok_or_else(|| "a data: URL that is not valid base64".into())
}

/// Standard base64, padded or not, spaces and line breaks ignored.
fn base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut bits, mut count) = (0u32, 0);
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        bits = (bits << 6) | value as u32;
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    Some(out)
}

/// The prompt with each image's placeholder replaced by its soft tokens between the begin and end
/// tokens, and each image with the index of its first soft token.
fn expand_images(
    prompt: Vec<u32>,
    images: Vec<Prepared>,
    config: &VisionConfig,
) -> Result<(Vec<u32>, Placed), Failure> {
    let placeholders = prompt.iter().filter(|&&id| id == config.image_token).count();
    if placeholders != images.len() {
        return Err(format!("{} images and {placeholders} places for them in the prompt", images.len()).into());
    }
    let mut images = images.into_iter();
    let mut expanded = Vec::with_capacity(prompt.len());
    let mut placed = Vec::new();
    for id in prompt {
        if id != config.image_token {
            expanded.push(id);
            continue;
        }
        let image = images.next().ok_or("more places than images")?;
        expanded.push(config.begin_image_token);
        let soft_tokens = image.soft_tokens;
        placed.push((expanded.len(), image));
        expanded.extend(std::iter::repeat_n(config.image_token, soft_tokens));
        expanded.push(config.end_image_token);
    }
    Ok((expanded, placed))
}

/// `text` is the body as it came: what goes to the chat template is read from it again with the
/// keys of its objects in their order.
fn prepare(state: &State, body: &Value, text: &str, chat: bool) -> Result<Job, Failure> {
    let mut images = Vec::new();
    let prompt = if chat {
        let ordered = Json::parse(text)?;
        let messages = ordered.get("messages").ok_or("`messages` is needed")?;
        let (mut messages, urls) = image_parts(messages)?;
        text::template_messages(&mut messages)?;
        let prompt = state.text.chat_prompt(&messages, ordered.get("tools"), ordered.get("chat_template_kwargs"))?;
        let prompt = state.text.encode(&prompt)?;
        if urls.is_empty() {
            prompt
        } else {
            let vision = state.vision.as_ref().ok_or("the model reads no images")?;
            let mut read = Vec::with_capacity(urls.len());
            for url in &urls {
                let image = gemma4::image::decode(&data_url(url)?)?;
                read.push(gemma4::image::prepare(&image, &vision.options)?);
            }
            let (prompt, placed) = expand_images(prompt, read, &vision.config)?;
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
    Ok(Job {
        chat,
        stream: body.get("stream").and_then(Value::as_bool).unwrap_or(false),
        usage_chunk: body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false),
        prompt,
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

/// One piece of output in the shape of the endpoint: a chunk when streaming, the whole answer
/// otherwise.
fn shaped(job: &Job, id: &str, piece: &str, finish: Option<&str>, usage: Option<Value>, stream: bool) -> Value {
    let created = now();
    let choice = match (job.chat, stream) {
        (true, true) => json!({"index": 0, "delta": {"role": "assistant", "content": piece}, "finish_reason": finish}),
        (true, false) => {
            json!({"index": 0, "message": {"role": "assistant", "content": piece}, "finish_reason": finish})
        }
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
fn media(state: &State, start: usize, image: Prepared) -> mlx_rt::Result<Media> {
    let vision = state.vision.as_ref().ok_or_else(|| Error::new("the model reads no images"))?;
    let hash = models::image_hash(&image);
    let len = image.soft_tokens as u32;
    let eyes = vision.eyes.clone();
    let mut image = Some(image);
    let embeddings = state
        .worker
        .spawn_task(Priority::Normal, move |cx| {
            let eyes = cx.borrow(&eyes)?;
            let image = image.take().ok_or_else(|| Error::new("an image encoded twice"))?;
            let embeddings = models::encode(&eyes, &image)?;
            drop(eyes);
            Ok(Step::Done(cx.own(embeddings)))
        })
        .wait()?;
    Ok(Media { hash, start: start as u32, len, embeddings, bidirectional: true })
}

fn generate(state: &State, request: Request, mut job: Job) {
    let prompt_tokens = job.prompt.len();
    let mut submit = Generate::new(job.prompt.clone(), job.max_tokens);
    submit.sampling = job.sampling.clone();
    submit.stop = job.stop_ids.iter().map(|&id| vec![id]).collect();
    submit.priority = Priority::Normal;
    submit.speculate = job.num_draft_tokens;
    submit.adapter = job.adapter.clone();
    for (start, image) in std::mem::take(&mut job.images) {
        match media(state, start, image) {
            Ok(media) => submit.media.push(media),
            Err(e) => {
                let _ = request.respond(json_response(500, &error_body(&e.to_string(), "server_error")));
                return;
            }
        }
    }
    let mut generation = match state.batcher.submit(submit) {
        Ok(g) => g,
        Err(e) => {
            let _ = request.respond(json_response(503, &error_body(&e.to_string(), "server_error")));
            return;
        }
    };
    let id = format!("{}-{}", if job.chat { "chatcmpl" } else { "cmpl" }, generation.id());
    let mut detok = Detokenizer::new(job.stops.clone());
    let mut completion = 0usize;

    if !job.stream {
        let mut out = String::new();
        let mut failure = None;
        for token in generation.by_ref() {
            match token {
                Ok(token) => {
                    completion += 1;
                    if job.stop_ids.contains(&token) {
                        continue;
                    }
                    match detok.push(&state.text, token) {
                        Ok(piece) => out.push_str(&piece),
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
            let _ = request.respond(json_response(500, &error_body(&message, "server_error")));
            return;
        }
        out.push_str(&detok.finish(&state.text).unwrap_or_default());
        let finish = if detok.stopped || generation.finish() == Some(&Finish::Stop) { "stop" } else { "length" };
        let cached = generation.cached().unwrap_or(0);
        let body = shaped(&job, &id, &out, Some(finish), Some(usage(prompt_tokens, completion, cached)), false);
        let _ = request.respond(json_response(200, &body));
        return;
    }

    // Server-sent events, written on the connection itself in chunks (chunked transfer encoding),
    // one per event, flushed at once; a write that fails (the client went away) ends the request
    let mut writer = request.into_writer();
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    if writer.write_all(head.as_bytes()).and_then(|_| writer.flush()).is_err() {
        return;
    }
    let mut chunk = move |data: &[u8]| -> bool {
        let framed = [format!("{:x}\r\n", data.len()).as_bytes(), data, b"\r\n"].concat();
        writer.write_all(&framed).and_then(|_| writer.flush()).is_ok()
    };
    let mut send = |value: &Value| -> bool { chunk(format!("data: {value}\n\n").as_bytes()) };
    if job.chat && !send(&shaped(&job, &id, "", None, None, true)) {
        return;
    }
    let mut failed = None;
    for token in generation.by_ref() {
        match token {
            Ok(token) => {
                completion += 1;
                if job.stop_ids.contains(&token) {
                    continue;
                }
                let piece = match detok.push(&state.text, token) {
                    Ok(piece) => piece,
                    Err(e) => {
                        failed = Some(e.to_string());
                        break;
                    }
                };
                // a chunk per token, even an empty one, so that clients count tokens as they come
                if !send(&shaped(&job, &id, &piece, None, None, true)) {
                    return; // the generation is dropped: the batcher cancels it
                }
                if detok.stopped {
                    break;
                }
            }
            Err(e) => {
                failed = Some(e.to_string());
                break;
            }
        }
    }
    if let Some(message) = failed {
        if send(&error_body(&message, "server_error")) {
            chunk(b"");
        }
        return;
    }
    let rest = detok.finish(&state.text).unwrap_or_default();
    let finish = if detok.stopped || generation.finish() == Some(&Finish::Stop) { "stop" } else { "length" };
    let cached = generation.cached().unwrap_or(0);
    let usage = usage(prompt_tokens, completion, cached);
    let sent = if job.usage_chunk {
        // as the OpenAI interface has it with `include_usage`: the usage alone, with no choices
        let mut alone = shaped(&job, &id, "", None, Some(usage), true);
        alone["choices"] = json!([]);
        send(&shaped(&job, &id, &rest, Some(finish), None, true)) && send(&alone)
    } else {
        send(&shaped(&job, &id, &rest, Some(finish), Some(usage), true))
    };
    if sent && chunk(b"data: [DONE]\n\n") {
        // the last chunk: an empty one
        chunk(b"");
    }
}
