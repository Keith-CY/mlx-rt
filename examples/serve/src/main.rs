//! An OpenAI-compatible local server on the library's batcher ([`mlx_rt::serve`]): what an engine
//! built on mlx-rt looks like, and the reference engine of the benchmarks (`tools/bench`).
//! The endpoints are those of `mlx-rt-server` ([`mlx_rt_server`]); what is here is the command
//! line, the model and its batcher, and the counters of `/v1/stats`.
//!
//! ```text
//! mlx-rt-serve --model <directory> [--tokenizer <directory>] [--host 127.0.0.1] [--port 8080]
//!              [--name | --served-model-name <model id>]
//!              [--api-key <key>] [--max-sequences 16] [--block-size 32]
//!              [--memory-budget <GiB>] [--fit-weights off] [--fit-steps off] [--prefix-cache <GiB>]
//!              [--mlx-cache steps]
//!              [--prompt-mlx-cache off] [--decode-buffer-mb off]
//!              [--step-reserve off] [--exact-resume off] [--turn-points on|off]
//!              [--point-spacing 0] [--image-cache 0.125]
//!              [--snapshot-every off] [--snapshot-cache <GiB>] [--step-ms 300]
//!              [--step-tokens <n>] [--alone-step-ms <ms>] [--alone-step-tokens 512-2048]
//!              [--fit-prompt-tokens <n> --fit-memory <GiB>]
//!              [--prompt-share even] [--together-ms 20] [--keep-alive-ms 1000]
//!              [--keep-alive-for-s 60] [--kv-bits 8|4] [--kv-group-size 64] [--key-bits 8|4]
//!              [--disk-cache <directory>]
//!              [--disk-cache-limit 16] [--disk-cache-write-budget <GiB>[/<hours>]]
//!              [--lora-modules <name>=<directory> ...]
//!              [--prompt-lookup on] [--num-draft-tokens 10] [--prompt-lookup-max 3]
//!              [--prompt-lookup-min 3] [--draft-step-tokens 32]
//!              [--copy on|off] [--copy-match 12] [--copy-first 8] [--copy-tokens 16]
//!              [--speculation adaptive|always] [--mtp on|off] [--mtp-floor 0]
//!              [--mtp-further-from 0.7] [--mtp-further-among 1] [--mtp-rows all]
//!              [--format-proposals on|off]
//!              [--draft-model <directory>] [--drafter mtp|dflash2|both] [--draft-floor 0.15]
//!              [--draft-rest 0.7] [--draft-bits 8|4|0]
//!              [--table-records <file>] [--table-cache-rows 2097152] [--table-file-cache off]
//!              [--embedding-in-files on]
//!              [--experts-dir <directory>] [--experts-limit <GiB>]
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
//! `--snapshot-every <blocks>` keeps a snapshot of the state every that many blocks inside a
//! prompt as well ([`BatcherOptions::snapshot_every`]); by default (`off`) the snapshots are those
//! at the ends of prompts and at the turn points (`--turn-points`, below). A snapshot inside a
//! piece of a prompt splits the piece's recurrence there, which made a prompt of 20k tokens slower
//! to read, and those inside a prompt are the first to go when the prefix cache is full, so that
//! a later request seldom found them (docs/bench.md). With `--disk-cache` the default is the
//! batcher's, every 16 blocks: what leaves memory goes to the files, and a prompt that shares
//! only the start of one there resumes from them.
//! `--snapshot-cache` bounds the snapshots alone, those of running requests' prompts included
//! ([`BatcherOptions::snapshot_limit`]; a snapshot of Qwen3.5-9B is 50 MiB, and under one, `0`
//! for instance, none are taken); `off`, the default, leaves them to `--prefix-cache`.
//!
//! MLX keeps the buffers of finished computations for the next ones, outside the budget: by
//! default (`--mlx-cache steps`) at most what one of the batcher's steps of the kind being run
//! has needed, a decoding step's between the steps that read prompts
//! ([`BatcherOptions::fit_mlx_cache`]; a 32nd of the budget until a step has run), `--mlx-cache`
//! GiB of them for a fixed limit, `off` for MLX's own limit.
//! `--prompt-mlx-cache <GiB>` (`0` for none kept) bounds them lower while a step reads prompts,
//! to save memory ([`BatcherOptions::prompt_mlx_cache`]): a long prompt peaks lower, the
//! decoding steps run under the limit above as without it, and the
//! answers are the same. `--prompt-mlx-cache 0.0625` took 0.7 GB off the peak of a 20,000-token
//! prompt on Qwen4-35B-A3B and read it within 1 % as fast (docs/bench.md). Off by default.
//! `--decode-buffer-mb` is how many MiB of inputs MLX puts in one command buffer in a step that
//! only decodes ([`BatcherOptions::decode_buffer_megabytes`]), past MLX's 40 or 50, which counts
//! the weights and the pools of keys and values: with 4096, at 8 clients on an M3 Ultra the
//! decoding steps are 1.6 % shorter and MLX's peak 0.09 GiB higher, but a conversation's next
//! turn, read right after an answer, starts 3 % later there and 7 % later on an M6, which
//! decodes no faster with it (docs/bench.md). For a server on a Max or an Ultra that decodes for
//! many clients at once. `off`, the default, for MLX's limit, which `MLX_MAX_MB_PER_BUFFER` in
//! the environment sets too.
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
//! `--turn-points on` (the default; `off` for none) names for every chat
//! request without images the positions where the requests of its conversation part
//! ([`Text::turn_points`]: the end of a leading system message, the start of each assistant
//! message, where the answer starts) as the positions of its prompt where the batcher keeps a
//! snapshot of the state ([`mlx_rt::serve::Request::snapshots`]): the next request of the conversation resumes
//! where this one ended, and one with the same instructions where they end. A completion
//! names none: of its prompt the batcher keeps the end, and the regular snapshots if
//! `--snapshot-every` asks for them.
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
//! its way to them at once ([`BatcherOptions::spill_limit`]): what leaves memory for
//! `--prefix-cache` beyond that waits in memory and is written while the server is idle, and what
//! is taken for another request or the budget beyond it is dropped as without the option.
//! `--disk-cache-write-budget 20/24` bounds what the tier writes
//! to 20 GiB in 24 hours (`5` alone: 5 GiB an hour), for a disk whose wear matters
//! ([`DiskTier::set_write_budget`]): what would go over it is dropped too; unbounded by default.
//! The counters have the bytes written (`disk_written_bytes`). What is still in memory when the
//! server is stopped is not written. Off by default: prompts become files, readable by whoever can read the directory.
//!
//! Speculative decoding ([`BatcherOptions::speculation`]), by default with copies of a request's
//! own tokens (`--copy`, below) and the model's head where it has one: tokens are proposed
//! for a decoding request and checked by the model in one forward pass, which gives the request
//! every proposed token up to the first that is not the model's own choice. No token is given
//! out that the model did not pick; what changes is how many forward passes an answer takes,
//! and, where two tokens score alike, which of them a step that reads several tokens rounds
//! to: free text can part from the answer without it there (docs/bench.md). `--prompt-lookup
//! on` proposes what followed the last `--prompt-lookup-max` (3) down to `--prompt-lookup-min`
//! (3) tokens where they occurred earlier in the request's own prompt and output, without a
//! second model. `--num-draft-tokens` is how many tokens are proposed for a request at a step
//! (mlx-lm's name; 10 by default, 16 at most), which a request may lower, or set to 0 for none,
//! with `num_draft_tokens` in its body (`--copy off` and that 0 for no speculation at all).
//! `--draft-step-tokens` (32) bounds the proposed tokens of
//! one step over all requests. `--speculation adaptive` (the default, but for a model whose own
//! head proposes with no prompt lookup beside it: `always` there) asks for proposals only
//! where they are expected to pay, from the measured cost of steps and the share of each
//! request's proposed tokens accepted lately, and never so that another request's tokens come
//! more slowly ([`Speculation::adaptive`]); `always` asks every step for as many as allowed.
//! A request with an adapter is speculated the same way, its proposed tokens read with its
//! adapter.
//!
//! `--copy` (on by default; `off` for none): where a request's last `--copy-match` (12) tokens
//! occurred earlier in its prompt or output, it reads the tokens that followed them there
//! ([`CopyLookup`]): `--copy-first` (8) of them, twice as many after a copy that held whole, up
//! to `--copy-tokens` (16); after four copies in a row of which nothing held, eight steps go
//! without. Beside a model that proposes tokens itself (its head, a draft model) a copy is read
//! in place of the model's proposal, and the model's own proposals keep the length they have
//! without it (`--num-draft-tokens`); for any other model copies are asked for where they pay
//! (`--speculation`). It pays where an answer copies out what is before it, an edited file or a
//! quoted passage: such an answer came 2.4 times as fast from Qwen4-35B-A3B with its head on an
//! Apple M6 32 GB and 3.2 times from Qwen3.5-9B on an M3 Ultra, the other prompts of the set as
//! fast as without, every answer the same (docs/bench.md). A run that long seldom recurs
//! elsewhere. `--prompt-lookup on` takes its place.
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
//! `--mtp-rows <n>` (Qwen4, with the head; `all`, the default, for the whole vocabulary) has the
//! head score at most `n` tokens in place of the 248,320 of the vocabulary: those the model has
//! read in prompts and picked, the most often first, then those the head has given the most
//! probability, used while at least 85 % of the model's last 512 picks were in the list
//! ([`qwen4::Options::mtp_rows`]). Every proposed token is checked by the model as before; a
//! token the head cannot propose costs the step in which it would have held. Where the output
//! layer is a large part of the head's pass, as on an Apple M6 32 GB, `--mtp-rows 65536` decodes
//! new prompts 6 % faster; on an M3 Ultra it gives nothing (docs/qwen4-design.md, "The head's
//! output layer on a list of tokens"). `GET /v1/stats` has its use in `mtp_rows`.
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
//! `--embedding-in-files on` (Qwen4) leaves the input embedding table in the checkpoint's files
//! too and reads the rows of each step's tokens from them, to save memory
//! ([`qwen4::Options::embedding_in_files`]): 0.54 GB less held for Qwen4-35B-A3B, the same
//! answers, and 0.4 to 0.5 ms more a decoding step with the head (docs/bench.md). Not with
//! `--draft-model`. Off by default.
//! `--experts-dir <directory>` (Qwen4) leaves the experts in files and reads them where they lie,
//! to save memory ([`qwen4::Options::experts`], [`qwen4::ExpertFiles`]): the files of the
//! directory, one a layer, are written at the first start (as large as the experts, 12.6 GB for
//! Qwen4-35B-A3B packed in 3 bits) and mapped at the later ones, and only the rest of the model is
//! read into memory. The pages of the experts in use are the system's copy of the files, kept in
//! memory while they are in use and not counted as memory of the process. `--experts-limit <GiB>`
//! is the most of them in use at once, the least recently used let go first; without it the
//! limit is chosen for the machine's memory: none where the experts take at most half of it,
//! three quarters of it otherwise ([`qwen4::ExpertFiles::limit_for`]). The experts in files are
//! computed by kernels of their own, so an answer is not bit for bit that of the experts in
//! memory; steps are slower by what the experts picked cost to find and, when the system has
//! dropped their pages, to read (docs/bench.md). Off by default: the experts are read into memory.
//!
//! `--step-ms` is the time a step that reads prompts aims at (the batcher's
//! [`ChunkSize::Target`]): what a decoding sequence waits for its next token while prompts are
//! read beside it. `--alone-step-tokens` is the tokens a step reads while one request is all
//! there is and it is reading its prompt ([`BatcherOptions::alone`]): `<min>-<max>` for the size
//! of 512, 1024 and 2048 (`512-2048`, the default; doublings of `min` below `max`, and `max`)
//! that has read the prompts fastest so far ([`ChunkSize::Fastest`]), and `<n>` for always `n`.
//! Which size reads fastest depends on the machine and the model (docs/bench.md), and the length
//! of such a step is what a request that comes during it waits before its own prompt is looked
//! at. `--alone-step-ms` has those steps aim at a time instead ([`ChunkSize::Target`], from 128
//! to 2048 tokens), and `--alone-step-ms 0` or `--alone-step-tokens 0` reads a prompt alone in
//! the steps of `--step-ms`. `--step-tokens` gives
//! the steps that read prompts a fixed number of tokens instead of a time ([`ChunkSize::Fixed`]).
//! `--prompt-share` is how the prompt tokens of a step are shared among the prompts waiting together
//! ([`BatcherOptions::prompt_share`]): `even` (the default) or `shortest` (the shortest rest
//! first). `--together-ms` is how close in time prompts submitted together are, to finish together
//! ([`BatcherOptions::together`]; 0 for none).
//! `--fit-prompt-tokens <n> --fit-memory <GiB>` (Qwen4) chooses the piece of a prompt read alone
//! for the memory there is, to save memory: the longest with which a prompt of `n` tokens is
//! predicted to keep the process within `--fit-memory` GiB while it is read
//! ([`mlx_rt_models::fit`]), no longer than the pieces would be without it; the steps that read
//! prompts beside others, a request's first piece among them, take no longer pieces. The prediction
//! counts the weights from the estimate, the KV pools and the snapshots the options keep, MLX's
//! free buffers under `--prompt-mlx-cache`, and the memory a step takes, as measured on
//! Qwen4-35B-A3B with a margin of a tenth (`FIT_STEP_MARGIN`); the server says it and the piece
//! chosen when it starts, and stops when not even pieces of 128 tokens are predicted to fit. On
//! Qwen4-35B-A3B the prediction with that margin was 0.6 to 17.5 % over the peaks measured for
//! prompts of 5,000 to 20,000 tokens in pieces of 512 to 2,048 (2.5 % under to 13.8 % over without
//! it; docs/bench.md). The pieces change the answers a little, as any change of what is computed
//! together does. Off by default.
//!
//! `--keep-alive-ms <ms>` (1000 by default, the batcher's default work, [`Idle::default`]) has
//! the model read one token, on a cache of its own, every `<ms>` while the server has no request
//! ([`BatcherOptions::idle`], [`Idle`]), for `--keep-alive-for-s <s>` (60 by default) after the
//! last request; `--keep-alive-ms off` reads none, and `--keep-alive-for-s off` reads for as long
//! as no request comes. A model that has computed nothing for a second or two answers its next
//! request late: the GPU has slowed down. With a token a second the first token after 5 or 30 s
//! without a request came 0.07 s sooner for Qwen4-35B-A3B on an M3 Ultra and 0.12 s sooner on an
//! M6, for 7 % and 3.5 % of a processor core while the reads go on; after the window it is as late
//! as without, and the reads cost nothing. With Qwen4's experts in files (`--experts-dir`) the
//! reads did not bring the first token sooner, and none are made unless `--keep-alive-ms` is
//! given ([`BatchModel::idle_work_helps`]). A request that comes while a read runs waits for the
//! rest of it; the prefix cache and the requests' sampling are not touched (docs/bench.md, "The
//! first token after an idle time"). `GET /v1/stats` counts the reads in `idle_runs`, their time
//! in `idle_micros`, and the bytes of their cache in `idle_bytes`.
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

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use mlx_rt::serve::{
    BatchHandle, BatchModel, Batcher, BatcherOptions, CopyLookup, DiskTier, Idle, LayerCache, MediaCache, MemoryBudget,
    ModelProposer, PromptLookup, PromptShare, Proposer, Speculation, WriteBudget,
};
use mlx_rt::{memory, ChunkSize, Priority, Quantization, Step, Worker};
use mlx_rt_models::fit::{CacheNeeds, Fit, Peak, Pieces, ReadNeeds};
use mlx_rt_models::{qwen4, LoadEstimate};
use serde_json::{json, Value};

use mlx_rt_chat::held::Constraints;
use mlx_rt_chat::{Failure, Json, Text};

use mlx_rt_server::http::{self, Method, Request, Routes, Server};
use mlx_rt_server::{bearer, error_body, Engine, Images, Policy};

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
    /// Bytes of MLX's cache while a step reads prompts; `None` for the limit of the other steps
    prompt_mlx_cache: Option<usize>,
    /// MiB of inputs in a command buffer of a decoding step; `None` for MLX's limit
    decode_buffer_megabytes: Option<u32>,
    /// A model whose weights are estimated over the budget is not loaded
    fit_weights: bool,
    /// Prompt steps cut to what the budget has left
    fit_steps: bool,
    /// The steps' own memory counted to the budget: the bytes of a prompt step before one was
    /// measured; `None` for not counted
    step_reserve: Option<usize>,
    /// The piece of a prompt read alone chosen so that a prompt of this many tokens stays within
    /// this many bytes of process memory
    fit_prompt: Option<(usize, u64)>,
    /// A prompt read in the same pieces whenever it is read
    exact_resume: bool,
    /// Whether a chat request names the positions where its conversation's requests part
    turn_points: bool,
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
    /// How often the model reads a token while the server has no request; `None` for never
    keep_alive: Option<Duration>,
    /// `--keep-alive-ms` was given: the reads are made whatever the model says of them
    keep_alive_given: bool,
    /// For how long after the last request the model reads them; `None` for as long as no
    /// request comes
    keep_alive_for: Option<Duration>,
    /// The directory of the prefix cache's disk tier; `None` for no tier
    disk_cache: Option<PathBuf>,
    /// Bytes of its files
    disk_cache_limit: usize,
    disk_cache_write_budget: Option<WriteBudget>,
    /// Tokens proposed from the request's own tokens, by its last `max` down to `min` tokens
    prompt_lookup: Option<PromptLookup>,
    /// Copies of the request's own tokens where they repeat a long run, beside the model's own
    /// proposals or alone
    copy: Option<CopyLookup>,
    /// The most tokens a copy proposes
    copy_tokens: u32,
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
    /// The most tokens the head scores; `None` for the whole vocabulary
    mtp_rows: Option<usize>,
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
    /// Qwen4's input embedding table left in the files
    embedding_in_files: bool,
    /// Qwen4's experts left in the files of a directory, and the most bytes of them in use
    experts: Option<qwen4::ExpertFiles>,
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
    let (mut fit_tokens, mut fit_memory) = (None, None);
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
        prompt_mlx_cache: None,
        decode_buffer_megabytes: BatcherOptions::default().decode_buffer_megabytes,
        fit_weights: false,
        fit_steps: true,
        step_reserve: None,
        fit_prompt: None,
        exact_resume: false,
        turn_points: true,
        point_spacing: 0,
        snapshot_every: None,
        snapshot_cache: None,
        step: ChunkSize::default(),
        alone: Some(ChunkSize::Fastest { min: 512, max: 2048 }),
        prompt_share: PromptShare::default(),
        kv_quantization: None,
        key_quantization: None,
        together: BatcherOptions::default().together,
        keep_alive: Some(Idle::default().every),
        keep_alive_given: false,
        keep_alive_for: Idle::default().window,
        disk_cache: None,
        disk_cache_limit: DISK_CACHE_LIMIT,
        disk_cache_write_budget: None,
        prompt_lookup: None,
        copy: Some(CopyLookup::default()),
        copy_tokens: MAX_DRAFT_TOKENS,
        num_draft_tokens: 0,
        draft_step_tokens: 32,
        adaptive: None,
        mtp: true,
        mtp_given: false,
        mtp_floor: 0.0,
        mtp_further_from: None,
        mtp_further_among: None,
        mtp_rows: None,
        format_proposals: true,
        draft_model: None,
        draft_floor: 0.15,
        draft_rest: 0.7,
        draft_bits: Some(8),
        table: qwen4::TableOptions::default(),
        embedding_in_files: false,
        experts: None,
        adapters: Vec::new(),
    };
    let (mut lookup, mut lookup_sizes, mut draft_tokens) = (false, PromptLookup::default(), None);
    let mut copy_sizes = CopyLookup::default();
    let (mut draft_model, mut drafter): (Option<PathBuf>, Option<String>) = (None, None);
    let mut rest_given = false;
    let (mut kv_bits, mut key_bits, mut kv_group_size) = (None, None, 64);
    let (mut budget, mut prefix, mut mlx_cache) = (None, None, None);
    // `--snapshot-every`, when given: `None` inside it for off
    let mut snapshots: Option<Option<i32>> = None;
    let (mut experts_dir, mut experts_limit) = (None, None);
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
            "--prompt-mlx-cache" => {
                parsed.prompt_mlx_cache = match value()?.as_str() {
                    "0" => Some(0),
                    given => gib(&flag, given)?,
                }
            }
            "--decode-buffer-mb" => {
                parsed.decode_buffer_megabytes = match value()?.as_str() {
                    "off" => None,
                    given => match given.parse::<u32>() {
                        Ok(megabytes) if megabytes > 0 => Some(megabytes),
                        _ => return Err("--decode-buffer-mb is a number of MiB over 0, or off".into()),
                    },
                }
            }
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
                    "on" => true,
                    "off" => false,
                    _ => return Err("--turn-points is on or off".into()),
                }
            }
            "--fit-prompt-tokens" => {
                let tokens = value()?.parse::<usize>().ok().filter(|&tokens| tokens > 0);
                fit_tokens = Some(tokens.ok_or("--fit-prompt-tokens is a number of tokens above 0")?);
            }
            "--fit-memory" => {
                let memory = gib(&flag, &value()?)?.ok_or("--fit-memory is a number of GiB above 0")?;
                fit_memory = Some(memory as u64);
            }
            "--snapshot-cache" => {
                parsed.snapshot_cache = match value()?.as_str() {
                    "0" => Some(0),
                    given => gib(&flag, given)?,
                }
            }
            "--snapshot-every" => {
                snapshots = Some(match value()?.as_str() {
                    "off" => None,
                    n => Some(
                        n.parse::<i32>()
                            .ok()
                            .filter(|&n| n > 0)
                            .ok_or("--snapshot-every is a number of blocks above 0, or off")?,
                    ),
                });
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
                let given = value()?;
                parsed.alone = match given.split_once('-') {
                    Some((min, max)) => {
                        let (min, max): (usize, usize) = (min.parse()?, max.parse()?);
                        if min == 0 || min > max {
                            return Err("--alone-step-tokens is <n>, or <min>-<max> with 0 < min <= max".into());
                        }
                        Some(ChunkSize::Fastest { min, max })
                    }
                    None => {
                        let tokens: usize = given.parse()?;
                        (tokens > 0).then_some(ChunkSize::Fixed(tokens))
                    }
                };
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
            "--keep-alive-ms" => {
                parsed.keep_alive = match value()?.as_str() {
                    "off" => None,
                    every => Some(Duration::from_millis(every.parse()?)).filter(|every| !every.is_zero()),
                };
                parsed.keep_alive_given = true;
            }
            "--keep-alive-for-s" => {
                parsed.keep_alive_for = match value()?.as_str() {
                    "off" => None,
                    seconds => match seconds.parse::<f64>() {
                        Ok(s) if s >= 0.0 && s.is_finite() => Some(Duration::from_secs_f64(s)),
                        _ => return Err("--keep-alive-for-s is a number of seconds, or off".into()),
                    },
                }
            }
            "--disk-cache" => parsed.disk_cache = Some(PathBuf::from(value()?)),
            "--prompt-lookup" => match value()?.as_str() {
                "on" => lookup = true,
                "off" => lookup = false,
                _ => return Err("--prompt-lookup is on or off".into()),
            },
            "--copy" => match value()?.as_str() {
                "on" => parsed.copy = parsed.copy.take().or_else(|| Some(CopyLookup::default())),
                "off" => parsed.copy = None,
                _ => return Err("--copy is on or off".into()),
            },
            "--copy-match" => copy_sizes.min_match = value()?.parse()?,
            "--copy-first" => copy_sizes.first = value()?.parse()?,
            "--copy-tokens" => parsed.copy_tokens = value()?.parse::<u32>()?.min(MAX_DRAFT_TOKENS),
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
            "--embedding-in-files" => {
                parsed.embedding_in_files = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err("--embedding-in-files is on or off".into()),
                }
            }
            "--experts-dir" => experts_dir = Some(PathBuf::from(value()?)),
            "--experts-limit" => {
                let limit = value()?.parse::<f64>().ok().filter(|gib| *gib > 0.0 && gib.is_finite());
                experts_limit = Some((limit.ok_or("--experts-limit is a number of GiB above 0")? * GIB) as usize);
            }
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
            "--mtp-rows" => {
                parsed.mtp_rows = match value()?.as_str() {
                    "all" => None,
                    rows => Some(rows.parse::<usize>()?).filter(|&rows| rows > 0),
                }
            }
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
            "--disk-cache-write-budget" => {
                let value = value()?;
                let (bytes, hours) = value.split_once('/').unwrap_or((&value, "1"));
                let wrong = "--disk-cache-write-budget is a number of GiB above 0, or GiB/hours";
                let hours = hours.parse::<f64>().ok().filter(|hours| *hours > 0.0 && hours.is_finite()).ok_or(wrong)?;
                let bytes = gib(&flag, bytes).ok().flatten().ok_or(wrong)? as u64;
                parsed.disk_cache_write_budget =
                    Some(WriteBudget { bytes, period: Duration::from_secs_f64(hours * 3600.0) });
            }
            other => return Err(format!("unknown argument {other}; see --help").into()),
        }
    }
    if parsed.model.as_os_str().is_empty() {
        return Err("--model <directory> is needed".into());
    }
    if key_bits.is_some() && kv_bits.is_none() {
        return Err("--key-bits needs --kv-bits".into());
    }
    parsed.experts = match (experts_dir, experts_limit) {
        // without a limit of its own, the one chosen for the machine
        (Some(dir), limit) => Some(qwen4::ExpertFiles { dir, limit: limit.map_or(u64::MAX, |bytes| bytes as u64) }),
        (None, Some(_)) => return Err("--experts-limit needs --experts-dir".into()),
        (None, None) => None,
    };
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
    if copy_sizes.min_match == 0 || copy_sizes.first == 0 {
        return Err("--copy-match and --copy-first are above 0".into());
    }
    if let Some(copy) = parsed.copy.as_mut() {
        (copy.min_match, copy.first) = (copy_sizes.min_match, copy_sizes.first);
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
    parsed.fit_prompt = match (fit_tokens, fit_memory) {
        (Some(tokens), Some(memory)) => Some((tokens, memory)),
        (None, None) => None,
        _ => return Err("--fit-prompt-tokens and --fit-memory go together".into()),
    };
    parsed.prefix_cache = match prefix {
        Some(given) => given,
        None => parsed.memory_budget.map(|budget| budget / PREFIX_CACHE_SHARE),
    };
    parsed.mlx_cache = match mlx_cache {
        Some(given) => given,
        None => parsed.memory_budget.map(|budget| budget / MLX_CACHE_SHARE),
    };
    // none inside a prompt by default; with the disk tier the batcher's, which a prompt that
    // shares only the start of one gone to the files resumes from
    parsed.snapshot_every = match snapshots {
        Some(given) => given,
        None => parsed.disk_cache.as_ref().and(BatcherOptions::default().snapshot_every),
    };
    Ok(parsed)
}

/// The margin on the memory a step takes, in percent, when the piece of a prompt is chosen for
/// the memory there is: with it the predictions were over the peaks measured on Qwen4-35B-A3B,
/// without it up to 2.5 % under (docs/bench.md).
const FIT_STEP_MARGIN: u32 = 10;

/// The piece of a prompt read alone with which a prompt of `tokens` tokens is predicted to stay
/// within `memory` bytes of process memory ([`ReadNeeds::fit`]), said on standard error with the
/// peak predicted; an error when not even the shortest piece is predicted to fit, or when the
/// architecture has no measured steps to predict from.
fn fitted_piece(
    options: &Options,
    estimate: &LoadEstimate,
    layers: &[LayerCache],
    tokens: usize,
    memory: u64,
) -> Result<usize, Failure> {
    if !qwen4::MODEL_TYPES.contains(&estimate.model_type.as_str()) {
        return Err(format!(
            "--fit-prompt-tokens: no steps of {} models are measured to predict from",
            estimate.model_type
        )
        .into());
    }
    let gb = |bytes: u64| bytes as f64 / 1e9;
    let limits = [options.snapshot_cache, options.prefix_cache];
    let needs = ReadNeeds {
        blocks: BatcherOptions::default().blocks,
        snapshot_every: options.snapshot_every.map(|blocks| blocks.max(1) as u32),
        snapshot_limit: limits.into_iter().flatten().min().map(|bytes| bytes as u64),
        mlx_cache: options.prompt_mlx_cache.map(|bytes| bytes as u64),
        ..ReadNeeds::new(CacheNeeds::of(layers, options.block_size), qwen4::STEP_NEED.with_margin(FIT_STEP_MARGIN))
    };
    let parts = |peak: &Peak| {
        format!(
            "{:.2} GB (weights {:.2}, cache {:.2}, step {:.2}, MLX's free buffers {:.2}, the rest {:.2})",
            gb(peak.total()),
            gb(peak.weights),
            gb(peak.cache),
            gb(peak.step),
            gb(peak.buffers),
            gb(peak.overhead)
        )
    };
    // no longer than the pieces would be without: the longest of steps by time, or the fixed one
    let pieces = match options.alone.or(Some(options.step)) {
        Some(ChunkSize::Fixed(most) | ChunkSize::Fastest { max: most, .. }) => {
            Pieces { max: most, min: Pieces::default().min.min(most), ..Pieces::default() }
        }
        Some(ChunkSize::Target { max, min, .. }) => Pieces { max, min: min.min(max), ..Pieces::default() },
        _ => Pieces::default(),
    };
    match needs.fit(estimate, tokens, memory, pieces) {
        Fit::Fits { piece, peak } => {
            eprintln!(
                "mlx-rt-serve: a prompt of {tokens} tokens read alone in pieces of {piece} is predicted to peak at {}, within {:.2} GB",
                parts(&peak),
                gb(memory)
            );
            Ok(piece)
        }
        Fit::TooLong { peak } => Err(format!(
            "a prompt of {tokens} tokens is predicted to peak at {} even in pieces of {}, over --fit-memory's {:.2} GB",
            parts(&peak),
            pieces.min,
            gb(memory)
        )
        .into()),
    }
}

/// `size` with no piece longer than `piece` tokens: steps by time stay by time.
fn capped(size: ChunkSize, piece: usize) -> ChunkSize {
    match size {
        ChunkSize::Fixed(tokens) => ChunkSize::Fixed(tokens.min(piece)),
        ChunkSize::Target { step, min, max } => ChunkSize::Target { step, min: min.min(piece), max: max.min(piece) },
        ChunkSize::Fastest { min, max } => ChunkSize::Fastest { min: min.min(piece), max: max.min(piece) },
    }
}

/// What this server changes about how the library's serves requests: the key, whether chat
/// requests name their turn points, and the lines on standard error.
struct Served {
    /// What `Authorization: Bearer` must carry; `None` for no check
    api_key: Option<String>,
    /// Whether chat requests name their turn points to the batcher (`--turn-points`)
    turn_points: bool,
}

impl Policy for Served {
    /// Whether a request may be served: it asks for `/health`, no key was set, or it carries
    /// the key.
    fn authorized(&self, path: &str, authorization: Option<&str>) -> bool {
        let Some(key) = &self.api_key else { return true };
        path == "/health" || bearer(authorization, key)
    }

    fn snapshot_points(&self, text: &Text, request: &Json, prompt: &[u32]) -> Vec<u32> {
        match self.turn_points {
            true => text.turn_points(request, prompt),
            false => Vec::new(),
        }
    }

    fn failed(&self, endpoint: &str, status: &str, model: &str, message: &str) {
        failed(endpoint, status, model, message)
    }
}

/// `GET /v1/stats` and `POST /v1/stats/reset-peak`: what they report.
struct Stats {
    /// The tables a model reads by row, for their row caches' use
    tables: qwen4::TableUse,
    /// The list of tokens a model's head scores, for its use
    mtp_rows: qwen4::ShortlistUse,
    batcher: BatchHandle,
    block_size: i32,
    budget: Option<MemoryBudget>,
    disk: Option<DiskTier>,
    /// The requests whose answers are held to a `response_format`
    constraints: Constraints,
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

/// What `--help` prints: the comment at the top of this file (`examples/help-build.rs`)
const HELP: &str = include_str!(concat!(env!("OUT_DIR"), "/help/main.txt"));

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;

fn main() -> ExitCode {
    if std::env::args().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    }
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
    let worker = Arc::new(Worker::spawn("serve")?);
    let path = options.model.clone();
    let adapter_dirs = options.adapters.clone();
    let tables = qwen4::TableUse::new();
    let table = qwen4::TableOptions { watch: Some(tables.clone()), ..options.table.clone() };
    let mtp_rows = qwen4::ShortlistUse::new();
    let qwen4_options = qwen4::Options::new()
        .mtp(options.mtp)
        .mtp_rows(options.mtp_rows)
        .mtp_rows_watch(Some(mtp_rows.clone()))
        .table(table)
        .embedding_in_files(options.embedding_in_files)
        .experts(options.experts.clone())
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
            let proposes = (served.proposes(), served.drafts(), served.idle_work_helps());
            let layers = served.layers();
            Ok(Step::Done((cx.own(served), vision, adapters, proposes, layers)))
        })
        .wait();
    // the tokenizer's failure first, as when it was read first
    let text = text.join().map_err(|_| "the tokenizer's thread panicked")??;
    let (model, vision, adapters, (proposes, drafts, idle_helps), layers) = loaded?;
    if options.keep_alive.is_some() && !options.keep_alive_given && !idle_helps {
        eprintln!("mlx-rt-serve: no reads while idle: they do not bring this model's first token sooner (--keep-alive-ms to have them)");
    }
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
    // copies beside the model's own proposals, which keep as many tokens as without them, or
    // alone (a prompt lookup takes their place)
    let copy = options.copy.clone().filter(|_| options.prompt_lookup.is_none());
    let proposer: Option<Box<dyn Proposer>> = match (options.prompt_lookup.clone(), copy.clone(), proposes || drafts) {
        (Some(lookup), _, true) => Some(Box::new(with_model(ModelProposer::with(lookup)))),
        (None, Some(copy), true) => {
            Some(Box::new(with_model(ModelProposer::with(copy)).with_tokens(options.num_draft_tokens.max(1) as usize)))
        }
        (None, None, true) => Some(Box::new(with_model(ModelProposer::new()))),
        (Some(lookup), _, false) => Some(Box::new(lookup)),
        (None, Some(copy), false) => Some(Box::new(copy)),
        (None, None, false) => None,
    };
    // nothing is proposed without a proposer, whatever the head's default asked for; a copy may
    // propose more than the model
    let num_draft_tokens = match (proposer.is_some(), copy.is_some()) {
        (true, true) => options.num_draft_tokens.max(options.copy_tokens),
        (true, false) => options.num_draft_tokens,
        (false, _) => 0,
    };
    // the model's own head costs a step little and holds most of the time: every step asks it
    // copies alone are asked for where they pay, as a prompt lookup is
    let adaptive = options.adaptive.unwrap_or(!((proposes || drafts) && options.prompt_lookup.is_none()));
    if copy.is_some() {
        eprintln!(
            "mlx-rt-serve: where a request repeats a run of its own tokens, they are copied (--copy off for none)"
        );
    }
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
    if let Some(disk) = &disk {
        disk.set_write_budget(options.disk_cache_write_budget);
    }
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
        Images::new(worker.clone(), eyes, reader, seen)
    });
    // the piece of a prompt read alone, where it is chosen for the memory there is
    // the pieces chosen for the memory there is: those of a prompt read alone, and those of the
    // steps that read prompts beside others, of which a request's first piece is one
    let (step, alone) = match options.fit_prompt {
        Some((tokens, memory)) => {
            let piece = fitted_piece(&options, &estimate, &layers, tokens, memory)?;
            (capped(options.step, piece), options.alone.map(|alone| capped(alone, piece)))
        }
        None => (options.step, options.alone),
    };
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
            step,
            alone,
            prompt_share: options.prompt_share,
            kv_quantization: options.kv_quantization,
            key_quantization: options.key_quantization,
            fit_mlx_cache: options.mlx_cache_steps,
            prompt_mlx_cache: options.prompt_mlx_cache,
            decode_buffer_megabytes: options.decode_buffer_megabytes,
            fit_steps: options.fit_steps,
            step_reserve: options.step_reserve,
            exact_resume: options.exact_resume,
            point_spacing: options.point_spacing,
            together: options.together,
            // the library's default work, at the pace and for the time asked: for a model that
            // says it helps, unless `--keep-alive-ms` was given
            idle: options.keep_alive.map(|every| Idle {
                every,
                window: options.keep_alive_for,
                only_where_it_helps: !options.keep_alive_given,
                ..Idle::default()
            }),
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
    let engine = Engine::new(batcher.clone(), text, name)
        .with_constraints(constraints.clone())
        .with_images(vision)
        .with_adapters(adapters)
        .with_num_draft_tokens(num_draft_tokens)
        .with_policy(Served { api_key: options.api_key.clone(), turn_points: options.turn_points });
    let stats = Stats { tables, mtp_rows, batcher, block_size: options.block_size, budget, disk, constraints };
    let server = Server::bind(Arc::new(engine), &options.host, options.port)?.with_routes(stats);
    let engine = server.engine();
    // the port listened on: the one the system picked for `--port 0`
    let port = server.port().unwrap_or(options.port);
    let shown = |bytes: Option<usize>| bytes.map_or("off".to_string(), |b| format!("{:.1} GiB", b as f64 / GIB));
    for adapter in engine.adapters() {
        eprintln!(
            "mlx-rt-serve: adapter {} from {} ({:.1} MiB)",
            adapter.name,
            adapter.dir.display(),
            adapter.bytes as f64 / (1 << 20) as f64
        );
    }
    eprintln!(
        "mlx-rt-serve: {} on http://{}:{} (memory budget {}, prefix cache {}, MLX's cache {}{}{})",
        engine.name(),
        options.host,
        port,
        shown(options.memory_budget),
        shown(options.prefix_cache),
        match options.mlx_cache_steps {
            true => format!("{} until fitted to the steps", shown(options.mlx_cache)),
            false => shown(options.mlx_cache),
        },
        match options.prompt_mlx_cache {
            Some(bytes) => format!(", {:.0} MiB while prompts are read", bytes as f64 / (1 << 20) as f64),
            None => String::new(),
        },
        match &options.disk_cache {
            Some(dir) => format!(", disk cache {} in {}", shown(Some(options.disk_cache_limit)), dir.display()),
            None => String::new(),
        }
    );
    while !STOP.load(Ordering::SeqCst) {
        // a request wakes this at once; the time is how often the signal's flag is looked at
        server.poll(Duration::from_millis(50))?;
    }
    eprintln!("mlx-rt-serve: stopped by a signal");
    // Without the destructors of the process's statics: the worker and the requests' threads are
    // still running, and MLX's device must not go away under them. The system takes the memory
    // and the socket back.
    // SAFETY: ends the process; nothing after it runs
    unsafe { _exit(0) }
}

/// The line on standard error for an answer the server failed with: a 5xx, or `stream` for a
/// stream that ended with an error after its status line. The endpoint, the model (the one the
/// request chose, or the server's) and the error as MLX or the batcher gave it, its line breaks
/// written as `\n` to keep it one line; never the prompt, the messages or the output.
fn failed(endpoint: &str, status: &str, model: &str, message: &str) {
    let message = message.replace('\r', "\\r").replace('\n', "\\n");
    eprintln!("mlx-rt-serve: {endpoint} {status} ({model}): {message}");
}

impl Routes for Stats {
    fn route(&self, engine: &Engine, request: Request) -> Option<Request> {
        let path = http::path(&request);
        let reads = *request.method() == Method::Get && path == "/v1/stats";
        let resets = *request.method() == Method::Post && path == "/v1/stats/reset-peak";
        if !reads && !resets {
            return Some(request);
        }
        // MLX's peak of active memory starts again from what is active now (not an OpenAI endpoint)
        if resets {
            match memory::reset_peak() {
                Ok(()) => {
                    self.batcher.reset_peak();
                    http::reply(request, 200, &json!({"status": "ok"}))
                }
                Err(e) => {
                    failed("/v1/stats/reset-peak", "500", engine.name(), &e.to_string());
                    http::reply(request, 500, &error_body(&e.to_string(), "server_error"))
                }
            }
            return None;
        }
        // the batcher's counters as of its last step (not an OpenAI endpoint)
        let (state, adapters) = (self, engine.adapters());
        {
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
                "adapters": adapters.len(),
                "adapter_bytes": adapters.iter().map(|adapter| adapter.bytes).sum::<usize>(),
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
            // requests that waited for a running request to read the start of a prompt they share
            counters["followed"] = json!(stats.followed);
            // what the disk tier has written since the server started, and the files it did not
            // write for `--disk-cache-write-budget`
            counters["disk_written_bytes"] = json!(state.disk.as_ref().map(DiskTier::bytes_written));
            counters["disk_over_budget_files"] = json!(state.disk.as_ref().map(|disk| disk.over_budget().0));
            // the idle work (`--keep-alive-ms`): its runs, their time and their cache's bytes
            counters["idle_runs"] = json!(stats.idle_runs);
            counters["idle_micros"] = json!(stats.idle_micros);
            counters["idle_bytes"] = json!(stats.idle_bytes);
            // the list of tokens the model's head scores (`--mtp-rows`)
            counters["mtp_rows"] = mtp_rows_use(&state.mtp_rows);
            // what the budget was counted for the steps, and what was given back for it
            counters["step_reserved_bytes"] = json!(stats.step_reserved);
            counters["step_reserve_short_bytes"] = json!(stats.step_reserve_short);
            // the steps that read prompts, their tokens and their time
            counters["prompt_steps"] = json!(stats.prompt_steps);
            counters["prompt_tokens"] = json!(stats.prompt_tokens);
            counters["prompt_micros"] = json!(stats.prompt_micros);
            // the tokens of the next step that reads a prompt alone (`--alone-step-tokens`)
            counters["lone_piece"] = json!(stats.lone_piece);
            // what the prefix cache keeps for later requests, as `--prefix-cache` counts it
            counters["kept_bytes"] = json!(stats.kept_bytes);
            counters["reclaimed_blocks"] = json!(stats.reclaimed_blocks);
            counters["reclaimed_snapshots"] = json!(stats.reclaimed_snapshots);
            counters["reclaimed_bytes"] = json!(stats.reclaimed_bytes);
            counters["format"] = format;
            // the checked steps by how many of their proposed tokens they took, and the time
            // spent asking for proposals
            let proposals = state.batcher.proposal_stats();
            counters["accepted_by"] = json!(proposals.accepted_by);
            counters["proposing_micros"] = json!(proposals.proposing_micros);
            http::reply(request, 200, &counters);
        }
        None
    }
}

/// The use of the list of tokens a model's head scores (`--mtp-rows`).
fn mtp_rows_use(list: &qwen4::ShortlistUse) -> Value {
    let used = list.get();
    json!({
        "rows": used.rows, "made": used.made, "windows": used.windows, "trusted_windows": used.trusted,
        "picks": used.picks, "listed_picks": used.listed, "short_passes": used.short, "whole_passes": used.whole,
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
