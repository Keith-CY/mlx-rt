# The reference server under SiliconBench

[SiliconBench](https://github.com/WindChimeRan/SiliconBench) (arXiv
[2609.19169](https://arxiv.org/abs/2609.19169)) is a public benchmark of local serving engines on
Apple silicon: speed, memory and fidelity. Its speed part drives any OpenAI-compatible server with
one script, `scripts/benchmark.py`, that knows nothing about the server. This page is about
`examples/serve` (`mlx-rt-serve`) as one engine under that script, unmodified, beside mlx-lm's
server, which the benchmark supports: what did not work, what was changed, whether the answers are
the same, and the numbers. It is not a submission to the benchmark and not one of its results.

Everything here is the benchmark at commit `58cc538` and the prompt files it pins on the Hub
(`windchimeran/SiliconBench` at `3e9fa20`).

The prompts, the answers at concurrency 1 and the levels chat 1, agent 1 and agent 16 were
measured again with MLX RT 0.3.3 and mlx-lm 0.32.2 on mlx 0.33.0, on 2026-12-26:
[SiliconBench at 0.3.3](bench.md#siliconbench-at-033). The rest of this page is from the
sessions of 2026-12-09 and 10.

## What the benchmark does

Read from `scripts/benchmark.py`, `scripts/run_all_apple.sh`, `scripts/config.sh` and
`scripts/serve_mlx_lm.sh`:

- Two splits of 100 requests each. `chat`: one user message, 25 to 3,480 prompt tokens for this
  model (median 499), an output cap of 64 or 256 tokens. `agent`: recorded agent conversations (a
  system message that describes tools in words, user turns, 484 assistant messages with
  `tool_calls`, 511 `tool` messages), 330 to 10,087 prompt tokens (median 3,791; 461,760 in all),
  an output cap of 256.
- One request is `POST /v1/chat/completions` with `model`, `messages`, `max_tokens`,
  `temperature: 0.0`, `stream: true`, `stream_options: {"include_usage": true}` and
  `chat_template_kwargs: {"enable_thinking": false}`. No `tools`, no `tool_choice`, no `stop`, no
  `Authorization` header.
- Per level: 3 warm-up requests one after another (the first three prompts), then the 100
  requests in a closed loop at a fixed concurrency. Levels 1, 8 and 16, each against a freshly
  started server, which is stopped afterwards with SIGTERM (and SIGKILL after 5 s).
- The server is ready when `GET /v1/models` answers. Without `--model`, the script sends the
  first id of that list as the request's `model`.
- What it reads of the stream: `data:` lines until `[DONE]`; `usage.prompt_tokens` and
  `usage.completion_tokens` from any chunk; `choices[0].finish_reason`; `choices[0].delta.content`
  and `delta.reasoning_content` or `delta.reasoning`. A chunk counts when one of those three texts
  is not empty; the first such chunk is the time to first token. A request with no such chunk is a
  failure ("silent failure"), as is one with at most one and a finish reason other than `stop`.
  A client-side limit of 300 s per request.
- What it reports: time to first token (average, median, 99th percentile), the decode rate of a
  request (tokens after the first over the time after the first; "throughput"), output tokens of
  the level over its wall time ("output"), the time between tokens, latency, failures.

The longest prompt of the pinned files is 10,087 tokens for this model. The 65,536 in
`run_all_apple.sh` is the context size it gives llama.cpp for the agent split, divided there over
four slots; no request is that long.

## Setup

- Machine: Apple M3 Ultra 256 GB, macOS 26.4.1. Other users' programs run on it; the two servers
  were measured in turns, level by level, in sessions of under 20 minutes, on 2026-12-09 and 10.
- Model: `mlx-community/Qwen3.5-9B-4bit`, one directory for both servers.
- `mlx-rt-serve`: the server of this change (its sources as of commit f0b465a; the commits after
  it change tools and documents only), the `size` profile without MLX's CPU backend, MLX 0.32.5,
  Rust 1.97.1, Xcode 26.5, `MACOSX_DEPLOYMENT_TARGET=26.2`. Defaults: 16 sequences at once, the memory
  budget the GPU recommends.
- mlx-lm's server: mlx-lm 0.32.2 with mlx 0.32.5 and transformers 5.27.0 on Python 3.14.7, the
  version this repository's references are made with, started as the benchmark's
  `serve_mlx_lm.sh` starts it (`python -m mlx_lm.server --model <dir> --port <port>`, nothing
  else). The benchmark's own install script takes mlx-lm from its main branch instead.
- The benchmark: `scripts/benchmark.py` of `58cc538`, unmodified, with aiohttp 3.14.5; 3 warm-ups
  and 100 requests per level.
- Peak memory: the server process's `ri_phys_footprint` (`proc_pid_rusage`), sampled every second
  from its start to the end of the level, by [`tools/bench/siliconbench.py`](../tools/bench/siliconbench.py),
  which also starts and stops the server for one level. (The benchmark's own memory figure comes
  from a tool that watches the whole machine's GPU memory; it was not used.)

```sh
git clone https://github.com/WindChimeRan/SiliconBench && git -C SiliconBench checkout 58cc538
python -m venv py && py/bin/pip install mlx-lm==0.32.2 aiohttp
MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --profile size -p serve

# one level, one server; for each of chat and agent, and each of 1, 8 and 16
py/bin/python tools/bench/siliconbench.py level --benchmark SiliconBench/scripts/benchmark.py \
    --name serve --command 'target/size/mlx-rt-serve --model {model} --port {port}' \
    --model <dir> --split chat --concurrency 1 --out res
py/bin/python tools/bench/siliconbench.py level --benchmark SiliconBench/scripts/benchmark.py \
    --name mlx_lm --command 'py/bin/python -m mlx_lm.server --model {model} --port {port}' \
    --request-model <dir> --model <dir> --split chat --concurrency 1 --out res
# the agent split at 16 with the shortest rest of a prompt first
py/bin/python tools/bench/siliconbench.py level --benchmark SiliconBench/scripts/benchmark.py \
    --name serve_shortest --command 'target/size/mlx-rt-serve --model {model} --port {port} --prompt-share shortest' \
    --model <dir> --split agent --concurrency 16 --out res
py/bin/python tools/bench/siliconbench.py table res

# the prompts of both splits, token for token against mlx-lm's (the server running)
py/bin/python crates/mlx-rt-chat/tools/template_reference.py compare --model <dir> \
    --server http://127.0.0.1:8080 --prompts chat_benchmark_prompts.json --prompts agent_benchmark_prompts.json

# the answers of two runs, and mlx-lm's scores where they part
py/bin/python tools/bench/siliconbench_answers.py compare res/serve_chat_c1_outputs.jsonl \
    res/mlx_lm_chat_c1_outputs.jsonl --tokenizer <dir> --out answers.json
py/bin/python tools/bench/siliconbench_answers.py gaps answers.json --model <dir> --prompts chat_benchmark_prompts.json
# the agent split: tool calls out of both sides, as mlx-lm's server sends them
py/bin/python tools/bench/siliconbench_answers.py compare res/serve_agent_c1_outputs.jsonl \
    res/mlx_lm_agent_c1_outputs.jsonl --tokenizer <dir> --without-tool-calls --out answers_agent.json
# and mlx-lm's own greedy answers for the requests its server sent no text for
py/bin/python tools/bench/siliconbench_answers.py generate --model <dir> --prompts agent_benchmark_prompts.json \
    --missing-from res/mlx_lm_agent_c1_outputs.jsonl --out res/mlx_lm_generate_agent_outputs.jsonl
```

`benchmark.py` downloads the prompt files from the Hub at the revision it pins; `--prompts`
gives it a local copy. The raw results in [`bench/siliconbench/`](bench/siliconbench/), per
server, split and level: `benchmark.py`'s result file (`machine.host` emptied), its outputs file
(the answers), what it printed, and the footprint samples; the answer comparisons as
`answers_*.json` (the token ids where the answers part and mlx-lm's scores there; the texts are
in the outputs files).

For another harness, the server is started as

```sh
mlx-rt-serve --model {model_path} --served-model-name {model} --host 127.0.0.1 --port {port} [--api-key {key}]
```

It writes one line to standard error when it listens (the model is loaded by then) and one for
each answer it fails with (a 5xx, or a stream ended by an error; never the prompt), answers
`GET /health` and `GET /v1/models` (whose one id is `{model}`), and ends with status 0 on SIGTERM
or SIGINT. The `model` of a request is not checked. `benchmark.py` sends no `Authorization`
header, so under it the server runs without `--api-key`; with it, every endpoint but `/health`
asks for `Authorization: Bearer {key}`. Nothing else needs setting for this benchmark: the
defaults run 16 sequences at once (`--max-sequences`) within the memory the GPU recommends.

## The gaps, and what was done about each

Found by reading the script and mlx-lm's server (0.32.2, `mlx_lm/server.py`), and by running the
script against the server as it was on main ([below](#on-main)).

| What the benchmark sends or reads | mlx-lm's server | `mlx-rt-serve` before | Now |
|---|---|---|---|
| Earlier tool calls in `messages`: an assistant message with `content: null` and `tool_calls` whose `arguments` are a string of JSON; `tool` messages with `tool_call_id` (99 of the agent split's 100 requests) | Turns `null` into the empty string and reads the arguments into an object (`process_message_content`), then renders the model's own template | The string went to the template as it was; the template goes through the arguments one by one and failed on a string: 400 | The same two steps as mlx-lm, then the model's own template. A string that is not JSON is a 400 |
| Rendering of the template (transformers' Jinja environment) | `trim_blocks`, `lstrip_blocks`; `tojson` as `json.dumps` (`", "` and `": "`, non-ASCII and `<>&'` as they are, keys in the given order); values written as Python writes them | minijinja's defaults: blocks not trimmed, `tojson` compact with keys sorted and HTML characters escaped, `true`/`none` for `True`/`None`; a request's objects lost the order of their keys when read | As transformers, checked against it (below). The request's objects keep their order on the way to the template |
| Tools | None sent by the benchmark (the agent split describes its tools in the system message). mlx-lm passes `tools` to the template | Passed to the template, written by minijinja's `tojson` | Passed to the template, written as transformers writes them |
| `chat_template_kwargs: {"enable_thinking": false}` | Passed to the template | The same | Unchanged |
| `stream_options: {"include_usage": true}` | The usage on a chunk of its own with `choices: []`, only when asked for | Ignored: the usage always on the chunk with the finish reason. The script reads it there too | With the option, on a chunk of its own with no choices, as the OpenAI interface has it; without it, as before |
| `model` | Loads whatever the request names: the benchmark is given the model's path for it | Not checked; `/v1/models` listed `Qwen3` for the directory `Qwen3.5-9B-4bit` | Not checked; the directory's whole name, or `--name` / `--served-model-name` |
| `max_tokens`, `temperature: 0.0` | | Read (`max_completion_tokens` too) | Unchanged |
| System messages; `content` as a list of parts; `stop` | Parts joined to a string | The template reads them; `stop` strings are cut from the text | Unchanged (the benchmark sends a string for every `content` and no `stop`) |
| The stream: `data:` lines, `[DONE]`, `delta.content`, `finish_reason` | One chunk per token that has text | A first chunk with the role, then one per token (an empty text for a token that completes no character) | Unchanged |
| The model's tool calls in its answer | Taken out of `content` and sent as `delta.tool_calls`, whether the request had `tools` or not; finish reason `tool_calls` | Text in `content`, as the model wrote it | Unchanged, and left out on purpose: see below |
| `GET /v1/models` as the sign of readiness; `GET /health` | Both | Both | Both; one line on standard error when listening |
| 16 requests at once | `--decode-concurrency 32`, `--prompt-concurrency 8` by default | 16 sequences at once by default; more wait in the batcher's queue, none is refused | Unchanged; tested with 16 requests over 2 sequences |
| Prompts of up to 10,087 tokens, 16 at once | | No limit on a prompt's length but the memory budget | Unchanged; a prompt of 65,536 tokens was tried (below) |
| No `Authorization` header | No key | No key | `--api-key` is optional; without it nothing is checked |
| SIGTERM after the level | Ends | Ended by the signal (no handler) | Ends with status 0 |

### Tool calls in the answer

`benchmark.py` counts a chunk only when it has `content` or reasoning text, takes the time to
first token from the first such chunk, writes only `content` and reasoning to its outputs file,
and calls a request with no such chunk a failure. A server that moves a tool call out of
`content` into `tool_calls` therefore shows the script less text, a later first token, or a failed
request when the answer is a tool call alone. Its requests carry no `tools`, and in the OpenAI
interface a response has `tool_calls` only for a request that had `tools`. So the server sends
what the model wrote, in `content`, and does not read tool calls out of it: nothing in the
benchmark depends on that reading, and its counts depend on the text staying where it is.
Reading them for requests that do carry `tools` is not written.

mlx-lm's server does read them out, and under the script that shows: in the agent split 52 of
its 100 answers at concurrency 1 have no text (finish reason `tool_calls` in those the script
lists; 51 of the same 52 are a tool call alone from `mlx-rt-serve` and from mlx-lm's own
`generate`), and the script counts each as a failed request ("silent failure"); in the others
the text before the tool call is all the script sees, while its token count includes the call.
Its agent lines below are therefore over 48 or 49 requests, and its decode rate there divides
tokens that include the calls by the time after the first text.

### On main

The script against the server as it was on main (e69110b, the same build settings), agent split
at concurrency 16: 99 of 100 requests and the 3 warm-ups failed with 400, the 99 that carry
earlier tool calls; the one that does not was answered. `/v1/models` named the model `Qwen3`, and
SIGTERM ended the process by the signal (status -15). Raw results in
[`bench/siliconbench/main/`](bench/siliconbench/main/). The chat split was not run on main.

## The prompts, token for token

`template_reference.py compare` renders every request of both prompt files as mlx-lm's server
does (`process_message_content`, then the tokenizer's `apply_chat_template` from transformers
5.27.0 with `enable_thinking=False`) and asks the running server for the same request's tokens
(`POST /tokenize`): 200 of 200 requests equal, 561,167 prompt tokens
([`template_comparison.json`](bench/siliconbench/template_comparison.json)). The test
`the_chat_template_is_rendered_as_transformers_renders_it` does the same in CI on a small
template with tools, earlier tool calls, non-ASCII text and keys out of order.

## A long prompt

One request of 65,536 prompt tokens (synthetic text) and 16 tokens out, on the server with its
defaults: answered in 71.9 s, finish reason `length`; the footprint went from 4.96 GiB to 14.03 GiB
(2,049 blocks of 32 tokens held, 128 snapshots of the model's state, 6.3 GiB of them), nothing
preempted, within the default budget of 222.7 GiB ([`long_prompt.json`](bench/siliconbench/long_prompt.json)).
No request of the benchmark is longer than 10,087 tokens.

## Answers

Greedy decoding, so two servers that compute the same scores give the same text; where they part,
the question is whether they part at a near tie. `siliconbench_answers.py compare` reads two
outputs files of `benchmark.py`, compares the answers request by request, and for those that
part gives the first token where they do; `gaps` then runs mlx-lm's model on the prompt and the
common tokens and reads its scores of the two tokens. Milestone 4's rule for bfloat16 rounding
([design.md](design.md)) counts a parting where the two scores are within one bfloat16 step as
a tie. At the scores where these answers part (17 to 29) one step is 0.125.

| Split | Compared | Identical | Where the others part (token) |
|---|---|---|---|
| chat | `mlx-rt-serve` against mlx-lm's server, both at 1 | 64 of 100 | 3 to 220, median 50 |
| chat | `mlx-rt-serve` at 8 against itself at 1 | 61 of 100 | 3 to 122, median 33 |
| chat | `mlx-rt-serve` at 16 against itself at 1 | 59 of 100 | 4 to 220, median 35 |
| chat | mlx-lm's server at 8 against itself at 1 | 62 of 100 | 3 to 185, median 39 |
| chat | mlx-lm's server at 16 against itself at 1 | 66 of 100 | 3 to 150, median 33 |
| agent | `mlx-rt-serve` against mlx-lm's server, both at 1, tool calls taken out of both | 28 of 48 | 2 to 254, median 53 |
| agent | `mlx-rt-serve` at 1 against mlx-lm's `generate`, on the 52 requests mlx-lm's server sent no text for | 48 of 52 | 7 to 13, median 12 |
| agent | `mlx-rt-serve` at 8 against itself at 1 | 78 of 100 | 0 to 138, median 41 |
| agent | `mlx-rt-serve` at 16 against itself at 1 | 75 of 100 | 2 to 179, median 23 |
| agent | mlx-lm's server at 8 against itself at 1 | 23 of 48 | 1 to 254, median 53 |
| agent | mlx-lm's server at 16 against itself at 1 | 28 of 48 | 2 to 139, median 53 |

Chat, `mlx-rt-serve` against mlx-lm's server at 1: of the 36 answers that part, mlx-lm's scores
of the two tokens at the parting place are equal in 14, one step apart (0.125) in 21 and two
steps apart (0.25) in one (`p062_long_out256`, at its 128th token: " Second" 18.375 against
" Race" 18.625; `mlx-rt-serve`'s own scores there were not read: it does not give log
probabilities). In 35 of the 36 the two tokens are mlx-lm's two best; in the other
(`p037_medium_out256`) three tokens are within one step and `mlx-rt-serve` took the third.
mlx-lm's scores here come from reading the prompt and the common tokens in one pass, not as its
server read them, so a tie there may fall either way in the server.

Agent, `mlx-rt-serve` against mlx-lm's server at 1: mlx-lm's server sends text for 48 of the
100 requests, the text before a tool call where there is one; `mlx-rt-serve`'s answers are
compared with their tool calls taken out too. Of the 20 that part, mlx-lm's scores of the two
tokens are equal in 7 and one step apart in 13; in 18 the two tokens are mlx-lm's two best, in
the other 2 three tokens are within one step. For the other 52 requests the script has no answer
of mlx-lm's server to compare with, so they are compared with mlx-lm's own greedy answers
(`siliconbench_answers.py generate`: mlx-lm 0.32.2's `stream_generate`, one request at a time,
tool calls left in the text): 48 of 52 identical. Of the 4 others, mlx-lm's scores are equal in 2
and one step apart in 1; in the fourth (`a077_vlong_bfcl_v3`) mlx-lm's answer ends after
`</function>`, where `mlx-rt-serve` writes the two tokens of `\n</tool_call>` first (mlx-lm's
score of the end of the turn there was not read). One of the 52 (`a085_long_clawsbench`) has
no text from mlx-lm's server but text from mlx-lm's `generate` and from `mlx-rt-serve`: mlx-lm's
two ways of running the model part there.

Neither server gives the same answers at 8 or 16 as at 1, and they differ from themselves about
as often as from each other: a batch of several sequences can take other kernels and sum in
another order than one sequence (both servers batch), and greedy decoding turns the first
difference at a near tie into a different text. The answers of mlx-lm's server at 8 and 16 are
compared over the requests it answered with text at both levels.

## Numbers

Apple M3 Ultra 256 GB, one run per level, the two servers in turns with a fresh server each time;
other users' programs were running on the machine (one-minute load averages of 1.3 to 9.9 at the
starts of the levels), and the script and both servers ran at nice 5 (the shell's priority for
jobs it starts in the background), alike for both. The columns are `benchmark.py`'s, from its
result files, and the peak footprint of the server process. "Throughput" is the script's decode
rate of one request (its tokens after the first over the time after its first text), averaged
over requests; "Output" is all output tokens of the level over its wall time.

| Split | Concurrency | Server | Failed | TTFT avg (ms) | TTFT p99 (ms) | Throughput avg (tok/s) | Output (tok/s) | ITL avg (ms) | Latency p50 (s) | Wall (s) | Peak footprint (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chat | 1 | mlx-lm | 0 of 100 | 833.2 | 2967.5 | 97.9 | 51.8 | 10.2 | 1.13 | 175.7 | 8.42 |
| chat | 1 | `mlx-rt-serve` | 0 of 100 | 805.6 | 2976.1 | 117.1 | 57.2 | 8.5 | 1.00 | 156.7 | 7.96 |
| chat | 8 | mlx-lm | 0 of 100 | 5619.7 | 12987.2 | 10.6 | 50.8 | 94.6 | 12.58 | 176.8 | 20.37 |
| chat | 8 | `mlx-rt-serve` | 0 of 100 | 1392.5 | 7823.3 | 13.1 | 85.8 | 76.1 | 6.66 | 103.8 | 9.82 |
| chat | 16 | mlx-lm | 0 of 100 | 8282.2 | 18297.7 | 4.5 | 50.2 | 221.9 | 23.71 | 176.9 | 41.33 |
| chat | 16 | `mlx-rt-serve` | 0 of 100 | 2803.4 | 14785.8 | 7.3 | 93.4 | 137.0 | 12.82 | 95.4 | 12.46 |
| agent | 1 | mlx-lm | 52 of 100 | 4171.4 | 8996.4 | 112.3 | 15.0 | 8.9 | 5.59 | 445.1 | 11.05 |
| agent | 1 | `mlx-rt-serve` | 0 of 100 | 3755.1 | 8679.1 | 110.7 | 17.9 | 9.0 | 4.34 | 447.6 | 8.30 |
| agent | 8 | mlx-lm | 51 of 100 | 14546.9 | 25926.8 | 3.8 | 14.9 | 262.3 | 48.41 | 452.7 | 28.63 |
| agent | 8 | `mlx-rt-serve` | 0 of 100 | 13902.1 | 51928.4 | 4.5 | 20.3 | 224.1 | 27.22 | 403.2 | 13.67 |
| agent | 16 | mlx-lm | 51 of 100 | 21935.3 | 76378.1 | 1.7 | 14.2 | 603.9 | 105.69 | 482.4 | 48.56 |
| agent | 16 | `mlx-rt-serve` | 0 of 100 | 50616.0 | 156813.2 | 3.6 | 17.6 | 281.5 | 71.61 | 465.1 | 16.85 |
| agent | 16 | `mlx-rt-serve --prompt-share shortest` | 1 of 100 | 35716.9 | 236126.9 | 4.0 | 19.4 | 251.5 | 35.71 | 391.9 | 14.55 |

mlx-lm's agent lines are over the 48 or 49 requests it answered with text: the requests it
sent no text for (its tool calls) are failures to the script and out of its averages (but not out
of the level's wall time), and its token counts include the calls, which the script never sees.
Read the agent lines side by side with that in mind.

- Chat at 1: `mlx-rt-serve` decodes a request at 117.1 tok/s against 97.9 (1.20 times; the
  same ratio as workload 1 of [bench.md](bench.md) on this machine), first tokens alike (805.6
  against 833.2 ms on average).
- Chat at 8 and 16: 85.8 and 93.4 tok/s of output against 50.8 and 50.2, the level done in 103.8
  and 95.4 s against 176.8 and 176.9; first tokens after 1.39 and 2.80 s on average against 5.62
  and 8.28 s; peak footprint 9.82 and 12.46 GiB against 20.37 and 41.33. mlx-lm's server batches
  this model (its caches have `merge`), but its output rate on this split stays where it is at 1;
  why was not looked into.
- Agent at 1: alike but for the failures (decode 110.7 against 112.3 tok/s, first token 3.76
  against 4.17 s); prompts are 4,618 tokens on average and reading them is most of the level.
- Agent at 8 and 16: every request answered, the level in 403.2 and 465.1 s against 447.6 at 1
  (the level's prompt tokens over its wall time: 1,145 and 993 tok/s against 1,032). Reading
  the prompts is the level, and it is not faster with more of them at once: neither server's
  level is much shorter at 8 or 16 than at 1. The time between tokens is shorter than mlx-lm's
  (224.1 and 281.5 ms against 262.3 and 603.9) and the footprint much lower (13.67 and 16.85 GiB
  against 28.63 and 48.56). The time to first token is not better: at 8, 13.9 s on average
  against mlx-lm's 14.5 s over its 49, but 51.9 s at the 99th percentile against 25.9 s; at 16,
  50.6 s on average against 21.9 s and 156.8 s at the 99th percentile against 76.4 s, the
  slowest request taking 203 s of the script's limit of 300. This follows from the batcher's
  default for prompts (`PromptShare::Even`, chosen in milestone 11 for the time per output token
  at 8 clients): the prompts waiting share each step's prompt tokens evenly, so with 16 prompts
  of several thousand tokens waiting, a prompt's first token comes when most of the others are
  read too, and in a closed loop, where each answered request is replaced at once, a long prompt
  keeps sharing with new arrivals (not measured request by request).
- Agent at 16 with the batcher's other share, `--prompt-share shortest` (the prompt with the
  shortest rest first), one run in a later session (load average 7.9 at its start): the first
  token after 35.7 s on average and 7.8 s at the median against 50.6 and 42.5 s with the even
  share, the level in 391.9 s against 465.1, the footprint 14.55 GiB. But the longest prompts now
  wait behind the shorter ones that keep arriving: 236.1 s at the 99th percentile, and one
  request, `a022_vlong_bfcl_v3` (one of the split's longest prompts), failed at the script's limit
  of 300 s (its error has no text, as a timeout of the script's HTTP client has). Its averages are
  over the other 99. Neither share is better than mlx-lm's server on the 99th percentile at 16; a
  share that also bounds how long a prompt waits was not tried.

The script's warning that a server "bundles multiple tokens per SSE delta" (13 to 19 of 100
requests, for both servers) is not about bundling here: the usage's completion tokens count the
end-of-turn token, which has no text, so an answer of under 20 tokens is over 5 % short of its
count in chunks (16 of the chat answers are). For mlx-lm's agent lines the tool calls add to it
(20 of its 48 or 49, at 3.2 to 3.5 times).

## What is not covered

- SiliconBench's other parts: its fidelity part (a classification task checked against a
  reference run on another vendor's GPU), its other engines (llama.cpp, vllm-metal, oMLX and
  others), its other models and machines, its report scripts, and its own memory figure (a tool
  that watches the whole machine's GPU memory). Only `benchmark.py`, against two servers.
- One model, one machine, one run per level: no spread between runs is measured, and the machine
  was shared. A difference of a few percent between the two servers is within what such a run
  can show.
- mlx-lm's server at the release this repository's references use (0.32.2 from PyPI), not its
  main branch as the benchmark's install script takes it, and on Python 3.14, not 3.12.
- The model's tool calls read into `tool_calls` (see above): `mlx-rt-serve` still sends them as
  text in `content`, and `tool_choice` and structured output are not read. A client that wants
  them parsed has to parse the model's format itself.
- Thinking on: the benchmark turns it off. With it on, `mlx-rt-serve` sends the thinking in
  `content` (it has no `reasoning_content`); the script times both alike, but its outputs file
  would have the thinking as the answer.
- `benchmark.py` records `framework_version` as null for this server: its version probes know
  only the engines it installs. The commit is under Setup.
