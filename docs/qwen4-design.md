# Qwen4 in mlx-rt-models: design and measurements

The text model of Qwen4 (`qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`) in `mlx-rt-models`, feature
`qwen4`: what is computed, how it is laid out over the library, what was measured, and what is
left. Speed and memory are from an Apple M6 32 GB with the library built from source for macOS
26.2; correctness runs are from an M3 Ultra 256 GB. The checkpoint is a 35B-A3B conversion with
3-bit expert stacks, 5-, 6- and 8-bit dense matrices, a 4-bit n-gram table and a
multi-token-prediction head (29 GB in files).

What is computed follows the reference implementation named in the notices of
`crates/mlx-rt-models/src/qwen4/*.rs`; the checks against it are in section 6.

## 1. The model

| | |
|---|---|
| Width, layers | 2,048; 40 layers: three gated delta layers, then one layer of attention over selected blocks, ten times |
| Hyper-connections | 4 residual streams (`[tokens, 8192]`), low rank 256, around every mixer and every expert layer (81 in a pass) |
| Experts | 256 of 2048 → 512 → 2048, 8 picked per token, a shared expert beside them |
| Gated delta | 16 key heads and 32 value heads of 128; the memory is float32 |
| Attention | 16 query heads over 2 key heads of 256; a scorer of 4 heads of 128 |
| Selection | a query with more than 2,051 positions before it reads its 512 best-scoring blocks of 4 positions and the positions after its last complete block |
| N-gram layer | before layer 1: 16 hashed rows of 128 values per token from a table of 160 million rows (12.8 GB) |
| Head | 248,320 tokens, not tied to the embedding |
| Multi-token prediction | one more attention layer and its own tail, giving the token after the next |

What a decoding step reads is its bound on this hardware. The products of a step alone, with
nothing else of the model, take 19.9 ms (dense 15.6 ms, of which the head 2.9 ms; experts
4.4 ms).

## 2. Layout

| Part | Where | Notes |
|---|---|---|
| Loader, two key layouts | `qwen4/load.rs`, `config.rs` | the head (`mtp.*`) is loaded only when asked for; the vision tower is not loaded |
| Hyper-connections | `qwen4/hyper.rs`, `hyper_kernel.rs` | three Metal kernels: grouped norm; add-back fused with the next norm; mix. Bit for bit what the plain operations give. In a pass of a few positions two more compute the packed projections with their activations and the mix (`hyper_kernel::projected`) |
| Gated delta layers | `qwen35` (shared) | Qwen3.5's layer and kernels with a sigmoid output gate; over a piece of a prompt the convolution and its activation are one kernel that writes queries, keys and values apart (`conv_span_parts`), bit for bit what the concatenation, MLX's convolution and the activation give |
| Attention over selected blocks | `qwen4/qsa.rs` | block keys kept as rows beside the keys and values; the scorer's unfinished block is the layer's state; scores in float32; the listed blocks are read by `CacheView::attend_groups` |
| Experts | `qwen4/moe.rs`, `moe_kernel.rs`, `experts_kernel.rs`, `experts_tiles.rs` | the library's gathered quantized products; tokens sorted by expert from 3 rows up; in a piece of a prompt the sorted pairs' products are two kernels in tiles of each expert's pairs (`experts_tiles`) and their outputs are summed by one; ties go to the lower index. In a pass of a few tokens the picks are one kernel, the picked experts two and the shared expert two (`moe_kernel::route`, `experts_kernel::stacked`) |
| N-gram layer | `qwen4/ple.rs`, `hash.rs` | the table stays in the files and is read by row through `RowTable` |
| Head and proposals | `qwen4/mtp.rs` | the model proposes the token after the one a step picks |
| Draft model | `qwen4/dflash.rs` | a small model that guesses several tokens a step from the states of five layers (section 8) |
| Serving | `qwen4/served.rs` | `BatchModel` for the library's batcher |
| Chat | `mlx-rt-chat`: `tiktoken.rs`, `qwen4.rs` | the checkpoint's own vocabulary and chat format; reasoning and tool calls split out of an answer |

Projections are multiplied as stored.

## 3. What the library gained

All additive; models that do not use them behave as before.

| Item | Interface |
|---|---|
| A model reads token ids on the host, and is given the tokens before a span | `BatchModel::reads_token_ids`, `BatchModel::history`, `Batch::history` |
| A model is told when a request is admitted | `BatchModel::admitted` (Qwen4 has the prompt's table rows read ahead) |
| A model proposes tokens itself, sampled with the request's own sampler | `BatchModel::proposes`, `BatchModel::propose`, `ModelProposer` |
| A model's head goes on from its own proposal to the tokens after it, down to a floor of its own chance | `BatchModel::proposes_further`, `BatchModel::proposal_state`, `BatchModel::propose_further`, `ModelProposer::floor` |
| Attention over selected groups of positions, read in place from the paged pools | `CacheView::attend_groups`, `SelectedGroups`, `GroupRead` |
| Table rows: a row cache, rows read ahead, unpacking on the host, a file with one record per row, reads past the file cache | `RowTable::with_cache`, `prefetch`, `take_on_host`, the records file |

In `examples/serve`: the head is loaded when the checkpoint has one (`--mtp off` for none), and
where it is the only proposer it is asked at every step; `--table-records`, `--table-cache-rows`
and `--table-file-cache` set how the table is read.

## 4. Measurements

Served by `examples/serve`, one request at a time, greedy, prompts of token ids nothing of which
is cached, 128 tokens out; the second and third request of a size.

| | Without the head | With the head (the default) |
|---|---|---|
| First token, 1,024 tokens | 0.73 s | 0.74 to 0.75 s |
| First token, 4,096 tokens | 2.74 to 2.76 s | 2.80 to 2.83 s |
| First token, 16,384 tokens | 12.35 to 12.61 s | 12.34 to 12.37 s |
| First token of the first request of a size, 1,024 tokens | 0.88 s | 0.91 s |
| First token of the first request of a process, 1,024 tokens | | 1.55 s |
| Prompt rate at 4,096 tokens, to the first token | 1,495 tokens/s | 1,463 tokens/s |
| Decode after 1,024 / 4,096 / 16,384 tokens | 42.5 / 41.2 / 40.2 tokens/s | 61 to 62 / 56 to 60 / 58 to 60 tokens/s |
| Peak footprint of the process | 20.6 GB | 21.2 GB |

With every step of a prompt fixed at 2,048 tokens (`--step-tokens 2048 --alone-step-tokens
2048`) the first token comes at 0.68 / 2.60 / 12.06 to 12.34 s with the head, for 0.5 GB more at
the peak.

The synthetic prompts above are easy to guess after. On chat prompts, 200 tokens out:

| Prompts | Without the head | With the head | Proposals taken |
|---|---|---|---|
| 12 mails with an instruction to answer in JSON | 41.5 tokens/s | 53.3 tokens/s | 75.5 % |
| 6 free long-form | 42.1 tokens/s | 51.9 tokens/s | 68.2 % |
| the same two sets at temperature 0.7 | | 52.3 and 51.3 tokens/s | 76.0 % and 68.7 % |
| a long document, a question to answer in JSON | 39.1 tokens/s | 55.9 tokens/s | 94.8 % |
| the same document, a free answer | 38.9 tokens/s | 52.6 tokens/s | 83.3 % |

Steps, without the batcher: a 2,048-token chunk at the start of a sequence takes 1.19 s (1,722
tokens/s). A decoding step takes 24.0 ms for one row and 28.7 ms for two; with the head 27.5 ms
and 32.2 ms.

What each step of the work gave, on the same machine and checkpoint:

| Step | First token at 1,024 / 4,096 / 16,384 tokens | Decode |
|---|---|---|
| Plain port | 0.86 / 3.32 / 14.92 s | 42.5 tokens/s |
| Hyper-connection kernels; the experts' sum in one kernel | 0.74 / 2.76 / 12.60 s | 43.1 |
| The head proposing at every step | 0.74 / 2.81 / 13.2 to 13.7 s | 52.6 and 53.4 on the chat prompts, 48.6 and 51.7 after the long document |
| Selected blocks read in place | 0.75 / 2.80 / 12.34 s | 51.9 and 53.3; 52.6 and 55.9 after the long document (38.9 from 36.8 without the head) |

The gated delta layers' convolution over a chunk as one kernel, measured later with the `qwen4`
example, back to back with the same build without it (no head; the example's prompt of token
ids): 1,024 tokens in 0.63 s from 0.64, 4,096 in 2.45 s from 2.53 (its chunks in 1.17 and 1.27 s
from 1.21 and 1.32), 16,384 in 12.5 s from 12.9; decode steps and peak memory as before. Outside
the packed products, a chunk's time is otherwise spread thin: per layer and chunk the recurrence
takes 2.8 ms, a hyper-connection's add and norm 0.65 ms and its mix 0.4 ms at the rate memory is
read and written, the experts' rows gathered 0.6 ms (`tests/qwen4/prefill_parts.rs` measures each
by itself). In that example every chunk reads its own rows of the table first, which shows from
the third chunk of token ids that do not repeat (1.66 s a chunk from 1.25); with the rows read
ahead as the server reads them (`--read-ahead`) the 16,384 tokens take 11.1 s, their chunks
growing from 1.17 to 1.52 s with the attention's selection and read.

### A decoding step in fewer pieces of work

On an Apple M3 Ultra 256 GB a decoding step is bound by how many kernels it starts, not by what
they read: the 40 layers start about 1,850, a layer's experts 23 and each of its two
hyper-connections 7, and no part stands out by the time a kernel takes. A gathered product also
binds its whole stack of experts, which ends MLX's command buffer at every one of them. So in a
pass of up to 8 positions (`Config::experts_stacked_upto`, `Config::step_kernels_upto`; 0 turns
either off) the model's own kernels compute:

- the picks and their weights from the router's probabilities, in one kernel;
- the gate and up products of the picked experts with their activation in one, and the down
  products with the weighted sum in another, each reading an expert where it lies in its stack
  behind a view of one expert;
- the shared expert in two, the second with its gate and the addition to the picked experts' sum;
- a hyper-connection's down and inject products in one, and its up product, sigmoids and mix in
  another.

The experts in files (`--experts-dir`) keep their own kernels; they take those of the
hyper-connections and the shared expert.

Measured with the `qwen4` example after a prompt of 512 tokens, 128 steps, median step, and
served by `examples/serve` on 14 chat prompts at temperature 0 (1,222 tokens out):

| | Before | Experts and picks | All of the above |
|---|---|---|---|
| A step of 1 row | 16.1 ms | 14.9 ms | 13.8 ms |
| A step of 2 rows | 18.9 ms | 17.5 ms | 15.9 ms |
| A step of 4 rows | 23.5 ms | 21.7 ms | 19.2 ms |
| Served without the head | 57.5 tokens/s | | 74.5 tokens/s |
| Served with the head | 87.9 tokens/s | | 107.3 tokens/s |
| Peak memory of the example | 17.6 GB | 17.6 GB | 17.6 GB |

By what each part adds to a step evaluated at once, the experts went from 4.3 to 2.4 ms and the
hyper-connections from 5.0 to 3.4 ms; the gated delta layers stay at 3.3 ms and are now the
largest part.

The kernels of the picks and of the picked experts give the bits of the operations they replace
at any number of tokens. Those of the hyper-connections and the shared expert give them for one
position, and compute every position of several as one alone is computed, where MLX's packed
product of several rows adds in another order. So a step of one row is unchanged in every bit:
without the head the 14 served answers are the same text as before. A step of several rows
differs in its last bits from before, and with the head answers part where two tokens are
close, as they already part from the answers without it: 12 of the 14 differ from before, and 11
differ from those without the head where 12 did.

The kernel of a hyper-connection's down and inject products reads each of the two as it is
packed. A connection whose two are packed differently (11 of this checkpoint's 80, in 5 and in 6
bits) used to be left to the plain operations and takes the kernels as the others do
(`Config::step_kernels_mixed`): a step of 1 row in 10.4 ms for 10.55, of 2 rows in 12.5 for
12.75, of 4 in 15.25 for 15.7 (240 steps after 1,024 tokens, twice). One row has the same bits:
served without the head, 23 of 24 answers are the same, and the prompt of the other ends in a
piece of 8 tokens, a pass of several rows. Several rows have other last bits in those
connections, as in the others: the scores after 4 tokens read at once following 512
differ by 0.41 on average, and served with the head 17 of 24 answers of 64 tokens differ
somewhere from those before.

### A step with proposed tokens

A step that checks proposed tokens reads two or three positions of a sequence. The gated delta
layers' convolution over them took the one kernel of a piece of a prompt only from as many
positions as it keeps inputs (3): a step of two positions, the default with the head, went
through a concatenation, MLX's convolution, the activation and their copies, and its kernels
waited for one another 885 times where those of a step of three positions do 764 times. It takes
the one kernel now, which gives the same bits at any length (`tests/qwen35/conv_step.rs`).

Apple M3 Ultra 256 GB, the `qwen4` example after a prompt of 1,024 tokens, 240 steps, median
step, twice each:

| Positions in a step | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Before | 10.41 ms | 12.45 ms | 13.86 ms | 15.30 ms |
| After | 10.38 ms | 11.98 ms | 13.84 ms | 15.32 ms |
| Before, with the head | 11.29 ms | 13.49 ms | 14.97 ms | 16.63 ms |
| After, with the head | 11.31 ms | 13.05 ms | 14.92 ms | 16.62 ms |

Served on 48 chat prompts at temperature 0, up to 256 tokens each, after two that are not
counted, decode time from the first token to the last: 132.3 and 131.8 tokens/s from 127.8 and
128.1 with the head's one token (a step in 13.56 ms from 14.00), 94.1 from 94.7 without the
head, a step of one position, which is the same within what two runs differ by. The 48 answers
are the same text before and after, with the head and without, and so are the steps and the
proposed tokens that held (2,129 of 2,540). Peak memory is the same (28.2 GB of MLX's). With the
experts in files (`--experts-dir`), with the head: a step of 1, 2 and 3 positions in 23.6, 30.7 and 35.2 ms from 23.6, 31.2 and 35.3.

What is left of a step of several positions is work, not waiting: a step of 3 has no more
kernels in a row than a step of 1, and each position more costs about 1.7 ms of products. MLX's
packed product of 2 or 3 rows reads the matrix once for all of them; a thread per row, as its
product of one row does it, is slower here (with the head 14.1, 17.5 and 20.5 ms for 2, 3 and 4
positions against 13.1, 14.9 and 16.6).

### A decoding step sent as it is built

MLX runs the kernels of a command buffer side by side until one reads what another of them
wrote; there it places a barrier, and the device finishes all it has before it goes on. So a
step's time is the work of its kernels plus what its chain of dependent kernels costs: with the
kernels above a step of one row started about 1,330 kernels behind 860 barriers, and the same
kernels in an order that takes 150 barriers more took 0.8 ms more, about 5 µs a barrier.
Kernels that run side by side cost little by their number. Two changes follow.

- **A decoding step is sent to the device layer by layer** (`Config::step_sent_every`, 1; 0
  sends the step whole). A step of one evaluation is built on the host for 2 ms and encoded for
  3.4 ms before the device has anything to do; sent as each layer is built, the device works
  through the first layers while the host builds the rest. The values are the same. A pass
  with a piece of a prompt in it is sent as before.
- **A layer's experts are four kernels in a decoding step** (`Config::step_fused_upto`, 8
  positions; 0 for the kernels above alone): the router's scores with the shared expert's gate
  and its first two products; the softmax with the picks; the picked experts' first products;
  their down products with the shared expert's and the sum. That is 5 kernels and 3 barriers
  a layer fewer. For one position each gives the bits of the operations it replaces: the
  router's product as MLX's kernel for one row of a plain matrix computes it, the softmax as
  MLX's kernel for one row. Every position of a step of several is computed as one alone is.

The experts in files (`--experts-dir`) keep the kernels and the order they had: their steps
already send each layer's reads ahead, and with the two changes a step of one row measured the
same and a step of two rows 1 ms more.

Measured as above, the baseline being the table's last column on the same day:

| | Before | Sent layer by layer | And the experts in four kernels |
|---|---|---|---|
| A step of 1 row | 13.3 ms | 11.1 ms | 10.6 ms |
| A step of 2 rows | 15.6 ms | 13.1 ms | 12.7 ms |
| A step of 3 rows | 16.8 ms | 14.1 ms | 13.7 ms |
| A step of 4 rows | 18.7 ms | 15.9 ms | 15.4 ms |
| Served without the head | 75.5 tokens/s | | 96.5 tokens/s |
| Served with the head, one proposed token | 105.9 tokens/s | | 133.3 tokens/s |
| Served with the head, two proposed tokens | 114.2 tokens/s | | 136.0 tokens/s |
| Peak memory of the example | 17.6 GB | 17.6 GB | 17.6 GB |
| The experts in files, 1 row | 22.7 ms, 10.9 GB | | 22.8 ms, 10.9 GB |
| The experts in files, 2 rows | 30.0 ms, 11.7 GB | | 30.1 ms, 11.7 GB |

A step of one row is unchanged in every bit, and a piece of a prompt is read by the operations
it was read by before: the 14 served answers are the same text as before without the head, and
with it at one and at two proposed tokens. A step of several rows may differ from before in its
last bits
(`Config::step_fused_upto` of 1 keeps the kernels to steps of one row).

A step of one row now starts about 1,130 kernels behind 740 barriers. What was tried and left
out, because the step did not get shorter: the gated delta layers' four input products in one
kernel, their convolution with the norms and gates in one, and their output's norm and gate
inside the output product (three barriers a layer fewer, but each kernel's own threads then
compute more one after the other, and the step took 0.2 ms more); a packed product of several
rows that reads its matrix once for all of them (the products are bound by what a thread
computes, not by what it reads: 3 rows took 2.7 ms more); and larger command buffers
(`MLX_MAX_OPS_PER_BUFFER`, `MLX_MAX_MB_PER_BUFFER`: no change).

More detail: `docs/bench/qwen4-kernels` (hyper-connections, attention read in place) and
`docs/bench/qwen4-rows` (table rows).

### What a piece of a prompt costs

Measured on an Apple M3 Ultra 256 GB, the experts in memory, prompts of the token ids of real
text. Served by `examples/serve`, the pass that reads a piece of a prompt takes a fixed part and
a part by the token:

| Tokens of the piece | 16 | 32 | 128 | 256 | 512 | 512 after 8,000 |
|---|---|---|---|---|---|---|
| The pass | 43 ms | 57 ms | 100 ms | 156 ms | 270 ms | 292 ms |

From 128 tokens on that is about 43 ms and 0.44 ms a token; in the `qwen4` example a piece of
2,048 takes 0.87 s, 0.40 ms a token beyond the fixed part. So a prompt is read fastest in few
long pieces: 8,000 tokens to the first token in 4.55 s in pieces of 512, 4.06 s in pieces of
1,024 and 3.85 s in pieces of 2,048 (`--step-tokens`, with `--snapshot-every` 16, 32 and 64
under `--exact-resume on`, where a piece ends at every snapshot).

The device is busy for the whole pass. Of a served piece of 512 tokens (270 ms) the host builds
the graph for 3 ms and sends it for 8 to 10 ms, layer by layer while the device computes
([`Cx::yield_point`]), and waits the rest. By what each part adds to the one evaluation of a
piece (`qwen4 --prefix-prompt`, summed over the layers):

| Part | 128 tokens | 512 tokens |
|---|---|---|
| The experts with the hyper-connection around them | 75 ms | 138 ms |
| The gated delta layers (30) | 23 ms | 73 ms |
| Attention (10 layers) | 5 ms | 28 ms |
| The hyper-connections before the mixers | about 0 | 19 ms |
| The n-gram table, the embedding, the head | 3 ms | 4 ms |
| The pass | 105 ms | 262 ms |

The part by the token is the products themselves: about 2.7 thousand million multiply-adds a
token over the 40 layers, 6 to 7 million million a second at 0.40 to 0.44 ms a token. The fixed
part is in the experts. MLX's kernel for pairs sorted by their experts computes every picked
expert in tiles of 16 pairs, each of which unpacks the expert's matrix; a piece of 128 tokens
has about four pairs an expert, so every one of the 256 experts of a layer is unpacked for a
tile that is a quarter full. With one token repeated, whose positions pick few different
experts, the same piece takes 85 ms for 108 and its experts 36 ms for 60, the other parts the
same. Below 128 tokens the pairs are computed one by one and a piece costs by its pairs
whatever experts they are: 32 tokens take 51 ms with one token repeated as with text. These
times and the table are with MLX's kernels for the picked experts;
[the model's own](#the-picked-experts-of-a-piece-in-tiles) came after them.

Tried for the pieces and left out: MLX's command buffers larger or smaller
(`MLX_MAX_MB_PER_BUFFER` 10 and 4,000, the first with `MLX_MAX_OPS_PER_BUFFER` 10: pieces of 32
to 2,048 tokens within 4 % of the default, those of 128 within 1 % over three runs each; with
100,000 MB and 4,000 operations 14 to 48 % slower), and the
kernels of a decoding step's picked experts for pieces of up to 32 tokens
(`Config::experts_stacked_upto` 32: a piece of 16 tokens in 35 ms for 38, one of 32 in 48 for
51, the same values; the limit stays where the steps of several rows were measured).

One piece of a prompt cannot be made of two without other values: the products of MLX choose
their kernel, and how they divide a sum, by the number of rows, so the same 2,048 tokens read
in pieces of 2,048, 1,024, 700, 512, 256 or 128 leave six different sets of scores for the
tokens after them (the first token's score 24.250 to 24.500 over the six, the second's 26.875
to 27.875, the same tokens picked). That is why a batcher with `exact_resume` ends a piece at
every position a later request may resume from, and why each such position costs a pass's
fixed part.

### The picked experts of a piece in tiles

The model's own kernels compute the picked experts of a piece (`qwen4/experts_tiles.rs`,
`Config::experts_tiles`). They are MLX's kernel for pairs sorted by their experts with three
changes: a tile holds 8, 16, 24 or 32 pairs of one expert, as many as the expert has left, so
its weights are unpacked once for up to 32 pairs and only the blocks of 8 pairs that have pairs
are multiplied; the gate and up products of a tile are one kernel over one copy of the inputs,
with their activation; and the inputs are read by the pairs' places and not gathered first. The
sums are MLX's: the same bits wherever MLX takes its kernel, from 4 pairs an expert on.

Below 4 pairs an expert MLX computes each pair by a kernel of its own, which costs by the pair
about six times what a full tile does, so that a piece of 112 tokens took longer than one of
128. The kernels compute those pieces too, from 2 pairs an expert on
(`Config::experts_tiles_from`; 64 tokens here), with the sums of a longer piece: other values in
the last bits than MLX's kernel for one pair gives.

A piece of a prompt in the `qwen4` example after the same text, the median of 8 pieces (4 of
2,048), before and after:

| Tokens of the piece | 16 | 32 | 48 | 64 | 96 | 112 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Before | 38 ms | 52 ms | 70 ms | 81 ms | 112 ms | 131 ms | 106 ms | 164 ms | 279 ms | 519 ms | 977 ms |
| After | 38 ms | 52 ms | 70 ms | 67 ms | 83 ms | 94 ms | 98 ms | 153 ms | 266 ms | 493 ms | 935 ms |
| Tokens/s after | 420 | 620 | 690 | 960 | 1,160 | 1,190 | 1,310 | 1,680 | 1,930 | 2,080 | 2,190 |

By part (`qwen4 --prefix-prompt`), the experts of a piece of 128 tokens went from 55 to 48 ms
of a pass of 101 and now 91, those of 512 from 121 to 109 ms of 262 and now 249; the picked
experts' products are 41 ms of the 48. The peak of memory is 0.1 to 0.3 GB higher for pieces of
64 to 1,024 tokens (17.7 GB for 17.4 at 256) and the same at 16, 32 and 2,048. Decoding steps
and the experts in files (`--experts-dir`) do not take these kernels: with the experts in
files a piece of 128 tokens takes 187 ms and one of 512 440 ms, as before. Four prompts of
2,000 tokens served at once, 32 tokens out each, take 4.8 to 5.1 s for 4.9 to 5.1.

What the pieces of 2 or 3 pairs an expert change, on 24 prompts of real text: the scores after
a piece of 64, 96 or 112 tokens, alone or after 512, differ from MLX's by 0.39 to 0.85 on
average over the vocabulary (the largest 4.8 to 13.4), and the same piece read in two halves by
MLX's kernels differs from the whole by 0.44 to 0.78 (the largest 4.3 to 12.5): a change of the
same size as the choice of the pieces. Served with pieces of 512 tokens at temperature 0, 9 of 24 answers
of 64 tokens differ somewhere from those with `experts_tiles_from` 4, with which all 24 are
those before, and two runs of the same server give the same 24. With `exact_resume` a request
that resumes from a cached prefix answers as one that reads the whole prompt, as before: 10 of
10 prompts of 1,640 tokens, whose last pieces are of 96 and 8, that share their first 1,100
with the request before them.

Tried for the tiles and left out, a layer of the model's sizes with every expert picked alike,
for MLX's kernel 1.77, 2.56 and 7.57 ms at 128, 512 and 2,048 tokens and 1.19, 2.12 and 6.52 for
the kernels taken:

- tiles of 16 pairs at most: 1.20, 2.30 and 7.37 ms; of 8: 1.29, 2.95 and 9.80; of 64: 1.33,
  2.47 and 6.88, a thread then holding more sums than it has registers for;
- no threadgroup memory, every thread unpacking the weights of its own two places in the 8 by
  8 matrices: 2.86, 6.54 and 22.4 ms;
- one path with a branch for the blocks without pairs in place of a path for each number of
  blocks: 2.12, 4.76 and 15.8 ms;
- the weights and inputs widened to float32 before they are multiplied, or the gate and up
  products as two kernels: within 1 % of the kernels taken;
- the kernels of a decoding step's picked experts for whole pieces (`experts_stacked_upto`
  4,096): 136, 255 and 496 ms for pieces of 128, 256 and 512 tokens.

### The size of the pieces under a time target

With a step sized by time ([`ChunkSize::Target`], the batcher's default: 300 ms, 128 to 2,048
tokens) the size of the next piece followed the last one's tokens and time and was at most
twice those tokens. The last piece of a prompt is short (under `exact_resume` the tokens after
its last full block, 1 to 32), so every prompt left the size at 128 and the next one began in
pieces of 128, 256 and 128 tokens where one of 512 fits the target, three fixed parts for one.
A piece shorter than the size asked for now changes the size only if it took longer than the
target ([`Chunker::took`]).

Served with `--exact-resume on --alone-step-ms 0` (the batcher's defaults with `exact_resume`),
one request at a time, nothing cached, the median of three and the range over two starts of
the server:

| Prompt | First token before | After | Tokens/s to the first token |
|---|---|---|---|
| 500 tokens | 0.41 to 0.43 s | 0.29 s | 1,160 to 1,210, now 1,700 |
| 2,000 tokens | 1.25 to 1.32 s | 1.09 s | 1,520 to 1,600, now 1,830 |
| 8,000 tokens | 4.69 to 4.71 s | 4.55 s | 1,700, now 1,760 |
| 20 chat prompts of 2,400 to 9,700 tokens, mean | 3.29 s | 3.10 to 3.13 s | |
| 4 prompts of 8,000 tokens at once, all answered | 23.4 s | 19.9 s | |
| 4 prompts of 2,000 tokens at once, all answered | 6.8 s | 5.7 s | |

With the server's own defaults (no `exact_resume`, a step of 1 s for a request that is alone)
2,000 tokens come to 1.03 s from 1.08 and 8,000 to 3.99 s from 4.03; 500 tokens are the same
0.27 s. Fixed steps (`--step-tokens`) are read as before: 8,000 tokens in pieces of 1,024 in
4.06 s on both builds. Decoding is not touched (131 to 142 tokens/s after these prompts on both
builds, with the head), and the peak of one request is the same 20.0 GB. The `qwen4` example
reads in chunks of a fixed size and is as it was: with the experts mapped from files
(`--experts-dir`) 2,048 tokens in chunks of 512 at 1,178 to 1,184 tokens/s on both builds, three
runs each, 15.39 GB at the peak on both; in memory 1,900 and 1,902. With four long
prompts at once the process ends 2 GB higher (24.0 GB for 22.1): 1.6 GB of snapshots and 0.3 GB
of blocks that stay in the prefix cache, all four prompts' where the first one's were given to
the later ones before, and 0.13 GB for the largest step. Of four requests that arrive together
the first gets its first token 0.05 to 0.11 s later than before, the others sooner.

The pieces of a prompt are other pieces than before, so the values are other values, and
answers at temperature 0 part where two tokens are close: of the 20 chat prompts above (96
tokens out), 18 give another text than before, and the same text on every run of either build.
Under `exact_resume` the answers are now those of fixed steps of 512 tokens (19 of the 20 the
same text as `--step-tokens 512`; the other is the first request after a start, which still
begins at 128 tokens), and a resumed request gives what it gives read from its start: of 10
requests that share the first 1,100 of 2,000 tokens with a request before them, all 10 gave the
same 48 tokens with that prefix in the cache as on a server that had not read it, where 6 of
the 10 differed before, the pieces after the resumed position being other pieces than those
read from the start. That still depends on the size staying at the distance between two
snapshots or above: a step of a fixed size holds it whatever the machine does.

## 5. Decisions the measurements made

- **Chunks of 2,048 tokens.** A 4,096-token prompt in one chunk took 2.67 s against 2.54 s in
  two.
- **The file with one record per row and reads past the file cache are options, off by default.**
  With the row cache and the rows read ahead, neither changed a served number; a record file
  reads 2.5 times fewer pages from a cold disk and costs 12.8 GB.
- **The head proposes at every step where it proposes alone.** Asking only where the estimate
  says it pays gave 49.8 and 50.8 tokens/s on the chat prompts against 52.6 and 53.4.
- **The head is not combined with prompt lookup by default.** Together they gave 47.5 and 47.7
  tokens/s on the chat prompts, and 37.8 and 45.7 after the long document.
- **One proposed token a step.** A second row costs 4.7 ms and the head 3.5 ms; a third row and
  a second pass of the head, for a token taken less often than the first, does not pay by these
  costs. Built since and measured on another machine (section 8, the head going on): a second
  token gives 3 % to one request and nothing to four, a third costs more than it gives.
- **Projections are not merged.** One row through a merged projection was slower, and merged
  products round differently once several rows are multiplied.

## 6. Correctness

The reference's outputs were exported with every weight in float32 and as shipped, for prompts of
44 to 16,126 tokens; the tests are `crates/mlx-rt-models/tests/qwen4/reference.rs` and `mtp.rs`
(ignored without a checkpoint and an export).

| Check | Result |
|---|---|
| Kernels against the plain operations they replace | bit for bit (those of a step's dense products for one position, and for every position of several against that position alone); the whole small model with and without them differs in no bit |
| Table rows from the files against the unpacked table | 9,608 rows, none differs |
| Rows read for sequences with end-of-sequence tokens | 9,600 rows over 25 sequences, all the reference's |
| Float32, prompts up to 471 tokens | every layer within 1.0e-5 of the reference's largest value; 24 of 24 greedy tokens |
| Float32, longer prompts, each layer fed the reference's input | further than 1e-3 at 1 of 62,040, 1 of 124,080, 4 of 165,880 and 24 of 645,040 (layer, position) pairs; every one at a choice (an expert or a block) closer than the thresholds |
| The same, the two longest read 2,048 tokens at a time, selected keys and values read in place | 16 of 165,880 and 62 of 645,040 pairs, every one at such a choice |
| Blocks each query selects, against the reference's (the two longest prompts, whole and in chunks) | 41,470 and 161,260 queries; 10 and 339 select another set, every one with a score within 1e-4 of the best block left out |
| Float32, longer prompts, running free | such choices carry on: the most probable token is the reference's on 3 of 4 prompts; greedy tokens equal for 0 of 24, 24 of 24, 9 of 64 and 60 of 64. Given the reference's tokens instead of its own, the model's most probable token is the reference's at 62 and 63 of the last two prompts' 64 steps |
| As shipped against the float32 reference, beside the reference as shipped | mean KL 0.058 against 0.047 on 5 prompts up to 3,102 tokens, 0.093 against 0.149 on 2 longer ones; most probable token kept on 4 of 5 and 2 of 2, against 3 of 5 and 1 of 2 |
| A prefix restored from its blocks and state | goes on bit for bit as the prefix computed |
| With the head, float32 | every token on 7 prompts is that of the model without it |
| With the head under penalties, float32 | every token is that of the model without it under the frequency penalty (2.0 over 20 tokens, the logits hook), the repetition penalty (1.3) and the presence penalty (1.0): 64 tokens on each of 4 chat prompts and of the reference's 5 prompts |
| With the head, as shipped | the tokens part from those without it where two tokens are close (a step of two rows rounds differently from a step of one), with or without penalties: on 4 chat prompts (40 tokens) they part on 3 without a penalty, on 2 under the frequency penalty, 1 under the repetition and 4 under the presence penalty; against the float32 reference they hold as long as without it or longer |

Bits do not survive a change in the number of rows multiplied at once, so answers with the head,
in a batch, or from other chunk sizes are compared by tolerance, never by bits. As shipped, the
scores of a position read in a step of two rows (its token and the right next one) differ from
those of the same position read alone by up to 0.75 among its 16 best tokens at the median, 1.25
at the 90th percentile and 3.5 at most (96 positions of 4 chat prompts; 0.75, 1.44 and 2.19 with
0.3.2's kernels): two tokens that close can change places with the head. A penalty moves scores
by the same amount whether a position is read alone or behind a proposed token, and can bring two
tokens that close where they were not: under a frequency penalty of 2.0, a request that ends
after 7 tokens without the head runs to its limit with it, where the end of the text and a space
score 15.875 each after the penalty in the step of two rows (17.875 and 15.875 before it) and
16.375 and 14.9375 alone.

How many greedy tokens agree on a long prompt running free says little by itself. With the grouped
norm computed by the fast norm operation instead of the mean of squares, its reciprocal root and
two products (what the kernels are checked against, and how the reference writes it), every layer
of both prompts differs in its last bits, the first layer is as near the reference either way
(within 4e-6 of it on one prompt and 8e-6 on the other), and the counts are 64 and 50 of 64
instead of 9 and 60: other near choices flip, on one prompt for the better and on the other for
the worse.

## 7. Limits and what is left

- Text only; adapters are refused; the second key layout was tested on a small synthetic
  checkpoint only.
- A prebuilt core built for macOS 14 lacks MLX's kernels for the matrix hardware of newer chips,
  so prompt rates there need a build for macOS 26.2.
- A decoding step is 4 ms above its products: the gated delta layers and the hyper-connections'
  arithmetic are what the profile shows there.
- Penalties with proposals were not measured.
- The head going on (section 8) is held back by what a row of a step costs, 2 to 2.7 ms beside
  15.7 ms for a step of one row, and by its own pass being an evaluation apart, after
  the step is read: the step that checks could be built on the head's tokens before they are
  computed, which was not done.
- Open after the measurements of section 8: the first token is later on the second start of a
  server than on the first, for every configuration (cause not found); how many of a draft's
  tokens are taken was not recorded in those runs; with a temperature above 0 only speed was
  measured with a draft model, not the answers; drafts are not switched off when several
  sequences decode together, where they cost more than they give.
- Checkpoints whose matrices are stored as trellis codes are not read.

## 8. Drafts, and answers held to a format

Measured after sections 4 to 6 were written, on the same machine and checkpoint, by another
harness: prompts of text through the chat interface, so the figures below are not those of
section 4's token-id prompts.

### What proposes

| Server options | Who proposes | Tokens a step |
|---|---|---|
| none | the head, where the checkpoint has one, going on from a token it gave 0.7 or more while one request is served | up to 2 |
| `--num-draft-tokens <n>` | the head, going on from its own token to the ones after: `--mtp-further-from` (0.7), `--mtp-further-among` (1); `--mtp-floor` (none) ends them at a chance | up to n |
| `--mtp off` | nobody (answers held to a format still get the format's own tokens, below) | |
| `--draft-model <dir>` | the head and the draft model: `--draft-floor 0.15`, `--draft-bits 8`, `--draft-rest 0.7` | up to 7 |
| `--draft-model <dir> --drafter dflash2` | the draft model alone, no rest; the head is not loaded | up to 7 |
| `--draft-model <dir> --drafter mtp` | the head; the draft model is not loaded | 1 |

The draft model is a checkpoint of five layers made for this model (`DFlash2`, 790 MB in files,
0.54 GB in memory with its matrices packed to 8 bits). It reads the states of five of the
model's layers at the last position and gives a block of guesses in one pass (7.0 ms for 7
guesses). A draft may begin with the head's token; it ends where its own chance that all its
guesses hold falls under the floor. Every guess is a row of the next step and is checked by the
request's own sampler, so a wrong guess costs time and changes no token: in float32 the tokens
with a draft are those without, on 5 prompts of 96 tokens.

A step of 1, 2, 4 and 8 tokens after 1,024 takes 24.1, 27.3, 34.9 and 46.9 ms: the states after
proposed tokens are computed only when a later step asks for them, and the experts are put in
order from 3 tokens up. The size that order starts from changes no bit as shipped (steps of 1 to
8 tokens, 580 positions, against the order from 9).

### Measured

Apple M6 32 GB, one start of the server per column group; greedy.

| | Nobody | Head (default) | Draft alone | Head and draft |
|---|---|---|---|---|
| First token, about 4k tokens of prompt | 2.69 s | 2.76 s | 2.70 s | 2.78 s |
| Prompt rate to the first token | 1,489 tokens/s | 1,452 | 1,486 | 1,443 |
| First token, about 1k / 16k tokens | 0.76 / 11.81 s | 0.74 / 12.15 s | 0.73 / 11.79 s | 0.75 / 12.35 s |
| Decode, continuing three stories, 512 tokens | 41.9 tokens/s | 51.4 | 44.5 | 49.9 |
| Four requests at once, 256 tokens each, in total | 100 tokens/s | 95 to 98 | 54 to 57 | 85 to 90 |
| Peak footprint | 20.42 GB | 20.95 GB | 21.27 GB | 21.60 GB |
| 106 mails classified into a JSON schema, right on every field (two runs) | 100, 100 | 101, 101 | 101, 101 | 101, 101 |
| Seconds a mail | 3.90, 3.87 (2.80 with the format's tokens proposed) | 2.22, 2.25 | 2.11, 2.14 | 2.23, 2.24 |

On chat prompts, 200 tokens out, free text and JSON asked for in the prompt: the head 57.2 and
61.9 tokens/s, the draft alone 68.5 and 91.5, both together 67.5 and 86.1 (at temperature 0.7:
57.1 and 59.7, 65.6 and 89.4, 65.0 and 81.5). After a document of 15k tokens: 57.2 and 60.5,
61.0 and 90.4, 58.8 and 70.2.

Back to back, the head costs about 2 % of the first token at 4k tokens (2.87 to 2.90 s against
2.81 to 2.87 s) and about 3 % at 16k.

What the numbers decided:

- **The head stays the default without a draft model.** It needs no second download and is the
  best or near it on every row above.
- **A draft model given with nothing else said proposes beside the head.** Alone it is the
  fastest on chat and on structured answers, and the slowest proposer on prose it guesses badly
  and with several requests at once (44.5 against 51.4, 54 to 57 against 95 to 98). Beside the
  head, with the rest, it keeps most of the first and loses little of the second.
  `--drafter dflash2` is for one stream of chat or structured output.
- **Adaptive asking is off with a draft model**: 61.9 and 78.0 tokens/s on the chat prompts
  against always.

### The head going on

With `--num-draft-tokens` above 1 the head reads its own output again: its hyper state at a
position, in place of the model's at the next, and the token it guessed there give the token
after, and so on (`Mtp::forward_further`, after the reference's `draft_block`). This runs once a
step has been read, for the row the request went on from, as one evaluation of the head alone;
the head's keys and values at those positions are written again by the step that reads them,
and its block keys and scorer state are not touched. A request under a logits hook or with
penalties keeps the head's one token.

Apple M3 Ultra 256 GB, the same checkpoint, 14 chat prompts through the chat interface at
temperature 0, up to 256 tokens each, after two that are not counted; decode time from the
first token to the last; two starts of the server per row, which agree within 1 %. "Four at
once" is 12 of the prompts four at a time, all tokens over the wall time, both starts.

| `--num-draft-tokens` | Tokens a step | A step | Tokens/s | Steps that took at least 1 / 2 / 3 / 4 | The head going on, a step | Four at once, tokens/s |
|---|---|---|---|---|---|---|
| `--mtp off` | 0.99 | 15.7 ms | 62.7 | | | 102, 102 |
| 1 (the default then) | 1.75 | 19.4 ms | 90.2 | 82 % | | 126, 131 |
| 2 | 2.18 | 23.4 ms | 93.2 | 82 / 47 % | 1.30 ms | 126, 119 |
| 3 | 2.29 | 26.4 ms | 87.0 | 82 / 45 / 15 % | 2.34 ms | 121, 112 |
| 4 | 2.33 | 29.8 ms | 78.2 | 82 / 46 / 15 / 3 % | 3.37 ms | 108, 107 |
| 2, `--mtp-floor 0.4` | 2.00 | 22.1 ms | 90.7 | 83 / 38 % | 1.24 ms | 124, 122 |
| 3, `--mtp-floor 0.4` | 2.05 | 23.0 ms | 89.0 | 83 / 38 / 5 % | 1.95 ms | 123, 120 |
| 4, `--mtp-floor 0.4` | 2.05 | 23.2 ms | 88.5 | 83 / 38 / 5 / 0 % | 2.10 ms | 120, 120 |
| 4, `--mtp-floor 0.2` | 2.22 | 25.1 ms | 88.8 | 80 / 42 / 11 / 1 % | 2.77 ms | 120, 121 |

A token the head goes on to holds, the one before it having held, 57 % of the time for the
second, 33 % for the third and 19 % for the fourth, against 82 % for the first. Each costs a
pass of the head (1.0 to 1.3 ms) and a row of the next step (2.0 to 2.7 ms), whether it holds or
not, where a step gives a token for 11 ms: the second pays a little, the third does not. A
floor saves rows and passes of the head and loses as many tokens as it saves time.

In float32, on 5 prompts of 44 to 3,102 tokens and 96 tokens out, the tokens with three
proposed a step are those without the head (480 of 480). As shipped, the answers with 2, 3 and
4 proposed tokens are those with 1 on all 14 prompts; with or without a floor they are those of
`--mtp off` on 2 or 3 of the 14, as with 1: a step of several rows rounds differently from a
step of one (section 6).

What the numbers decided:

- **One token was the default.** Two give one request 3 % more and four requests at once
  nothing or less; three and four are slower than one for both.
- **No floor by default.** The head's own chance tells which tokens to leave out, but the tokens
  left out are paid for by then in the head's pass, and no floor measured beat none at 2.

### Going on from a likely token, for one request

A floor is read after the head's pass for a token. What can be known before it is the chance
the head gave the token it goes on from, which the step computed anyway, and that chance says
well whether the token holds: on 50 chat prompts with four tokens proposed at every step (1,921
steps), a first token given 0.9 or more held 98.5 % of the time and one given 0.5 to 0.6 held
52 %; both of two tokens held 91 % of the time where the product of their chances was 0.9 or
more, 45 % around 0.5. A second token after a first that does not hold is a pass of the head
and a row of the step for nothing.

So the head goes on only from a token it gave at least `--mtp-further-from` (0.7 with the head
alone; `ModelProposer::further_from`), and only while the server holds at most
`--mtp-further-among` requests (1; `ModelProposer::further_among`): with several requests a row
more is time the others wait for too. Elsewhere a step checks the head's one token, as with
`--num-draft-tokens 1`.

Apple M3 Ultra 256 GB, the 48 chat prompts of section 4's last table, one start of the server
per row:

| `--num-draft-tokens`, `--mtp-further-from` | Tokens a step | A step | Tokens/s | Steps that took at least 1 / 2 |
|---|---|---|---|---|
| 1 | 1.79 | 13.6 ms | 131.6 | 84 % |
| 2, from any chance | 2.25 | 16.6 ms | 135.2 | 84 / 47 % |
| 2, from 0.5 | 2.22 | 16.3 ms | 136.4 | 84 / 44 % |
| 2, from 0.7 (the default now) | 2.17 | 15.7 ms | 137.7, 138.0 | 84 / 39 % |
| 2, from 0.85 | 2.12 | 15.4 ms | 137.3 | 84 / 34 % |
| 3, from 0.7 | 2.32 | 18.4 ms | 125.7 | 85 / 39 / 15 % |

A chat benchmark of 100 requests, one at a time and four at once (the mean of the requests'
decode rates, and all output tokens over the wall time):

| | One at a time | Four at once |
|---|---|---|
| Before: 1 token, the step of two positions as it was | 125.2 tokens/s | 100.3 tokens/s in all |
| 1 token | 129.4 | 101.8 |
| 2, from any chance, among any number | 133.0 | |
| 2, from 0.7, among any number | 135.4 | 88.6 |
| 2, from 0.7, for one request (the default now) | 135.4 | 100.3 |

What the numbers decided:

- **Two tokens are the default with the head alone, from a chance of 0.7 and for one request.**
  One request gets 5 % more than with one token; four at once get what they got. A third token
  does not pay from any chance measured.
- Beside a prompt lookup or a draft model the head goes on as before unless the options are
  given: those were not measured again.

The answers with two tokens differ from those with one where a step of three positions rounds
otherwise than a step of two: 15 of the 48 from any chance, 16 from 0.7, as the answers with one
token differ from those without the head on 35 of the 48 (section 6). No proposed token is
given out that the model did not pick.

### The head's output layer on a list of tokens

The head's pass ends in the model's output layer, a product with one row for each of the 248,320
tokens of the vocabulary. On an Apple M6 32 GB that product is 3.0 of the pass's 3.4 ms, 10 to
12 % of a decoding step; on an M3 Ultra it is 0.57 of 0.95 ms, 4 to 5 %.
`qwen4::Options::mtp_rows` (`--mtp-rows <n>` of `examples/serve`; off by default) has the head
score at most n tokens instead (`qwen4::shortlist`): the tokens the model has read in prompts
and picked, the most often first, then the others in the order of their share of the head's own
probabilities over some of its latest inputs. Nothing is read from a file. The list is used
while at least 85 % of the model's last 512 picks were in it, and made again after each 512
picks with one outside it; its rows of the output layer are a matrix of their own (0.14 GB for
65,536 tokens of the 8-bit layer).

Every token the head proposes is still checked by the model. A token outside the list that would
have held costs its step a token, so fewer proposals hold. The answers are the model's own picks:
the same as with the whole vocabulary where the steps have the same rows, and they may differ
where a step of another number of rows rounds two close tokens otherwise, as answers with one
proposed token differ from those with two (above).

Measured with `examples/serve`, one stream, temperature 0, 256 tokens a request: 24 chat prompts
(8 in English, 8 in Chinese, 8 asking for code) read first, then 24 others not seen before,
then (on the M6) those 24 again; one start of the server per measurement, the list and the whole
vocabulary in turns, the same build. Decoding tokens/s, the median of 3 starts with the range:

| | M6, whole vocabulary | M6, `--mtp-rows 65536` | M3 Ultra, whole vocabulary | M3 Ultra, `--mtp-rows 65536` |
|---|---|---|---|---|
| The first 24 prompts | 62.97 [62.91..62.98] | 65.04 [64.97..65.07] | 119.8 [119.2..138.1] | 137.3 [130.1..137.5] |
| 24 new prompts | 62.78 [62.73..62.87] | 66.72 [66.67..66.79] | 132.2 [128.5..132.2] | 132.1 [127.7..132.2] |
| Tokens a step, new prompts | 2.108 | 2.030 | 2.073 | 1.998 |
| A step, new prompts | 33.6 ms | 30.4 ms | 15.7 ms | 15.1 ms |
| Proposals that held, new prompts | 67.3 % | 62.8 % | 65.1 % | 60.8 % |
| The 24 new prompts again | 64.33 [64.17..64.33] | 71.75 [71.65..71.77] | | |

On the M6 the list makes new prompts 6.3 % faster and prompts it has seen 11.5 %; it was used in
91 % of the head's passes on the new prompts, with 93 % of the picks in it. On the M3 Ultra it
gives nothing: the step is 0.56 ms shorter and holds 3.6 % fewer tokens, which cancel (two of the
whole vocabulary's three runs of the first prompts ran beside other work there). The answers: 71
of 72 the same as with the whole vocabulary on the M6, 46 of 48 on the M3 Ultra, in each pair;
every server repeated the answers of the other servers of its kind. Hence off by default, for
machines whose output layer is a large part of the head's pass.

How the size and the share were chosen (M6, one start each, the new prompts): 32,768 tokens and
96 %: never used (86 % of the picks were in the list), as fast as the whole vocabulary; 65,536
and 96 %: used in 46 % of the head's passes, 3.1 % faster; 90 %: in 74 %, 4.3 %; used whatever
the share once made: 6.8 %; 131,072 used whatever the share: 98.7 % of the picks in it, 5.1 %
(a product twice as long). Tokens a step fall by about 0.57 times the share of picks outside the
list, and the list takes 10 % off the M6's step: it pays down to about 82 % of the picks in it,
whence 85 %, which leaves out content the list does not cover.

### Answers held to a format

A request with `response_format` (`json_object` or `json_schema`) has its scores masked by a
grammar. Its proposed tokens are checked like any other's: each proposed token's row is masked by
the grammar advanced through the proposed tokens before it, a token the grammar cannot take is
not read, and the head's proposal is drawn from masked scores. The hook also proposes tokens
itself: the one token the grammar leaves where it leaves one, and the keys and punctuation
between values once two answers to the same format agreed on them. Requests beside a held one get
proposals as without it. `--format-proposals off` gives held requests one token a step again.
What of JSON Schema the grammar reads, lengths of strings and bounds of integers among it, is in
[structured-output.md](structured-output.md).

On the 106 mails this takes a mail from 144 steps to 80 without the head and 49 with it (3.9,
2.8 and 2.2 s a mail). Masks are built once per grammar state and kept on the device (263 in the
whole run, 0.16 s; at most 256 a format and four formats, about 64 MB a format when full, not
counted in the memory budget).

In float32 the tokens of a held request with proposals are those without (480 of 480, with and
without the head). As shipped they are not always: which tokens share a step now depends on the
answers the server gave before, a step of several rows rounds differently from a step of one,
and close choices in free-text fields move. On the 106 mails about three in four answers differ
in some wording from run to run of that kind, with the same score; the server without the option
gives the same answers whatever came before.

