# Workload 9 at 2 clients, step by step: why off was not main, and the fix (2b78eb2)

Apple M3 Ultra 256 GB, macOS 26.4.1, 2026-12-11 between 09:48 and 11:05, the model files of
[Setup](../../bench.md#setup), `size` profile, `MACOSX_DEPLOYMENT_TARGET=26.2`. Workload 9 at 2
clients alone (8 or 14 runs a pass), with a temporary trace of the batcher's steps that is not
part of the change: for every step, what it read for each request, how long it took, the
prompt chunk size after it, and whether it was sent ahead or waited for.

The times of the holds are in [`2b78eb2-holds.txt`](2b78eb2-holds.txt): `t9` is hold 1, `t9b`
hold 2, `t9c` hold 3 and `t9d` hold 4; there `hyb1` is the branch's library with main's
example, `hyb2` main with the branch's split of the gated delta layer, and `fix` the branch
with 2b78eb2's `model.rs`. `tests`, `f1` and `f2` are the workspace's tests and the two rounds
after the fix ([bench.md](../../bench.md)).

## What the trace shows

The two requests of a run arrive one step apart, the repeating client first. The chunk size the
batcher learns from the time of each step that reads prompts (`Chunker::took`: a target of
300 ms, rounded to a multiple of 128 tokens, at most twice and at least half the step's
tokens) carries from one run to the next, and the last prompt step of a run sets it for the
next. Main goes through two kinds of run by turns:

- Starting at 128 tokens: the repeating client's prompt is read in 128, 128, 53, 53 and 52
  tokens, the other's in 128, 299, 299 and 298, and both start decoding after the same step.
  Every decoding step of the repeating client is a step of two decoding requests, sent ahead
  of the one before: 97 tok/s.
- Starting at 256 tokens: the repeating client's prompt is read in 256 and 158 tokens, and its
  first 3 decoding steps are steps that also read 383, 383 and 32 tokens of the other's prompt:
  76 tok/s.

The step that ends a run starting at 128 reads 52 and 298 tokens (350) and takes about 333 ms.
350 tokens in 328 ms or less would make the next chunk 384 tokens rather than 256, and the next
run would read its prompts in other pieces: the 79 to 80 tok/s that the branch without the
options showed in some passes and main in none.

## Step times, ms (median, steps measured)

Holds 3 and 4: main (b6f7361), the branch at e4abaa0 without the options ("off"), the branch's
library with main's Qwen3.5 example (`examples/qwen35/src/model.rs` and `served.rs`), main
with the branch's split of the gated delta layer (its `project`, `mix`, `convolve` and `gate`,
without the path of spans with proposed tokens), and the branch with the fix (2b78eb2's
`model.rs`). A step is named by the tokens it read for each request, `p` a piece of a prompt
and `d` a decoding token.

| Step | main | off | branch library, main's example | main, branch's gated delta split | fix |
|---|---:|---:|---:|---:|---:|
| 128p | 122.0 (16) | 122.2 (14) | 122.1 (8) | 122.3 (8) | 122.2 (8) |
| 128p + 128p | 225.9 (16) | 225.9 (14) | 226.1 (8) | 226.0 (8) | 226.2 (8) |
| 53p + 299p | 316.1 (32) | 314.2 (28) | 316.0 (16) | 314.7 (16) | 316.4 (16) |
| **52p + 298p** | **333.2 (16)** | **330.3 (14)** | **333.3 (8)** | **330.4 (8)** | **333.5 (8)** |
| 256p | 224.1 (16) | 224.2 (14) | 224.0 (8) | 224.5 (8) | 224.2 (8) |
| 158p + 226p | 354.9 (16) | 355.0 (14) | 354.4 (8) | 355.4 (8) | 355.2 (8) |
| 1d + 383p | 344.3 (32) | 344.6 (32) | 344.2 (16) | 344.3 (16) | 344.5 (16) |
| 1d + 32p | 64.6 (16) | 64.6 (14) | 64.8 (8) | 64.8 (8) | 64.9 (8) |
| decoding step of 2 requests, sent ahead | 10.24 | 10.24 | 10.23 | 10.27 | 10.27 |

The 3 ms of the step that sets the next run's chunk size go with the gated delta split, not
with the batcher or the cache: the branch's library with main's example is main, main with the
split is off. Every step but the ones of 53 + 299 and 52 + 298 tokens is the same in all five,
and so is the share of decoding steps sent ahead (all but the first of each run).

## The cause

`GatedDelta::mix` reshaped the qkv projection to `[batch, length, -1]`. MLX returns an array
unchanged from a reshape to its own shape, but a shape with `-1` in it is never equal to it, so
every gated delta layer of every step got a reshape node that main's graph does not have. No
value changes; some step shapes take a different time. With the width written out (2b78eb2), a
projection that already has the shape is used as it is, and every step is main's again.

## Runs into the third state (79 to 80 tok/s for the repeating client)

| Passes with the trace | main | off | branch library, main's example | main, branch's split | fix |
|---|---:|---:|---:|---:|---:|
| Hold 1 (14 runs) | 0 of 3 | 0 of 3 | | | |
| Hold 2 (14 runs) | 0 of 3 | 1 of 3 | | | |
| Hold 3 (8 runs) | 0 of 2 | 1 of 2 | 0 of 2 | 0 of 2 | |
| Hold 4 (8 runs) | 0 of 2 | 0 of 2 | | | 0 of 2 |

In hold 2 another program used the GPU during many runs of both servers (in one pass of off,
decoding steps of 13.3 ms against 10.3 throughout), which put runs of both into other states;
off went into the third state there at run 13 of its first pass, after a step of 52 + 298
tokens that took 330.0 ms. The step times above are from holds 3 and 4 only, which had none of
that.
