# MLX RT in numbers

<!-- written by tools/bench/release_numbers.py render from docs/numbers/; edit the script, not this file -->

Each release is measured with `tools/bench/release_numbers.py` on the machines below:
`examples/serve` at its defaults and with the settings a user is most likely to change, beside
mlx-lm's server and a server over mlx-swift-lm (`tools/bench/swift-server`, one request at a time),
on the same model files and prompts. The workloads are those of `tools/bench/bench.py`: one stream;
a short request while three clients send long prompts; 4 and 8 clients; a conversation's fourth
turn. Each server runs them once a round, five runs each, in two rounds, the second in the reverse
order, every launch a warm one (the model's files read and each executable launched once before),
and a round run again where its rates were more than 3 % below the other round's, slowed by
something else on the machine (the rounds set aside are published with the rest); a cell is the two
rounds' medians, one figure where they agree to the digits shown. The best of a row is in bold.
Every run's values are in [`numbers/`](numbers/), and the history of every number before this page,
with the method, in [bench.md](bench.md).

Main is measured the same way between releases, under its commit ("after" the release before):
`release_numbers.py compare <label> <label>` gives every measure's change between two labels on one
machine, and whether it is beyond the spread of the rounds, the figures an optimization is held to.
The README's table has the latest release's.

## Apple M6 32 GB

MLX RT 0.3.3, 2026-12-26, macOS 27.0.1, `mlx-community/Qwen3.5-9B-4bit`; mlx-lm 0.32.2, mlx 0.33.0;
mlx-swift-lm 3.33.0, mlx-swift 0.33.1.

### Beside mlx-lm and mlx-swift-lm

| Measure | MLX RT | mlx-lm | mlx-swift-lm | MLX RT against the better of the others |
|---|---:|---:|---:|---|
| One stream: decode, tok/s | **30.0–30.1** | 28.9–29.0 | 29.9 | 1.006 × (mlx-swift-lm) |
| One stream: a 4096-token prompt read, tok/s | **1082–1120** | 900–904 | 1040–1062 | 1.048 × (mlx-swift-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (median) | **354–517** | 645–699 | 29682–29701 | 0.648 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | **630–676** | 27053–30573 | 30783–30856 | 0.023 × (mlx-lm) |
| 4 clients: output, tok/s | **70.9–72.2** | 63.1–63.6 | 26.8–26.9 | 1.129 × (mlx-lm) |
| 4 clients: time per output token, ms (p95) | 42.0–43.1 | 43.4–43.9 | **33.7–33.8** | 1.261 × (mlx-swift-lm) |
| 8 clients: output, tok/s | **102.7–106.9** | 89.6–90.5 | 26.8 | 1.164 × (mlx-lm) |
| 8 clients: time per output token, ms (p95) | 46.9–48.1 | 48.5–49.1 | **33.9–34.0** | 1.401 × (mlx-swift-lm) |
| 8 clients: peak memory, GiB | 6.66–6.72 | 12.29 | **5.79** | 1.155 × (mlx-swift-lm) |
| 8 clients: KV pool over the blocks holding tokens | 1.00 | – | – |  |
| A conversation's fourth turn: first token, ms (median) | **126–127** | 165–166 | 2469–2475 | 0.765 × (mlx-lm) |
| The same prompt sent cold: first token, ms (median) | **2169–2241** | 2670–2690 | 2458–2476 | 0.894 × (mlx-swift-lm) |
| From launch to the first token, s | **0.48–0.86** | 1.29–1.42 | 0.35–4.30 | 0.496 × (mlx-lm) |
| What is shipped, MB | **14.2** | 505.1 | 34.4 | 0.412 × (mlx-swift-lm) |

Where MLX RT does not lead, beyond the spread of the rounds:

- 4 clients: time per output token (p95): mlx-swift-lm 33.7–33.8 ms against 42.0–43.1
- 8 clients: time per output token (p95): mlx-swift-lm 33.9–34.0 ms against 46.9–48.1
- 8 clients: peak memory: mlx-swift-lm 5.79 GiB against 6.66–6.72

Every run's values: [0.3.3](bench/release-0.3.3/m6).

## Apple M3 Ultra 256 GB

MLX RT 8b21c7f (after 0.3.3), 2026-12-27, macOS 26.4.1, `mlx-community/Qwen3.5-9B-4bit`; mlx-lm
0.32.2, mlx 0.33.0; mlx-swift-lm 3.33.0, mlx-swift 0.33.1. MLX RT built with the `size` profile and
`MACOSX_DEPLOYMENT_TARGET=26.2`, Xcode 26.5, Rust 1.97.1.

### Beside mlx-lm and mlx-swift-lm

| Measure | MLX RT | mlx-lm | mlx-swift-lm | MLX RT against the better of the others |
|---|---:|---:|---:|---|
| One stream: decode, tok/s | **117.5–117.6** | 96.4–97.0 | 113.5 | 1.036 × (mlx-swift-lm) |
| One stream: a 4096-token prompt read, tok/s | **1174** | 1165–1166 | 1089–1159 | 1.007 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (median) | **351–510** | 9603–9628 | 15687–25202 | 0.045 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | **562–598** | 20140–20202 | 18999–27740 | 0.029 × (mlx-lm) |
| 4 clients: output, tok/s | **134.1–137.0** | 132.3–133.2 | 81.0–81.1 | 1.021 × (mlx-lm) |
| 4 clients: time per output token, ms (p95) | 14.6–15.2 | 16.8–17.1 | **8.8–8.9** | 1.684 × (mlx-swift-lm) |
| 8 clients: output, tok/s | 176.3–176.7 | **177.9–178.2** | 81.1 | 0.991 × (mlx-lm) |
| 8 clients: time per output token, ms (p95) | 16.0–16.2 | 18.7–18.8 | **8.8** | 1.826 × (mlx-swift-lm) |
| 8 clients: peak memory, GiB | 13.36–13.51 | 13.24–13.94 | **6.18** | 2.173 × (mlx-swift-lm) |
| 8 clients: peak memory less what is kept for later requests, GiB | 6.31–6.42 | – | – |  |
| 8 clients: kept for later requests, at most, GiB | 6.96 | – | – |  |
| 8 clients: KV pool over the blocks holding tokens | 1.07 | – | – |  |
| A conversation's fourth turn: first token, ms (median) | 135 | **125–127** | 2197 | 1.069 × (mlx-lm) |
| The same prompt sent cold: first token, ms (median) | **2081–2082** | 2106–2108 | 2196–2197 | 0.988 × (mlx-lm) |
| From launch to the first token, s | 0.48–0.51 | 1.70–1.71 | **0.42–0.52** | 1.041 × (mlx-swift-lm) |
| What is shipped, MB | **14.2** | 515.2 | 60.2 | 0.236 × (mlx-swift-lm) |

Where MLX RT does not lead, beyond the spread of the rounds:

- 4 clients: time per output token (p95): mlx-swift-lm 8.8–8.9 ms against 14.6–15.2
- 8 clients: output: mlx-lm 177.9–178.2 tok/s against 176.3–176.7
- 8 clients: time per output token (p95): mlx-swift-lm 8.8 ms against 16.0–16.2
- 8 clients: peak memory: mlx-swift-lm 6.18 GiB against 13.36–13.51
- A conversation's fourth turn: first token (median): mlx-lm 125–127 ms against 135

### MLX RT's settings

| Measure | defaults | `--prefix-cache 0` | `--kv-bits 8` | `--mlx-cache off` |
|---|---:|---:|---:|---:|
| One stream: decode, tok/s | 117.5–117.6 | 117.4–117.5 | 116.6–116.7 | 117.4–117.5 |
| One stream: a 4096-token prompt read, tok/s | 1174 | 1185 | 1173–1175 | 1174 |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 351–510 | 517–521 | 326 | 350–496 |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 562–598 | 680–919 | 577–585 | 587–590 |
| 4 clients: output, tok/s | 134.1–137.0 | 137.7–138.1 | 137.2 | 137.0 |
| 4 clients: time per output token, ms (p95) | 14.6–15.2 | 14.3–14.4 | 14.7 | 14.6 |
| 8 clients: output, tok/s | 176.3–176.7 | 177.1–177.2 | 175.4–175.6 | 176.3–176.5 |
| 8 clients: time per output token, ms (p95) | 16.0–16.2 | 15.7–15.8 | 16.2–16.3 | 16.0 |
| 8 clients: peak memory, GiB | 13.36–13.51 | 6.70–6.81 | 13.22–13.25 | 14.64–15.08 |
| 8 clients: peak memory less what is kept for later requests, GiB | 6.31–6.42 | 6.67–6.79 | 6.33–6.39 | 6.42 |
| 8 clients: kept for later requests, at most, GiB | 6.96 | 0.00 | 6.96 | 6.96 |
| 8 clients: KV pool over the blocks holding tokens | 1.07 | 1.00 | 1.10 | 1.07 |
| A conversation's fourth turn: first token, ms (median) | 135 | 2081 | 137 | 135 |
| The same prompt sent cold: first token, ms (median) | 2081–2082 | 2079–2080 | 2077 | 2082 |
| From launch to the first token, s | 0.48–0.51 | 0.50–0.51 | 0.50–0.70 | 0.49–0.50 |

- `--prefix-cache 0`: keeps nothing for later requests: less memory, and every prompt is read from
  its start (a conversation's next turn too).
- `--kv-bits 8`: keys and values packed in 8 bits: about half the KV cache's bytes, for answers
  that are no longer those of the model's own element type (their quality: docs/bench.md).
- `--mlx-cache off`: MLX keeps the buffers of finished computations up to its own limit, not to
  what a step needs: more memory held between steps.

### MLX RT by version, at its defaults

| Measure | 0.3.3, 2026-12-26 | 8b21c7f (after 0.3.3), 2026-12-27 | change |
|---|---:|---:|---|
| One stream: decode, tok/s | 117.2–117.4 | 117.5–117.6 | +0.2 %, better |
| One stream: a 4096-token prompt read, tok/s | 1175–1177 | 1174 | −0.2 %, worse |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 383–534 | 351–510 | −6.1 %, within the rounds |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 616–656 | 562–598 | −8.8 %, better |
| 4 clients: output, tok/s | 136.8–136.9 | 134.1–137.0 | −1.0 %, within the rounds |
| 4 clients: time per output token, ms (p95) | 14.8 | 14.6–15.2 | +0.8 %, within the rounds |
| 8 clients: output, tok/s | 173.9–174.0 | 176.3–176.7 | +1.4 %, better |
| 8 clients: time per output token, ms (p95) | 16.0–16.1 | 16.0–16.2 | +0.4 %, within the rounds |
| 8 clients: peak memory, GiB | 13.38 | 13.36–13.51 | +0.4 %, within the rounds |
| 8 clients: peak memory less what is kept for later requests, GiB | – | 6.31–6.42 |  |
| 8 clients: kept for later requests, at most, GiB | – | 6.96 |  |
| 8 clients: KV pool over the blocks holding tokens | 1.11 | 1.07 | −3.9 %, better |
| A conversation's fourth turn: first token, ms (median) | 134–135 | 135 | +0.1 %, within the rounds |
| The same prompt sent cold: first token, ms (median) | 2080–2082 | 2081–2082 | +0.0 %, within the rounds |
| From launch to the first token, s | 0.48–0.50 | 0.48–0.51 | +0.0 %, within the rounds |
| What is shipped, MB | 14.2 | 14.2 | +0.0 %, within the rounds |

Every run's values: [0.3.3](bench/release-0.3.3/m3-ultra), [8b21c7f (after
0.3.3)](numbers/8b21c7f/m3-ultra-256-gb).
