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

MLX RT 0.3.4, 2026-12-28, macOS 27.0.1, `mlx-community/Qwen3.5-9B-4bit`; mlx-lm 0.32.2, mlx 0.33.0;
mlx-swift-lm 3.33.0, mlx-swift 0.33.1.

### Beside mlx-lm and mlx-swift-lm

| Measure | MLX RT | mlx-lm | mlx-swift-lm | MLX RT against the better of the others |
|---|---:|---:|---:|---|
| One stream: decode, tok/s | **30.2–30.3** | 29.0–29.1 | 29.9 | 1.012 × (mlx-swift-lm) |
| One stream: a 4096-token prompt read, tok/s | 1114–1116 | 904–911 | **1126–1131** | 0.988 × (mlx-swift-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (median) | **315–526** | 704–724 | 29840–29920 | 0.589 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | **540–992** | 26983–27231 | 30817–30895 | 0.028 × (mlx-lm) |
| 4 clients: output, tok/s | **72.1–72.5** | 63.7–63.9 | 26.8 | 1.133 × (mlx-lm) |
| 4 clients: time per output token, ms (p95) | 42.1 | 43.2 | **33.8** | 1.247 × (mlx-swift-lm) |
| 8 clients: output, tok/s | **104.4–106.3** | 90.6–91.1 | 26.6 | 1.160 × (mlx-lm) |
| 8 clients: time per output token, ms (p95) | 46.8–46.9 | 48.4 | **34.1** | 1.374 × (mlx-swift-lm) |
| 8 clients: peak memory, GiB | 6.65–6.81 | 12.28 | **5.79–5.81** | 1.161 × (mlx-swift-lm) |
| 8 clients: peak memory less what is kept for later requests, GiB | 5.87–6.11 | – | – |  |
| 8 clients: kept for later requests, at most, GiB | 0.78 | – | – |  |
| 8 clients: KV pool over the blocks holding tokens | 1.00 | – | – |  |
| A conversation's fourth turn: first token, ms (median) | **135–136** | 165 | 2511–2530 | 0.820 × (mlx-lm) |
| The same prompt sent cold: first token, ms (median) | **2187–2237** | 2672–2688 | 2487–2525 | 0.883 × (mlx-swift-lm) |
| From launch to the first token, s | **0.45–0.46** | 1.29–1.30 | 0.35–0.93 | 0.713 × (mlx-swift-lm) |
| What is shipped, MB | **14.2** | 493.2 | 34.4 | 0.412 × (mlx-swift-lm) |

Where MLX RT does not lead, beyond the spread of the rounds:

- One stream: a 4096-token prompt read: mlx-swift-lm 1126–1131 tok/s against 1114–1116
- 4 clients: time per output token (p95): mlx-swift-lm 33.8 ms against 42.1
- 8 clients: time per output token (p95): mlx-swift-lm 34.1 ms against 46.8–46.9
- 8 clients: peak memory: mlx-swift-lm 5.79–5.81 GiB against 6.65–6.81

### MLX RT's settings

| Measure | defaults | `--prefix-cache 0` | `--kv-bits 8` | `--mlx-cache off` | `--decode-buffer-mb off` |
|---|---:|---:|---:|---:|---:|
| One stream: decode, tok/s | 30.2–30.3 | 30.1 | 30.2 | 30.1–30.2 | 30.0 |
| One stream: a 4096-token prompt read, tok/s | 1114–1116 | 1120–1123 | 1115–1116 | 1113–1116 | 1104–1111 |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 315–526 | 289–487 | 292–490 | 514–532 | 512–543 |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 540–992 | 606–616 | 591–631 | 617–620 | 986–1002 |
| 4 clients: output, tok/s | 72.1–72.5 | 72.1–72.3 | 71.9–72.4 | 71.7–72.4 | 71.9–72.6 |
| 4 clients: time per output token, ms (p95) | 42.1 | 41.9–42.1 | 41.9–42.1 | 41.9–42.2 | 41.8–42.3 |
| 8 clients: output, tok/s | 104.4–106.3 | 105.6–106.5 | 105.5–106.7 | 106.0–106.5 | 105.3–106.3 |
| 8 clients: time per output token, ms (p95) | 46.8–46.9 | 46.6–46.9 | 46.6–46.9 | 46.5–46.9 | 46.8–47.4 |
| 8 clients: peak memory, GiB | 6.65–6.81 | 6.40–6.43 | 6.59–6.77 | 6.86–7.20 | 6.71–6.73 |
| 8 clients: peak memory less what is kept for later requests, GiB | 5.87–6.11 | 6.24–6.28 | 5.86–5.99 | 5.87–6.08 | 5.80–5.87 |
| 8 clients: kept for later requests, at most, GiB | 0.78 | 0.00 | 0.78 | 0.77–0.78 | 0.78 |
| 8 clients: KV pool over the blocks holding tokens | 1.00 | 1.00 | 1.03 | 1.00–1.01 | 1.00–1.01 |
| A conversation's fourth turn: first token, ms (median) | 135–136 | 2267–2271 | 135 | 135 | 127 |
| The same prompt sent cold: first token, ms (median) | 2187–2237 | 2247–2255 | 2202–2209 | 2176–2178 | 2175–2179 |
| From launch to the first token, s | 0.45–0.46 | 0.44–0.45 | 0.47–0.59 | 0.45–0.47 | 0.47–0.82 |

- `--prefix-cache 0`: keeps nothing for later requests: less memory, and every prompt is read from
  its start (a conversation's next turn too).
- `--kv-bits 8`: keys and values packed in 8 bits: about half the KV cache's bytes, for answers
  that are no longer those of the model's own element type (their quality: docs/bench.md).
- `--mlx-cache off`: MLX keeps the buffers of finished computations up to its own limit, not to
  what a step needs: more memory held between steps.
- `--decode-buffer-mb off`: a decoding step's command buffers end at MLX's limit on their inputs'
  bytes, as the steps that read prompts do: more buffers a step, which takes longer, and a little
  less memory held within it.

### MLX RT by version, at its defaults

| Measure | 0.3.3, 2026-12-26 | 0.3.4, 2026-12-28 | change |
|---|---:|---:|---|
| One stream: decode, tok/s | 30.0–30.1 | 30.2–30.3 | +0.6 %, better |
| One stream: a 4096-token prompt read, tok/s | 1082–1120 | 1114–1116 | +1.3 %, within the rounds |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 354–517 | 315–526 | −3.4 %, within the rounds |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 630–676 | 540–992 | +17.2 %, within the rounds |
| 4 clients: output, tok/s | 70.9–72.2 | 72.1–72.5 | +1.0 %, within the rounds |
| 4 clients: time per output token, ms (p95) | 42.0–43.1 | 42.1 | −1.1 %, within the rounds |
| 8 clients: output, tok/s | 102.7–106.9 | 104.4–106.3 | +0.5 %, within the rounds |
| 8 clients: time per output token, ms (p95) | 46.9–48.1 | 46.8–46.9 | −1.4 %, within the rounds |
| 8 clients: peak memory, GiB | 6.66–6.72 | 6.65–6.81 | +0.7 %, within the rounds |
| 8 clients: peak memory less what is kept for later requests, GiB | – | 5.87–6.11 |  |
| 8 clients: kept for later requests, at most, GiB | – | 0.78 |  |
| 8 clients: KV pool over the blocks holding tokens | 1.00 | 1.00 | +0.0 %, within the rounds |
| A conversation's fourth turn: first token, ms (median) | 126–127 | 135–136 | +7.0 %, worse |
| The same prompt sent cold: first token, ms (median) | 2169–2241 | 2187–2237 | +0.3 %, within the rounds |
| From launch to the first token, s | 0.48–0.86 | 0.45–0.46 | −31.8 %, better |
| What is shipped, MB | 14.2 | 14.2 | +0.0 %, worse |

Every run's values: [0.3.3](bench/release-0.3.3/m6), [0.3.4](numbers/0.3.4/m6-32-gb).

## Apple M3 Ultra 256 GB

MLX RT 0.3.4, 2026-12-28, macOS 26.4.1, `mlx-community/Qwen3.5-9B-4bit`; mlx-lm 0.32.2, mlx 0.33.0;
mlx-swift-lm 3.33.0, mlx-swift 0.33.1.

### Beside mlx-lm and mlx-swift-lm

| Measure | MLX RT | mlx-lm | mlx-swift-lm | MLX RT against the better of the others |
|---|---:|---:|---:|---|
| One stream: decode, tok/s | **117.2–117.5** | 98.2–98.3 | 113.5 | 1.034 × (mlx-swift-lm) |
| One stream: a 4096-token prompt read, tok/s | **1173–1174** | 1165–1167 | 1159 | 1.006 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (median) | **327–351** | 9597–9602 | 15682–15684 | 0.035 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | **589–607** | 20125–20131 | 19015–19016 | 0.031 × (mlx-swift-lm) |
| 4 clients: output, tok/s | **137.8** | 133.3–133.4 | 80.9 | 1.033 × (mlx-lm) |
| 4 clients: time per output token, ms (p95) | 14.5–14.6 | 16.8 | **8.9** | 1.639 × (mlx-swift-lm) |
| 8 clients: output, tok/s | 177.3–177.5 | **177.2–178.2** | 80.9 | 0.998 × (mlx-lm) |
| 8 clients: time per output token, ms (p95) | 15.9–16.0 | 18.7 | **8.9** | 1.800 × (mlx-swift-lm) |
| 8 clients: peak memory, GiB | 13.52–13.86 | 13.92–13.94 | **6.18–6.20** | 2.211 × (mlx-swift-lm) |
| 8 clients: peak memory less what is kept for later requests, GiB | 6.33–6.38 | – | – |  |
| 8 clients: kept for later requests, at most, GiB | 6.96 | – | – |  |
| 8 clients: KV pool over the blocks holding tokens | 1.07 | – | – |  |
| A conversation's fourth turn: first token, ms (median) | 139 | **125–126** | 2197 | 1.110 × (mlx-lm) |
| The same prompt sent cold: first token, ms (median) | **2087–2091** | 2105–2107 | 2197 | 0.992 × (mlx-lm) |
| From launch to the first token, s | 0.52–0.53 | 1.56–1.61 | **0.41–0.44** | 1.222 × (mlx-swift-lm) |
| What is shipped, MB | **14.2** | 515.2 | 60.2 | 0.236 × (mlx-swift-lm) |

Where MLX RT does not lead, beyond the spread of the rounds:

- 4 clients: time per output token (p95): mlx-swift-lm 8.9 ms against 14.5–14.6
- 8 clients: time per output token (p95): mlx-swift-lm 8.9 ms against 15.9–16.0
- 8 clients: peak memory: mlx-swift-lm 6.18–6.20 GiB against 13.52–13.86
- A conversation's fourth turn: first token (median): mlx-lm 125–126 ms against 139
- From launch to the first token: mlx-swift-lm 0.41–0.44 s against 0.52–0.53

### MLX RT's settings

| Measure | defaults | `--prefix-cache 0` | `--kv-bits 8` | `--mlx-cache off` | `--decode-buffer-mb off` |
|---|---:|---:|---:|---:|---:|
| One stream: decode, tok/s | 117.2–117.5 | 117.3–117.6 | 116.9–117.1 | 117.6–117.7 | 117.4–117.5 |
| One stream: a 4096-token prompt read, tok/s | 1173–1174 | 1183–1185 | 1174–1175 | 1174 | 1172–1174 |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 327–351 | 514–529 | 261–266 | 351–518 | 353–517 |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 589–607 | 679–732 | 591–635 | 581–705 | 575–708 |
| 4 clients: output, tok/s | 137.8 | 137.9 | 137.5–137.7 | 137.8–137.9 | 137.0 |
| 4 clients: time per output token, ms (p95) | 14.5–14.6 | 14.2 | 14.6–14.7 | 14.5 | 14.6–14.7 |
| 8 clients: output, tok/s | 177.3–177.5 | 177.9–178.0 | 175.9–176.3 | 177.6–177.7 | 176.3 |
| 8 clients: time per output token, ms (p95) | 15.9–16.0 | 15.5 | 16.0 | 15.8 | 16.1 |
| 8 clients: peak memory, GiB | 13.52–13.86 | 6.70 | 13.33 | 14.97–15.50 | 13.43–13.72 |
| 8 clients: peak memory less what is kept for later requests, GiB | 6.33–6.38 | 6.70 | 6.26–6.33 | 6.41–6.50 | 6.32–6.38 |
| 8 clients: kept for later requests, at most, GiB | 6.96 | 0.00 | 6.96 | 6.96 | 6.96 |
| 8 clients: KV pool over the blocks holding tokens | 1.07 | 1.00 | 1.10 | 1.07 | 1.07 |
| A conversation's fourth turn: first token, ms (median) | 139 | 2084–2090 | 140–142 | 139 | 135 |
| The same prompt sent cold: first token, ms (median) | 2087–2091 | 2079–2080 | 2078 | 2082–2092 | 2082–2089 |
| From launch to the first token, s | 0.52–0.53 | 0.52–0.53 | 0.53–0.67 | 0.53–0.60 | 0.52–0.53 |

- `--prefix-cache 0`: keeps nothing for later requests: less memory, and every prompt is read from
  its start (a conversation's next turn too).
- `--kv-bits 8`: keys and values packed in 8 bits: about half the KV cache's bytes, for answers
  that are no longer those of the model's own element type (their quality: docs/bench.md).
- `--mlx-cache off`: MLX keeps the buffers of finished computations up to its own limit, not to
  what a step needs: more memory held between steps.
- `--decode-buffer-mb off`: a decoding step's command buffers end at MLX's limit on their inputs'
  bytes, as the steps that read prompts do: more buffers a step, which takes longer, and a little
  less memory held within it.

### MLX RT by version, at its defaults

| Measure | 0.3.3, 2026-12-26 | 8b21c7f (after 0.3.3), 2026-12-27 | 0.3.4, 2026-12-28 | change |
|---|---:|---:|---:|---|
| One stream: decode, tok/s | 117.2–117.4 | 117.5–117.6 | 117.2–117.5 | −0.2 %, within the rounds |
| One stream: a 4096-token prompt read, tok/s | 1175–1177 | 1174 | 1173–1174 | −0.0 %, worse |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 383–534 | 351–510 | 327–351 | −21.2 %, within the rounds |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 616–656 | 562–598 | 589–607 | +3.1 %, within the rounds |
| 4 clients: output, tok/s | 136.8–136.9 | 134.1–137.0 | 137.8 | +1.7 %, better |
| 4 clients: time per output token, ms (p95) | 14.8 | 14.6–15.2 | 14.5–14.6 | −2.4 %, better |
| 8 clients: output, tok/s | 173.9–174.0 | 176.3–176.7 | 177.3–177.5 | +0.5 %, better |
| 8 clients: time per output token, ms (p95) | 16.0–16.1 | 16.0–16.2 | 15.9–16.0 | −1.0 %, better |
| 8 clients: peak memory, GiB | 13.38 | 13.36–13.51 | 13.52–13.86 | +1.9 %, worse |
| 8 clients: peak memory less what is kept for later requests, GiB | – | 6.31–6.42 | 6.33–6.38 | −0.2 %, within the rounds |
| 8 clients: kept for later requests, at most, GiB | – | 6.96 | 6.96 | +0.0 % |
| 8 clients: KV pool over the blocks holding tokens | 1.11 | 1.07 | 1.07 | +0.0 %, within the rounds |
| A conversation's fourth turn: first token, ms (median) | 134–135 | 135 | 139 | +3.5 %, worse |
| The same prompt sent cold: first token, ms (median) | 2080–2082 | 2081–2082 | 2087–2091 | +0.4 %, worse |
| From launch to the first token, s | 0.48–0.50 | 0.48–0.51 | 0.52–0.53 | +7.0 %, worse |
| What is shipped, MB | 14.2 | 14.2 | 14.2 | +0.0 %, worse |

Every run's values: [0.3.3](bench/release-0.3.3/m3-ultra), [8b21c7f (after
0.3.3)](numbers/8b21c7f/m3-ultra-256-gb), [0.3.4](numbers/0.3.4/m3-ultra-256-gb).
