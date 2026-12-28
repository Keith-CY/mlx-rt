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

MLX RT 0.3.5, 2026-12-28, macOS 27.0.1, `mlx-community/Qwen3.5-9B-4bit`; mlx-lm 0.32.2, mlx 0.33.0;
mlx-swift-lm 3.33.0, mlx-swift 0.33.1.

### Beside mlx-lm and mlx-swift-lm

| Measure | MLX RT | mlx-lm | mlx-swift-lm | MLX RT against the better of the others |
|---|---:|---:|---:|---|
| One stream: decode, tok/s | **30.1–30.3** | 29.0–29.1 | 29.9 | 1.012 × (mlx-swift-lm) |
| One stream: a 4096-token prompt read, tok/s | 1113–1121 | 907 | **1105–1129** | 1.000 × (mlx-swift-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (median) | **399–400** | 714 | 29954–29966 | 0.559 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | **605–623** | 26938–27076 | 30835–31027 | 0.023 × (mlx-lm) |
| 4 clients: output, tok/s | **72.3–72.8** | 63.7–64.3 | 26.8 | 1.134 × (mlx-lm) |
| 4 clients: time per output token, ms (p95) | 41.4–41.9 | 42.7–43.2 | **33.8** | 1.233 × (mlx-swift-lm) |
| 8 clients: output, tok/s | **104.9–105.5** | 90.9–91.7 | 26.5–26.6 | 1.152 × (mlx-lm) |
| 8 clients: time per output token, ms (p95) | 46.6–46.7 | 47.8–48.3 | **34.2–34.3** | 1.363 × (mlx-swift-lm) |
| 8 clients: peak memory, GiB | 6.80 | 12.28–12.29 | **5.79** | 1.175 × (mlx-swift-lm) |
| 8 clients: peak memory less what is kept for later requests, GiB | 5.99–6.08 | – | – |  |
| 8 clients: kept for later requests, at most, GiB | 0.78 | – | – |  |
| 8 clients: KV pool over the blocks holding tokens | 1.00 | – | – |  |
| A conversation's fourth turn: first token, ms (median) | **127** | 165 | 2573–2574 | 0.765 × (mlx-lm) |
| The same prompt sent cold: first token, ms (median) | **2192–2223** | 2667–2669 | 2550–2573 | 0.862 × (mlx-swift-lm) |
| From launch to the first token, s | **0.46** | 1.27–1.28 | 0.37–0.92 | 0.715 × (mlx-swift-lm) |
| What is shipped, MB | **14.2** | 493.2 | 34.4 | 0.412 × (mlx-swift-lm) |

Where MLX RT does not lead, beyond the spread of the rounds:

- 4 clients: time per output token (p95): mlx-swift-lm 33.8 ms against 41.4–41.9
- 8 clients: time per output token (p95): mlx-swift-lm 34.2–34.3 ms against 46.6–46.7
- 8 clients: peak memory: mlx-swift-lm 5.79 GiB against 6.80

### MLX RT's settings

| Measure | defaults | `--prefix-cache 0` | `--kv-bits 8` | `--mlx-cache off` | `--decode-buffer-mb 4096` |
|---|---:|---:|---:|---:|---:|
| One stream: decode, tok/s | 30.1–30.3 | 30.0–30.1 | 30.1–30.3 | 30.0 | 30.1 |
| One stream: a 4096-token prompt read, tok/s | 1113–1121 | 1126 | 1112–1116 | 1105–1111 | 1108–1113 |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 399–400 | 512–533 | 308–510 | 491–510 | 310–502 |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 605–623 | 612–630 | 540–620 | 586–606 | 558–614 |
| 4 clients: output, tok/s | 72.3–72.8 | 72.3–72.9 | 72.1–72.8 | 72.3–72.8 | 72.6–72.7 |
| 4 clients: time per output token, ms (p95) | 41.4–41.9 | 41.4–41.9 | 41.4–41.9 | 41.5–41.9 | 41.6–41.7 |
| 8 clients: output, tok/s | 104.9–105.5 | 106.3–107.0 | 105.6–106.9 | 105.4–106.3 | 106.1–106.5 |
| 8 clients: time per output token, ms (p95) | 46.6–46.7 | 46.3–46.7 | 46.1–46.6 | 46.3–46.7 | 46.4–46.5 |
| 8 clients: peak memory, GiB | 6.80 | 6.51–6.55 | 6.70–6.78 | 6.80 | 6.80–6.86 |
| 8 clients: peak memory less what is kept for later requests, GiB | 5.99–6.08 | 6.36–6.41 | 5.92–5.98 | 6.02–6.07 | 6.07–6.10 |
| 8 clients: kept for later requests, at most, GiB | 0.78 | 0.00 | 0.78 | 0.78 | 0.78 |
| 8 clients: KV pool over the blocks holding tokens | 1.00 | 1.00 | 1.03 | 1.00 | 1.00 |
| A conversation's fourth turn: first token, ms (median) | 127 | 2239–2250 | 129 | 127 | 135 |
| The same prompt sent cold: first token, ms (median) | 2192–2223 | 2229–2230 | 2202–2203 | 2174–2194 | 2179–2189 |
| From launch to the first token, s | 0.46 | 0.44–0.46 | 0.46–0.47 | 0.48 | 0.46–0.84 |

- `--prefix-cache 0`: keeps nothing for later requests: less memory, and every prompt is read from
  its start (a conversation's next turn too).
- `--kv-bits 8`: keys and values packed in 8 bits: about half the KV cache's bytes, for answers
  that are no longer those of the model's own element type (their quality: docs/bench.md).
- `--mlx-cache off`: MLX keeps the buffers of finished computations up to its own limit, not to
  what a step needs: more memory held between steps.
- `--decode-buffer-mb 4096`: a decoding step's command buffers filled to 4096 MiB of inputs, past
  MLX's limit on their bytes: fewer buffers a step, which is shorter at 8 clients on a Max or an
  Ultra, a little more memory held within it, and a step that reads a prompt right after decoding,
  a conversation's next turn, slower.

### MLX RT by version, at its defaults

| Measure | 0.3.3, 2026-12-26 | 0.3.4, 2026-12-28 | 0.3.5, 2026-12-28 | change |
|---|---:|---:|---:|---|
| One stream: decode, tok/s | 30.0–30.1 | 30.2–30.3 | 30.1–30.3 | −0.1 %, within the rounds |
| One stream: a 4096-token prompt read, tok/s | 1082–1120 | 1114–1116 | 1113–1121 | +0.1 %, within the rounds |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 354–517 | 315–526 | 399–400 | −5.1 %, within the rounds |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 630–676 | 540–992 | 605–623 | −19.9 %, within the rounds |
| 4 clients: output, tok/s | 70.9–72.2 | 72.1–72.5 | 72.3–72.8 | +0.4 %, within the rounds |
| 4 clients: time per output token, ms (p95) | 42.0–43.1 | 42.1 | 41.4–41.9 | −1.1 %, better |
| 8 clients: output, tok/s | 102.7–106.9 | 104.4–106.3 | 104.9–105.5 | −0.2 %, within the rounds |
| 8 clients: time per output token, ms (p95) | 46.9–48.1 | 46.8–46.9 | 46.6–46.7 | −0.4 %, better |
| 8 clients: peak memory, GiB | 6.66–6.72 | 6.65–6.81 | 6.80 | +1.0 %, within the rounds |
| 8 clients: peak memory less what is kept for later requests, GiB | – | 5.87–6.11 | 5.99–6.08 | +0.8 %, within the rounds |
| 8 clients: kept for later requests, at most, GiB | – | 0.78 | 0.78 | +0.0 % |
| 8 clients: KV pool over the blocks holding tokens | 1.00 | 1.00 | 1.00 | +0.0 %, within the rounds |
| A conversation's fourth turn: first token, ms (median) | 126–127 | 135–136 | 127 | −6.4 %, better |
| The same prompt sent cold: first token, ms (median) | 2169–2241 | 2187–2237 | 2192–2223 | −0.2 %, within the rounds |
| From launch to the first token, s | 0.48–0.86 | 0.45–0.46 | 0.46 | +1.0 %, within the rounds |
| What is shipped, MB | 14.2 | 14.2 | 14.2 | +0.0 %, within the rounds |

Every run's values: [0.3.3](bench/release-0.3.3/m6), [0.3.4](numbers/0.3.4/m6-32-gb),
[0.3.5](numbers/0.3.5/m6-32-gb).

## Apple M3 Ultra 256 GB

MLX RT 0.3.5, 2026-12-28, macOS 26.4.1, `mlx-community/Qwen3.5-9B-4bit`; mlx-lm 0.32.2, mlx 0.33.0;
mlx-swift-lm 3.33.0, mlx-swift 0.33.1.

### Beside mlx-lm and mlx-swift-lm

| Measure | MLX RT | mlx-lm | mlx-swift-lm | MLX RT against the better of the others |
|---|---:|---:|---:|---|
| One stream: decode, tok/s | **117.3–117.5** | 98.2–98.5 | 113.4–113.5 | 1.035 × (mlx-swift-lm) |
| One stream: a 4096-token prompt read, tok/s | **1173–1174** | 1166 | 1159 | 1.007 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (median) | **351–487** | 9608–9611 | 15683–15684 | 0.044 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | **587–588** | 20102–20117 | 19009–19014 | 0.031 × (mlx-swift-lm) |
| 4 clients: output, tok/s | **137.0–137.1** | 133.3 | 80.9–81.1 | 1.028 × (mlx-lm) |
| 4 clients: time per output token, ms (p95) | 14.6–14.7 | 16.8 | **8.8–8.9** | 1.655 × (mlx-swift-lm) |
| 8 clients: output, tok/s | 176.3 | **178.1–178.2** | 81.0–81.1 | 0.990 × (mlx-lm) |
| 8 clients: time per output token, ms (p95) | 16.1 | 18.7 | **8.8–8.9** | 1.819 × (mlx-swift-lm) |
| 8 clients: peak memory, GiB | 13.53–13.86 | 13.16–13.18 | **6.18–6.20** | 2.212 × (mlx-swift-lm) |
| 8 clients: peak memory less what is kept for later requests, GiB | 6.43 | – | – |  |
| 8 clients: kept for later requests, at most, GiB | 6.96 | – | – |  |
| 8 clients: KV pool over the blocks holding tokens | 1.07 | – | – |  |
| A conversation's fourth turn: first token, ms (median) | 135 | **125** | 2197 | 1.077 × (mlx-lm) |
| The same prompt sent cold: first token, ms (median) | **2083–2086** | 2105–2107 | 2197–2198 | 0.990 × (mlx-lm) |
| From launch to the first token, s | 0.48–0.51 | 1.61 | **0.41–0.42** | 1.185 × (mlx-swift-lm) |
| What is shipped, MB | **14.2** | 515.2 | 60.2 | 0.236 × (mlx-swift-lm) |

Where MLX RT does not lead, beyond the spread of the rounds:

- 4 clients: time per output token (p95): mlx-swift-lm 8.8–8.9 ms against 14.6–14.7
- 8 clients: output: mlx-lm 178.1–178.2 tok/s against 176.3
- 8 clients: time per output token (p95): mlx-swift-lm 8.8–8.9 ms against 16.1
- 8 clients: peak memory: mlx-swift-lm 6.18–6.20 GiB against 13.53–13.86
- A conversation's fourth turn: first token (median): mlx-lm 125 ms against 135
- From launch to the first token: mlx-swift-lm 0.41–0.42 s against 0.48–0.51

### MLX RT's settings

| Measure | defaults | `--prefix-cache 0` | `--kv-bits 8` | `--mlx-cache off` | `--decode-buffer-mb 4096` |
|---|---:|---:|---:|---:|---:|
| One stream: decode, tok/s | 117.3–117.5 | 117.3–117.4 | 116.7 | 117.3–117.5 | 117.4 |
| One stream: a 4096-token prompt read, tok/s | 1173–1174 | 1185 | 1174 | 1174 | 1172–1174 |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 351–487 | 529–530 | 279–327 | 485–510 | 327–352 |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 587–588 | 646–661 | 575–577 | 599–710 | 577–580 |
| 4 clients: output, tok/s | 137.0–137.1 | 137.7–137.8 | 137.2–137.3 | 137.0 | 137.6–137.7 |
| 4 clients: time per output token, ms (p95) | 14.6–14.7 | 14.3 | 14.7 | 14.6 | 14.5–14.6 |
| 8 clients: output, tok/s | 176.3 | 177.2 | 175.3–175.6 | 176.2–176.5 | 177.3–177.4 |
| 8 clients: time per output token, ms (p95) | 16.1 | 15.8 | 16.3 | 16.0–16.1 | 15.9 |
| 8 clients: peak memory, GiB | 13.53–13.86 | 6.81 | 13.33–13.41 | 15.52–15.53 | 13.63–13.97 |
| 8 clients: peak memory less what is kept for later requests, GiB | 6.43 | 6.64–6.81 | 6.41–6.47 | 6.43–6.46 | 6.49 |
| 8 clients: kept for later requests, at most, GiB | 6.96 | 0.00 | 6.96 | 6.96 | 6.96 |
| 8 clients: KV pool over the blocks holding tokens | 1.07 | 1.00 | 1.10 | 1.07 | 1.07 |
| A conversation's fourth turn: first token, ms (median) | 135 | 2081–2086 | 136–137 | 134–135 | 140–142 |
| The same prompt sent cold: first token, ms (median) | 2083–2086 | 2079 | 2078 | 2082–2084 | 2082–2088 |
| From launch to the first token, s | 0.48–0.51 | 0.48–0.51 | 0.50–0.51 | 0.50–0.51 | 0.51–0.53 |

- `--prefix-cache 0`: keeps nothing for later requests: less memory, and every prompt is read from
  its start (a conversation's next turn too).
- `--kv-bits 8`: keys and values packed in 8 bits: about half the KV cache's bytes, for answers
  that are no longer those of the model's own element type (their quality: docs/bench.md).
- `--mlx-cache off`: MLX keeps the buffers of finished computations up to its own limit, not to
  what a step needs: more memory held between steps.
- `--decode-buffer-mb 4096`: a decoding step's command buffers filled to 4096 MiB of inputs, past
  MLX's limit on their bytes: fewer buffers a step, which is shorter at 8 clients on a Max or an
  Ultra, a little more memory held within it, and a step that reads a prompt right after decoding,
  a conversation's next turn, slower.

### MLX RT by version, at its defaults

| Measure | 0.3.3, 2026-12-26 | 8b21c7f (after 0.3.3), 2026-12-27 | 0.3.4, 2026-12-28 | 0.3.5, 2026-12-28 | change |
|---|---:|---:|---:|---:|---|
| One stream: decode, tok/s | 117.2–117.4 | 117.5–117.6 | 117.2–117.5 | 117.3–117.5 | +0.0 %, within the rounds |
| One stream: a 4096-token prompt read, tok/s | 1175–1177 | 1174 | 1173–1174 | 1173–1174 | +0.0 %, within the rounds |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 383–534 | 351–510 | 327–351 | 351–487 | +23.5 %, within the rounds |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 616–656 | 562–598 | 589–607 | 587–588 | −1.8 %, better |
| 4 clients: output, tok/s | 136.8–136.9 | 134.1–137.0 | 137.8 | 137.0–137.1 | −0.5 %, worse |
| 4 clients: time per output token, ms (p95) | 14.8 | 14.6–15.2 | 14.5–14.6 | 14.6–14.7 | +0.8 %, worse |
| 8 clients: output, tok/s | 173.9–174.0 | 176.3–176.7 | 177.3–177.5 | 176.3 | −0.6 %, worse |
| 8 clients: time per output token, ms (p95) | 16.0–16.1 | 16.0–16.2 | 15.9–16.0 | 16.1 | +0.8 %, worse |
| 8 clients: peak memory, GiB | 13.38 | 13.36–13.51 | 13.52–13.86 | 13.53–13.86 | +0.0 %, within the rounds |
| 8 clients: peak memory less what is kept for later requests, GiB | – | 6.31–6.42 | 6.33–6.38 | 6.43 | +1.2 %, worse |
| 8 clients: kept for later requests, at most, GiB | – | 6.96 | 6.96 | 6.96 | +0.0 % |
| 8 clients: KV pool over the blocks holding tokens | 1.11 | 1.07 | 1.07 | 1.07 | +0.0 %, within the rounds |
| A conversation's fourth turn: first token, ms (median) | 134–135 | 135 | 139 | 135 | −3.1 %, better |
| The same prompt sent cold: first token, ms (median) | 2080–2082 | 2081–2082 | 2087–2091 | 2083–2086 | −0.2 %, better |
| From launch to the first token, s | 0.48–0.50 | 0.48–0.51 | 0.52–0.53 | 0.48–0.51 | −6.5 %, better |
| What is shipped, MB | 14.2 | 14.2 | 14.2 | 14.2 | +0.0 %, within the rounds |

Every run's values: [0.3.3](bench/release-0.3.3/m3-ultra), [8b21c7f (after
0.3.3)](numbers/8b21c7f/m3-ultra-256-gb), [0.3.4](numbers/0.3.4/m3-ultra-256-gb),
[0.3.5](numbers/0.3.5/m3-ultra-256-gb).
