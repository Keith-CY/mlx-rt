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

MLX RT 0.3.6, 2026-12-29, macOS 27.0.1, `mlx-community/Qwen3.5-9B-4bit`; mlx-lm 0.32.2, mlx 0.33.0;
mlx-swift-lm 3.33.0, mlx-swift 0.33.1.

### Beside mlx-lm and mlx-swift-lm

| Measure | MLX RT | mlx-lm | mlx-swift-lm | MLX RT against the better of the others |
|---|---:|---:|---:|---|
| One stream: decode, tok/s | **30.1** | 29.0–29.1 | 29.9 | 1.006 × (mlx-swift-lm) |
| One stream: a 4096-token prompt read, tok/s | 1013–1014 | 906–907 | **1084–1121** | 0.919 × (mlx-swift-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (median) | **501–538** | 697–705 | 30209–30243 | 0.742 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | **598–619** | 26724–27139 | 31083–31265 | 0.023 × (mlx-lm) |
| 4 clients: output, tok/s | **71.5–72.0** | 64.0–64.2 | 26.8 | 1.120 × (mlx-lm) |
| 4 clients: time per output token, ms (p95) | 42.0–42.3 | 42.9–43.0 | **33.7–33.8** | 1.250 × (mlx-swift-lm) |
| 8 clients: output, tok/s | **105.1** | 90.7–91.1 | 26.4 | 1.156 × (mlx-lm) |
| 8 clients: time per output token, ms (p95) | 47.0 | 48.0–48.1 | **34.5** | 1.363 × (mlx-swift-lm) |
| 8 clients: peak memory, GiB | 6.96–6.98 | 12.29 | **5.79–5.81** | 1.201 × (mlx-swift-lm) |
| 8 clients: peak memory less what is kept for later requests, GiB | 5.95–5.96 | – | – |  |
| 8 clients: kept for later requests, at most, GiB | 0.78 | – | – |  |
| 8 clients: KV pool over the blocks holding tokens | 1.05 | – | – |  |
| A conversation's fourth turn: first token, ms (median) | **126–127** | 165–166 | 2642–2660 | 0.765 × (mlx-lm) |
| The same prompt sent cold: first token, ms (median) | **2392–2396** | 2671–2675 | 2617–2641 | 0.911 × (mlx-swift-lm) |
| From launch to the first token, s | **0.47–0.48** | 1.29–1.32 | 0.36–0.94 | 0.728 × (mlx-swift-lm) |
| What is shipped, MB | **14.2** | 497.2 | 34.4 | 0.414 × (mlx-swift-lm) |

Where MLX RT does not lead, beyond the spread of the rounds:

- One stream: a 4096-token prompt read: mlx-swift-lm 1084–1121 tok/s against 1013–1014
- 4 clients: time per output token (p95): mlx-swift-lm 33.7–33.8 ms against 42.0–42.3
- 8 clients: time per output token (p95): mlx-swift-lm 34.5 ms against 47.0
- 8 clients: peak memory: mlx-swift-lm 5.79–5.81 GiB against 6.96–6.98

### MLX RT's settings

| Measure | defaults | `--prefix-cache 0` | `--kv-bits 8` | `--mlx-cache off` | `--decode-buffer-mb 4096` |
|---|---:|---:|---:|---:|---:|
| One stream: decode, tok/s | 30.1 | 29.9–30.2 | 30.0–30.2 | 29.9–30.0 | 30.0–30.1 |
| One stream: a 4096-token prompt read, tok/s | 1013–1014 | 1021–1022 | 1009–1016 | 1012–1014 | 1012–1014 |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 501–538 | 529–543 | 503–525 | 536–538 | 530–536 |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 598–619 | 628–631 | 588–621 | 626–627 | 626–629 |
| 4 clients: output, tok/s | 71.5–72.0 | 72.0–72.2 | 71.9–72.3 | 71.7–72.3 | 72.2–72.8 |
| 4 clients: time per output token, ms (p95) | 42.0–42.3 | 41.8–42.0 | 41.7–42.0 | 41.7–42.0 | 41.7–41.9 |
| 8 clients: output, tok/s | 105.1 | 104.9–105.4 | 105.5–105.8 | 105.7–106.1 | 105.6–105.7 |
| 8 clients: time per output token, ms (p95) | 47.0 | 46.8–46.9 | 46.5–46.9 | 46.7–46.9 | 46.6 |
| 8 clients: peak memory, GiB | 6.96–6.98 | 6.28–6.38 | 6.96–6.98 | 6.83–7.36 | 7.12–7.36 |
| 8 clients: peak memory less what is kept for later requests, GiB | 5.95–5.96 | 6.19–6.30 | 6.20–6.24 | 5.95–6.56 | 6.08 |
| 8 clients: kept for later requests, at most, GiB | 0.78 | 0.00 | 0.78 | 0.78 | 0.77 |
| 8 clients: KV pool over the blocks holding tokens | 1.05 | 1.00 | 1.11 | 1.03–1.05 | 1.05 |
| A conversation's fourth turn: first token, ms (median) | 126–127 | 2402–2405 | 129 | 127 | 135 |
| The same prompt sent cold: first token, ms (median) | 2392–2396 | 2385–2392 | 2401–2418 | 2397–2415 | 2402–2403 |
| From launch to the first token, s | 0.47–0.48 | 0.46–0.47 | 0.47–0.82 | 0.46–0.47 | 0.46–0.84 |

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

| Measure | 0.3.3, 2026-12-26 | 0.3.4, 2026-12-28 | 0.3.5, 2026-12-28 | 0.3.6, 2026-12-29 | change |
|---|---:|---:|---:|---:|---|
| One stream: decode, tok/s | 30.0–30.1 | 30.2–30.3 | 30.1–30.3 | 30.1 | −0.5 %, within the rounds |
| One stream: a 4096-token prompt read, tok/s | 1082–1120 | 1114–1116 | 1113–1121 | 1013–1014 | −9.2 %, worse |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 354–517 | 315–526 | 399–400 | 501–538 | +30.3 %, worse |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 630–676 | 540–992 | 605–623 | 598–619 | −0.8 %, within the rounds |
| 4 clients: output, tok/s | 70.9–72.2 | 72.1–72.5 | 72.3–72.8 | 71.5–72.0 | −1.1 %, worse |
| 4 clients: time per output token, ms (p95) | 42.0–43.1 | 42.1 | 41.4–41.9 | 42.0–42.3 | +1.3 %, worse |
| 8 clients: output, tok/s | 102.7–106.9 | 104.4–106.3 | 104.9–105.5 | 105.1 | −0.1 %, within the rounds |
| 8 clients: time per output token, ms (p95) | 46.9–48.1 | 46.8–46.9 | 46.6–46.7 | 47.0 | +0.8 %, worse |
| 8 clients: peak memory, GiB | 6.66–6.72 | 6.65–6.81 | 6.80 | 6.96–6.98 | +2.5 %, worse |
| 8 clients: peak memory less what is kept for later requests, GiB | – | 5.87–6.11 | 5.99–6.08 | 5.95–5.96 | −1.3 %, better |
| 8 clients: kept for later requests, at most, GiB | – | 0.78 | 0.78 | 0.78 | +0.0 % |
| 8 clients: KV pool over the blocks holding tokens | 1.00 | 1.00 | 1.00 | 1.05 | +4.8 %, worse |
| A conversation's fourth turn: first token, ms (median) | 126–127 | 135–136 | 127 | 126–127 | −0.1 %, within the rounds |
| The same prompt sent cold: first token, ms (median) | 2169–2241 | 2187–2237 | 2192–2223 | 2392–2396 | +8.4 %, worse |
| From launch to the first token, s | 0.48–0.86 | 0.45–0.46 | 0.46 | 0.47–0.48 | +2.5 %, worse |
| What is shipped, MB | 14.2 | 14.2 | 14.2 | 14.2 | +0.4 %, worse |

Every run's values: [0.3.3](bench/release-0.3.3/m6), [0.3.4](numbers/0.3.4/m6-32-gb),
[0.3.5](numbers/0.3.5/m6-32-gb), [0.3.6](numbers/0.3.6/m6-32-gb).

## Apple M3 Ultra 256 GB

MLX RT 0.3.6, 2026-12-30, macOS 26.4.1, `mlx-community/Qwen3.5-9B-4bit`; mlx-lm 0.32.2, mlx 0.33.0;
mlx-swift-lm 3.33.0, mlx-swift 0.33.1.

### Beside mlx-lm and mlx-swift-lm

| Measure | MLX RT | mlx-lm | mlx-swift-lm | MLX RT against the better of the others |
|---|---:|---:|---:|---|
| One stream: decode, tok/s | **117.1–117.6** | 98.7–98.9 | 113.6 | 1.033 × (mlx-swift-lm) |
| One stream: a 4096-token prompt read, tok/s | **1177–1179** | 1165–1167 | 1158 | 1.010 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (median) | **514–522** | 9599–9610 | 15689–15695 | 0.054 × (mlx-lm) |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | **667–713** | 20113–20119 | 19022 | 0.036 × (mlx-swift-lm) |
| 4 clients: output, tok/s | **136.1** | 132.7–133.2 | 81.0 | 1.024 × (mlx-lm) |
| 4 clients: time per output token, ms (p95) | 14.6 | 16.9–17.0 | **8.8** | 1.655 × (mlx-swift-lm) |
| 8 clients: output, tok/s | 174.6–176.2 | **177.3–178.1** | 81.0–81.1 | 0.987 × (mlx-lm) |
| 8 clients: time per output token, ms (p95) | 16.0 | 18.7–18.9 | **8.8** | 1.809 × (mlx-swift-lm) |
| 8 clients: peak memory, GiB | 13.60–13.66 | 13.16–13.17 | **6.18–6.20** | 2.202 × (mlx-swift-lm) |
| 8 clients: peak memory less what is kept for later requests, GiB | 6.39–6.42 | – | – |  |
| 8 clients: kept for later requests, at most, GiB | 6.96 | – | – |  |
| 8 clients: KV pool over the blocks holding tokens | 1.02 | – | – |  |
| A conversation's fourth turn: first token, ms (median) | 135 | **125–126** | 2198 | 1.072 × (mlx-lm) |
| The same prompt sent cold: first token, ms (median) | **2033–2041** | 2106–2108 | 2197–2198 | 0.967 × (mlx-lm) |
| From launch to the first token, s | 0.47–0.50 | 1.53–1.56 | **0.42–0.48** | 1.083 × (mlx-swift-lm) |
| What is shipped, MB | **14.2** | 519.3 | 60.2 | 0.236 × (mlx-swift-lm) |

Where MLX RT does not lead, beyond the spread of the rounds:

- 4 clients: time per output token (p95): mlx-swift-lm 8.8 ms against 14.6
- 8 clients: output: mlx-lm 177.3–178.1 tok/s against 174.6–176.2
- 8 clients: time per output token (p95): mlx-swift-lm 8.8 ms against 16.0
- 8 clients: peak memory: mlx-swift-lm 6.18–6.20 GiB against 13.60–13.66
- A conversation's fourth turn: first token (median): mlx-lm 125–126 ms against 135

### MLX RT's settings

| Measure | defaults | `--prefix-cache 0` | `--kv-bits 8` | `--mlx-cache off` | `--decode-buffer-mb 4096` |
|---|---:|---:|---:|---:|---:|
| One stream: decode, tok/s | 117.1–117.6 | 116.1–116.7 | 115.6–116.0 | 116.2–116.3 | 116.0–116.4 |
| One stream: a 4096-token prompt read, tok/s | 1177–1179 | 1187 | 1177–1181 | 1176–1179 | 1176 |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 514–522 | 524–529 | 510 | 522–523 | 514–516 |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 667–713 | 713–1062 | 594–598 | 714–1194 | 662–664 |
| 4 clients: output, tok/s | 136.1 | 136.7–136.9 | 135.8–136.0 | 136.1 | 136.9–137.2 |
| 4 clients: time per output token, ms (p95) | 14.6 | 14.5–14.6 | 14.7 | 14.6–14.7 | 14.5 |
| 8 clients: output, tok/s | 174.6–176.2 | 175.5–176.7 | 173.6–173.7 | 174.7–175.4 | 176.5–176.9 |
| 8 clients: time per output token, ms (p95) | 16.0 | 15.9–16.1 | 16.2–16.4 | 16.0–16.1 | 15.7–15.8 |
| 8 clients: peak memory, GiB | 13.60–13.66 | 6.72–6.81 | 13.23–13.28 | 15.58–15.61 | 13.80–13.83 |
| 8 clients: peak memory less what is kept for later requests, GiB | 6.39–6.42 | 6.71–6.77 | 6.34–6.35 | 6.86–6.98 | 6.41–6.45 |
| 8 clients: kept for later requests, at most, GiB | 6.96 | 0.00 | 6.96 | 6.96 | 6.96 |
| 8 clients: KV pool over the blocks holding tokens | 1.02 | 1.00 | 1.07 | 1.02 | 1.02–1.03 |
| A conversation's fourth turn: first token, ms (median) | 135 | 2028–2043 | 136–137 | 135 | 139–140 |
| The same prompt sent cold: first token, ms (median) | 2033–2041 | 2025–2033 | 2030–2040 | 2033–2047 | 2043–2051 |
| From launch to the first token, s | 0.47–0.50 | 0.50–0.52 | 0.50–0.71 | 0.50–0.52 | 0.50–0.53 |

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

| Measure | 0.3.3, 2026-12-26 | 8b21c7f (after 0.3.3), 2026-12-27 | 0.3.4, 2026-12-28 | 0.3.5, 2026-12-28 | 0.3.6, 2026-12-30 | change |
|---|---:|---:|---:|---:|---:|---|
| One stream: decode, tok/s | 117.2–117.4 | 117.5–117.6 | 117.2–117.5 | 117.3–117.5 | 117.1–117.6 | −0.0 %, within the rounds |
| One stream: a 4096-token prompt read, tok/s | 1175–1177 | 1174 | 1173–1174 | 1173–1174 | 1177–1179 | +0.4 %, better |
| First token of a short request while three clients send 8192-token prompts, ms (median) | 383–534 | 351–510 | 327–351 | 351–487 | 514–522 | +23.7 %, worse |
| First token of a short request while three clients send 8192-token prompts, ms (p95) | 616–656 | 562–598 | 589–607 | 587–588 | 667–713 | +17.5 %, worse |
| 4 clients: output, tok/s | 136.8–136.9 | 134.1–137.0 | 137.8 | 137.0–137.1 | 136.1 | −0.7 %, worse |
| 4 clients: time per output token, ms (p95) | 14.8 | 14.6–15.2 | 14.5–14.6 | 14.6–14.7 | 14.6 | −0.1 %, within the rounds |
| 8 clients: output, tok/s | 173.9–174.0 | 176.3–176.7 | 177.3–177.5 | 176.3 | 174.6–176.2 | −0.5 %, worse |
| 8 clients: time per output token, ms (p95) | 16.0–16.1 | 16.0–16.2 | 15.9–16.0 | 16.1 | 16.0 | −0.6 %, better |
| 8 clients: peak memory, GiB | 13.38 | 13.36–13.51 | 13.52–13.86 | 13.53–13.86 | 13.60–13.66 | −0.5 %, within the rounds |
| 8 clients: peak memory less what is kept for later requests, GiB | – | 6.31–6.42 | 6.33–6.38 | 6.43 | 6.39–6.42 | −0.4 %, better |
| 8 clients: kept for later requests, at most, GiB | – | 6.96 | 6.96 | 6.96 | 6.96 | +0.0 % |
| 8 clients: KV pool over the blocks holding tokens | 1.11 | 1.07 | 1.07 | 1.07 | 1.02 | −4.3 %, better |
| A conversation's fourth turn: first token, ms (median) | 134–135 | 135 | 139 | 135 | 135 | −0.2 %, better |
| The same prompt sent cold: first token, ms (median) | 2080–2082 | 2081–2082 | 2087–2091 | 2083–2086 | 2033–2041 | −2.3 %, better |
| From launch to the first token, s | 0.48–0.50 | 0.48–0.51 | 0.52–0.53 | 0.48–0.51 | 0.47–0.50 | −0.6 %, within the rounds |
| What is shipped, MB | 14.2 | 14.2 | 14.2 | 14.2 | 14.2 | +0.4 %, worse |

Every run's values: [0.3.3](bench/release-0.3.3/m3-ultra), [8b21c7f (after
0.3.3)](numbers/8b21c7f/m3-ultra-256-gb), [0.3.4](numbers/0.3.4/m3-ultra-256-gb),
[0.3.5](numbers/0.3.5/m3-ultra-256-gb), [0.3.6](numbers/0.3.6/m3-ultra-256-gb).
