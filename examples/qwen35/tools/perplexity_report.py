#!/usr/bin/env python3
"""The tables of docs/bench.md's "Keys and values in 4 and 8 bits: quality" from the raw results.

    python3 perplexity_report.py <directory> [<directory of the loss files>]

The first directory holds what `--bin perplexity` and tools/perplexity_mlx_lm.py wrote with
`--out <engine>-w<window>.jsonl`, the engines being `mlx-rt` and `mlx-lm`: a line of JSON per
window and setting, then one summary per setting. The second (the first by default) holds every
token's loss and divergence per setting, `<engine>-w<window>-<setting>.f32` and `.kl.f32`, written
with `--losses <engine>-w<window>`; the tables that need them are left out without them. Prints
markdown, and writes the numbers derived from the loss files as `summary.json` in the first
directory.

The difference of a setting's mean loss from the plain cache's in the same engine, and the
difference between the two engines' differences, are means over the same tokens, token by token.
Two standard errors are given: that of the token-by-token differences, which understates the
uncertainty because neighbouring tokens are not independent, and that of the window-by-window
differences of the mean loss (64, 16 and 4 windows), which does not assume that but rests on few
windows at the longer lengths.
"""
import json
import math
import pathlib
import re
import sys

import numpy as np

ENGINES = ("mlx-rt", "mlx-lm")


def read(directory, losses_dir):
    results = {}
    for path in sorted(directory.glob("*.jsonl")):
        match = re.fullmatch(r"(mlx-rt|mlx-lm)-w(\d+)(-piece1)?\.jsonl", path.name)
        if not match:
            continue
        engine, window, piece1 = match.group(1), int(match.group(2)), match.group(3) or ""
        lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        summaries = {line["setting"]: line for line in lines if line.get("summary")}
        by_window = {}
        for line in lines:
            if "loss_sum" in line:
                by_window.setdefault(line["setting"], []).append(line["loss_sum"] / line["scored"])
        loss, kl = {}, {}
        for setting in summaries:
            stem = f"{engine}-w{window}{piece1}-{setting}"
            if (losses_dir / f"{stem}.f32").exists():
                loss[setting] = np.fromfile(losses_dir / f"{stem}.f32", dtype="<f4").astype(np.float64)
            if (losses_dir / f"{stem}.kl.f32").exists():
                kl[setting] = np.fromfile(losses_dir / f"{stem}.kl.f32", dtype="<f4").astype(np.float64)
        results[(engine, window, piece1)] = {
            "summary": summaries,
            "by_window": {k: np.array(v) for k, v in by_window.items()},
            "loss": loss,
            "kl": kl,
            "one_pass": [line for line in lines if line.get("one_pass")],
        }
    return results


def mean_se(values):
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size))


def settings_of(results, window):
    found = []
    for engine in ENGINES:
        for setting in results.get((engine, window, ""), {}).get("summary", {}):
            if setting not in found:
                found.append(setting)
    return found


def main():
    directory = pathlib.Path(sys.argv[1])
    losses_dir = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else directory
    results = read(directory, losses_dir)
    windows = sorted({w for _, w, p in results if not p})
    out = {}

    print("Perplexity, and against the plain cache of the same engine (the change of perplexity, and of the mean")
    print("loss in nats per token with its standard error over tokens and, in brackets, over windows):\n")
    print("| Window | Setting | Tokens scored | mlx-rt | against plain | mlx-lm | against plain "
          "| mlx-rt's change less mlx-lm's, nats |")
    print("|---:|---|---:|---:|---|---:|---|---:|")
    for window in windows:
        for setting in settings_of(results, window):
            cells, scored, deltas, windowed = [], None, {}, {}
            for engine in ENGINES:
                r = results.get((engine, window, ""))
                s = r["summary"].get(setting) if r else None
                if s is None:
                    cells += ["–", "–"]
                    continue
                scored = s["scored"]
                cells.append(f"{s['perplexity']:.4f}")
                if setting == "plain":
                    cells.append("–")
                    continue
                if setting in r["loss"] and "plain" in r["loss"]:
                    deltas[engine] = r["loss"][setting] - r["loss"]["plain"]
                    m, se = mean_se(deltas[engine])
                else:
                    m, se = s["delta_mean_loss"], s["delta_mean_loss_se"]
                windowed[engine] = r["by_window"][setting] - r["by_window"]["plain"]
                _, wse = mean_se(windowed[engine])
                cells.append(f"{s['delta_perplexity_percent']:+.3f} %; {m:+.5f} ± {se:.5f} ({wse:.5f})")
                out.setdefault(str(window), {}).setdefault(setting, {})[engine] = {
                    "perplexity": s["perplexity"],
                    "delta_perplexity_percent": s["delta_perplexity_percent"],
                    "delta_mean_loss": m,
                    "delta_mean_loss_se": se,
                    "delta_mean_loss_se_by_window": wse,
                }
            if len(deltas) == 2:
                m, se = mean_se(deltas["mlx-rt"] - deltas["mlx-lm"])
                _, wse = mean_se(windowed["mlx-rt"] - windowed["mlx-lm"])
                cells.append(f"{m:+.6f} ± {se:.6f} ({wse:.6f})")
                out[str(window)][setting]["difference"] = {"delta_mean_loss": m, "se": se, "se_by_window": wse}
            else:
                cells.append("–")
            print(f"| {window} | {setting} | {scored} | " + " | ".join(cells) + " |")

    print("\nThe next token's distribution against the plain cache's, token by token (KL divergence in nats; how")
    print("often the most likely token is the same):\n")
    print("| Window | Setting | mlx-rt: mean KL | median | 99th percentile | same top token "
          "| mlx-lm: mean KL | median | 99th percentile | same top token |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for window in windows:
        for setting in settings_of(results, window):
            if setting == "plain":
                continue
            cells = []
            for engine in ENGINES:
                s = results.get((engine, window, ""), {}).get("summary", {}).get(setting)
                if s is None:
                    cells += ["–"] * 4
                    continue
                cells += [f"{s['mean_kl']:.5f}", f"{s['median_kl']:.5f}", f"{s['p99_kl']:.4f}",
                          f"{100 * s['same_top']:.2f} %"]
            print(f"| {window} | {setting} | " + " | ".join(cells) + " |")

    print("\nThe tail, from the loss and divergence files: tokens whose loss moved by more than 5 nats, and the")
    print("share of the mean KL in the 0.1 % of tokens with the largest:\n")
    print("| Window | Setting | Engine | tokens moved by > 5 nats | their part of the loss's change "
          "| change of the mean loss without them, nats | share of the mean KL in the top 0.1 % |")
    print("|---:|---|---|---:|---:|---:|---:|")
    for window in windows:
        for setting in settings_of(results, window):
            if setting == "plain":
                continue
            for engine in ENGINES:
                r = results.get((engine, window, ""))
                if not r or setting not in r["loss"] or "plain" not in r["loss"]:
                    continue
                d = r["loss"][setting] - r["loss"]["plain"]
                big = np.abs(d) > 5
                share = "–"
                if setting in r["kl"]:
                    k = np.sort(r["kl"][setting])[::-1]
                    share = f"{k[: k.size // 1000].sum() / k.sum():.2f}"
                part = d[big].sum() / d.sum() if d.sum() else float("nan")
                m, se = mean_se(d[~big])
                print(f"| {window} | {setting} | {engine} | {big.sum()} | {part:.2f} | {m:+.5f} ± {se:.5f} | {share} |")
                entry = out[str(window)][setting][engine]
                entry["moved_over_5"] = int(big.sum())
                entry["delta_mean_loss_without_them"] = m

    print("\nThe plain cache, between the engines, and mlx-lm's own script in one pass without a cache:\n")
    print("| Window | mlx-rt | mlx-lm | `mlx_lm.perplexity.eval_ppl`, one pass | token losses apart, plain: largest "
          "| in 8 bits | in 4 bits |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for window in windows:
        rt, lm = results.get(("mlx-rt", window, "")), results.get(("mlx-lm", window, ""))
        if not (rt and lm):
            continue
        cells = [f"{rt['summary']['plain']['perplexity']:.6f}", f"{lm['summary']['plain']['perplexity']:.6f}"]
        cells.append(f"{lm['one_pass'][0]['perplexity']:.6f}" if lm["one_pass"] else "–")
        for setting in ("plain", "kv8-g64", "kv4-g64"):
            if setting in rt["loss"] and setting in lm["loss"]:
                apart = np.abs(rt["loss"][setting] - lm["loss"][setting])
                cells.append(f"{apart.max():.2g} (mean {apart.mean():.1g})")
                out[str(window)].setdefault("between_engines", {})[setting] = {
                    "max_abs": float(apart.max()),
                    "mean_abs": float(apart.mean()),
                }
            else:
                cells.append("–")
        print(f"| {window} | " + " | ".join(cells) + " |")

    one = results.get(("mlx-rt", 2048, "-piece1"))
    whole = results.get(("mlx-rt", 2048, ""))
    if one and whole:
        print("\nmlx-rt, one token per step (the paged decode kernel) against pieces of 512 (gathered blocks), the "
              "same tokens:\n")
        print("| Setting | Tokens | perplexity, one per step | in pieces of 512 | mean loss, one per step less pieces, "
              "nats | token losses apart: largest | mean |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for setting in one["summary"]:
            if setting not in one["loss"] or setting not in whole["loss"]:
                continue
            a = one["loss"][setting]
            b = whole["loss"][setting][: a.size]
            apart = np.abs(a - b)
            m, se = mean_se(a - b)
            print(f"| {setting} | {a.size} | {math.exp(a.mean()):.4f} | {math.exp(b.mean()):.4f} | "
                  f"{m:+.4f} ± {se:.4f} | {apart.max():.3f} | {apart.mean():.5f} |")
            out.setdefault("piece1", {})[setting] = {
                "tokens": int(a.size),
                "perplexity_one_per_step": math.exp(a.mean()),
                "perplexity_pieces": math.exp(b.mean()),
                "delta_mean_loss": m,
                "delta_mean_loss_se": se,
                "max_abs": float(apart.max()),
                "mean_abs": float(apart.mean()),
            }
    (directory / "summary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
