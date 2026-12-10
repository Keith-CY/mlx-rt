#!/usr/bin/env python3
"""The tables of docs/bench.md's "Keys and values in 4 and 8 bits: quality" from the raw results.

    python3 perplexity_report.py <directory>

The directory holds what `--bin perplexity` and tools/perplexity_mlx_lm.py wrote with
`--out <engine>-w<window>.jsonl --losses <engine>-w<window>`, the engines being `mlx-rt` and
`mlx-lm`: a line of JSON per window and setting, then one summary per setting, and every token's
loss per setting in `<engine>-w<window>-<setting>.f32`. Prints markdown, and writes the numbers
as `summary.json` in the directory.

The difference of a setting from the plain cache of the same engine, and the difference between
the two engines' differences, are means over the same tokens, token by token; their standard
errors are those of the token-by-token differences (neighbouring tokens are not independent, so
these understate the uncertainty somewhat).
"""
import json
import math
import pathlib
import re
import sys

import numpy as np

ENGINES = ("mlx-rt", "mlx-lm")


def read(directory):
    results = {}
    for path in sorted(directory.glob("*-w*.jsonl")):
        match = re.fullmatch(r"(mlx-rt|mlx-lm)-w(\d+)\.jsonl", path.name)
        if not match:
            continue
        engine, window = match.group(1), int(match.group(2))
        lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        header = lines[0]
        summaries = {line["setting"]: line for line in lines if line.get("summary")}
        one_pass = [line for line in lines if line.get("one_pass")]
        losses = {}
        for setting in summaries:
            file = directory / f"{engine}-w{window}-{setting}.f32"
            if file.exists():
                losses[setting] = np.fromfile(file, dtype="<f4").astype(np.float64)
        results[(engine, window)] = {"header": header, "summary": summaries, "losses": losses, "one_pass": one_pass}
    return results


def mean_se(values):
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size))


def main():
    directory = pathlib.Path(sys.argv[1])
    results = read(directory)
    windows = sorted({window for _, window in results})
    out = {"windows": {}}

    print("| Window | Setting | Tokens scored | mlx-rt perplexity | against plain | mean KL | same top token "
          "| mlx-lm perplexity | against plain | mean KL | same top token |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for window in windows:
        settings = []
        for engine in ENGINES:
            for setting in results.get((engine, window), {}).get("summary", {}):
                if setting not in settings:
                    settings.append(setting)
        for setting in settings:
            cells = []
            scored = None
            for engine in ENGINES:
                s = results.get((engine, window), {}).get("summary", {}).get(setting)
                if s is None:
                    cells += ["–"] * 4
                    continue
                scored = s["scored"]
                if setting == "plain":
                    cells += [f"{s['perplexity']:.4f}", "–", "–", "–"]
                else:
                    cells += [
                        f"{s['perplexity']:.4f}",
                        f"{s['delta_perplexity']:+.4f} ({s['delta_perplexity_percent']:+.2f} %)",
                        f"{s['mean_kl']:.5f}",
                        f"{100 * s['same_top']:.2f} %",
                    ]
            print(f"| {window} | {setting} | {scored} | " + " | ".join(cells) + " |")

    print()
    print("| Window | Setting | mlx-rt: mean loss against plain, nats | mlx-lm: the same | "
          "mlx-rt's difference less mlx-lm's |")
    print("|---:|---|---:|---:|---:|")
    for window in windows:
        rt, lm = results.get(("mlx-rt", window)), results.get(("mlx-lm", window))
        out["windows"][window] = {}
        for setting in (rt or {}).get("losses", {}):
            if setting == "plain":
                continue
            row = {}
            cells = []
            for name, r in (("mlx-rt", rt), ("mlx-lm", lm)):
                if r and setting in r["losses"] and "plain" in r["losses"]:
                    m, se = mean_se(r["losses"][setting] - r["losses"]["plain"])
                    row[name] = {"delta_mean_loss": m, "se": se}
                    cells.append(f"{m:+.5f} ± {se:.5f}")
                else:
                    cells.append("–")
            if "mlx-rt" in row and "mlx-lm" in row:
                d = (rt["losses"][setting] - rt["losses"]["plain"]) - (lm["losses"][setting] - lm["losses"]["plain"])
                m, se = mean_se(d)
                row["difference"] = {"delta_mean_loss": m, "se": se}
                cells.append(f"{m:+.5f} ± {se:.5f}")
            else:
                cells.append("–")
            out["windows"][window][setting] = row
            print(f"| {window} | {setting} | " + " | ".join(cells) + " |")

    print()
    print("| Window | Tokens | plain: mlx-rt perplexity | mlx-lm | mlx-lm in one pass (`eval_ppl`) "
          "| token losses apart: mean | largest | correlation |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for window in windows:
        rt, lm = results.get(("mlx-rt", window)), results.get(("mlx-lm", window))
        if not (rt and lm and "plain" in rt["losses"] and "plain" in lm["losses"]):
            continue
        a, b = rt["losses"]["plain"], lm["losses"]["plain"]
        apart = np.abs(a - b)
        one = lm["one_pass"][0]["perplexity"] if lm["one_pass"] else None
        out["windows"][window]["plain_between_engines"] = {
            "mean_abs": float(apart.mean()),
            "max_abs": float(apart.max()),
            "correlation": float(np.corrcoef(a, b)[0, 1]),
            "one_pass_perplexity": one,
        }
        print(
            f"| {window} | {a.size} | {math.exp(a.mean()):.4f} | {math.exp(b.mean()):.4f} | "
            + (f"{one:.4f}" if one else "–")
            + f" | {apart.mean():.5f} | {apart.max():.4f} | {np.corrcoef(a, b)[0, 1]:.6f} |"
        )
    (directory / "summary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
