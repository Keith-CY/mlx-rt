"""Turns the records of `sched_bench` into tables.

    python examples/qwen35/tools/sched_report.py results.jsonl > results.md

Reads the lines of JSON one or more runs appended to a file and prints Markdown: one table per
measurement, medians with the 95th percentile where a time was sampled. Nothing is computed that
is not in the records, except the ratios between two of their numbers.
"""

import json
import sys
import time


def spread(stats, digits=1):
    """Median and 95th percentile of a sampled time."""
    if not stats or not stats.get("n"):
        return "-"
    return f"{stats['median']:.{digits}f} ({stats['p95']:.{digits}f})"


def table(title, header, rows):
    if not rows:
        return
    print(f"\n### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")


def chunk_name(size):
    return "whole prompt" if size == 0 else str(size)


def threshold(value):
    return "default" if value is None else str(value)


def sched_name(label):
    """`t300` and `t300:256:1024` as targets, a number as a fixed size; see `--sched-sizes`."""
    if not label.startswith("t"):
        return f"chunks of {label}"
    parts = label[1:].split(":")
    tokens = f"{parts[1]}-{parts[2]}" if len(parts) == 3 else "128-2048"
    return f"target {parts[0]} ms ({tokens} tokens)"


def main(path):
    records = [json.loads(line) for line in open(path) if line.strip()]

    def of(m, what):
        return [r for r in records if r["m"] == m and r.get("what") == what]

    for r in records:
        if r["m"] == "conditions":
            when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(r["unix_seconds"]))
            print(f"Run `{r['command']}` at {when}, MLX {r['mlx']}, model {r['model']}.")
            print(f"Load averages at the start: {r['load_averages']}. {r['note']}")
            print(f"Options: `{json.dumps(r['options'])}`")
        if r["m"] == "model":
            print(
                f"{r['layers']} layers, long prompt {r['long_prompt_tokens']} tokens, "
                f"short prompt {r['short_prompt_tokens']} tokens."
            )
    done = [r for r in records if r["m"] == "done"]
    table(
        "Time taken",
        ["measurement", "seconds", "load averages at its end"],
        [[r["what"], f"{r['seconds']:.0f}", r["load_averages"]] for r in done],
    )

    table(
        "M1: decode step",
        ["decoding", "tokens in the cache", "ms per token, median (p95)", "slowest"],
        [[r["mode"], r["cache_tokens"], spread(r["step_ms"]), r["step_ms"]["max"]] for r in of("M1", "decode")],
    )
    prefills = of("M1", "prefill")
    best = max((r["tokens_per_s"] for r in prefills), default=1)
    table(
        "M1: prefill by chunk size",
        ["chunk", "tokens/s", "of the fastest", "ms per chunk, median (p95)", "first chunk", "last chunk"],
        [
            [
                chunk_name(r["chunk"]),
                f"{r['tokens_per_s']:.0f}",
                f"{100 * r['tokens_per_s'] / best:.0f}%",
                spread(r["chunk_ms"]),
                r["chunk_ms_all"][0],
                r["chunk_ms_all"][-1],
            ]
            for r in prefills
        ],
    )

    for what, unit in (("decode", "step"), ("prefill", "chunk")):
        rows = [
            [
                chunk_name(r["chunk"]) if what == "prefill" else "-",
                threshold(r["ops"]),
                threshold(r["mb"]),
                f"{r['buffers']['median']:.0f} ({r['buffers']['min']:.0f}-{r['buffers']['max']:.0f})",
                f"{r['buffers']['mean'] / r['layers']:.2f}",
                spread(r["eval_ms"]),
                r["ms_per_buffer"],
                f"{r['tokens_per_s']:.0f}",
            ]
            for r in of("M2", what)
        ]
        table(
            f"M2: command buffers per {unit}",
            [
                "chunk",
                "ops threshold",
                "MB threshold",
                f"buffers per {unit}, median (range)",
                "buffers per layer",
                f"ms per {unit}, median (p95)",
                "ms per buffer",
                "tokens/s",
            ],
            rows,
        )

    pairs = [r for r in records if r.get("what") == "two-queues"]
    table(
        "M3 and M4: two workers, no gate",
        [
            "",
            "class of the prefill thread",
            "class of the decode thread",
            "decode alone, ms (p95)",
            "decode during the prefill, ms (p95)",
            "slowest step during",
            "prefill alone, tokens/s",
            "prefill with the decode, tokens/s",
        ],
        [
            [
                r["m"],
                r["class_prefill"],
                r["class_decode"],
                spread(r["decode_alone_ms"]),
                spread(r["decode_during_prefill_ms"]),
                r["decode_during_prefill_ms"].get("max", "-"),
                f"{r['prefill_alone']['tokens_per_s']:.0f}",
                f"{r['prefill_with_decode']['tokens_per_s']:.0f}",
            ]
            for r in pairs
        ],
    )

    table(
        "M3: two workers behind one gate",
        [
            "prefill read",
            "decode alone: first, ms",
            "later steps, ms (p95)",
            "during the prefill: first, ms",
            "later steps, ms (p95)",
            "slowest step during",
            "prefill alone, s",
            "prefill with the decode loop, s",
            "prefill result as alone",
        ],
        [
            [
                "with yield points" if r["yields"] else f"in chunks of {r['chunk']}",
                r["decode_alone_first_ms"],
                spread(r["decode_alone_ms"]),
                r["decode_first_during_prefill_ms"],
                spread(r["decode_during_prefill_ms"]),
                r["decode_during_prefill_ms"].get("max", "-"),
                r["prefill_alone"]["seconds"],
                r["prefill_with_decode"]["seconds"],
                "yes" if r["prefill_identical"] else "NO",
            ]
            for r in of("M3", "gated")
        ],
    )

    table(
        "M5: an evaluation at every layer boundary, decode",
        ["evaluated", "ms per step, median (p95)", "ms per layer, median (p95)", "slowest layer of a step, median (p95)"],
        [
            [
                "every layer" if r["boundaries"] else "once",
                spread(r["step_ms"]),
                spread(r["layer_ms"], 2),
                spread(r["slowest_layer_ms"], 2),
            ]
            for r in of("M5", "decode")
        ],
    )
    table(
        "M5: an evaluation at every layer boundary, prefill",
        [
            "chunk",
            "evaluated",
            "tokens/s",
            "ms per chunk, median (p95)",
            "ms per layer, median (p95)",
            "slowest layer of a chunk, median (p95)",
            "slowest layer",
        ],
        [
            [
                chunk_name(r["chunk"]),
                "every layer" if r["boundaries"] else "once",
                f"{r['tokens_per_s']:.0f}",
                spread(r["chunk_ms"]),
                spread(r["layer_ms"]),
                spread(r["slowest_layer_ms"]),
                r["slowest_layer_ms"].get("max", "-"),
            ]
            for r in of("M5", "prefill")
        ],
    )

    for r in of("M6", "held"):
        print(f"\nM6: the model holds {r['model_mib']:.0f} MiB of buffers ({r['model_values_mib']:.0f} MiB of values).")
    table(
        "M6: memory by chunk size",
        [
            "chunk",
            "clear_cache after each chunk",
            "tokens/s",
            "peak of a chunk over the start, MiB, median (largest)",
            "allocator cache at most, MiB",
            "clear_cache, ms (p95)",
            "filled KV cache, MiB",
        ],
        [
            [
                chunk_name(r["chunk"]),
                "yes" if r["clear_cache"] else "no",
                f"{r['tokens_per_s']:.0f}",
                f"{r['peak_over_start_mib']['median']:.0f} ({r['peak_over_start_mib']['max']:.0f})",
                f"{r['largest_allocator_cache_mib']:.0f}",
                spread(r["clear_ms"], 2),
                f"{r['kv_cache_held_mib']:.0f}",
            ]
            for r in of("M6", "prefill")
        ],
    )
    table(
        "M6: active memory after an evaluation, without synchronize",
        ["chunk", "last change after, ms", "released meanwhile, MiB", "left for synchronize, MiB"],
        [
            [chunk_name(r["chunk"]), r["last_change_ms"], r["released_meanwhile_mib"], r["left_for_synchronize_mib"]]
            for r in of("M6", "settle")
        ],
    )

    for alone in of("M7", "alone"):
        rows = [
            [
                "each alone",
                f"{spread(alone['a_ahead_ms'])} ahead, {spread(alone['a_sync_ms'])} waited for",
                spread(alone["b_chunk_ms"]),
                f"{alone['b_tokens_per_s']:.0f}",
                f"{alone['a_ahead_total_ms'] + alone['b_total_ms']:.0f}",
                "-",
                "-",
            ]
        ]
        for r in of("M7", "alternating"):
            base = alone["b_total_ms"] + (alone["a_sync_total_ms"] if r["mode"] == "sync" else alone["a_ahead_total_ms"])
            rows.append(
                [
                    r["mode"],
                    spread(r["a_ms"]),
                    spread(r["b_chunk_ms"]),
                    f"{r['b_tokens_per_s']:.0f}",
                    f"{r['total_ms']:.0f}",
                    f"{100 * (r['total_ms'] / base - 1):+.1f}%",
                    "yes" if r["b_result_same_as_alone"] else "NO",
                ]
            )
        table(
            f"M7: a decode step of A, then a {alone['chunk']}-token chunk of B, {alone['switches']} times",
            [
                "A decodes",
                "A, ms per token (p95)",
                "B, ms per chunk (p95)",
                "B, tokens/s",
                "all, ms",
                "against the two alone",
                "B's result as alone",
            ],
            rows,
        )

    for r in of("TTFT", "probe-alone"):
        print(f"\nInteractive request alone: first token after {spread(r['ttft_ms'])} ms, median (p95).")
    alone = {r["chunk"]: r for r in of("TTFT", "background-alone")}
    table(
        "Time to first token of a short request arriving during a long prefill on the same worker",
        [
            "background prefill",
            "arrivals",
            "first token after, ms: median",
            "p95",
            "max",
            "background alone, s",
            "background with the request, s, median",
            "peak memory alone, MiB",
            "background result as alone",
            "arrived too late",
        ],
        [
            [
                "one job" if r["chunk"] == 0 else f"chunks of {r['chunk']}",
                r["ttft_ms"]["n"],
                r["ttft_ms"].get("median", "-"),
                r["ttft_ms"].get("p95", "-"),
                r["ttft_ms"].get("max", "-"),
                r["background_seconds_alone"],
                r["background_seconds"].get("median", "-"),
                f"{alone[r['chunk']]['peak_mib']:.0f}",
                "yes" if r["background_identical"] else "NO",
                r["arrived_after_background"],
            ]
            for r in of("TTFT", "summary")
        ],
    )

    through_scheduler(of, "SCHED", "")

    quiet = of("YIELD", "nobody-waiting")
    table(
        "Yield points between the layers, nobody waiting",
        [
            "chunking",
            "tokens/s without",
            "tokens/s with",
            "with, of without",
            "ms per yield point, median (p95)",
            "slowest yield point, ms",
            "peak memory without, with, MiB",
            "result the same bits",
        ],
        [
            [
                sched_name(r["size"]),
                f"{r['tokens_per_s_without']:.0f}",
                f"{r['tokens_per_s_with']:.0f}",
                f"{100 * r['tokens_per_s_with'] / r['tokens_per_s_without']:.0f}%",
                spread(r["yield_ms"]),
                r["yield_ms"].get("max", "-"),
                f"{r['peak_mib_without']:.0f}, {r['peak_mib_with']:.0f}",
                ("yes" if r["identical"] else "NO") if r["same_chunks"] else "other chunks",
            ]
            for r in quiet
        ],
    )
    table(
        "One yield point by itself: nothing to evaluate, nobody waiting",
        ["priority", "calls", "ns per call"],
        [[r["priority"], r["calls"], r["ns_per_call"]] for r in of("YIELD", "call")],
    )
    through_scheduler(of, "YIELD", ", with yield points between the layers")


def through_scheduler(of, m, how):
    """The background prefill task alone and the interactive task arriving during it, from the
    records marked `m` (`SCHED`, or `YIELD` for the prefill with yield points)."""
    for r in of(m, "probe-alone"):
        print(f"\nInteractive request alone, as a task: first token after {spread(r['ttft_ms'])} ms, median (p95).")
    alone = {r["size"]: r for r in of(m, "background-alone")}
    table(
        f"Background prefill through the scheduler{how}, alone",
        [
            "chunking",
            "tokens/s",
            "seconds",
            "tokens per chunk, median (range)",
            "ms per step, median (p95)",
            "slowest step, ms",
            "peak memory, MiB",
        ],
        [
            [
                sched_name(r["size"]),
                f"{r['tokens_per_s']:.0f}",
                r["seconds"],
                f"{r['chunk_tokens']['median']:.0f} ({r['chunk_tokens']['min']:.0f}-{r['chunk_tokens']['max']:.0f})",
                spread(r["step_ms"]),
                r["step_ms"]["max"],
                f"{r['peak_mib']:.0f}",
            ]
            for r in alone.values()
        ],
    )
    table(
        f"Time to first token of an interactive task arriving during a background prefill task{how}",
        [
            "background prefill",
            "arrivals",
            "first token after, ms: median",
            "p95",
            "max",
            "waited for its step, ms: median (p95)",
            "background alone, s",
            "background with the request, s, median",
            "result as alone, of those with its chunks",
            "arrived too late",
        ],
        [
            [
                sched_name(r["size"]),
                r["ttft_ms"]["n"],
                r["ttft_ms"].get("median", "-"),
                r["ttft_ms"].get("p95", "-"),
                r["ttft_ms"].get("max", "-"),
                spread(r["queued_ms"]),
                r["background_seconds_alone"],
                r["background_seconds"].get("median", "-"),
                f"{r['identical_with_same_chunks']} of {r['same_chunks']}",
                r["arrived_after_background"],
            ]
            for r in of(m, "summary")
        ],
    )


if __name__ == "__main__":
    main(sys.argv[1])
