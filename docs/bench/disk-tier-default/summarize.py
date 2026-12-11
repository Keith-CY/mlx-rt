"""The tables of docs/bench.md's section on the disk tier at its defaults, from the raw results in
this directory (run.sh's files): one row per run.

    python summarize.py [directory]

Only the standard library is used."""

import json
import pathlib
import re
import sys

GIB = float(1 << 30)
MIB = float(1 << 20)
HERE = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent


def holds():
    """For each run, the swap used, the memory pressure level and the pages swapped in and out at
    its start and end, from holds.txt."""
    out = {}
    pattern = re.compile(
        r"^\S+ (\S+) (\S+) (start|end): .*swap (\S+)M used, pressure level (\d+), Swapins: (\d+) Swapouts: (\d+)"
    )
    for line in (HERE / "holds.txt").read_text().splitlines():
        m = pattern.match(line)
        if m:
            _, name, when, swap, level, ins, outs = m.groups()
            out.setdefault(name, {})[when] = (float(swap), int(level), int(ins), int(outs))
    return out


HOLDS = holds() if (HERE / "holds.txt").exists() else {}


def memory(name):
    """Swap used at the start and end of a run, the highest pressure level seen at either, and the
    pages (16 KiB) swapped in and out during it."""
    h = HOLDS.get(name, {})
    if "start" not in h or "end" not in h:
        return "–", "–"
    (s0, l0, i0, o0), (s1, l1, i1, o1) = h["start"], h["end"]
    return f"{s0:.0f} → {s1:.0f}", f"{i1 - i0} / {o1 - o0}"


def io(before, after):
    if not before or not after:
        return None
    return {k: after[k] - before[k] for k in before}


def gib(value, digits=2):
    return "–" if value is None else f"{value / GIB:.{digits}f}"


def written(io_delta):
    """Bytes written to the disk (as the kernel counts the process's I/O), and to files."""
    if not io_delta:
        return "–", "–"
    return gib(io_delta["bytes_written"]), gib(io_delta["logical_writes"])


def tier_row(last, first=None):
    """The disk tier's counters over a run: blocks and snapshots sent to it, those dropped unwritten,
    blocks read back, bytes of its files read, its files at the end, the worker's time sending."""
    if not last or last.get("disk_bytes") is None:
        return ["–"] * 6
    first = first or {}
    d = lambda k: (last.get(k) or 0) - (first.get(k) or 0)
    return [
        f"{d('spilled_blocks')} / {d('spilled_snapshots')}",
        f"{d('unspilled')}",
        f"{d('restored_blocks')}",
        gib(d("disk_read_bytes")),
        gib(last.get("disk_bytes")),
        f"{d('spill_micros') / 1e6:.1f} / {(last.get('spill_micros_max') or 0) / 1e3:.0f}",
    ]


def prefix_share():
    print(
        "| Run | later: prompt tokens read from cache | resumed | TTFT median, s | TTFT p95, s | TPOT p95, ms "
        "| output, tok/s | wall, s | peak, GiB | snapshots at most, GiB | swap, MiB | swapped in / out, pages "
        "| written to disk, GiB | written to files, GiB | read from disk, GiB |"
    )
    print("|---|" + "---:|" * 14)
    for path in sorted(HERE.glob("r*-*-T*.json")):
        r = json.loads(path.read_text())
        if "later" not in r:
            continue
        later, top = r["later"], r["counters"]["max"]
        delta = io(r["disk_io"]["start"], r["disk_io"]["end"])
        swap, swapped = memory(path.stem)
        print("| " + " | ".join([
            path.stem,
            f"{later['reused']:.1%}",
            f"{later['resumed_requests']} of {later['requests']}",
            f"{later['ttft_s']['median']:.2f}",
            f"{later['ttft_s']['p95']:.2f}",
            f"{later['tpot_s']['p95'] * 1e3:.0f}",
            f"{r['all']['output_tok_s']:.1f}",
            f"{r['seconds']:.0f}",
            gib(r["footprint"]["kernel_peak_bytes"]),
            gib(top.get("snapshot_bytes")),
            swap,
            swapped,
            *written(delta),
            gib(delta["bytes_read"]) if delta else "–",
        ]) + " |")
    print()
    print(
        "| Run | sent: blocks / snapshots | dropped unwritten | blocks read back | bytes read back, GiB "
        "| files at the end, GiB | worker's time sending, s in all / ms at most | start, s | stop, s |"
    )
    print("|---|" + "---:|" * 8)
    for path in sorted(HERE.glob("r*-*-T*.json")):
        r = json.loads(path.read_text())
        if "later" not in r:
            continue
        print("| " + " | ".join([
            path.stem,
            *tier_row(r["counters"]["last"], r["counters"]["first"]),
            f"{r['startup']['first_token_s']:.2f}",
            f"{r.get('stopping_s', 0):.2f}",
        ]) + " |")


def siliconbench():
    print(
        "| Run | prompt tokens read from cache | failed | TTFT avg, s | TTFT p50, s | TTFT p99, s | decode, tok/s "
        "| output, tok/s | latency p50, s | wall, s | peak, GiB | swap, MiB | swapped in / out, pages "
        "| written to disk, GiB | written to files, GiB | read from disk, GiB |"
    )
    print("|---|" + "---:|" * 15)
    rows = []
    for path in sorted((HERE / "sb").glob("*_agent_c*.json")):
        if path.stem.endswith("_memory"):
            continue
        r = json.loads(path.read_text())["concurrency_results"][0]
        m = json.loads(path.with_name(path.stem + "_memory.json").read_text())
        stats = m.get("server_stats") or {}
        start, end = stats.get("at_start") or {}, stats.get("at_end") or {}
        cached = (end.get("cached_tokens") or 0) - (start.get("cached_tokens") or 0)
        delta = io(m["disk_io"]["at_start"], m["disk_io"]["at_end"])
        tag, setting = path.stem.split("_")[0].split("-")
        swap, swapped = memory(f"{tag}-sb-c{r['concurrency']}-{setting}")
        rows.append((path, r, m, start, end))
        print("| " + " | ".join([
            path.stem,
            f"{cached / r['total_input_tokens']:.1%}",
            f"{r.get('failed', 0)} of {r['num_requests']}",
            f"{r['ttft_avg_ms'] / 1e3:.1f}",
            f"{r['ttft_p50_ms'] / 1e3:.1f}",
            f"{r['ttft_p99_ms'] / 1e3:.1f}",
            f"{r['throughput_avg_tps']:.1f}",
            f"{r['output_throughput_tps']:.1f}",
            f"{r['latency_p50_s']:.1f}",
            f"{r['wall_time_s']:.0f}",
            gib(m.get("lifetime_peak_footprint_bytes")),
            swap,
            swapped,
            *written(delta),
            gib(delta["bytes_read"]) if delta else "–",
        ]) + " |")
    print()
    print(
        "| Run | sent: blocks / snapshots | dropped unwritten | blocks read back | bytes read back, GiB "
        "| files at the end, GiB | worker's time sending, s in all / ms at most | ready, s | stop, s |"
    )
    print("|---|" + "---:|" * 8)
    for path, r, m, start, end in rows:
        print("| " + " | ".join([path.stem, *tier_row(end, start), f"{m['ready_s']:.2f}", f"{m['stopping_s']:.2f}"]) + " |")


def common():
    print(
        "| Run | w1 decode, tok/s | w1 prefill, tok/s | w3 4 clients, tok/s | w3 8 clients, tok/s "
        "| w3 8 clients TPOT p95, ms | w3 peak, GiB | w6 copy, tok/s | w6 free, tok/s | w9 2: others, tok/s "
        "| w9 8: others, tok/s | w9 8: others' TPOT p95, ms | written to disk, GiB | written to files, GiB |"
    )
    print("|---|" + "---:|" * 13)
    for path in sorted(HERE.glob("r*-common-T*/serve.json")):
        r = json.loads(path.read_text())
        w = r["workloads"]
        med = lambda x: x["median"]
        total = {"bytes_written": 0, "logical_writes": 0}
        for value in w.values():
            delta = io(value["disk"]["io_before"], value["disk"]["io_after"])
            for k in total:
                total[k] += delta[k] if delta else 0
        print("| " + " | ".join([
            path.parent.name,
            f"{med(w['1']['decode_tok_s']):.2f}",
            f"{med(w['1']['prefill_tok_s']):.1f}",
            f"{med(w['3']['clients_4']['tok_s']):.2f}",
            f"{med(w['3']['clients_8']['tok_s']):.2f}",
            f"{w['3']['clients_8']['tpot_s']['p95'] * 1e3:.0f}",
            gib(w["3"].get("kernel_peak_footprint_bytes")),
            f"{med(w['6']['copy']['decode_tok_s']):.2f}",
            f"{med(w['6']['free']['decode_tok_s']):.2f}",
            f"{med(w['9']['clients_2']['others_tok_s']):.2f}",
            f"{med(w['9']['clients_8']['others_tok_s']):.2f}",
            f"{w['9']['clients_8']['others_tpot_s']['p95'] * 1e3:.0f}",
            gib(total["bytes_written"]),
            gib(total["logical_writes"]),
        ]) + " |")
    print()
    print("| Run | workload | sent: blocks / snapshots | dropped unwritten | blocks read back | bytes read back, GiB "
          "| files at the end, GiB | worker's time sending, s in all / ms at most |")
    print("|---|---|" + "---:|" * 6)
    for path in sorted(HERE.glob("r*-common-T*/serve.json")):
        r = json.loads(path.read_text())
        for name, value in r["workloads"].items():
            print("| " + " | ".join([path.parent.name, name, *tier_row(value["disk"]["tier_after"], value["disk"]["tier_before"])]) + " |")


def startup():
    print("| Run | /v1/models, s | first token, s | stop, s |")
    print("|---|---:|---:|---:|")
    for path in sorted(HERE.glob("r*-startup-T*.json")):
        r = json.loads(path.read_text())
        cells = lambda key: ", ".join(f"{run[key]:.2f}" for run in r["runs"])
        print(f"| {path.stem} | {cells('models_s')} | {cells('first_token_s')} | {cells('stopping_s')} |")


if __name__ == "__main__":
    for part in (prefix_share, siliconbench, common, startup):
        print(f"### {part.__name__}\n")
        try:
            part()
        except (KeyError, IndexError, TypeError, ValueError, FileNotFoundError) as error:
            print(f"(incomplete: {error!r})")
        print()
