"""The tables of docs/bench.md's section on the disk tier at its defaults, from the raw results in
this directory (run.sh's files): for each workload, one row per setting and round.

    python summarize.py [directory]

Only the standard library is used."""

import json
import pathlib
import re
import sys

GIB = float(1 << 30)
HERE = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent
SETTINGS = {
    "T0": "off (default)",
    "T16": "on, 16 GiB",
    "T16X": "on, 16 GiB, with the fix",
    "T16F": "on, 16 GiB, on the files of the run before",
}
WORKLOADS = {
    "conv8": "8 conversations",
    "conv8L": "8 long conversations",
    "conv16": "16 conversations at 8 clients",
    "agent": "Agent-like sessions",
}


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
    """Swap used at the start and end of a run, and the pages (16 KiB) swapped in and out during it."""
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


def order(key):
    """Runs in order of workload as given, setting as in SETTINGS, then round."""
    rnd, setting = key
    return list(SETTINGS).index(setting), rnd


def name_of(stem):
    """("r1", "conv8", "T16") from "r1-conv8-T16"."""
    rnd, rest = stem.split("-", 1)
    workload, setting = rest.rsplit("-", 1)
    return rnd, workload, setting


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|---|---|" + "---:|" * (len(header) - 2))
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def tier_cells(last, first, delta, name, start_s, stop_s):
    """The disk tier's costs over a run: bytes written to and read from the disk (as the kernel
    counts the server's I/O), blocks and snapshots sent to the tier, those dropped unwritten,
    blocks read back, bytes of its files read, its files at the end, the worker's time sending
    (in all, and the longest step), swap and pages swapped, start and stop."""
    swap, swapped = memory(name)
    disk = [gib(delta["bytes_written"]), gib(delta["bytes_read"])] if delta else ["–", "–"]
    if not last or last.get("disk_bytes") is None:
        tier = ["–"] * 6
    else:
        first = first or {}
        d = lambda k: (last.get(k) or 0) - (first.get(k) or 0)
        tier = [
            f"{d('spilled_blocks')} / {d('spilled_snapshots')}",
            f"{d('unspilled')}",
            f"{d('restored_blocks')}",
            gib(d("disk_read_bytes")),
            gib(last.get("disk_bytes")),
            f"{d('spill_micros') / 1e6:.1f} / {(last.get('spill_micros_max') or 0) / 1e3:.0f}",
        ]
    return [*disk, *tier, swap, swapped, f"{start_s:.2f}", f"{stop_s:.2f}"]


TIER_HEADER = [
    "written to disk, GiB", "read from disk, GiB", "sent: blocks / snapshots", "dropped unwritten",
    "blocks read back", "read back, GiB", "files at the end, GiB", "worker's time sending, s / ms at most",
    "swap, MiB", "swapped in / out, pages",
]


def prefix_share():
    runs = {}
    for path in HERE.glob("r*-*-T*.json"):
        r = json.loads(path.read_text())
        if "later" in r:
            rnd, workload, setting = name_of(path.stem)
            runs.setdefault(workload, {})[rnd, setting] = (path.stem, r)
    for workload in [w for w in WORKLOADS if w in runs] + [w for w in runs if w not in WORKLOADS]:
        print(f"{WORKLOADS.get(workload, workload)} (`{workload}`):\n")
        keys = sorted(runs[workload], key=order)
        rows = []
        for key in keys:
            stem, r = runs[workload][key]
            later = r["later"]
            rows.append([
                SETTINGS[key[1]], key[0][1:],
                f"{later['reused']:.1%}",
                f"{later['resumed_requests']} of {later['requests']}",
                f"{later['ttft_s']['median']:.2f}",
                f"{later['ttft_s']['p95']:.2f}",
                f"{later['tpot_s']['p95'] * 1e3:.0f}",
                f"{r['all']['output_tok_s']:.1f}",
                f"{r['seconds']:.0f}",
                gib(r["footprint"]["kernel_peak_bytes"]),
            ])
        table(["Disk tier", "round", "later requests: prompt tokens read from cache", "resumed", "TTFT median, s",
               "TTFT p95, s", "TPOT p95, ms", "output, tok/s", "wall, s", "peak, GiB"], rows)
        rows = []
        for key in keys:
            stem, r = runs[workload][key]
            delta = io(r["disk_io"]["start"], r["disk_io"]["end"])
            rows.append([SETTINGS[key[1]], key[0][1:], *tier_cells(
                r["counters"]["last"], r["counters"]["first"], delta, stem,
                r["startup"]["first_token_s"], r.get("stopping_s", 0))])
        table(["Disk tier", "round", *TIER_HEADER, "first token after start, s", "stop, s"], rows)


def siliconbench():
    runs = {}
    for path in (HERE / "sb").glob("*_agent_c*.json"):
        if path.stem.endswith("_memory"):
            continue
        r = json.loads(path.read_text())["concurrency_results"][0]
        m = json.loads(path.with_name(path.stem + "_memory.json").read_text())
        rnd, setting = path.stem.split("_")[0].split("-")
        runs[rnd, setting] = (f"{rnd}-sb-c{r['concurrency']}-{setting}", r, m)
    keys = sorted(runs, key=order)
    rows = []
    for key in keys:
        name, r, m = runs[key]
        stats = m.get("server_stats") or {}
        start, end = stats.get("at_start") or {}, stats.get("at_end") or {}
        cached = (end.get("cached_tokens") or 0) - (start.get("cached_tokens") or 0)
        rows.append([
            SETTINGS[key[1]], key[0][1:],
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
        ])
    table(["Disk tier", "round", "prompt tokens read from cache", "failed", "TTFT avg, s", "TTFT p50, s",
           "TTFT p99, s", "decode, tok/s", "output, tok/s", "latency p50, s", "wall, s", "peak, GiB"], rows)
    rows = []
    for key in keys:
        name, r, m = runs[key]
        stats = m.get("server_stats") or {}
        delta = io(m["disk_io"]["at_start"], m["disk_io"]["at_end"])
        rows.append([SETTINGS[key[1]], key[0][1:], *tier_cells(
            stats.get("at_end"), stats.get("at_start"), delta, name, m["ready_s"], m["stopping_s"])])
    table(["Disk tier", "round", *TIER_HEADER, "ready after start, s", "stop, s"], rows)


def common():
    runs = {}
    for path in HERE.glob("r*-common-T*/serve.json"):
        rnd, _, setting = name_of(path.parent.name)
        runs[rnd, setting] = (path.parent.name, json.loads(path.read_text()))
    keys = sorted(runs, key=order)
    med = lambda x: x["median"]
    rows = []
    for key in keys:
        name, r = runs[key]
        w = r["workloads"]
        rows.append([
            SETTINGS[key[1]], key[0][1:],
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
        ])
    table(["Disk tier", "round", "1: decode, tok/s", "1: prefill, tok/s", "3: 4 clients, tok/s",
           "3: 8 clients, tok/s", "3: 8 clients TPOT p95, ms", "3: peak, GiB", "6: copy, tok/s", "6: free, tok/s",
           "9: 2 clients, others, tok/s", "9: 8 clients, others, tok/s", "9: 8 clients, others' TPOT p95, ms"], rows)
    rows = []
    for key in [k for k in keys if k[1] != "T0"]:
        name, r = runs[key]
        for workload, value in r["workloads"].items():
            disk = value["disk"]
            rows.append([f"{SETTINGS[key[1]]}, workload {workload}", key[0][1:], *tier_cells(
                disk["tier_after"], disk["tier_before"], io(disk["io_before"], disk["io_after"]), None, 0, 0)[:8]])
    table(["Disk tier", "round", *TIER_HEADER[:8]], rows)
    rows = []
    for key in keys:
        name, r = runs[key]
        swap, swapped = memory(name)
        rows.append([SETTINGS[key[1]], key[0][1:], swap, swapped, f"{r.get('stopping_s', 0):.2f}"])
    table(["Disk tier", "round", "swap, MiB", "swapped in / out, pages", "stop, s"], rows)


def startup():
    rows = []
    for path in sorted(HERE.glob("r*-startup-T*.json"), key=lambda p: order(name_of(p.stem)[::2])):
        rnd, _, setting = name_of(path.stem)
        r = json.loads(path.read_text())
        cells = lambda key: ", ".join(f"{run[key]:.2f}" for run in r["runs"])
        rows.append([SETTINGS[setting], rnd[1:], cells("models_s"), cells("first_token_s"), cells("stopping_s")])
    table(["Disk tier", "round", "/v1/models answered, s", "first token, s", "stop, s"], rows)


OURS = {"mlx-rt-serve", "python", "python3", "Python"}


def others():
    """For each run, from load-r<round>.txt: the 5 s samples, those in which another program than the
    server and the scripts' Python took more than half a core, the most such a program took, and
    the highest one-minute load average; and the seconds holds.txt says the run waited to start."""
    spans, waited, pending = [], {}, None
    for line in (HERE / "holds.txt").read_text().splitlines():
        m = re.match(r"^\S+ (\S+) (\S+) (start|end):", line)
        if m:
            when, name, edge = m.groups()
            if edge == "start":
                spans.append([name, when, None])
                if pending is not None:
                    waited[name], pending = pending, None
            elif spans and spans[-1][0] == name:
                spans[-1][2] = when
        m = re.match(r"^\S+ \S+ waited (\d+) s", line)
        if m:
            pending = int(m.group(1))
    samples = []
    for path in HERE.glob("load-r*.txt"):
        for line in path.read_text().splitlines():
            m = re.match(r"^(\d\d:\d\d:\d\d) (\S+) \S+ \S+ .*\| (.*)$", line)
            if m:
                busy = [float(p.split(" ", 1)[0]) for p in m.group(3).split("; ") if p.strip()
                        and p.split(" ", 1)[1].strip() not in OURS]
                samples.append((m.group(1), float(m.group(2)), max(busy, default=0.0)))
    rows = []
    for name, start, end in spans:
        inside = [s for s in samples if end and start <= s[0] <= end]
        if not inside:
            continue
        rnd, workload, setting = name_of(name)
        rows.append([f"{workload}, {SETTINGS[setting]}", rnd[1:], str(len(inside)),
                     str(sum(1 for s in inside if s[2] > 50)), f"{max(s[2] for s in inside):.0f}",
                     f"{max(s[1] for s in inside):.2f}", str(waited.get(name, 0))])
    table(["Run", "round", "samples", "another program over half a core", "its most, %CPU",
           "load average (1 min) at most", "waited to start, s"], rows)


if __name__ == "__main__":
    for part in (prefix_share, siliconbench, common, startup, others):
        print(f"### {part.__name__}\n")
        try:
            part()
        except (KeyError, IndexError, TypeError, ValueError, FileNotFoundError) as error:
            print(f"(incomplete: {error!r})\n")
