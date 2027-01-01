#!/usr/bin/env python3
"""MLX RT's numbers, version by version: one command measures a build of examples/serve, at its
defaults and with the settings a user is most likely to change, beside mlx-lm's server and the
server over mlx-swift-lm, on one machine; another writes docs/numbers.md and the README's table
from every machine's latest results.

    release_numbers.py run --model <dir> [--serve target/size/mlx-rt-serve] [--swift <swift-server>]
                           [--label <name>] [--commit <sha>] [--rounds 2] [--runs 5] [--gap 90]
                           [--hold '<a command prefix each server's run is run under>']
                           [--settings default,prefix-cache-0,kv-bits-8,mlx-cache-off,
                                       decode-buffer-mb-4096]
                           [--others mlx-lm,swift] [--model-name mlx-community/Qwen3.5-9B-4bit]
                           [--out <work directory>] [--note <text>]
    release_numbers.py render             # docs/numbers.md and the README's table
    release_numbers.py compare <label> <label> [--machine <slug>] [--server serve]
    release_numbers.py import <round dir> [<round dir> ...] --label 0.3.3 --commit 7057619
                              --date 2026-12-26 --raw <the rounds' directory> [--size serve=<bytes>]

`run` is what was done by hand for each release before it ([docs/bench.md](../../docs/bench.md),
"How 0.3.3 was measured"): workloads 1 to 4 of bench.py, five runs each, every server started once
a round and running the four workloads, in the order of SETTINGS then OTHERS and the reverse in
the next round, `--gap` seconds between two servers' runs. Before the first, the model's files are
read once and each executable is launched once for one stream, so that every measured launch is
a warm one. A round slower than the other by more than AGREE in one of the CHECKED rates was
slowed by something else on the machine: it is set aside (round-N/disturbed-K/, published with
the rest, and a line in holds.txt) and run again. `--hold` puts each server's run under a command of one's own, a lock of the machine
for instance: the run is appended to its arguments. The results go to
docs/numbers/<label>/<machine>.json (each round's median of every measure, the versions, the
sizes of what is shipped) and every run's values to docs/numbers/<label>/<machine>/, then
docs/numbers.md and the README are written again (the README's table from releases only). A run
that is complete in the work directory (`--out`) is not run again, so an interrupted session goes
on where it stopped.

The label is the version in Cargo.toml where HEAD is its tag (`v<version>`), and the commit's short
name otherwise, written "<commit> (after <version>)". Run it from mlx-lm's environment (the server
is started with that Python, and the environment's size is what mlx-lm ships); `--swift` is the
executable of tools/bench/swift-server built with xcodebuild (docs/bench.md, Setup).

`compare` lists every measure of one server at two labels on one machine: the change, and whether
it is beyond the spread of the rounds (the two labels' ranges of round medians do not overlap).
It ends with status 1 when a measure is worse beyond that spread: an optimization's gate.
"""

import argparse
import datetime
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import textwrap
import time
from decimal import ROUND_HALF_UP, Decimal

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "docs" / "numbers"
PAGE = ROOT / "docs" / "numbers.md"
README = ROOT / "README.md"
BENCH = HERE / "bench.py"
WORKLOADS = "1,2,3,4"

# examples/serve's settings measured beside its defaults: the options a user is most likely to
# change, each with what it is for. The id names the result; the options are appended to the
# server's command.
SETTINGS = {
    "default": ("", "the defaults: what a server started with only `--model` does"),
    "prefix-cache-0": (
        "--prefix-cache 0",
        "keeps nothing for later requests: less memory, and every prompt is read from its start "
        "(a conversation's next turn too)",
    ),
    "kv-bits-8": (
        "--kv-bits 8",
        "keys and values packed in 8 bits: about half the KV cache's bytes, for answers that are "
        "no longer those of the model's own element type (their quality: docs/bench.md)",
    ),
    "mlx-cache-off": (
        "--mlx-cache off",
        "MLX keeps the buffers of finished computations up to its own limit, not to what a step "
        "needs: more memory held between steps",
    ),
    "decode-buffer-mb-4096": (
        "--decode-buffer-mb 4096",
        "a decoding step's command buffers filled to 4096 MiB of inputs, past MLX's limit on their "
        "bytes: fewer buffers a step, which is shorter at 8 clients on a Max or an Ultra, a little "
        "more memory held within it, and a step that reads a prompt right after decoding, a "
        "conversation's next turn, slower",
    ),
}

# the other servers, as bench.py starts them ({swift} is --swift)
OTHERS = {
    "mlx-lm": "{python} -m mlx_lm server --model {model} --port {port} --decode-concurrency 32 --prompt-concurrency 8",
    "swift": "{swift} --model {model} --port {port}",
}

NAMES = {"serve": "MLX RT", "mlx-lm": "mlx-lm", "swift": "mlx-swift-lm"}


def w(r, n):
    return r["workloads"][n]


def kv(r):
    return w(r, "3")["kv"]


# (id, words, unit, 1 where more is better and -1 where less is, 0 for neither, digits, value of a
# bench.py result, servers it is measured for: None for all)
MEASURES = [
    ("decode", "One stream: decode", "tok/s", 1, 1, lambda r: w(r, "1")["decode_tok_s"]["median"], None),
    ("prefill", "One stream: a 4096-token prompt read", "tok/s", 1, 0, lambda r: w(r, "1")["prefill_tok_s"]["median"], None),
    (
        "short",
        "First token of a short request while three clients send 8192-token prompts (median)",
        "ms",
        -1,
        0,
        lambda r: w(r, "2")["ttft_s"]["median"] * 1e3,
        None,
    ),
    (
        "short-p95",
        "First token of a short request while three clients send 8192-token prompts (p95)",
        "ms",
        -1,
        0,
        lambda r: w(r, "2")["ttft_s"]["p95"] * 1e3,
        None,
    ),
    ("c4", "4 clients: output", "tok/s", 1, 1, lambda r: w(r, "3")["clients_4"]["tok_s"]["median"], None),
    ("c4-tpot", "4 clients: time per output token (p95)", "ms", -1, 1, lambda r: w(r, "3")["clients_4"]["tpot_s"]["p95"] * 1e3, None),
    ("c8", "8 clients: output", "tok/s", 1, 1, lambda r: w(r, "3")["clients_8"]["tok_s"]["median"], None),
    ("c8-tpot", "8 clients: time per output token (p95)", "ms", -1, 1, lambda r: w(r, "3")["clients_8"]["tpot_s"]["p95"] * 1e3, None),
    ("peak", "8 clients: peak memory", "GiB", -1, 2, lambda r: w(r, "3")["peak_footprint_bytes"] / (1 << 30), None),
    (
        "peak-less-kept",
        "8 clients: peak memory less what is kept for later requests",
        "GiB",
        -1,
        2,
        lambda r: kv(r)["peak_without_kept_bytes"] / (1 << 30),
        ("serve",),
    ),
    ("kept", "8 clients: kept for later requests, at most", "GiB", 0, 2, lambda r: kv(r)["max_kept_bytes"] / (1 << 30), ("serve",)),
    ("kv-pool", "8 clients: KV pool over the blocks holding tokens", "", -1, 2, lambda r: kv(r)["pool_over_blocks_in_use"], ("serve",)),
    ("turn4", "A conversation's fourth turn: first token (median)", "ms", -1, 0, lambda r: w(r, "4")["turn4_ttft_s"]["median"] * 1e3, None),
    ("cold", "The same prompt sent cold: first token (median)", "ms", -1, 0, lambda r: w(r, "4")["cold_ttft_s"]["median"] * 1e3, None),
    ("start", "From launch to the first token", "s", -1, 2, lambda r: r["startup"]["first_token_s"], None),
]
SIZE = ("size", "What is shipped", "MB", -1, 1)

# Rates a round of a server is checked by: something else on the machine only slows a run down, so
# where one round's median of one of them is below the other round's by more than AGREE, that
# round is taken as disturbed, set aside and run again, RETRY_WAIT seconds later (what slowed it
# may be over by then), RETRIES times at most.
CHECKED = ("decode", "c4", "c8")
AGREE = 0.03
RETRIES = 3
RETRY_WAIT = 300

# The README's table: (measure, machine, the row's words), for MLX RT, mlx-lm and the Swift server
# at the machine's latest release (its latest label where it has none). How a cell is written is
# in readme_cell.
README_ROWS = [
    ("short-p95", "m6-32-gb", "First token of a short request while three clients send 8192-token prompts (p95, {machine})"),
    ("c8", "m6-32-gb", "Output with 8 clients ({machine})"),
    ("peak", "m6-32-gb", "Peak memory with 8 clients ({machine})"),
    ("decode", "m3-ultra-256-gb", "One stream ({machine})"),
    ("size", "m6-32-gb", "What is shipped"),
]
# A measure's words in the README's sentence of what MLX RT does not lead in
README_WORDS = {
    "decode": "decoding in one stream",
    "prefill": "a 4096-token prompt read in one stream",
    "short": "first token of a short request beside three long prompts (median)",
    "short-p95": "first token of a short request beside three long prompts (p95)",
    "c4": "output with 4 clients",
    "c4-tpot": "time per output token with 4 clients (p95)",
    "c8": "output with 8 clients",
    "c8-tpot": "time per output token with 8 clients (p95)",
    "peak": "peak memory with 8 clients",
    "turn4": "first token of a conversation's fourth turn (median)",
    "cold": "first token of a prompt sent cold (median)",
    "start": "time from launch to the first token",
    "size": "size of what is shipped",
}
README_BEGIN = "<!-- numbers: written by tools/bench/release_numbers.py render; edit the script, not the table -->"
README_END = "<!-- /numbers -->"


# ---------------------------------------------------------------------------------------------
# helpers


def rounded(value, digits):
    """`value` to `digits` places, halves up (90.5 is 91), as a reader rounds."""
    q = Decimal(1).scaleb(-digits)
    return str(Decimal(repr(value)).quantize(q, rounding=ROUND_HALF_UP))


def spread(values, digits, sep="–"):
    """The round medians as a cell: one figure where they agree to the digits shown, else the range."""
    values = [v for v in values if v is not None]
    if not values:
        return "–"
    lo, hi = rounded(min(values), digits), rounded(max(values), digits)
    return lo if lo == hi else f"{lo}{sep}{hi}"


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def apart(a, b, better):
    """1 where every value of a is better than every value of b, -1 where every one is worse, 0
    where the two ranges overlap (or either is empty)."""
    a, b = [v for v in a if v is not None], [v for v in b if v is not None]
    if not a or not b or not better:
        return 0
    if better > 0:
        return 1 if min(a) > max(b) else -1 if max(a) < min(b) else 0
    return 1 if max(a) < min(b) else -1 if min(a) > max(b) else 0


def slug(machine):
    return re.sub(r"[^a-z0-9]+", "-", machine.lower().removeprefix("apple ")).strip("-")


def memory_of(machine):
    found = re.search(r"(\d+) GB", machine)
    return int(found.group(1)) if found else 0


def short_machine(machine):
    return machine.removeprefix("Apple ")


def sh(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def machine():
    memory = int(sh("sysctl", "-n", "hw.memsize") or 0) // (1 << 30)
    return f"{sh('sysctl', '-n', 'machdep.cpu.brand_string')} {memory} GB", f"macOS {sh('sw_vers', '-productVersion')}"


def tree_bytes(path):
    total = 0
    for dirpath, _, files in os.walk(path):
        for f in files:
            p = os.path.join(dirpath, f)
            if not os.path.islink(p):
                total += os.path.getsize(p)
    return total


def swift_versions():
    text = (HERE / "swift-server" / "Package.swift").read_text()
    pins = dict(re.findall(r'github\.com/[^/]+/([^"]+)", exact: "([^"]+)"', text))
    return ", ".join(f"{k} {pins[k]}" for k in ("mlx-swift-lm", "mlx-swift") if k in pins)


def version_and_label(args):
    cargo = (ROOT / "Cargo.toml").read_text()
    version = re.search(r'\[workspace\.package\][^\[]*?version\s*=\s*"([^"]+)"', cargo, re.S).group(1)
    commit = args.commit or sh("git", "-C", str(ROOT), "rev-parse", "--short", "HEAD")
    if not commit:
        raise SystemExit("no git history here: give --commit (and --label for a release)")
    tagged = sh("git", "-C", str(ROOT), "tag", "--points-at", "HEAD").split()
    label = args.label or (version if f"v{version}" in tagged else commit)
    return version, commit, label


# ---------------------------------------------------------------------------------------------
# results


def load_all():
    """Every label's results, by machine, oldest first."""
    found = {}
    for p in sorted(DATA.glob("*/*.json")):
        r = json.loads(p.read_text())
        found.setdefault(r["machine_slug"], []).append(r)
    for runs in found.values():
        runs.sort(key=lambda r: (r["date"], r.get("finished", "")))
    return found


def values(result, key, measure):
    server = result["servers"].get(key)
    if not server:
        return []
    if measure == "size":
        return [server["size_bytes"] / 1e6] if server.get("size_bytes") else []
    return [rnd.get(measure) for rnd in server["rounds"] if rnd.get(measure) is not None]


def measured(result_of_run, measure):
    """A measure of one bench.py result, None where it lacks it."""
    try:
        v = measure[5](result_of_run)
        return None if v is None else float(v)
    except (KeyError, TypeError, ZeroDivisionError):
        return None


def summarize(rounds_of, label, commit, version, machine_name, os_version, model, date, raw, notes, sizes, environment):
    """rounds_of: key -> (bench.py server name, [bench.py result of each round])."""
    servers = {}
    for key, (name, results) in rounds_of.items():
        if not results:
            continue
        servers[key] = {
            "name": name,
            "version": results[0].get("version", ""),
            "command": results[0].get("command", ""),
            "size_bytes": sizes.get(key),
            "rounds": [
                {m[0]: measured(r, m) for m in MEASURES if m[6] is None or key.split(":")[0] in m[6]}
                | {"workloads": sorted(r.get("workloads", {}))}
                for r in results
            ],
            "notes": sorted({n for r in results for n in r.get("notes", [])}),
            "short_random_wait_s": results[0].get("workloads", {}).get("2", {}).get("random_wait_s"),
        }
    return {
        "label": label,
        "commit": commit,
        "after": version if label != version else None,
        "version": version,
        "date": date,
        "finished": datetime.datetime.now().isoformat(timespec="seconds"),
        "machine": machine_name,
        "machine_slug": slug(machine_name),
        "os": os_version,
        "model": model,
        "workloads": WORKLOADS,
        "rounds": max((len(s["rounds"]) for s in servers.values()), default=0),
        "raw": raw,
        "environment": environment,
        "notes": notes,
        "servers": servers,
    }


def label_words(result):
    if result.get("after"):
        return f"{result['commit']} (after {result['after']})"
    return result["label"]


# ---------------------------------------------------------------------------------------------
# run


def plan_of(args):
    plan = []
    for s in [s for s in args.settings.split(",") if s]:
        if s not in SETTINGS:
            raise SystemExit(f"no setting {s}: {', '.join(SETTINGS)}")
        key = "serve" if s == "default" else f"serve:{s}"
        name = "serve" if s == "default" else f"serve-{s}"
        command = f"{args.serve} --model {{model}} --port {{port}} {SETTINGS[s][0]}".strip()
        plan.append((key, name, command))
    for o in [o for o in args.others.split(",") if o]:
        if o not in OTHERS:
            raise SystemExit(f"no server {o}: {', '.join(OTHERS)}")
        if o == "swift" and not args.swift:
            raise SystemExit("--swift <the swift-server executable>, or --others mlx-lm")
        plan.append((o, o, OTHERS[o].replace("{swift}", str(args.swift or ""))))
    return plan


def complete(path):
    try:
        r = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return sorted(r.get("workloads", {})) == sorted(WORKLOADS.split(",")) and "stopping_s" in r


def holds_line(work, text):
    load = sh("sysctl", "-n", "vm.loadavg")
    power = " ".join(sh("pmset", "-g").split("lowpowermode")[1:2]).split("\n")[0].strip()
    with open(work / "holds.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text} load {load} lowpowermode {power or '?'}\n")


def one(args):
    """One server's run, inside --hold: its start and end in holds.txt, bench.py between them."""
    work = pathlib.Path(args.work)
    holds_line(work, f"start {args.name}")
    rc = subprocess.run([sys.executable, str(BENCH), "run", *args.bench]).returncode
    holds_line(work, f"end {args.name} exit {rc}")
    sys.exit(rc)


def read_through(directory):
    """Reads every file under `directory` once, so that no server's launch is the one that brings
    the model into memory."""
    for path in sorted(pathlib.Path(directory).rglob("*")):
        if path.is_file():
            with open(path, "rb") as f:
                while f.read(1 << 24):
                    pass


def disturbed_round(work, name, rounds):
    """The round of `name` slower than another by more than AGREE in a CHECKED rate, and why;
    None where they agree."""
    results = {}
    for n in range(1, rounds + 1):
        p = work / f"round-{n}" / f"{name}.json"
        if complete(p):
            results[n] = json.loads(p.read_text())
    if len(results) < 2:
        return None
    worst = None
    for m in MEASURES:
        if m[0] not in CHECKED:
            continue
        got = {n: m[5](r) for n, r in results.items()}
        low, high = min(got, key=got.get), max(got, key=got.get)
        ratio = got[low] / got[high]
        if ratio < 1 - AGREE and (worst is None or ratio < worst[0]):
            worst = (ratio, low, f"{m[1].lower()} {got[low]:.1f} against {got[high]:.1f} {m[2]} in round {high}")
    return (worst[1], worst[2]) if worst else None


def executable_of(key):
    """Runs of one executable share its first launch: the settings of serve share serve's."""
    return key.split(":")[0]


def sanitized(command, args):
    """A command as published: executables by their names, no directories of this machine."""
    for path, name in ((args.serve, "mlx-rt-serve"), (args.swift, "swift-server")):
        if path:
            command = command.replace(str(path), name)
    return command


def run(args):
    version, commit, label = version_and_label(args)
    machine_name, os_version = machine()
    ms = slug(machine_name)
    work = pathlib.Path(args.out or f"numbers-{label}-{ms}").resolve()
    work.mkdir(parents=True, exist_ok=True)
    args.serve = str(pathlib.Path(args.serve).resolve())
    if args.swift:
        args.swift = str(pathlib.Path(args.swift).resolve())
    plan = plan_of(args)
    hold = shlex.split(args.hold) if args.hold else []
    print(f"{label} on {machine_name}: {len(plan)} servers, {args.rounds} rounds, into {work}", file=sys.stderr)
    first = True

    def bench_run(what, name, out, workloads, runs, command, wait=None):
        nonlocal first
        if not first:
            time.sleep(max(args.gap, wait or 0))
        first = False
        bench = ["--server", name, "--model", args.model, "--out", str(out), "--workloads", workloads]
        bench += ["--runs", str(runs), "--command", command]
        if args.tokenizer:
            bench += ["--tokenizer", args.tokenizer]
        inner = [sys.executable, str(pathlib.Path(__file__).resolve()), "one", "--work", str(work)]
        inner += ["--name", f"{label} {what} {name}", "--", *bench]
        print(f"{what}, {name}", file=sys.stderr)
        rc = subprocess.run(hold + inner).returncode
        if rc:
            print(f"{what}, {name}: exit {rc} (see {out / (name + '.log')})", file=sys.stderr)

    # Every measured launch is a warm one: the model's files read once, and each executable
    # launched once beforehand (one stream, one run), for the caches of its first launch (Metal's
    # shaders, Python's bytecode).
    pending = [
        (n, key, name, command)
        for n in range(1, args.rounds + 1)
        for key, name, command in (plan if n % 2 else list(reversed(plan)))
        if not complete(work / f"round-{n}" / f"{name}.json")
    ]
    if pending:
        read_through(args.model)
    warmed = set()
    for _, key, name, command in pending:
        if executable_of(key) not in warmed:
            warmed.add(executable_of(key))
            bench_run("warm-up", name, work / "warm-up", "1", 1, command)
    for n in range(1, args.rounds + 1):
        for key, name, command in plan if n % 2 else list(reversed(plan)):
            if complete(work / f"round-{n}" / f"{name}.json"):
                print(f"round {n}, {name}: complete, kept", file=sys.stderr)
                continue
            bench_run(f"round {n}", name, work / f"round-{n}", WORKLOADS, args.runs, command)
    for key, name, command in plan:
        for attempt in range(1, RETRIES + 1):
            slow = disturbed_round(work, name, args.rounds)
            if not slow:
                break
            n, why = slow
            taken = len(list((work / f"round-{n}").glob(f"disturbed-*/{name}.json")))
            aside = work / f"round-{n}" / f"disturbed-{taken + 1}"
            aside.mkdir(exist_ok=True)
            for suffix in (".json", ".log"):
                if (work / f"round-{n}" / f"{name}{suffix}").exists():
                    (work / f"round-{n}" / f"{name}{suffix}").rename(aside / f"{name}{suffix}")
            holds_line(work, f"set aside {label} round {n} {name} as disturbed: {why}")
            if executable_of(key) not in warmed:
                warmed.add(executable_of(key))
                bench_run("warm-up", name, work / "warm-up", "1", 1, command, RETRY_WAIT)
                bench_run(f"round {n}", name, work / f"round-{n}", WORKLOADS, args.runs, command)
            else:
                bench_run(f"round {n}", name, work / f"round-{n}", WORKLOADS, args.runs, command, RETRY_WAIT)
        else:
            slow = disturbed_round(work, name, args.rounds)
            if slow:
                print(f"{name}: the rounds still disagree ({slow[1]})", file=sys.stderr)
                args.note.append(f"The rounds of {name} disagree by more than {AGREE:.0%}: {slow[1]}.")
    rounds_of = {}
    for key, name, _ in plan:
        results = []
        for n in range(1, args.rounds + 1):
            p = work / f"round-{n}" / f"{name}.json"
            if p.exists():
                r = json.loads(p.read_text())
                r["command"] = sanitized(r["command"], args)
                results.append(r)
        rounds_of[key] = (name, results)
    sizes = {"serve": os.path.getsize(args.serve)}
    for key, _, _ in plan:
        if key.startswith("serve:"):
            sizes[key] = sizes["serve"]
    if "mlx-lm" in rounds_of:
        sizes["mlx-lm"] = tree_bytes(sys.prefix)
    if "swift" in rounds_of:
        beside = pathlib.Path(args.swift).parent
        sizes["swift"] = os.path.getsize(args.swift) + sum(tree_bytes(b) for b in beside.glob("*.bundle"))
    environment = {
        "xcode": sh("xcodebuild", "-version").replace("\n", ", "),
        "python": sys.version.split()[0],
        "swift-server": swift_versions(),
    }
    raw = f"docs/numbers/{label}/{ms}"
    result = summarize(
        rounds_of, label, commit, version, machine_name, os_version, args.model_name or pathlib.Path(args.model).name,
        datetime.date.today().isoformat(), raw, args.note, sizes, environment,
    )
    target = DATA / label
    for n in range(1, args.rounds + 1):
        (target / ms / f"round-{n}").mkdir(parents=True, exist_ok=True)
        for key, (name, results) in rounds_of.items():
            sources = [(work / f"round-{n}" / f"{name}.json", target / ms / f"round-{n}" / f"{name}.json")]
            for aside in sorted((work / f"round-{n}").glob(f"disturbed-*/{name}.json")):
                sources.append((aside, target / ms / f"round-{n}" / aside.parent.name / aside.name))
            for p, to in sources:
                if p.exists():
                    r = json.loads(p.read_text())
                    r["command"] = sanitized(r["command"], args)
                    to.parent.mkdir(parents=True, exist_ok=True)
                    to.write_text(json.dumps(r, indent=1) + "\n")
    if (work / "holds.txt").exists():
        (target / ms / "holds.txt").write_text((work / "holds.txt").read_text())
    (target / f"{ms}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {target / (ms + '.json')}", file=sys.stderr)
    if not args.no_render:
        render(args)


def import_rounds(args):
    """bench.py results of a session before this script, one directory a round."""
    rounds_of = {}
    for d in args.rounds:
        for p in sorted(pathlib.Path(d).glob("*.json")):
            r = json.loads(p.read_text())
            if "workloads" not in r:
                continue
            key = r["server"] if not r["server"].startswith("serve-") else "serve:" + r["server"][len("serve-"):]
            rounds_of.setdefault(key, (r["server"], []))[1].append(r)
    any_result = next(iter(rounds_of.values()))[1][0]
    machine_name, os_version = any_result["machine"].split(", ")
    sizes = {k: int(v) for k, v in (s.split("=", 1) for s in args.size)}
    result = summarize(
        rounds_of, args.label, args.commit, args.version or args.label, machine_name, os_version,
        args.model_name or any_result["model"], args.date, args.raw, args.note, sizes,
        {"swift-server": swift_versions()} if "swift" in rounds_of else {},
    )
    result["after"] = None if not args.after else args.after
    target = DATA / args.label
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{result['machine_slug']}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {target / (result['machine_slug'] + '.json')}", file=sys.stderr)


# ---------------------------------------------------------------------------------------------
# render


def row_label(m):
    """A measure's words with its unit, before a statistic in parentheses: "…, ms (p95)"."""
    words, unit = m[1], m[2]
    if not unit:
        return words
    if words.endswith(")") and " (" in words:
        head, stat = words.rsplit(" (", 1)
        return f"{head}, {unit} ({stat}"
    return f"{words}, {unit}"


def all_measures():
    return [m[:5] for m in MEASURES] + [SIZE]


def cell(result, key, m, bold=False):
    text = spread(values(result, key, m[0]), m[4])
    return f"**{text}**" if bold and text != "–" else text


def best_key(result, keys, m):
    """The key of the best mean of a measure among keys, None for a measure of no direction."""
    if not m[3]:
        return None
    means = [(mean(values(result, k, m[0])), k) for k in keys]
    means = [(v, k) for v, k in means if v is not None]
    if len(means) < 2:
        return None
    return (max if m[3] > 0 else min)(means)[1]


def against_others(result):
    """The table of MLX RT at its defaults, mlx-lm and the Swift server, and what MLX RT trails in."""
    keys = [k for k in ("serve", "mlx-lm", "swift") if k in result["servers"]]
    others = [k for k in keys if k != "serve"]
    lines = ["| Measure | " + " | ".join(NAMES[k] for k in keys) + " | MLX RT against the better of the others |"]
    lines.append("|---|" + "---:|" * len(keys) + "---|")
    trailing = []
    for m in all_measures():
        if not any(values(result, k, m[0]) for k in keys):
            continue
        best = best_key(result, keys, m)
        cells = [cell(result, k, m, k == best) for k in keys]
        ratio = ""
        rival = best_key(result, others, m) if len(others) > 1 else (others[0] if others and m[3] else None)
        if rival and "serve" in keys and values(result, "serve", m[0]) and values(result, rival, m[0]):
            ratio = f"{mean(values(result, 'serve', m[0])) / mean(values(result, rival, m[0])):.3f} × ({NAMES[rival]})"
            if apart(values(result, "serve", m[0]), values(result, rival, m[0]), m[3]) < 0:
                trailing.append((m, rival, cell(result, rival, m), cell(result, "serve", m)))
        lines.append(f"| {row_label(m)} | " + " | ".join(cells) + f" | {ratio} |")
    return lines, trailing


def settings_table(result):
    keys = ["serve"] + [f"serve:{s}" for s in SETTINGS if s != "default" and f"serve:{s}" in result["servers"]]
    if len(keys) < 2:
        return []
    heads = ["defaults"] + [f"`{SETTINGS[k.split(':')[1]][0]}`" for k in keys[1:]]
    lines = ["| Measure | " + " | ".join(heads) + " |", "|---|" + "---:|" * len(keys)]
    for m in [m[:5] for m in MEASURES]:
        if not any(values(result, k, m[0]) for k in keys):
            continue
        lines.append(f"| {row_label(m)} | " + " | ".join(cell(result, k, m) for k in keys) + " |")
    lines.append("")
    for k in keys[1:]:
        option, words = SETTINGS[k.split(":")[1]]
        lines.append(bullet(f"`{option}`: {words}."))
    return lines


def spaced_alike(old, new, key, m):
    """Whether two labels sent workload 2's short requests alike (until the numbers after 0.4.0
    every 2 s or as the one before ended, since with a random wait), where the measure is one of
    them."""
    if m[0] not in ("short", "short-p95"):
        return True
    waits = [r["servers"].get(key, {}).get("short_random_wait_s") for r in (old, new)]
    return waits[0] == waits[1]


def change(old, new, m):
    """The change of a measure's mean between two labels, and whether it is beyond the rounds' spread."""
    a, b = mean(old), mean(new)
    if a is None or b is None or not a:
        return "", 0
    pct = (b - a) / a * 100
    side = apart(new, old, m[3])
    sign = "+" if pct >= 0 else "−"
    words = {1: "better", -1: "worse", 0: "within the rounds"}[side] if m[3] else ""
    return f"{sign}{abs(pct):.1f} %" + (f", {words}" if words else ""), side


def by_version(runs, key="serve", last=5):
    runs = [r for r in runs if key in r["servers"]][-last:]
    if len(runs) < 2:
        return []
    heads = [f"{label_words(r)}, {r['date']}" for r in runs]
    lines = ["| Measure | " + " | ".join(heads) + " | change |", "|---|" + "---:|" * len(runs) + "---|"]
    for m in all_measures():
        if not any(values(r, key, m[0]) for r in runs):
            continue
        text, _ = change(values(runs[-2], key, m[0]), values(runs[-1], key, m[0]), m)
        if not spaced_alike(runs[-2], runs[-1], key, m):
            text = "sent differently"
        lines.append(f"| {row_label(m)} | " + " | ".join(cell(r, key, m) for r in runs) + f" | {text} |")
    return lines


def versions_line(result):
    """The other servers' versions: mlx-lm's as it reports them, the Swift server's packages."""
    parts = []
    if "mlx-lm" in result["servers"]:
        parts.append(result["servers"]["mlx-lm"]["version"])
    if "swift" in result["servers"]:
        parts.append(result.get("environment", {}).get("swift-server") or "the Swift server")
    return "; ".join(parts)


def para(text):
    return textwrap.fill(text, 99, break_on_hyphens=False, break_long_words=False)


def bullet(text):
    return textwrap.fill(text, 99, initial_indent="- ", subsequent_indent="  ", break_on_hyphens=False, break_long_words=False)


def page(found):
    out = [
        "# MLX RT in numbers",
        "",
        "<!-- written by tools/bench/release_numbers.py render from docs/numbers/; edit the script, not this file -->",
        "",
        para("Each release is measured with `tools/bench/release_numbers.py` on the machines below: `examples/serve` at "
        "its defaults and with the settings a user is most likely to change, beside mlx-lm's server and a "
        "server over mlx-swift-lm (`tools/bench/swift-server`, one request at a time), on the same model "
        "files and prompts. The workloads are those of `tools/bench/bench.py`: one stream; a short request "
        "while three clients send long prompts (at random points since the numbers after 0.4.0; before, "
        "every 2 s or as the one before ended, which [bench.md](bench.md) found to come at the same point "
        "of a server's steps again and again); 4 and 8 clients; a conversation's fourth turn. Each server "
        "runs them once a round, five runs each, in two rounds, the second in the reverse order, every "
        "launch a warm one (the model's files read and each executable launched once before), and a round "
        "run again where its rates were more than 3 % below the other round's, slowed by something else "
        "on the machine (the rounds set aside are published with the rest); a cell "
        "is the two rounds' medians, one figure where they agree to the digits shown. The best of a row "
        "is in bold. Every run's values are in [`numbers/`](numbers/), and the history of every number "
        "before this page, with the method, in [bench.md](bench.md)."),
        "",
        para("Main is measured the same way between releases, under its commit (\"after\" the release before): "
        "`release_numbers.py compare <label> <label>` gives every measure's change between two labels on one "
        "machine, and whether it is beyond the spread of the rounds, the figures an optimization is held to. "
        "The README's table has the latest release's."),
    ]
    for ms, runs in sorted(found.items(), key=lambda kv: memory_of(kv[1][-1]["machine"])):
        latest = runs[-1]
        out += ["", f"## {latest['machine']}", ""]
        others = versions_line(latest)
        out.append(para(
            f"MLX RT {label_words(latest)}, {latest['date']}, {latest['os']}, `{latest['model']}`"
            + (f"; {others}." if others else ".")
            + "".join(f" {note}" for note in latest.get("notes") or [])
        ))
        lines, trailing = against_others(latest)
        out += ["", "### Beside mlx-lm and mlx-swift-lm", "", *lines, ""]
        if trailing:
            out.append("Where MLX RT does not lead, beyond the spread of the rounds:")
            out.append("")
            for m, rival, theirs, ours in trailing:
                unit = f" {m[2]}" if m[2] else ""
                out.append(bullet(f"{m[1]}: {NAMES[rival]} {theirs}{unit} against {ours}"))
        else:
            out.append("MLX RT leads, or is within the spread of the rounds, in every measure.")
        st = settings_table(latest)
        if st:
            out += ["", "### MLX RT's settings", "", *st]
        bv = by_version(runs)
        if bv:
            out += ["", "### MLX RT by version, at its defaults", "", *bv]
        files = ", ".join(f"[{label_words(r)}]({r['raw'].removeprefix('docs/')})" for r in runs)
        out += ["", para(f"Every run's values: {files}.")]
    return "\n".join(out) + "\n"


def readme_cell(m, key, vals, first):
    """A README cell: its figures to a reader's precision, the range of the rounds where they differ."""
    if not vals:
        return "–"
    if m == "size":
        mb = vals[0]
        text = rounded(mb, 1) if mb < 20 else rounded(mb, 0)
        return {"serve": f"one executable, {text} MB", "mlx-lm": f"a Python environment, {text} MB"}.get(key, f"{text} MB")
    if m in ("short", "short-p95", "turn4", "cold"):
        secs = [v / 1e3 for v in vals]
        digits = 1 if max(secs) < 10 else 0
        return spread(secs, digits, " to ") + " s"
    if m == "peak":
        return spread(vals, 1, " to ") + " GiB"
    text = spread(vals, 0, " to ")
    return text + (" tok/s" if first and m in ("decode", "c8", "c4") else "")


def readme_table(found):
    rows = ["| | MLX RT | mlx-lm | mlx-swift-lm |", "|---|---|---|---|"]
    used = {}
    for m, ms, words in README_ROWS:
        runs = found.get(ms)
        if not runs:
            continue
        # a release's figures: the README changes with releases, measures of main between them
        # are on the page only
        releases = [r for r in runs if not r.get("after")]
        r = (releases or runs)[-1]
        used[ms] = r
        spec = next(x for x in all_measures() if x[0] == m)
        keys = ("serve", "mlx-lm", "swift")
        best = best_key(r, keys, spec)
        cells = []
        for i, k in enumerate(keys):
            text = readme_cell(m, k, values(r, k, m), i == 0)
            cells.append(f"**{text}**" if k == best and text != "–" else text)
        rows.append(f"| {words.format(machine=short_machine(r['machine']))} | " + " | ".join(cells) + " |")
    groups = {}
    for r in used.values():
        groups.setdefault((label_words(r), r["date"]), []).append(short_machine(r["machine"]))
    if len(groups) == 1:
        (words, date), _ = next(iter(groups.items()))
        when = f"MLX RT {words}, {date}"
    else:
        when = "MLX RT " + ", ".join(f"{w} on the {' and '.join(ms)} ({d})" for (w, d), ms in groups.items())
    caption = (
        f"Timings and memory are two rounds' medians, a range where they differ: {when}. Every measure, "
        "setting and version: [docs/numbers.md](docs/numbers.md)."
    )
    rows += ["", *textwrap.wrap(caption, 99, break_on_hyphens=False)]
    # what MLX RT does not lead in, at each machine's latest release
    parts = []
    for ms, runs in sorted(found.items(), key=lambda kv: memory_of(kv[1][-1]["machine"])):
        releases = [r for r in runs if not r.get("after")]
        if not releases:
            continue
        items = []
        for m, rival, theirs, ours in against_others(releases[-1])[1]:
            unit = f" {m[2]}" if m[2] else ""
            items.append(
                f"{NAMES[rival]}'s {README_WORDS.get(m[0], m[1])}, {theirs.replace('–', ' to ')}{unit} against "
                f"{ours.replace('–', ' to ')}"
            )
        if items:
            parts.append(bullet(f"{short_machine(releases[-1]['machine'])}: " + "; ".join(items) + "."))
    if parts:
        rows += ["", "Where MLX RT does not lead in that release, beyond the spread of the rounds:", "", *parts]
    return rows


def render(_args=None):
    found = load_all()
    PAGE.write_text(page(found))
    print(f"wrote {PAGE}", file=sys.stderr)
    text = README.read_text()
    if README_BEGIN in text and README_END in text:
        head, rest = text.split(README_BEGIN, 1)
        _, tail = rest.split(README_END, 1)
        README.write_text(head + README_BEGIN + "\n" + "\n".join(readme_table(found)) + "\n" + README_END + tail)
        print(f"wrote the table of {README}", file=sys.stderr)
    else:
        print(f"{README} has no {README_BEGIN!r}: its table is left as it is", file=sys.stderr)


# ---------------------------------------------------------------------------------------------
# compare


def compare(args):
    found = load_all()
    machines = [args.machine] if args.machine else list(found)
    worse = 0
    for ms in machines:
        runs = {r["label"]: r for r in found.get(ms, [])}
        if args.old not in runs or args.new not in runs:
            continue
        old, new = runs[args.old], runs[args.new]
        print(f"{new['machine']}, {NAMES.get(args.server, args.server)}: {label_words(old)} → {label_words(new)}")
        for m in all_measures():
            a, b = values(old, args.server, m[0]), values(new, args.server, m[0])
            if not a and not b:
                continue
            text, side = change(a, b, m)
            if not spaced_alike(old, new, args.server, m):
                text, side = "not comparable: the short requests were sent differently (bench.py's workload 2)", 0
            worse += side < 0
            print(f"  {row_label(m)}: {spread(a, m[4])} → {spread(b, m[4])}  {text}")
    if worse:
        print(f"{worse} measure(s) worse beyond the spread of the rounds")
    sys.exit(1 if worse else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--model-name", help="the model as the page names it (its Hub id), if not the directory's name")
    r.add_argument("--tokenizer", help="the directory of tokenizer.json, if not --model")
    r.add_argument("--serve", default=str(ROOT / "target" / "release" / "mlx-rt-serve"))
    r.add_argument("--swift", help="tools/bench/swift-server's executable")
    r.add_argument("--settings", default=",".join(SETTINGS))
    r.add_argument("--others", default=",".join(OTHERS))
    r.add_argument("--label")
    r.add_argument("--commit")
    r.add_argument("--rounds", type=int, default=2)
    r.add_argument("--runs", type=int, default=5)
    r.add_argument("--gap", type=float, default=90, help="seconds between two servers' runs")
    r.add_argument("--hold", help="a command prefix each server's run is run under")
    r.add_argument("--out", help="the work directory (logs and results before they are published)")
    r.add_argument("--note", action="append", default=[], help="a line for the page, about this label's builds")
    r.add_argument("--no-render", action="store_true")
    o = sub.add_parser("one")
    o.add_argument("--work", required=True)
    o.add_argument("--name", required=True, help="the run, as holds.txt names it")
    o.add_argument("bench", nargs=argparse.REMAINDER)
    sub.add_parser("render")
    c = sub.add_parser("compare")
    c.add_argument("old")
    c.add_argument("new")
    c.add_argument("--machine")
    c.add_argument("--server", default="serve", help="serve, serve:<setting>, mlx-lm or swift")
    i = sub.add_parser("import")
    i.add_argument("rounds", nargs="+")
    i.add_argument("--label", required=True)
    i.add_argument("--commit", required=True)
    i.add_argument("--version")
    i.add_argument("--after")
    i.add_argument("--date", required=True)
    i.add_argument("--model-name")
    i.add_argument("--raw", required=True, help="where the rounds are published, from the repository's root")
    i.add_argument("--size", action="append", default=[], help="key=bytes: what a server ships")
    i.add_argument("--note", action="append", default=[])
    args = parser.parse_args()
    if args.what == "one" and args.bench[:1] == ["--"]:
        args.bench = args.bench[1:]
    {"run": run, "one": one, "render": render, "compare": compare, "import": import_rounds}[args.what](args)


if __name__ == "__main__":
    main()
