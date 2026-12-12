#!/usr/bin/env python3
"""Moves the pinned MLX and mlx-c to new releases; run by .github/workflows/mlx-upgrade.yml.

    tools/mlx_upgrade.py check                       # prints {"mlx": ..., "mlx_c": ...} as JSON
    tools/mlx_upgrade.py apply [--mlx vX.Y.Z] [--mlx-c vX.Y.Z] --report report.md

`check` compares the submodules' tags with the newest release tags upstream and prints what is
newer (null where nothing is). `apply` moves the submodules (vendor/mlx, vendor/mlx-c) to the
given tags and updates what names the versions:

- the pins of the Python MLX in the reference tools (`PINNED` in tools/make_reference.py and the
  `pip install mlx==` lines), which the workflow then runs to regenerate the parity references;
- the commits of MLX and mlx-c in crates/mlx-rt-sys/prebuilt.txt, whose archive lines are for
  another core and are deleted.

It then checks every file in patches/ against the new sources: still applies, taken upstream
(applies in reverse: delete it), or no longer applies (to be redone), and lists the C functions
that mlx-c's headers added and removed, with how many of each header the safe crate binds, for the
table of milestone 8d in docs/design.md. All of that goes into the report, the pull request's
description. It changes nothing in patches/: what to do with a patch is for the pull request.

Only git, patch and Python's standard library are used.
"""

import argparse
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
UPSTREAM = {
    "mlx": ("vendor/mlx", "https://github.com/ml-explore/mlx"),
    "mlx_c": ("vendor/mlx-c", "https://github.com/ml-explore/mlx-c"),
}
TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
# the safe crate's sources, where a bound function appears as `sys::<name>`
BOUND = ["crates/mlx-rt/src"]


def git(*args, cwd=ROOT, check=True):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=check).stdout.strip()


def version(tag):
    match = TAG.match(tag or "")
    return tuple(int(n) for n in match.groups()) if match else None


def current_tag(path):
    return git("describe", "--tags", "--exact-match", "HEAD", cwd=ROOT / path, check=False) or None


def newest_tag(url):
    tags = []
    for line in git("ls-remote", "--tags", "--refs", url).splitlines():
        name = line.split("refs/tags/", 1)[-1]
        if version(name):
            tags.append(name)
    return max(tags, key=version) if tags else None


def check():
    found = {}
    for name, (path, url) in UPSTREAM.items():
        have, newest = current_tag(path), newest_tag(url)
        found[name] = newest if version(newest) and (not version(have) or version(newest) > version(have)) else None
        found[f"{name}_current"] = have
    return found


def kind(old, new):
    """"patch" or "minor" (or "major"): the size of the step from tag `old` to tag `new`."""
    a, b = version(old), version(new)
    if not a or not b:
        return "unknown"
    return "major" if a[0] != b[0] else "minor" if a[1] != b[1] else "patch"


def c_functions(directory):
    """{header: set of function names} of mlx-c's public headers."""
    functions = {}
    declaration = re.compile(r"^\s*(?:[A-Za-z_][\w\s\*]*?[\s\*])\b(mlx_\w+)\s*\(", re.M)
    for header in sorted((directory / "mlx/c").glob("*.h")):
        text = re.sub(r"/\*.*?\*/", "", header.read_text(), flags=re.S)
        names = {m.group(1) for m in declaration.finditer(text)}
        names = {n for n in names if not n.endswith("_")}
        if names:
            functions[header.name] = names
    return functions


def bound_names():
    names = set()
    for directory in BOUND:
        for source in (ROOT / directory).rglob("*.rs"):
            names.update(re.findall(r"\bsys::(mlx_\w+)", source.read_text()))
    return names


def move(path, tag):
    directory = ROOT / path
    git("fetch", "--quiet", "--tags", "origin", cwd=directory)
    git("checkout", "--quiet", tag, cwd=directory)


def patch_states():
    """Each patch against the sources as they are now."""
    states = []
    for sub, path in (("mlx", "vendor/mlx"), ("mlx-c", "vendor/mlx-c")):
        for patch in sorted((ROOT / "patches" / sub).glob("*.patch")):

            def dry(*extra):
                run = subprocess.run(
                    ["patch", "-p1", "--dry-run", "--silent", "--force", *extra, "-i", str(patch)],
                    cwd=ROOT / path,
                    capture_output=True,
                    text=True,
                )
                return run.returncode == 0

            if dry("--forward"):
                state = "applies"
            elif dry("--reverse"):
                state = "taken upstream: delete it"
            else:
                state = "no longer applies: to be redone"
            states.append((f"patches/{sub}/{patch.name}", state))
    return states


def set_pins(mlx_tag):
    """The Python MLX of the reference tools, when MLX moved (`mlx_tag`), and the submodules'
    commits in prebuilt.txt. Returns the files that changed."""
    changed = []
    if mlx_tag:
        new = mlx_tag.lstrip("v")
        for relative in ["tools/make_reference.py", "crates/mlx-rt-models/tools/qwen35/layer_reference.py",
                         "crates/mlx-rt-models/tools/qwen35/reference.py"]:
            file = ROOT / relative
            text = file.read_text()
            updated = re.sub(r"mlx==\d+\.\d+\.\d+", f"mlx=={new}", text)
            updated = re.sub(r'^PINNED = "\d+\.\d+\.\d+"', f'PINNED = "{new}"', updated, flags=re.M)
            if updated != text:
                file.write_text(updated)
                changed.append(relative)
    commits = {name: git("rev-parse", "HEAD", cwd=ROOT / f"vendor/{name}") for name in ("mlx", "mlx-c")}
    table = ROOT / "crates/mlx-rt-sys/prebuilt.txt"
    before = table.read_text()
    lines = []
    for line in before.splitlines():
        words = line.split()
        if len(words) == 2 and words[0] in commits:
            line = f"{words[0]} {commits[words[0]]}"
        elif words and len(words[0]) == 64:
            continue  # the archives of the old core
        lines.append(line)
    after = "\n".join(lines) + "\n"
    if after != before:
        table.write_text(after)
        changed.append("crates/mlx-rt-sys/prebuilt.txt")
    return changed


def apply(args):
    before_c = c_functions(ROOT / "vendor/mlx-c")
    old = {name: current_tag(path) for name, (path, _) in UPSTREAM.items()}
    if args.mlx:
        move("vendor/mlx", args.mlx)
    if args.mlx_c:
        move("vendor/mlx-c", args.mlx_c)
    changed = set_pins(args.mlx)
    after_c = c_functions(ROOT / "vendor/mlx-c")
    bound = bound_names()
    states = patch_states()

    out = []
    title = []
    for name, new in (("MLX", args.mlx), ("mlx-c", args.mlx_c)):
        key = "mlx" if name == "MLX" else "mlx_c"
        if new:
            title.append(f"{name} {new}")
            out.append(f"- {name}: {old[key]} → {new} ({kind(old[key], new)} release)")
    out.insert(0, f"Moves the pinned core to {' and '.join(title)}.\n")
    if changed:
        out.append(f"- Pins updated: {', '.join(f'`{c}`' for c in changed)}.")
    out.append("\n### Patches\n")
    out.append("| Patch | Against the new sources |\n|---|---|")
    out += [f"| `{p}` | {s} |" for p, s in states] or ["| (none) | |"]

    out.append("\n### mlx-c's functions (for the table of milestone 8d)\n")
    out.append("| Header | Functions | Bound by mlx-rt | Added | Removed |\n|---|---:|---:|---|---|")
    for header in sorted(set(before_c) | set(after_c)):
        now, then = after_c.get(header, set()), before_c.get(header, set())
        added = ", ".join(f"`{n}`" for n in sorted(now - then)) or ""
        removed = ", ".join(f"`{n}`" for n in sorted(then - now)) or ""
        out.append(f"| `{header}` | {len(now)} | {len(now & bound)} | {added} | {removed} |")
    before_all = set().union(*before_c.values()) if before_c else set()
    after_all = set().union(*after_c.values()) if after_c else set()
    gone = sorted((bound & before_all) - after_all)
    if gone:
        out.append("\n**Bound by mlx-rt and no longer in mlx-c's headers:** " + ", ".join(f"`{n}`" for n in gone))
    patches_failed = any(not s.startswith("applies") for _, s in states)
    report = "\n".join(out) + "\n"
    pathlib.Path(args.report).write_text(report)
    print(report)
    return {"title": " and ".join(title), "patches_failed": patches_failed}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    a = sub.add_parser("apply")
    a.add_argument("--mlx")
    a.add_argument("--mlx-c", dest="mlx_c")
    a.add_argument("--report", required=True)
    args = parser.parse_args()
    if args.command == "check":
        print(json.dumps(check()))
    else:
        if not args.mlx and not args.mlx_c:
            parser.error("nothing to move to: give --mlx, --mlx-c or both")
        print(json.dumps(apply(args)), file=sys.stderr)


if __name__ == "__main__":
    main()
