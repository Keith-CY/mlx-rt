#!/usr/bin/env python3
"""What an executable on this library is made of, and whether it is within its budget.

    tools/size_report.py <executable> <linker map> [--metallib-bytes N] [--budget size-budget.toml]
                         [--json out.json] [--dylib]

Prints a Markdown table (for a CI job summary): the executable's size, its __TEXT segment, the
embedded shader library, and the share of MLX, mlx-c, the runtime layer and Rust code, taken from
the linker's map (`-Wl,-map,<file>`, which examples/size/build.rs asks for). The map is written
before `strip`, so the shares add up to the symbols' sizes, not to the file's.

With --budget, exits with 1 when the executable is more than 5 % over `executable_bytes` in that
file. A pull request raises the budget only by changing the file, with the reason in its
description.

With --dylib the file is the dynamic library (tools/pack_dylib.sh, which writes its map too) and
the budget is `dylib_bytes`. The shader library is a section of its own there
(__TEXT,__mlx_metallib), which the map counts as the linker's: its size is read from the file,
so --metallib-bytes is not given.
"""

import argparse
import json
import os
import re
import subprocess
import sys

TOLERANCE = 0.05

def split(path):
    """(library file name, member) for `lib.a(member.o)` or `lib.a[3](member.o)`; (name, "")."""
    archive = re.match(r"(.*?)(?:\[\s*\d+\])?\((.*)\)$", path)
    if archive:
        return os.path.basename(archive.group(1)), archive.group(2)
    return os.path.basename(path), ""


def by_symbols(names):
    """MLX, mlx-c or the runtime layer, for an object of theirs, by the symbols it defines: the
    runtime layer's are `mlx_rt_*` and `mlx_rt::`, mlx-c's are C functions `mlx_*`, MLX's are in
    `mlx::core`. Their file names alone do not tell (array.cpp.o is in all three)."""
    if any(n.startswith("_mlx_rt_") or n.startswith("__ZN6mlx_rt") for n in names):
        return "runtime layer"
    if any(n.startswith("_mlx_") for n in names):
        return "mlx-c"
    return "MLX"


def classify(path, names):
    """The part of the program an object file of the map belongs to."""
    if path == "linker synthesized":
        return "linker and system stubs"
    library, member = split(path)
    if library == "init.o":
        return "the dynamic library's initializer"
    if library.endswith(".tbd") or library.endswith(".dylib"):
        return "linker and system stubs"
    if library.startswith("libclang_rt"):
        return "compiler runtime"
    if library in ("libmlx.a", "libmlxc.a") or library.startswith("libmlxrt_"):
        return by_symbols(names)
    if library.endswith(".rlib") and member and not member.endswith(".rcgu.o"):
        # native code bundled into a crate's rlib (fat LTO): the core in mlx-rt-sys's
        crate = re.sub(r"^lib|-[0-9a-f]+\.rlib$", "", library)
        return by_symbols(names) if crate == "mlx_rt_sys" else f"other native code ({crate})"
    return "Rust"


def read_map(path):
    files = {}
    symbols = {}
    part = None
    pattern_file = re.compile(r"^\[\s*(\d+)\]\s+(.*)$")
    pattern_symbol = re.compile(r"^0x([0-9A-Fa-f]+)\s+0x([0-9A-Fa-f]+)\s+\[\s*(\d+)\]\s+(.*)$")
    with open(path, errors="replace") as text:
        for line in text:
            line = line.rstrip("\n")
            if line.startswith("#"):
                heading = line.lstrip("# ").strip()
                if heading.startswith("Object files"):
                    part = "files"
                elif heading.startswith("Symbols"):
                    part = "symbols"
                elif heading.startswith("Dead Stripped") or heading.startswith("Sections"):
                    part = None
                continue
            if part == "files":
                match = pattern_file.match(line)
                if match:
                    files[int(match.group(1))] = match.group(2).strip()
            elif part == "symbols":
                match = pattern_symbol.match(line)
                if match:
                    entry = symbols.setdefault(int(match.group(3)), [0, []])
                    entry[0] += int(match.group(2), 16)
                    entry[1].append(match.group(4).strip())
    sizes = {}
    for index, (size, names) in symbols.items():
        owner = classify(files.get(index, ""), names)
        sizes[owner] = sizes.get(owner, 0) + size
    return sizes


def text_segment(executable):
    loads = subprocess.run(["otool", "-l", executable], capture_output=True, text=True, check=True).stdout
    segment = None
    for line in loads.splitlines():
        words = line.split()
        if len(words) == 2 and words[0] == "segname":
            segment = words[1]
        elif len(words) == 2 and words[0] == "filesize" and segment == "__TEXT":
            return int(words[1])
    return 0


def section_size(binary, name):
    """The size of the section `name` of a Mach-O file, 0 if it has none."""
    loads = subprocess.run(["otool", "-l", binary], capture_output=True, text=True, check=True).stdout
    found = False
    for line in loads.splitlines():
        words = line.split()
        if len(words) == 2 and words[0] == "sectname":
            found = words[1] == name
        elif len(words) == 2 and words[0] == "size" and found:
            return int(words[1], 16)
    return 0


def read_budget(path):
    budget = {}
    with open(path) as text:
        for line in text:
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                key, value = (part.strip() for part in line.split("=", 1))
                budget[key] = int(value.replace("_", ""))
    return budget


def mib(n):
    return f"{n / (1 << 20):.2f} MiB"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("executable")
    parser.add_argument("map")
    parser.add_argument("--metallib-bytes", type=int, default=0)
    parser.add_argument("--budget")
    parser.add_argument("--json")
    parser.add_argument("--dylib", action="store_true")
    args = parser.parse_args()

    total = os.path.getsize(args.executable)
    text = text_segment(args.executable)
    parts = read_map(args.map)
    # the shader library is a constant of the Rust code (include_bytes!)
    if args.metallib_bytes:
        parts["Rust"] = parts.get("Rust", 0) - args.metallib_bytes
        parts["shader library (embedded)"] = args.metallib_bytes
    if args.dylib:
        # the section the linker made from the shader library's file (ld -sectcreate)
        metallib = section_size(args.executable, "__mlx_metallib")
        if metallib:
            parts["linker and system stubs"] = parts.get("linker and system stubs", 0) - metallib
            parts["shader library (embedded)"] = metallib
    mapped = sum(parts.values())

    what = "dynamic library" if args.dylib else "executable"
    key = "dylib_bytes" if args.dylib else "executable_bytes"
    rows = [(f"{what} (stripped)", total), ("__TEXT segment", text)]
    print("| | bytes | |")
    print("|---|---:|---|")
    for name, size in rows:
        print(f"| {name} | {size:,} | {mib(size)} |")
    order = [
        "MLX",
        "mlx-c",
        "runtime layer",
        "shader library (embedded)",
        "Rust",
        "the dynamic library's initializer",
        "compiler runtime",
        "linker and system stubs",
    ]
    for name in order + sorted(set(parts) - set(order)):
        if name in parts:
            share = 100 * parts[name] / mapped if mapped else 0
            print(f"| {name} (from the map) | {parts[name]:,} | {share:.1f} % |")

    report = {key: total, "text_bytes": text, "parts": parts}
    failed = False
    if args.budget:
        budget = read_budget(args.budget)[key]
        limit = int(budget * (1 + TOLERANCE))
        report["budget_bytes"] = budget
        print()
        print(f"Budget: {budget:,} bytes ({mib(budget)}); the limit is {limit:,} (5 % over); "
              f"this build is {100 * (total / budget - 1):+.1f} %.")
        if total > limit:
            print(f"\n**Over the budget.** Raise `{key}` in {args.budget} in the pull request, "
                  "with the reason in its description, if the growth is meant.")
            failed = True
    if args.json:
        with open(args.json, "w") as out:
            json.dump(report, out, indent=2)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
