#!/usr/bin/env python3
"""The C functions of the dynamic library (libmlxrt), from its headers, and the check that the
library built exports exactly those.

    tools/dylib_symbols.py list <include directory> [--header mlx/rt/rt.h] [-D NAME ...]
    tools/dylib_symbols.py check <dylib> <symbols file> [--bindings bindings.rs]

`list` reads the header and every `mlx/...` header it includes, as a C compiler for arm64 with
the given macros defined would, and prints one linker name per declared function (`_mlx_add`),
sorted: the file the dynamic library is linked with (`ld -exported_symbols_list`). The linker
then fails on a listed function that no object defines, and hides everything not listed.

`check` compares that file with what the library exports (`nm -gU`), both ways: a function of
the headers that is not exported, or an exported symbol that is not a function of the headers,
is an error. With --bindings it also compares the file with the functions bindgen found in the
same headers (the `bindings.rs` of the prebuilt core, made by clang's own parser), so that a
declaration this script's reading of C misses does not go unnoticed.

The reading of C here is small on purpose: comments, the conditionals the headers use (`#ifdef`,
`#ifndef`, `#if defined(A) || defined(B)`, `#else`, `#endif`), `#define` of a name, quoted
includes (system headers in angle brackets are not read), and top-level declarations. Anything else it does not understand is an error, not a
guess.
"""

import argparse
import os
import re
import subprocess
import sys

# what a C compiler for Apple silicon defines, of the names the headers ask about
PREDEFINED = {"__aarch64__", "__APPLE__"}


def fail(message):
    print(f"dylib_symbols: {message}", file=sys.stderr)
    sys.exit(1)


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def condition(expression, defined, where):
    """The value of an `#if` expression made of `defined(NAME)`, `||`, `&&` and `!`."""
    text = re.sub(r"defined\s*\(\s*(\w+)\s*\)|defined\s+(\w+)", lambda m: str((m.group(1) or m.group(2)) in defined), expression)
    text = text.replace("||", " or ").replace("&&", " and ").replace("!", " not ")
    if not re.fullmatch(r"(?:\s|True|False|or|and|not|\(|\))+", text):
        fail(f"{where}: cannot evaluate `#if {expression.strip()}`")
    return bool(eval(text))  # only True, False, or, and, not and parentheses are left


def preprocess(include, header, defined, seen, origin=None):
    """The text of `header` with its conditionals resolved and its `mlx/` includes in place."""
    path = os.path.join(include, header)
    if header in seen:
        return ""
    if not os.path.isfile(path):
        fail(f"{origin or 'the command line'} includes {header}, which is not in {include}")
    seen.add(header)
    with open(path) as file:
        text = strip_comments(file.read()).replace("\\\n", " ")
    out = []
    # one entry per open conditional: [the enclosing text is live, a branch was taken, this branch is live]
    stack = []
    live = True
    for number, line in enumerate(text.split("\n"), 1):
        where = f"{header}:{number}"
        directive = re.match(r"\s*#\s*(\w+)\s*(.*)$", line)
        if not directive:
            if live:
                out.append(line)
            continue
        name, rest = directive.group(1), directive.group(2).strip()
        if name in ("ifdef", "ifndef", "if"):
            if name == "if":
                value = condition(rest, defined, where)
            else:
                value = (rest.split()[0] in defined) == (name == "ifdef")
            stack.append([live, value, live and value])
            live = live and value
        elif name == "else":
            if not stack:
                fail(f"{where}: #else without #if")
            outer, taken, _ = stack[-1]
            live = outer and not taken
            stack[-1] = [outer, True, live]
        elif name == "elif":
            fail(f"{where}: #elif is not understood")
        elif name == "endif":
            if not stack:
                fail(f"{where}: #endif without #if")
            live = stack.pop()[0]
        elif not live:
            continue
        elif name == "define":
            defined.add(re.match(r"\w+", rest).group(0))
        elif name == "include":
            quoted = re.match(r'"([^"]+)"', rest)
            if quoted:
                # beside the including header first, as a compiler looks, then from the root
                beside = os.path.normpath(os.path.join(os.path.dirname(header), quoted.group(1)))
                found = beside if os.path.isfile(os.path.join(include, beside)) else quoted.group(1)
                out.append(preprocess(include, found, defined, seen, where))
        elif name not in ("pragma", "undef", "error", "warning"):
            fail(f"{where}: #{name} is not understood")
    if stack:
        fail(f"{header}: an #if is not closed")
    return "\n".join(out)


def statements(text):
    """The top-level statements of preprocessed C: split at `;` outside braces and parentheses."""
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if char in "{(":
            depth += 1
        elif char in "})":
            depth -= 1
            if depth < 0:
                fail("unbalanced braces in the headers")
        elif char == ";" and depth == 0:
            yield " ".join(text[start:index].split())
            start = index + 1
    if text[start:].strip():
        fail(f"text after the last statement of the headers: {text[start:].strip()[:60]!r}")


def functions(include, header, defines):
    defined = set(PREDEFINED) | set(defines)
    text = preprocess(include, header, defined, set())
    names = set()
    for statement in statements(text):
        if not statement or statement.startswith("typedef") or "(" not in statement:
            # types, and the one variable of the headers (`static mlx_array mlx_array_empty`)
            continue
        if statement.startswith("static") or "{" in statement.split("(")[0]:
            fail(f"a definition in a header is not understood: {statement[:60]!r}")
        name = re.match(r"[^()]*?\b([A-Za-z_]\w*)\s*\(", statement)
        if not name or not re.match(r"_?mlx_", name.group(1)):
            fail(f"not a declaration of an mlx function: {statement[:60]!r}")
        names.add(name.group(1))
    return names


def exported(dylib):
    """The names a Mach-O library defines for others: `nm -gU`, with the linker's underscore."""
    output = subprocess.run(["nm", "-gU", dylib], check=True, capture_output=True, text=True).stdout
    names = set()
    for line in output.splitlines():
        fields = line.split()
        if len(fields) == 3:
            names.add(fields[2])
    return names


def bindgen_functions(path):
    with open(path) as file:
        return {"_" + name for name in re.findall(r"^\s*pub fn (\w+)\s*\(", file.read(), flags=re.M)}


def show(title, names):
    print(f"{title} ({len(names)}):", file=sys.stderr)
    for name in sorted(names)[:40]:
        print(f"  {name}", file=sys.stderr)
    if len(names) > 40:
        print(f"  ... and {len(names) - 40} more", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    lister = commands.add_parser("list")
    lister.add_argument("include")
    lister.add_argument("--header", default="mlx/rt/rt.h")
    lister.add_argument("-D", dest="defines", action="append", default=[])
    checker = commands.add_parser("check")
    checker.add_argument("dylib")
    checker.add_argument("symbols")
    checker.add_argument("--bindings")
    args = parser.parse_args()

    if args.command == "list":
        names = functions(args.include, args.header, args.defines)
        if len(names) < 100:
            fail(f"only {len(names)} functions found under {args.include}")
        for name in sorted(names):
            print("_" + name)
        return

    with open(args.symbols) as file:
        listed = {line.strip() for line in file if line.strip()}
    found = exported(args.dylib)
    wrong = False
    if listed - found:
        show("declared in the headers, not exported by the library", listed - found)
        wrong = True
    if found - listed:
        show("exported by the library, not declared in the headers", found - listed)
        wrong = True
    if args.bindings:
        bound = bindgen_functions(args.bindings)
        if listed - bound:
            show("in the symbols file, not among bindgen's functions", listed - bound)
            wrong = True
        if bound - listed:
            show("among bindgen's functions, not in the symbols file", bound - listed)
            wrong = True
    if wrong:
        sys.exit(1)
    by = {"mlx-c": 0, "runtime layer": 0}
    for name in listed:
        by["runtime layer" if re.match(r"__?mlx_rt_", name) else "mlx-c"] += 1
    checked = " and bindgen's functions" if args.bindings else ""
    print(f"{len(listed)} C functions exported, the headers'{checked}: {by['mlx-c']} of mlx-c, {by['runtime layer']} of the runtime layer; nothing else")


if __name__ == "__main__":
    main()
