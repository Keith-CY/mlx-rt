"""Runs a Python script, unmodified, with its annotations evaluated lazily (PEP 563, `from
__future__ import annotations`), as Python 3.9 needs for annotations such as `int | None`, which
SiliconBench's benchmark.py has in a dataclass and which Python 3.10 and later evaluate as they are:

    python future.py <script> [arguments...]

The script runs as `__main__` with its own directory first on the path and its arguments in
`sys.argv`, as `python <script>` would run it. Only the standard library is used."""

import __future__
import os
import sys

path = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(path))
with open(path) as file:
    code = compile(file.read(), path, "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)
exec(code, {"__name__": "__main__", "__file__": path, "__builtins__": __builtins__})
