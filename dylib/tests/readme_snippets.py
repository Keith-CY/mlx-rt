#!/usr/bin/env python3
"""Writes the three programs of README.md's section on the dynamic library to files, so that
the tests build and run what the README shows.

    readme_snippets.py <README.md> <output directory> <path of the dylib>

demo.c, demo.py and demo.swift: the section's code blocks marked c, python and swift, the
Python one with the README's placeholder for the library's path replaced.
"""

import re
import sys

SECTION = "## From other languages: the dynamic library"
PLACEHOLDER = "<package>/lib/libmlxrt.dylib"


def main():
    readme, out, dylib = sys.argv[1:4]
    with open(readme) as file:
        text = file.read()
    start = text.index(SECTION)
    end = text.index("\n## ", start + 1)
    section = text[start:end]
    for language, name in (("c", "demo.c"), ("python", "demo.py"), ("swift", "demo.swift")):
        blocks = re.findall(rf"^```{language}\n(.*?)^```$", section, flags=re.S | re.M)
        if len(blocks) != 1:
            sys.exit(f"README.md's section has {len(blocks)} {language} blocks, not one")
        code = blocks[0]
        if language == "python":
            if PLACEHOLDER not in code:
                sys.exit(f"the Python block does not load {PLACEHOLDER}")
            code = code.replace(PLACEHOLDER, dylib)
        with open(f"{out}/{name}", "w") as file:
            file.write(code)


if __name__ == "__main__":
    main()
