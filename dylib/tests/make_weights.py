#!/usr/bin/env python3
"""Writes the safetensors file the dynamic library's tests read, with the standard library only.

    make_weights.py <file>

    w        float32 [2, 3]   [[0.5, -1.0, 2.0], [1.5, 0.0, -0.5]]
    b        float32 [2]      [0.25, -0.75]
    ids      int32   [3]      [7, 8, 9]
    made_by  (metadata)       mlx-rt dylib tests

The format: the length of a JSON header as 8 bytes, little endian; the header, which names each
tensor's type, shape and place in what follows; the tensors' bytes.
"""

import json
import struct
import sys

TENSORS = [
    ("w", "F32", [2, 3], struct.pack("<6f", 0.5, -1.0, 2.0, 1.5, 0.0, -0.5)),
    ("b", "F32", [2], struct.pack("<2f", 0.25, -0.75)),
    ("ids", "I32", [3], struct.pack("<3i", 7, 8, 9)),
]


def main():
    header = {"__metadata__": {"made_by": "mlx-rt dylib tests"}}
    data = b""
    for name, dtype, shape, raw in TENSORS:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(sys.argv[1], "wb") as file:
        file.write(struct.pack("<Q", len(text)) + text + data)


if __name__ == "__main__":
    main()
