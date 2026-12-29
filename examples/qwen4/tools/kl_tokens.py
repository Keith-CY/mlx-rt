#!/usr/bin/env python3
"""The texts `--bin kl` scores, as token ids (little-endian uint32). Standard library only.

    python kl_tokens.py code <out.txt>
    python kl_tokens.py zh <pg27166.txt> <pg24264.txt> <out.txt>
    python kl_tokens.py tokens <mlx-rt-serve> <model directory> <text file> <out.u32>
    python kl_tokens.py slice <in.u32> <out.u32> <from> <count>

`code`: this Python's standard library, its top-level modules whole in the order of their names,
each after a line `# file: <name>`, until 400 kB of them; the version is written beside it.
`zh`: two public-domain novels as Project Gutenberg publishes them in plain text (ebooks 27166 and
24264), their bodies between the `*** START` and `*** END` lines, one after the other, the first
160,000 characters. The files are read as data.
`tokens`: the text's token ids by `examples/serve`'s `POST /tokenize`, as one completion prompt
(no special tokens added): the server is started on the loopback address for it and stopped.
`slice`: the ids `[from, from + count)` of a file of them.
"""
import http.client
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import sysconfig
import time


def code(out):
    lib = sysconfig.get_paths()["stdlib"]
    parts, size = [], 0
    for name in sorted(os.listdir(lib)):
        if not name.endswith(".py"):
            continue
        with open(os.path.join(lib, name), encoding="utf-8", errors="replace") as f:
            text = f.read()
        parts.append(f"# file: {name}\n{text}\n")
        size += len(text)
        if size > 400_000:
            break
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    with open(out + ".json", "w") as f:
        json.dump({"python": sys.version.split()[0], "modules": len(parts)}, f)


def zh(first, second, out):
    bodies = []
    for path in (first, second):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        start = text.find("\n", text.find("*** START")) + 1
        bodies.append(text[start : text.find("*** END")].strip())
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n\n".join(bodies)[:160_000])


def tokens(serve, model, text, out):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = open(out + ".log", "w")
    server = subprocess.Popen(
        [serve, "--model", model, "--host", "127.0.0.1", "--port", str(port), "--mtp", "off"],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        started = time.time()
        while True:
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/v1/models")
                if c.getresponse().status == 200:
                    break
            except OSError:
                pass
            if server.poll() is not None or time.time() - started > 600:
                raise SystemExit(f"the server did not start: see {out}.log")
            time.sleep(0.5)
        with open(text, encoding="utf-8") as f:
            body = json.dumps({"prompt": f.read()})
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        c.request("POST", "/tokenize", body, {"Content-Type": "application/json"})
        ids = json.loads(c.getresponse().read())["tokens"]
        with open(out, "wb") as f:
            f.write(struct.pack(f"<{len(ids)}I", *ids))
        print(f"{len(ids)} tokens")
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()


def slice_ids(source, out, start, count):
    with open(source, "rb") as f:
        f.seek(4 * start)
        data = f.read(4 * count)
    if len(data) != 4 * count:
        raise SystemExit(f"{source} has {start + len(data) // 4} ids, not {start + count}")
    with open(out, "wb") as f:
        f.write(data)


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    if command == "code":
        code(*args)
    elif command == "zh":
        zh(*args)
    elif command == "tokens":
        tokens(*args)
    elif command == "slice":
        slice_ids(args[0], args[1], int(args[2]), int(args[3]))
    else:
        raise SystemExit(__doc__)
