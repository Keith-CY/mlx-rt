#!/usr/bin/env python3
"""The size serve reads a prompt alone in, as it chooses it: starts a server, sends long completion
prompts one after another (chat_mix.py's long texts, one token out), and prints after each its
time to first token and the size of the next lone step that GET /v1/stats reports (`lone_piece`).

    lone_piece.py --command 'mlx-rt-serve --model {model} --port {port}' --model <dir> \\
        --name <model id> [--prompts 8] [--words 6000]
"""

import argparse
import json
import os
import pathlib
import shlex
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import chat_mix as cm  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--command", required=True, help="the server's command, with {model} and {port}")
    p.add_argument("--model", required=True, help="the model's directory")
    p.add_argument("--name", required=True, help="the model's id in requests")
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--words", type=int, default=6000, help="words of each prompt's text")
    args = p.parse_args()
    port = cm.free_port()
    command = [part.format(model=args.model, port=port) for part in shlex.split(args.command)]
    proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        started = time.time()
        while True:
            if proc.poll() is not None:
                raise SystemExit(f"the server ended with {proc.returncode}")
            try:
                if cm.get(port, "/v1/models", 2)[0] == 200:
                    break
            except OSError:
                pass
            if time.time() - started > 600:
                raise SystemExit("no server after 600 s")
            time.sleep(0.25)

        def lone_piece():
            return json.loads(cm.get(port, "/v1/stats", 5)[1]).get("lone_piece")

        print(f"at start: lone_piece {lone_piece()}", flush=True)
        for seed in range(args.prompts):
            r = cm.chat(port, args.name, cm.long_text(500 + seed, args.words), 1, completion=True)
            print(
                f"prompt {seed}: {r.get('prompt_tokens')} tokens, first token {r.get('ttft'):.2f} s, "
                f"lone_piece {lone_piece()}",
                flush=True,
            )
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait()


if __name__ == "__main__":
    main()
