"""Compares the answers of two runs of SiliconBench's benchmark.py: their outputs files (one JSON
line per request, written with `--outputs`), request by request by the prompt's name.

  # how many answers are the same text, and where the others part (the token, with --tokenizer)
  python tools/bench/siliconbench_answers.py compare a_outputs.jsonl b_outputs.jsonl \
      --tokenizer <model directory> [--without-tool-calls] [--out report.json]

  # for the answers that part: the scores mlx-lm computes for the two tokens at that place
  # (needs mlx-lm and the split's prompt file; runs the model once per answer)
  python tools/bench/siliconbench_answers.py gaps report.json --model <model directory> \
      --prompts chat_benchmark_prompts.json [--limit 20]

  # mlx-lm's own greedy answers (`generate`, the request's max_tokens), as an outputs file, for
  # the requests that are not in another outputs file (needs mlx-lm; runs the model per request)
  python tools/bench/siliconbench_answers.py generate --model <model directory> \
      --prompts agent_benchmark_prompts.json [--missing-from b_outputs.jsonl] --out c_outputs.jsonl

`--without-tool-calls` removes `<tool_call>...</tool_call>` from both sides before comparing:
mlx-lm's server takes a model's tool calls out of `content`, a server that sends what the model
wrote does not, and the outputs file has `content` only. An answer that is a tool call alone is
therefore missing from mlx-lm's server's outputs file (benchmark.py counts it as failed);
`generate` gives mlx-lm's answer for those requests with the tool calls kept in the text.
"""

import argparse
import copy
import json
import re
import sys
from pathlib import Path

TOOL_CALL = re.compile(r"<tool_call>.*?(</tool_call>|$)", re.S)


def read(path):
    answers = {}
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        answers[record["prompt_name"]] = record["content"]
    return answers


def compare(args):
    first, second = read(args.a), read(args.b)
    tokenizer = None
    if args.tokenizer:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    report = {
        "a": Path(args.a).name,
        "b": Path(args.b).name,
        "without_tool_calls": args.without_tool_calls,
        "requests_a": len(first),
        "requests_b": len(second),
        "in_both": 0,
        "identical": 0,
        "different": [],
    }
    for name in sorted(first):
        if name not in second:
            continue
        a, b = first[name], second[name]
        if args.without_tool_calls:
            a, b = TOOL_CALL.sub("", a).strip(), TOOL_CALL.sub("", b).strip()
        report["in_both"] += 1
        if a == b:
            report["identical"] += 1
            continue
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        entry = {"name": name, "first_different_character": at, "a": a[max(at - 30, 0) : at + 30], "b": b[max(at - 30, 0) : at + 30]}
        if tokenizer is not None:
            ids_a = tokenizer.encode(a, add_special_tokens=False).ids
            ids_b = tokenizer.encode(b, add_special_tokens=False).ids
            token = next((i for i, (x, y) in enumerate(zip(ids_a, ids_b)) if x != y), min(len(ids_a), len(ids_b)))
            entry.update(
                first_different_token=token,
                tokens=[len(ids_a), len(ids_b)],
                common=ids_a[:token],
                next_a=ids_a[token] if token < len(ids_a) else None,
                next_b=ids_b[token] if token < len(ids_b) else None,
            )
        report["different"].append(entry)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    tokens = sorted(entry["first_different_token"] for entry in report["different"] if "first_different_token" in entry)
    print(
        f"{report['identical']} of {report['in_both']} identical"
        + (f"; the others part at token {tokens[0]} to {tokens[-1]} (median {tokens[len(tokens) // 2]})" if tokens else "")
    )
    return 0


def gaps(args):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.server import process_message_content

    report = json.loads(Path(args.report).read_text())
    prompts = {prompt["name"]: prompt for prompt in json.loads(Path(args.prompts).read_text())}
    model, tokenizer = load(args.model)
    done = 0
    for entry in report["different"]:
        if done >= args.limit or entry.get("next_a") is None or entry.get("next_b") is None:
            continue
        messages = copy.deepcopy(prompts[entry["name"]]["messages"])
        process_message_content(messages)
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
        if hasattr(prompt, "keys"):
            prompt = prompt["input_ids"]
        tokens = [int(token) for token in prompt] + entry["common"]
        scores = model(mx.array([tokens]))[0, -1].astype(mx.float32)
        best = mx.argsort(-scores)[:2].tolist()
        a, b = scores[entry["next_a"]].item(), scores[entry["next_b"]].item()
        entry["scores"] = {
            "a": a,
            "b": b,
            "gap": abs(a - b),
            "best_two": [[token, scores[token].item()] for token in best],
            "a_text": tokenizer.decode([entry["next_a"]]),
            "b_text": tokenizer.decode([entry["next_b"]]),
        }
        done += 1
        print(f"{entry['name']}: token {entry['first_different_token']}, scores {a:.4f} and {b:.4f}, gap {abs(a - b):.4f}")
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return 0


def generate(args):
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.server import process_message_content

    skip = set(read(args.missing_from)) if args.missing_from else set()
    model, tokenizer = load(args.model)
    with open(args.out, "w") as out:
        for prompt in json.loads(Path(args.prompts).read_text()):
            if prompt["name"] in skip:
                continue
            messages = copy.deepcopy(prompt["messages"])
            process_message_content(messages)
            tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
            if hasattr(tokens, "keys"):
                tokens = tokens["input_ids"]
            # greedy: generate_step's sampler without one given is the arg max
            text = "".join(r.text for r in stream_generate(model, tokenizer, tokens, max_tokens=prompt["max_tokens"]))
            out.write(json.dumps({"prompt_name": prompt["name"], "content": text}, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{prompt['name']}: {len(text)} characters")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    comparing = commands.add_parser("compare")
    comparing.add_argument("a")
    comparing.add_argument("b")
    comparing.add_argument("--tokenizer")
    comparing.add_argument("--without-tool-calls", action="store_true")
    comparing.add_argument("--out")
    scoring = commands.add_parser("gaps")
    scoring.add_argument("report")
    scoring.add_argument("--model", required=True)
    scoring.add_argument("--prompts", required=True)
    scoring.add_argument("--limit", type=int, default=20)
    generating = commands.add_parser("generate")
    generating.add_argument("--model", required=True)
    generating.add_argument("--prompts", required=True)
    generating.add_argument("--missing-from")
    generating.add_argument("--out", required=True)
    args = parser.parse_args()
    return {"compare": compare, "gaps": gaps, "generate": generate}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
