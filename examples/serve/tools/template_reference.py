"""Chat prompts as the reference renders them: Hugging Face transformers' chat templates through
mlx-lm's handling of a request's messages (`mlx_lm.server.process_message_content`), which is what
mlx-lm's server gives a model. Needs mlx-lm (which brings transformers).

  # the reference of the server's test, from the requests below and the test's template
  python template_reference.py make ../tests/tiny-tools

  # a running mlx-rt-serve against mlx-lm, token for token, on requests in the shape of
  # SiliconBench's prompt files (a list of {"name", "messages", "max_tokens"}), sent as its
  # benchmark.py sends them (thinking off)
  python template_reference.py compare --model <model directory> --server http://127.0.0.1:8080 \
      --prompts chat_benchmark_prompts.json --prompts agent_benchmark_prompts.json [--out report.json]
"""

import argparse
import copy
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "The weather in a town — today's, <now> & later",
            "parameters": {
                "type": "object",
                "required": ["town"],
                "properties": {
                    "town": {"type": "string", "description": "名前 of the town"},
                    "days": {"type": "integer", "default": 1},
                    "detail": {"type": "boolean", "default": False},
                    "scale": {"type": "number", "default": 1.0, "minimum": 1e-05, "maximum": 2.5e16},
                    "units": {"enum": ["metric", "imperial", None]},
                },
            },
        },
    },
    {"type": "function", "function": {"name": "now", "parameters": {"type": "object", "properties": {}}}},
]


def call(identifier, name, arguments):
    return {"id": identifier, "type": "function", "function": {"name": name, "arguments": arguments}}


# requests of the test: (name, body)
CASES = [
    ("one user message", {"messages": [{"role": "user", "content": "hi"}]}),
    (
        "thinking off, a system message",
        {
            "messages": [{"role": "system", "content": "  Be brief. \n"}, {"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": False},
        },
    ),
    (
        "thinking on",
        {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": True}},
    ),
    ("tools", {"messages": [{"role": "user", "content": "Is it raining in Zürich?"}], "tools": TOOLS}),
    (
        "tools and a system message",
        {
            "messages": [{"role": "system", "content": "Use the tools."}, {"role": "user", "content": "hi"}],
            "tools": TOOLS[1:],
            "chat_template_kwargs": {"enable_thinking": False},
        },
    ),
    (
        "earlier tool calls with arguments as strings of JSON, and their results",
        {
            "messages": [
                {"role": "system", "content": "Tools are described here in words."},
                {"role": "user", "content": "Is it raining in Zürich? And what time is it?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        call(
                            "call_0",
                            "weather",
                            json.dumps(
                                {
                                    "town": "Zürich",
                                    "days": 2,
                                    "detail": True,
                                    "brief": False,
                                    "scale": 1.0,
                                    "tiny": 1e-05,
                                    "huge": 2.5e16,
                                    "half": 0.5,
                                    "units": None,
                                    "alphabet": "z before a",
                                    "about": {"b": [1, 2.0, "three", True, None], "a": {"x": "<y> & 'z'"}},
                                    "list": ["é", "\"quoted\"", "line\nbreak", "tab\there"],
                                    "empty": {},
                                    "none": [],
                                },
                                ensure_ascii=False,
                            ),
                        ),
                        call("call_1", "now", "{}"),
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "content": '{"rain": true, "mm": 2.5}'},
                {"role": "tool", "tool_call_id": "call_1", "content": "12:00"},
                {"role": "assistant", "content": "It rains. One more look.", "tool_calls": [call("call_2", "now", '{"zone": "UTC"}')]},
                {"role": "tool", "tool_call_id": "call_2", "content": "12:01"},
                {"role": "user", "content": "Thanks. And tomorrow?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [call("call_3", "weather", {"town": "Zürich", "days": 3, "detail": False})],
                },
                {"role": "tool", "tool_call_id": "call_3", "content": "sun"},
            ],
            "chat_template_kwargs": {"enable_thinking": False},
        },
    ),
    (
        "ends with an assistant message",
        {
            "messages": [{"role": "user", "content": "Count."}, {"role": "assistant", "content": "One, two"}],
            "chat_template_kwargs": {"enable_thinking": False},
        },
    ),
]


def reference_messages(messages):
    """The messages as mlx-lm's server leaves them for the template."""
    from mlx_lm.server import process_message_content

    messages = copy.deepcopy(messages)
    process_message_content(messages)
    return messages


def make(directory):
    from transformers import PreTrainedTokenizerFast

    directory = Path(directory)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(directory / "tokenizer.json"),
        chat_template=(directory / "chat_template.jinja").read_text(),
    )
    cases = []
    for name, request in CASES:
        # the body as text: the order of the keys is part of what is checked
        body = json.dumps(request, ensure_ascii=False)
        request = json.loads(body)
        text = tokenizer.apply_chat_template(
            reference_messages(request["messages"]),
            tools=request.get("tools"),
            tokenize=False,
            add_generation_prompt=True,
            **request.get("chat_template_kwargs", {}),
        )
        cases.append({"name": name, "body": body, "text": text})
    import mlx_lm
    import transformers

    out = {"made_with": {"transformers": transformers.__version__, "mlx-lm": mlx_lm.__version__}, "cases": cases}
    (directory / "reference.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(cases)} cases written to {directory / 'reference.json'}")


def ids_of(encoded):
    """The token ids of what `apply_chat_template` returned."""
    if hasattr(encoded, "keys") and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    return [int(token) for token in encoded]


def compare(args):
    from mlx_lm.tokenizer_utils import load as load_tokenizer

    tokenizer = load_tokenizer(Path(args.model))
    report = {"requests": 0, "equal": 0, "prompt_tokens": 0, "different": [], "files": []}
    for path in args.prompts:
        prompts = json.loads(Path(path).read_text())
        report["files"].append({"file": Path(path).name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()})
        longest = 0
        for prompt in prompts:
            # the fields of benchmark.py's payload that reach the template
            kwargs = {"enable_thinking": False}
            body = {"messages": prompt["messages"], "chat_template_kwargs": kwargs}
            request = urllib.request.Request(
                f"{args.server}/tokenize",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                ours = json.loads(response.read())["tokens"]
            theirs = ids_of(
                tokenizer.apply_chat_template(
                    reference_messages(prompt["messages"]), tools=None, add_generation_prompt=True, **kwargs
                )
            )
            report["requests"] += 1
            report["prompt_tokens"] += len(theirs)
            longest = max(longest, len(theirs))
            if ours == theirs:
                report["equal"] += 1
                continue
            at = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
            report["different"].append(
                {
                    "name": prompt["name"],
                    "tokens": [len(ours), len(theirs)],
                    "first_difference": at,
                    "server": tokenizer.decode(ours[max(at - 8, 0) : at + 8]),
                    "reference": tokenizer.decode(theirs[max(at - 8, 0) : at + 8]),
                }
            )
        report["files"][-1].update(requests=len(prompts), longest_prompt_tokens=longest)
    import mlx_lm
    import transformers

    report["reference"] = {"transformers": transformers.__version__, "mlx-lm": mlx_lm.__version__}
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text if report["different"] else json.dumps({k: v for k, v in report.items() if k != "different"}, indent=1))
    print(f"{report['equal']} of {report['requests']} prompts equal token for token")
    return 0 if report["equal"] == report["requests"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("make")
    making.add_argument("directory")
    comparing = commands.add_parser("compare")
    comparing.add_argument("--model", required=True)
    comparing.add_argument("--server", default="http://127.0.0.1:8080")
    comparing.add_argument("--prompts", action="append", required=True)
    comparing.add_argument("--out")
    args = parser.parse_args()
    if args.command == "make":
        make(args.directory)
        return 0
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
