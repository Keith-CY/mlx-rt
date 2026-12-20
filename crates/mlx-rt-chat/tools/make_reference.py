"""Token ids as the reference gives them for a checkpoint that has `vocab.json` and `merges.txt`
and no `tokenizer.json`: Hugging Face transformers' `AutoTokenizer`, which builds the tokenizer
of the class `tokenizer_config.json` names. Needs transformers (which brings tokenizers).

  # the small checkpoints of the tests and their references: a vocabulary of the 256 bytes and
  # the merges learned from the lines below, once per tokenizer class
  python make_reference.py make ../tests/vocab-merges

  # the reference of a real checkpoint's directory (only its ids are written)
  python make_reference.py real <model directory> ../tests/vocab-merges/<name>.json
"""

import argparse
import json
import sys
from pathlib import Path

# what the merges of the small vocabulary are learned from
CORPUS = [
    "The quick brown fox jumps over the lazy dog, and the dog doesn't mind at all.",
    "It's the user's question that the assistant answers; the answer is the assistant's.",
    "In the beginning there was the word, and the word was with the tokenizer.",
    "for i in range(10):\n    print(i, i * 2)\n\n\nreturn x != y && !z;",
    "你好，世界。今天的天气怎么样？今天的天气很好，我们去公园吧。",
    "这是一个测试。测试的目的是检查分词器是否正确。",
    "日本語のテキストです。今日は天気がいいですね。",
    "한국어 텍스트입니다. 오늘 날씨가 좋습니다.",
    "Привет, мир! Сегодня хорошая погода.",
    "café, naïve, déjà vu, Zürich, São Paulo",
    "😀 😀 👍 👍🏽 🎉 🎉 🇯🇵",
    "1234567890 3.14159 2026-01-01 12:30:45",
]

# the texts whose ids are compared
TEXTS = [
    "Hello, world!",
    "The quick brown fox doesn't jump; it's 12345 o'clock.",
    "  leading and   runs of   spaces  ",
    "line one\nline two\r\n\r\nline three\n\n\n",
    "\ttabs\tand \t mixes \n ",
    "你好，世界。今天天气怎么样？",
    "日本語のテキストと한국어 텍스트",
    "emoji 😀👍🏽 👨\u200d👩\u200d👧\u200d👦 🇯🇵 done",
    "cafe\u0301 and caf\u00e9, the same once normalized",
    "Ａ fullwidth ｡ and a ﬁ ligature",
    "مرحبا بالعالم Привет мир",
    "x=1+2*3/4 && y!=z || !q; // comment",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
    'a<tool_call>{"x": 1}</tool_call>b',
    "x <left> y <right> z",
    "pre<word>post and <word> alone",
    "half a token <|im_end and <|endoftext|><|endoftext|>",
    "<café> written whole and <cafe\u0301> in two parts",
    "",
    " ",
    "\n",
]


# Texts whose ids alone are compared: the Python tokenizers' byte-level decoder takes the é of an
# added token for one byte, which is not UTF-8 by itself, and writes U+FFFD for it; the Rust
# crate writes the token's own text.
IDS_ONLY = {"<café> written whole and <cafe\u0301> in two parts"}


def added(content, special=True, lstrip=False, rstrip=False, single_word=False, normalized=False):
    return {
        "content": content,
        "lstrip": lstrip,
        "normalized": normalized,
        "rstrip": rstrip,
        "single_word": single_word,
        "special": special,
    }


# the added tokens of the small checkpoints, numbered after the vocabulary: every flag is set on
# one of them
QWEN2_ADDED = [
    added("<|endoftext|>"),
    added("<|im_start|>"),
    added("<|im_end|>"),
    added("<tool_call>", special=False),
    added("</tool_call>", special=False),
    added("<left>", lstrip=True),
    added("<right>", rstrip=True),
    added("<word>", special=False, single_word=True),
    added("<caf\u00e9>", special=False, normalized=True),
]
GPT2_ADDED = [added("<|endoftext|>"), added("<tool_call>", special=False)]

# directory, what tokenizer_config.json says
CHECKPOINTS = [
    ("qwen2", {"tokenizer_class": "Qwen2Tokenizer", "add_prefix_space": False, "eos_token": "<|im_end|>",
               "pad_token": "<|endoftext|>", "bos_token": None, "unk_token": None}, QWEN2_ADDED),
    ("gpt2", {"tokenizer_class": "GPT2Tokenizer", "add_prefix_space": False, "eos_token": "<|endoftext|>",
              "bos_token": "<|endoftext|>", "unk_token": "<|endoftext|>"}, GPT2_ADDED),
    ("gpt2-prefix-space", {"tokenizer_class": "GPT2Tokenizer", "add_prefix_space": True,
                           "eos_token": "<|endoftext|>", "bos_token": "<|endoftext|>",
                           "unk_token": "<|endoftext|>"}, GPT2_ADDED),
]


def versions():
    import tokenizers
    import transformers

    return {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__}


def reference(directory, texts):
    """The ids and the decoded text of each of `texts`, by the tokenizer AutoTokenizer builds."""
    from transformers import AutoTokenizer

    assert not (Path(directory) / "tokenizer.json").exists(), "the directory has a tokenizer.json"
    tokenizer = AutoTokenizer.from_pretrained(str(directory))
    cases = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        case = {"text": text, "ids": ids}
        if text not in IDS_ONLY:
            case["decoded"] = tokenizer.decode(ids, skip_special_tokens=True)
        cases.append(case)
    return {**versions(), "tokenizer_class": type(tokenizer).__name__, "cases": cases}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def train(merges):
    """A byte-level vocabulary: the 256 bytes and `merges` merges learned from CORPUS, cut as
    Qwen2's tokenizer cuts a text. Returns (vocab, the lines of merges.txt)."""
    import tempfile

    from tokenizers import Regex, Tokenizer, pre_tokenizers, trainers
    from tokenizers.models import BPE

    pattern = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    trainer = trainers.BpeTrainer(
        vocab_size=256 + merges,
        min_frequency=1,
        show_progress=False,
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
    )
    tokenizer.train_from_iterator(CORPUS * 3, trainer)
    with tempfile.TemporaryDirectory() as scratch:
        tokenizer.model.save(scratch)
        vocab = json.loads((Path(scratch) / "vocab.json").read_text(encoding="utf-8"))
        merged = (Path(scratch) / "merges.txt").read_text(encoding="utf-8")
    assert sorted(vocab.values()) == list(range(len(vocab)))
    return vocab, merged


def make(out):
    vocab, merged = train(160)
    for name, config, tokens in CHECKPOINTS:
        directory = Path(out) / name
        directory.mkdir(parents=True, exist_ok=True)
        ordered = dict(sorted(vocab.items(), key=lambda item: item[1]))
        (directory / "vocab.json").write_text(json.dumps(ordered, ensure_ascii=False) + "\n", encoding="utf-8")
        (directory / "merges.txt").write_text(merged, encoding="utf-8")
        decoder = {str(len(vocab) + i): token for i, token in enumerate(tokens)}
        write_json(directory / "tokenizer_config.json", {**config, "added_tokens_decoder": decoder})
        written = reference(directory, TEXTS)
        # the added tokens have the ids the file gives them
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(directory))
        for identifier, token in decoder.items():
            assert tokenizer.convert_tokens_to_ids(token["content"]) == int(identifier), token
        write_json(directory / "reference.json", written)
        print(f"{directory}: {len(vocab)} tokens, {len(tokens)} added, {len(written['cases'])} texts")


def real(directory, out):
    written = reference(directory, TEXTS)
    write_json(out, written)
    print(f"{out}: {len(written['cases'])} texts, {sum(len(case['ids']) for case in written['cases'])} ids")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("make").add_argument("out")
    for_real = commands.add_parser("real")
    for_real.add_argument("directory")
    for_real.add_argument("out")
    arguments = parser.parse_args()
    if arguments.command == "make":
        make(arguments.out)
    else:
        real(arguments.directory, arguments.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
