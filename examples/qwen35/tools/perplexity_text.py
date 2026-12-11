#!/usr/bin/env python3
"""The text `--bin perplexity` and tools/perplexity_mlx_lm.py score, as token ids.

    python perplexity_text.py text <test-00000-of-00001.parquet> <out.txt>       # needs pyarrow
    ref/bin/python perplexity_text.py tokens <out.txt> <model directory> <out.u32>  # needs mlx-lm

`text`: the WikiText-2 raw test split as the Hugging Face dataset `Salesforce/wikitext` publishes
it (`wikitext-2-raw-v1/test-00000-of-00001.parquet`, one row per line of the original files,
the blank lines as empty rows), as one text: the rows in order, an empty row as a blank line,
every article after the one before it. The file is read as data; nothing of the dataset's
repository is run.

`tokens`: the text through the model's tokenizer as mlx-lm loads it (`mlx_lm.utils.load_tokenizer`),
without special tokens, written as little-endian uint32, with a `.json` beside it saying what it
is.
"""
import hashlib
import json
import pathlib
import sys


def text(parquet, out):
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet).column("text").to_pylist()
    joined = "".join(row if row else "\n" for row in rows)
    pathlib.Path(out).write_text(joined, encoding="utf-8")
    print(len(rows), "rows,", len(joined), "characters, sha256", hashlib.sha256(joined.encode()).hexdigest())


def tokens(source, model, out):
    import mlx_lm
    import numpy as np
    from mlx_lm.utils import load_tokenizer

    data = pathlib.Path(source).read_text(encoding="utf-8")
    tokenizer = load_tokenizer(pathlib.Path(model))
    ids = tokenizer.encode(data, add_special_tokens=False)
    np.array(ids, dtype="<u4").tofile(out)
    about = {
        "text": pathlib.Path(source).name,
        "text_sha256": hashlib.sha256(data.encode()).hexdigest(),
        "characters": len(data),
        "tokenizer": f"{pathlib.Path(model).name}, mlx_lm.utils.load_tokenizer, mlx-lm {mlx_lm.__version__}",
        "special_tokens": False,
        "tokens": len(ids),
        "first": ids[:16],
        "decoded_start": tokenizer.decode(ids[:64]),
    }
    pathlib.Path(out + ".json").write_text(json.dumps(about, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(about, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "text":
        text(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 5 and sys.argv[1] == "tokens":
        tokens(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
