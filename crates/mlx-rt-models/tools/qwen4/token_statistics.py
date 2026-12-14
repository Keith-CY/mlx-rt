"""Two statistics of text under a Qwen4 checkpoint's tokenizer, for decisions about the port.

1. How much of the text a frequency-ranked shortlist of the vocabulary covers (a short output
   layer for draft tokens): ranked on one half of the texts and measured on the other, ranked on
   every domain but one and measured on that one, and with the tokens of a text's first half
   added to the shortlist.
2. How often the rows of the n-gram table repeat (a row cache in front of the table on disk):
   within a prompt, over a stream of texts with a direct-mapped cache of several sizes, and in
   the second half of a text.

    python token_statistics.py <checkpoint directory> <texts.jsonl> [<rows file>]

With a third argument the row numbers of the stream of texts are written there, 16 a token, as
64-bit numbers: what `ngram_rows_bench simulate` reads.

The checkpoint directory has `tiktoken.model` and `tokenizer_config.json`. Each line of the texts
is `{"d": <domain>, "k": <kind>, "t": <text>}`. Needs `tiktoken` and `numpy`. The row numbers use
the hash of the model with its default seed; they were not compared with a reference here, and
the statistics do not depend on them being the model's own.
"""
import json, sys, hashlib, collections, base64, random
import numpy as np, tiktoken
from tiktoken.load import load_tiktoken_bpe
model, corpus = sys.argv[1], sys.argv[2]
PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)" r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+" r"|\p{N}" r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*" r"|\s*[\r\n]+" r"|\s+(?!\S)" r"|\s+")
ranks = load_tiktoken_bpe(model + "/tiktoken.model")
known = {int(k): v["content"] for k, v in json.load(open(model + "/tokenizer_config.json")).get("added_tokens_decoder", {}).items()}
first = len(ranks)
special = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + 276)}
enc = tiktoken.Encoding(name="q4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=special)
assert enc.n_vocab == 248320, enc.n_vocab
EOS = 248044
print("base tokens", first, "longest token bytes", max(len(k) for k in ranks))

def lang(t):
    cjk = sum(1 for ch in t if "一" <= ch <= "鿿" or "぀" <= ch <= "ヿ")
    asc = sum(1 for ch in t if ch.isascii() and ch.isalpha())
    n = max(1, sum(1 for ch in t if not ch.isspace()))
    if cjk / n >= 0.3: return "zh"
    if cjk / n < 0.02 and asc / n >= 0.5: return "en"
    return "mixed"

docs = []
for l in open(corpus):
    r = json.loads(l)
    ids = enc.encode(r["t"], disallowed_special=())
    half = hashlib.sha1(r["t"].encode()).digest()[0] & 1
    docs.append((r["d"], r["k"], lang(r["t"]), half, np.array(ids, dtype=np.int64), len(r["t"])))
tok = sum(len(d[4]) for d in docs); ch = sum(d[5] for d in docs)
print(f"{len(docs)} texts, {ch} characters, {tok} tokens, {ch/tok:.2f} characters a token")
for name, idx in (("language", 2), ("kind", 1), ("domain", 0)):
    c = collections.Counter()
    for d in docs: c[d[idx]] += len(d[4])
    print(name, {k: v for k, v in c.most_common()})
allc = collections.Counter()
for d in docs: allc.update(d[4].tolist())
print("distinct tokens in all the text", len(allc))

def rank(ds):
    c = collections.Counter()
    for d in ds: c.update(d[4].tolist())
    return [t for t, _ in c.most_common()], c
def coverage(order, ds, sizes=(4096, 16384, 32768, 65536)):
    pos = np.full(248320, 1 << 30, dtype=np.int64)
    pos[np.array(order, dtype=np.int64)] = np.arange(len(order))
    allp = np.concatenate([pos[d[4]] for d in ds]) if ds else np.array([], dtype=np.int64)
    return [float((allp < s).mean()) if len(allp) else float("nan") for s in sizes], len(allp)
def show(label, order, ds):
    cov, n = coverage(order, ds)
    print(f"| {label} | {n} | {len(order)} | " + " | ".join(f"{100*c:.2f} %" for c in cov) + " |")

print("\n## coverage: ranked on one half of the texts, measured on the other")
print("| measured on | tokens | distinct tokens ranked | 4,096 | 16,384 | 32,768 | 65,536 |")
A = [d for d in docs if d[3] == 0]; B = [d for d in docs if d[3] == 1]
order, cnt = rank(A)
show("all", order, B)
for lg in ("zh", "en", "mixed"): show(lg, order, [d for d in B if d[2] == lg])
for k in ("set", "out"): show("kind " + k, order, [d for d in B if d[1] == k])
order2, _ = rank(B); show("all (halves swapped)", order2, A)
cs = np.cumsum(sorted(cnt.values(), reverse=True)) / sum(cnt.values())
for q in (0.9, 0.99, 0.999): print(f"rows for {q:.1%} of the ranking half itself: {int(np.searchsorted(cs, q)) + 1}")
# how many rows until the measured half is covered to x
pos = np.full(248320, 1 << 30, dtype=np.int64); pos[np.array(order)] = np.arange(len(order))
allp = np.sort(np.concatenate([pos[d[4]] for d in B]))
print("never seen in the ranking half:", f"{100*float((allp == 1 << 30).mean()):.2f} % of measured tokens")

print("\n## coverage: ranked on every domain but one, measured on that one")
print("| measured on | tokens | distinct tokens ranked | 4,096 | 16,384 | 32,768 | 65,536 |")
by_domain = collections.Counter()
for d in docs: by_domain[d[0]] += len(d[4])
for dom in [k for k, v in by_domain.most_common() if v >= 30000]:
    o, _ = rank([d for d in docs if d[0] != dom]); show(dom, o, [d for d in docs if d[0] == dom])

print("\n## coverage of the second half of a text by the shortlist plus the tokens of its first half")
print("| shortlist | tokens | shortlist alone | with the first half's tokens |")
for size in (4096, 16384, 32768):
    short = set(order[:size]); a = b = n = 0
    for d in B:
        x = d[4].tolist()
        if len(x) < 200: continue
        h = len(x) // 2; seen = set(x[:h])
        for t in x[h:]:
            n += 1; s = t in short; a += s; b += s or t in seen
    print(f"| {size} | {n} | {100*a/n:.2f} % | {100*b/n:.2f} % |")

# ---- n-gram rows
M64 = (1 << 64) - 1
def splitmix(v):
    v = (v + 0x9E3779B97F4A7C15) & M64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M64
    return v ^ (v >> 31)
bound = max(1, ((1 << 63) - 1) // 248320 // 2)
MUL = [2 * (splitmix((1234 + 0x9E3779B97F4A7C15 * (i + 1)) & M64) % bound) + 1 for i in range(3)]
def isprime(n):
    if n < 2: return False
    i = 2
    while i * i <= n:
        if n % i == 0: return False
        i += 1
    return True
primes = []; n = 10_000_000 - 1
while len(primes) < 16:
    n += 1
    while not isprime(n): n += 1
    primes.append(n)
offs = np.cumsum([0] + primes[:-1]).astype(np.uint64)
total = (sum(primes) + 511) // 512 * 512
print("\n## n-gram rows\nrows of the table by the configuration:", total, "= 128 x", total // 128)
def rows_of(x):  # one sequence, starting after an end of sequence
    x = x.astype(np.uint64)
    c1 = np.concatenate([[EOS], x[:-1]]).astype(np.uint64)
    c2 = np.concatenate([[EOS, EOS], x[:-2]]).astype(np.uint64)[: len(x)]
    c2 = np.where(c1 == EOS, np.uint64(EOS), c2)
    m2 = (x * np.uint64(MUL[0])) ^ (c1 * np.uint64(MUL[1]))
    m3 = m2 ^ (c2 * np.uint64(MUL[2]))
    out = np.empty((len(x), 16), dtype=np.uint64)
    for h in range(16):
        out[:, h] = (m2 if h < 8 else m3) % np.uint64(primes[h]) + offs[h]
    return out
random.seed(7)
order_docs = list(range(len(docs))); random.shuffle(order_docs)
per_doc = [rows_of(docs[i][4]) for i in order_docs if len(docs[i][4])]
stream = np.concatenate(per_doc).reshape(-1)
print("stream:", len(stream) // 16, "tokens,", len(stream), "rows asked,", len(np.unique(stream)), "distinct")
if len(sys.argv) > 3: stream.astype("<u8").tofile(sys.argv[3])
print("\n| prompt of | prompts | rows asked | distinct | repeats within the prompt |")
flat = np.concatenate(per_doc)
for size in (256, 1024, 4096, 16384):
    k = len(flat) // size; r = []
    for j in range(min(k, 200)):
        w = flat[j * size:(j + 1) * size].reshape(-1); r.append(1 - len(np.unique(w)) / len(w))
    print(f"| {size} tokens | {len(r)} | {size*16} | {size*16*(1-np.mean(r)):.0f} | {100*np.mean(r):.1f} % (from {100*np.min(r):.1f} to {100*np.max(r):.1f}) |")
print("\n| row cache | bytes of rows | hits over the stream | hits, bigram heads | hits, trigram heads |")
head = np.tile(np.arange(16), len(stream) // 16)
def hits_unbounded(s):
    _, first_at = np.unique(s, return_index=True)
    h = np.ones(len(s), dtype=bool); h[first_at] = False; return h
def hits_direct(s, slots):
    slot = (s * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - int(np.log2(slots)))
    o = np.argsort(slot, kind="stable"); ss = slot[o]; si = s[o]
    h = np.zeros(len(s), dtype=bool)
    same = (ss[1:] == ss[:-1]) & (si[1:] == si[:-1]); h[o[1:]] = same; return h
for label, h in [("unbounded", hits_unbounded(stream))] + [(f"direct-mapped, 2^{b} rows", hits_direct(stream, 1 << b)) for b in (16, 18, 20, 21, 22)]:
    size = "-" if label == "unbounded" else f"{(1 << int(label.split('^')[1].split()[0])) * 80 / 2**20:.0f} MiB"
    print(f"| {label} | {size} | {100*h.mean():.1f} % | {100*h[head < 8].mean():.1f} % | {100*h[head >= 8].mean():.1f} % |")
# decode: the second half of a text, with a cache that has seen (a) only its first half (b) all earlier texts too
a = b = n = 0; seen_all = set()
for r in per_doc:
    if len(r) < 200:
        seen_all.update(r.reshape(-1).tolist()); continue
    h = len(r) // 2; own = set(r[:h].reshape(-1).tolist()); seen_all |= own
    for row in r[h:].reshape(-1).tolist():
        n += 1; a += row in own; b += row in seen_all
        own.add(row); seen_all.add(row)
print(f"\nrows of the second half of a text ({n} rows): {100*a/n:.1f} % already read for this text; {100*b/n:.1f} % already read for this or an earlier text")
