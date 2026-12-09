"""Summarise the tensor layout of model repositories from their safetensors headers.

usage: python3 survey.py out_dir repo [repo ...]

For each repository: the revision, the parts of config.json that describe experts and
quantization, and every tensor name with its digits replaced by {n} ("pattern"), with the shapes,
element types and count of the tensors of that pattern. Only headers are read."""
import json, os, re, sys, collections
import hf

CONFIG_KEYS = re.compile(r"expert|moe|rout|top_k|model_type|architectures|quantiz|shared|dense|ffn|intermediate|hidden_size$|num_hidden_layers|n_layer|torch_dtype|dtype", re.I)

def pattern(name):
    return re.sub(r"(?<![A-Za-z_])\d+(?![A-Za-z_\d])", "{n}", name)

def pick_config(cfg, depth=0):
    out = {}
    for k, v in cfg.items():
        if k in ("quantization", "quantization_config"):
            out[k] = summarise_quant(v)
        elif isinstance(v, dict) and depth < 2:
            sub = pick_config(v, depth + 1)
            if sub: out[k] = sub
        elif CONFIG_KEYS.search(k) and not isinstance(v, (dict, list)) or (CONFIG_KEYS.search(k) and isinstance(v, list) and len(v) < 8):
            out[k] = v
    return out

def summarise_quant(q):
    """The default entry, and the per-layer entries counted by (pattern of path, entry)."""
    if not isinstance(q, dict): return q
    top = {k: v for k, v in q.items() if not isinstance(v, dict)}
    layers = collections.Counter()
    nested = {}
    for k, v in q.items():
        if isinstance(v, dict):
            if set(v) <= {"group_size", "bits", "mode", "global_scale", "quantize_input"}:
                layers[(pattern(k), json.dumps(v, sort_keys=True))] += 1
            else:
                nested[k] = v if len(json.dumps(v)) < 2000 else "(large)"
    out = dict(top)
    if layers:
        out["per_layer"] = [{"path": p, "entry": json.loads(e), "count": c} for (p, e), c in sorted(layers.items())]
    if nested: out["other"] = nested
    return out

def survey(repo, revision=None):
    meta = hf.info(repo, revision)
    rev = meta["sha"]
    files = {s["rfilename"]: s.get("size") for s in meta.get("siblings", [])}
    out = {"repo": repo, "revision": rev, "last_modified": meta.get("lastModified"),
           "base_model": (meta.get("cardData") or {}).get("base_model"),
           "tags": [t for t in meta.get("tags", []) if t in ("mlx", "safetensors", "gguf", "transformers")],
           "weight_bytes": sum(v or 0 for k, v in files.items() if k.endswith(".safetensors")), "errors": []}
    if "config.json" in files:
        try:
            cfg = json.loads(hf.text(repo, rev, "config.json"))
            out["config"] = pick_config(cfg)
        except Exception as e:
            out["errors"].append(f"config.json: {e}")
    st = sorted(k for k in files if k.endswith(".safetensors") and "/" not in k)
    # weights of the language model only: adapters and separately shipped towers are listed, not read
    main = [k for k in st if re.match(r"(model|weights)([-.].*)?\.safetensors$", k)] or st
    out["safetensors_files"] = len(st); out["files_read"] = len(main)
    out["other_safetensors"] = [k for k in st if k not in main][:10]
    pats = {}
    meta_seen = {}
    from concurrent.futures import ThreadPoolExecutor
    def one(f):
        try: return f, hf.header(repo, rev, f), None
        except Exception as e: return f, None, e
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, main))
    for f, h, e in results:
        if e is not None:
            out["errors"].append(f"{f}: {e}"); continue
        for k, v in (h.pop("__metadata__", None) or {}).items():
            if len(str(v)) < 200: meta_seen[k] = v
        for name, t in h.items():
            p = pats.setdefault(pattern(name), {"count": 0, "dtypes": set(), "shapes": collections.Counter()})
            p["count"] += 1; p["dtypes"].add(t["dtype"]); p["shapes"][json.dumps(t["shape"])] += 1
    out["metadata"] = meta_seen
    out["tensors"] = sum(p["count"] for p in pats.values())
    out["patterns"] = {k: {"count": v["count"], "dtypes": sorted(v["dtypes"]),
                           "shapes": [[json.loads(s), c] for s, c in v["shapes"].most_common(6)],
                           "distinct_shapes": len(v["shapes"])} for k, v in sorted(pats.items())}
    return out

if __name__ == "__main__":
    out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)
    for repo in sys.argv[2:]:
        revision = None
        if "@" in repo: repo, revision = repo.split("@")
        path = os.path.join(out_dir, repo.replace("/", "__") + ".json")
        if os.path.exists(path): print("have", repo); continue
        try:
            r = survey(repo, revision)
        except Exception as e:
            print("FAILED", repo, repr(e)); continue
        json.dump(r, open(path, "w"), indent=1, sort_keys=True)
        print("ok", repo, r["revision"][:10], r["tensors"], "tensors", len(r["patterns"]), "patterns", r["errors"])
