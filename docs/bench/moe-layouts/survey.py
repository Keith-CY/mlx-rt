"""Summarise the tensor layout of model repositories from their safetensors headers.

usage: python3 survey.py out_dir repo[@revision] [repo ...]

For each repository, one JSON file in out_dir with: the revision read; the parts of config.json
that describe experts and quantization; every tensor name with its numbers replaced by {n} (a
"pattern"), with the count, element types and most common shape of the tensors of that pattern; and for
every layer that has a `scales` tensor, whether its arrays agree with the packing that
config.json declares for its path (an entry of its own, or the default), by the rule the
library's loaders apply. Only listings, config.json and headers are read (hf.py). With
MOE_SURVEY_CACHE set to a directory, what was fetched is kept there and not fetched again."""
import collections, gzip, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor

import hf

CACHE = os.environ.get("MOE_SURVEY_CACHE")
CONFIG_KEYS = re.compile(
    r"expert|moe|rout|top_k|model_type|architectures|shared|dense|ffn|intermediate|hidden_size$|num_hidden_layers|n_layer|dtype",
    re.I,
)
ENTRY_KEYS = {"group_size", "bits", "mode", "global_scale", "quantize_input"}
MODES = {"affine": (64, 4), "mxfp4": (32, 4), "mxfp8": (32, 8), "nvfp4": (16, 4)}


def cached(key, fetch):
    if not CACHE:
        return fetch()
    path = os.path.join(CACHE, re.sub(r"[^A-Za-z0-9._-]", "_", key) + ".json.gz")
    if os.path.exists(path):
        return json.load(gzip.open(path, "rt"))
    value = fetch()
    os.makedirs(CACHE, exist_ok=True)
    json.dump(value, gzip.open(path + ".tmp", "wt"))
    os.replace(path + ".tmp", path)
    return value


def pattern(name):
    """The name with the numbers that count layers and experts replaced by {n}: a component that
    is a number, or `e`, `layer_`, `block_`, `shard_` or `expert_` and a number."""
    return re.sub(r"(?<![A-Za-z0-9_])((?:e|layer_|block_|shard_|expert_?)?)\d+(?![A-Za-z0-9_])", r"\1{n}", name)


def pick_config(cfg, depth=0):
    out = {}
    for k, v in cfg.items():
        if k in ("quantization", "quantization_config"):
            out[k] = summarise_quant(v)
        elif isinstance(v, dict):
            if depth < 2 and (sub := pick_config(v, depth + 1)):
                out[k] = sub
        elif CONFIG_KEYS.search(k) and (not isinstance(v, list) or len(v) < 8) and len(json.dumps(v)) < 300:
            out[k] = v
    return out


def summarise_quant(q):
    """The default entry, and the entries of layers counted by (pattern of path, entry)."""
    if not isinstance(q, dict):
        return q
    out = {k: v if not isinstance(v, list) or len(v) < 8 else f"({len(v)} items)"
           for k, v in q.items() if not isinstance(v, (dict, bool))}
    layers, other = collections.Counter(), []
    for flag in (True, False):
        if count := sum(1 for v in q.values() if v is flag):
            out["layers_given_as_" + str(flag).lower()] = count
    for k, v in q.items():
        if isinstance(v, dict):
            if set(v) <= ENTRY_KEYS:
                layers[(pattern(k), json.dumps(v, sort_keys=True))] += 1
            else:
                other.append(k)
    if layers:
        out["per_layer"] = [
            {"path": p, "entry": json.loads(e), "count": c} for (p, e), c in sorted(layers.items())
        ]
    if other:
        out["other_keys"] = other[:20]
    return out


def declared(quant, path):
    """The entry that applies to a layer's path and where it comes from."""
    if not isinstance(quant, dict):
        return None, "none"
    if isinstance(quant.get(path), dict):
        return quant[path], "layer"
    if quant.get(path) is False:
        return None, "layer, as not quantized"
    return {k: v for k, v in quant.items() if k in ENTRY_KEYS}, "default"


def check(entry, weight, scales, biases, global_scale):
    """Whether a layer's arrays can be what the entry says: the rule of the library's loaders."""
    if entry is None:
        return "no quantization declared"
    if entry.get("global_scale") and (entry.get("mode") or "affine") != "nvfp4":
        return "global_scale with a mode other than nvfp4"
    if entry.get("global_scale") and global_scale is None:
        return "global_scale declared, no such array"
    if global_scale is not None:
        # one float32 for each matrix of a stack packed as nvfp4
        if (entry.get("mode") or "affine") != "nvfp4" or len(weight["shape"]) < 3:
            return "global_scale on a layer that is not a stack packed as nvfp4"
        if global_scale["dtype"] != "F32" or global_scale["shape"] != weight["shape"][:-2]:
            return "global_scale of another shape or type"
    if entry.get("quantize_input"):
        return "quantize_input"
    mode = entry.get("mode") or "affine"
    if mode not in MODES:
        return f"mode {mode}"
    group, bits = entry.get("group_size") or MODES[mode][0], entry.get("bits") or MODES[mode][1]
    if mode != "affine" and (group, bits) != MODES[mode]:
        return f"{mode} with group {group} and {bits} bits"
    if weight["dtype"] != "U32":
        return f"weight of {weight['dtype']}"
    if (mode == "affine") == (scales["dtype"] == "U8"):
        return f"{mode} with scales of {scales['dtype']}"
    if (mode == "affine") != (biases is not None):
        return f"{mode} with{'' if biases else 'out'} biases"
    if weight["shape"][-1] * 32 != scales["shape"][-1] * group * bits:
        return f"rows disagree with group {group} and {bits} bits"
    return "ok"


def survey(repo, revision=None):
    meta = cached(f"info-{repo}-{revision}", lambda: hf.info(repo, revision))
    rev = meta["sha"]
    files = {s["rfilename"]: s.get("size") for s in meta.get("siblings", [])}
    out = {
        "repo": repo,
        "revision": rev,
        "last_modified": meta.get("lastModified"),
        "base_model": (meta.get("cardData") or {}).get("base_model"),
        "weight_bytes": sum(v or 0 for k, v in files.items() if k.endswith(".safetensors")),
        "errors": [],
    }
    quant = None
    if "config.json" in files:
        try:
            cfg = json.loads(cached(f"config-{repo}-{rev}", lambda: hf.text(repo, rev, "config.json")))
            out["config"] = pick_config(cfg)
            quant = cfg.get("quantization")
        except Exception as e:
            out["errors"].append(f"config.json: {e}")
    st = sorted(k for k in files if k.endswith(".safetensors") and "/" not in k)
    # the model's own weights; adapters and towers shipped beside them are listed, not read
    main = [k for k in st if re.match(r"(model|weights)([-.].*)?\.safetensors$", k)] or st
    out["safetensors_files"] = len(st)
    out["files_not_read"] = [k for k in st if k not in main][:10]
    out["other_weight_files"] = sorted(
        k for k in files if re.search(r"\.(npz|bin|gguf|pt|pth)$", k) and "/" not in k
    )[:10]

    # experts kept in files of their own, one per layer: the first is read, as a sample, and its
    # tensors are named `<file>:<tensor>`
    apart = sorted(k for k in files if re.match(r"experts/[^/]*\.safetensors$", k))
    out["expert_files"] = len(apart)
    main = main + apart[:1]

    def one(f):
        try:
            return f, cached(f"header-{repo}-{rev}-{f}", lambda: hf.header(repo, rev, f)), None
        except Exception as e:
            return f, None, e

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, main))
    tensors, metadata = {}, {}
    for f, h, e in results:
        if e is not None:
            out["errors"].append(f"{f}: {e}")
            continue
        for k, v in (h.pop("__metadata__", None) or {}).items():
            if len(str(v)) < 200:
                metadata[k] = v
        tensors.update({f"{f}:{k}": v for k, v in h.items()} if "/" in f else h)
    out["metadata"], out["tensors"], out["files_read"] = metadata, len(tensors), len(main)

    pats = {}
    for name, t in tensors.items():
        p = pats.setdefault(pattern(name), {"count": 0, "dtypes": set(), "shapes": collections.Counter()})
        p["count"] += 1
        p["dtypes"].add(t["dtype"])
        p["shapes"][json.dumps(t["shape"])] += 1
    # pattern: [tensors, element types, the most common shape, distinct shapes]
    out["patterns"] = {
        k: [v["count"], "/".join(sorted(v["dtypes"])), json.loads(v["shapes"].most_common(1)[0][0]), len(v["shapes"])]
        for k, v in sorted(pats.items())
    }

    packing = collections.Counter()
    for name, scales in tensors.items():
        if not name.endswith(".scales"):
            continue
        path = name[: -len(".scales")]
        weight = tensors.get(path + ".weight")
        if weight is None:
            packing[(pattern(path), "scales without weight", "none", "null", "")] += 1
            continue
        entry, source = declared(quant, path.rpartition(":")[2])
        verdict = check(entry, weight, scales, tensors.get(path + ".biases"), tensors.get(path + ".global_scale"))
        ratio = f"{weight['shape'][-1] * 32}/{scales['shape'][-1]}"
        key = (pattern(path), verdict, source, json.dumps(entry, sort_keys=True), f"{scales['dtype']} {len(weight['shape'])}d {ratio}")
        packing[key] += 1
    out["packing"] = [
        {"path": p, "verdict": v, "declared_by": s, "entry": json.loads(e), "arrays": a, "count": c}
        for (p, v, s, e, a), c in sorted(packing.items())
    ]
    return out


if __name__ == "__main__":
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    for repo in sys.argv[2:]:
        repo, _, revision = repo.partition("@")
        path = os.path.join(out_dir, repo.replace("/", "__") + ".json")
        if os.path.exists(path):
            continue
        try:
            r = survey(repo, revision or None)
        except Exception as e:
            print("FAILED", repo, repr(e), flush=True)
            continue
        open(path, "w").write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")
        bad = sum(p["count"] for p in r["packing"] if p["verdict"] != "ok")
        print("ok", repo, r["revision"][:10], r["tensors"], "tensors", bad, "packings not ok", r["errors"], flush=True)
