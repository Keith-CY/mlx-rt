"""One row per surveyed repository: how its expert matrices are laid out and packed, and what
reading them with the library takes.

usage: python3 table.py results.jsonl repos-published.txt > table.md

"What it takes" follows from the layout and from survey.py's check of each layer's arrays against
the packing config.json declares for it; no weights were loaded."""
import json, re, sys

TOWERS = re.compile(r"vision|visual|audio|speech|mtp|speculator|draft|aligner|engram|projector")
FLOATS = {"BF16", "F16", "F32"}


def expert_tensors(r):
    """layout -> (example name, shape, element types) of the tensors that hold expert matrices."""
    found = {}
    for p, (count, dtypes, shape, _) in r["patterns"].items():
        if TOWERS.search(p) or not re.search(r"expert|switch|moe|\.ffn\.|mlp\.(w|fc)\d", p):
            continue
        if re.search(r"\.(scales?|biases|bias)$|_bias$|_scale(s|_\d|_inv)?$|_shape$|global_scale|shared|gate\.|router|norm", p):
            continue
        short = re.sub(r"^.*?(layers|blocks|h)\.\{n\}\.", "", p)
        if re.search(r"(experts?\.|:e)\{n\}\.", p) and len(shape) == 2:
            layout = "one layer per expert"
        elif re.search(r"gate_up|input_linear", p) and len(shape) >= 3:
            layout = "stacked, gate and up in one array"
        elif len(shape) == 3:
            layout = "stacked"
        else:
            continue
        found.setdefault(layout, (short, shape, dtypes))
    return found


def packings(r, experts):
    out = {}
    for p in r.get("packing", []):
        is_expert = bool(re.search(r"expert|switch", p["path"])) and "shared" not in p["path"]
        if TOWERS.search(p["path"]) or is_expert != experts:
            continue
        e = p["entry"] or {}
        how = f"{e.get('mode') or 'affine'} {e.get('bits') or '-'}/{e.get('group_size') or '-'}" if p["entry"] else "undeclared"
        if e.get("global_scale"):
            how += " with a scale per expert"
        key = (how, p["verdict"])
        out[key] = out.get(key, 0) + p["count"]
    return out


def cell(p):
    if not p:
        return "plain"
    parts = sorted(p.items(), key=lambda kv: -kv[1])
    return ", ".join(f"{how} ×{n}" + ("" if v == "ok" else f" ({v})") for (how, v), n in parts)


def takes(r, found, ex, rest):
    """What reading the experts with the library takes."""
    types = {t for _, _, d in found.values() for t in d.split("/")}
    declared = all(v == "ok" for (_, v) in list(ex) + list(rest))
    steps = []
    if types - FLOATS - {"U32"}:
        return "the publisher's own packed format: the engine unpacks or repacks it"
    if "U32" in types and not ex and not r.get("packing"):
        return "packed, in a format of the converter's own"
    if "one layer per expert" in found:
        steps.append("`SwitchLinear::load_each`")
    if "stacked, gate and up in one array" in found and "U32" in found["stacked, gate and up in one array"][2]:
        steps.append("`SwitchLinear::load`, the two projections as one stack whose output the model halves")
    elif "stacked, gate and up in one array" in found:
        steps.append("`split`, then `SwitchLinear::new`")
    elif "stacked" in found and "one layer per expert" not in found:
        steps.append("`SwitchLinear::load`")
    if not declared:
        steps.append("with a `QuantizationConfig` built by hand: `config.json` declares the packing elsewhere")
    return ", ".join(steps)


published = set(open(sys.argv[2]).read().split()) if len(sys.argv) > 2 else set()
rows = []
for line in open(sys.argv[1]):
    r = json.loads(line)
    c = r.get("config") or {}
    kind = c.get("model_type") or (c.get("text_config") or {}).get("model_type") or "?"
    found = expert_tensors(r)
    if not found:
        continue
    ex, rest = packings(r, True), packings(r, False)
    fmt = "as published" if r["repo"] in published else "MLX conversion"
    layout = "; ".join(f"{k}: `{n}` {s} {d}" for k, (n, s, d) in sorted(found.items()))
    rows.append((kind, f"{r['repo']} @ `{r['revision'][:10]}`", fmt, layout, cell(ex), cell(rest), takes(r, found, ex, rest)))

print("| Architecture | Repository and revision | Kind | Expert matrices | Packing of the experts | Packing of the other layers | Reading the experts takes |")
print("|---|---|---|---|---|---|---|")
for row in sorted(rows, key=lambda row: (row[0].lower(), row[2] != "as published", row[1].lower())):
    print("| " + " | ".join(row) + " |")
