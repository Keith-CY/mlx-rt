#!/usr/bin/env python3
"""Parse xctrace's metal-gpu-intervals export: (start ns, duration ns, channel) of each row, refs resolved,
then group the Compute rows into steps by gaps, and print per-step statistics."""
import re, sys, statistics as st

def rows(path):
    x = open(path).read()
    ids = {}
    out = []
    for r in x.split("<row>")[1:]:
        for m in re.finditer(r'<[\w-]+ id="(\d+)"[^>]*?>([^<]*)<', r):
            ids[m.group(1)] = m.group(2)
        vals = []
        for tag in ("start-time", "duration", "gpu-channel-name"):
            m = re.search(r"<%s (id=\"(\d+)\"[^>]*>([^<]*)</%s>|ref=\"(\d+)\"/>)" % (tag, tag), r)
            if m.group(2):
                ids[m.group(2)] = m.group(3); vals.append(m.group(3))
            else:
                vals.append(ids[m.group(4)])
        out.append((int(vals[0]), int(vals[1]), vals[2]))
    return out

def steps(rs, gap_ns):
    rs = sorted(r for r in rs if r[2] == "Compute")
    groups, cur, end = [], [], None
    for s, d, _ in rs:
        if cur and s - end > gap_ns:
            groups.append(cur); cur = []
        cur.append((s, d)); end = max(end or 0, s + d) if cur[:-1] else s + d
    if cur: groups.append(cur)
    return groups

if __name__ == "__main__":
    path = sys.argv[1]
    gap = float(sys.argv[2]) * 1e3 if len(sys.argv) > 2 else 200e3
    rs = rows(path)
    chans = {}
    for r in rs: chans[r[2]] = chans.get(r[2], 0) + 1
    print("channels", chans)
    comp = sorted(r for r in rs if r[2] == "Compute")
    print("compute rows", len(comp), "span s", (comp[-1][0] - comp[0][0]) / 1e9)
    busy = sum(d for _, d, _ in comp) / 1e9
    print("busy s", round(busy, 3))
    # gaps distribution
    gaps = [comp[i+1][0] - (comp[i][0] + comp[i][1]) for i in range(len(comp)-1)]
    for q in (50, 90, 99):
        print("gap p%d us" % q, round(sorted(gaps)[len(gaps)*q//100] / 1e3, 1))
    durs = sorted(d for _, d, _ in comp)
    print("dur p50/p90/max us", durs[len(durs)//2]/1e3, durs[len(durs)*9//10]/1e3, durs[-1]/1e3)

def dump(path, start=None, n=150):
    comp = sorted(r for r in rows(path) if r[2] == "Compute")
    i = start if start is not None else len(comp) // 2
    print(" ".join(str(round(d / 1e3)) for _, d, _ in comp[i:i + n]))

def positions(path, period=35, lo=1000e3):
    """Decode steps anchored at a submission over `lo` ns followed by two short ones; steps of
    exactly `period` submissions to the next anchor. Mean duration (us) at each position."""
    comp = sorted(r for r in rows(path) if r[2] == "Compute")
    d = [x[1] for x in comp]
    anchors = [i for i in range(len(d) - 2) if d[i] > lo and d[i + 1] < 150e3 and d[i + 2] < 60e3]
    good = [a for a, b in zip(anchors, anchors[1:]) if b - a == period]
    sums = [0.0] * period
    sq = [[] for _ in range(period)]
    for a in good:
        for k in range(period):
            sums[k] += d[a + k]
            sq[k].append(d[a + k])
    n = len(good)
    means = [s / n / 1e3 for s in sums]
    return n, len(anchors), means, sq

def steps_summary(path, lo=1000e3):
    """Anchors as in positions; the most common spacing; per-step GPU sum and wall (anchor to anchor)."""
    comp = sorted(r for r in rows(path) if r[2] == "Compute")
    d = [x[1] for x in comp]
    s = [x[0] for x in comp]
    anchors = [i for i in range(len(d) - 2) if d[i] > lo and d[i + 1] < 150e3 and d[i + 2] < 60e3]
    spacing = {}
    for a, b in zip(anchors, anchors[1:]):
        spacing[b - a] = spacing.get(b - a, 0) + 1
    period = max(spacing, key=spacing.get)
    good = [(a, b) for a, b in zip(anchors, anchors[1:]) if b - a == period]
    gpu = sorted(sum(d[a:b]) / 1e3 for a, b in good)
    wall = sorted((s[b] - s[a]) / 1e3 for a, b in good)
    gaps = sorted(((s[b] - s[a]) - sum(d[a:b])) / 1e3 for a, b in good)
    med = lambda v: v[len(v) // 2]
    mean = lambda v: sum(v) / len(v)
    print(f"{path}: spacing {dict(sorted(spacing.items(), key=lambda kv: -kv[1])[:4])} period {period} steps {len(good)}")
    print(f"  gpu per step mean {mean(gpu):.1f} med {med(gpu):.1f} us; wall mean {mean(wall):.1f} med {med(wall):.1f}; idle in step mean {mean(gaps):.1f}")
    return period, good, d

def aligned(path, head=6, group=4):
    period, good, d = steps_summary(path)
    n = len(good)
    groups = (period - head) // group
    tail = period - head - groups * group
    mh = [sum(d[a + k] for a, _ in good) / n / 1e3 for k in range(head)]
    mg = [sum(sum(d[a + head + g * group: a + head + (g + 1) * group]) for a, _ in good) / n / 1e3 for g in range(groups)]
    mt = sum(sum(d[a + head + groups * group: a + period]) for a, _ in good) / n / 1e3
    print("  head", [round(x, 1) for x in mh], "sum", round(sum(mh), 1))
    print("  groups", [round(x, 1) for x in mg], "sum", round(sum(mg), 1))
    print("  tail", round(mt, 1))

def odd_steps(path, lo=1000e3, show=4):
    comp = sorted(r for r in rows(path) if r[2] == "Compute")
    d = [x[1] for x in comp]
    s = [x[0] for x in comp]
    anchors = [i for i in range(len(d) - 2) if d[i] > lo and d[i + 1] < 150e3 and d[i + 2] < 60e3]
    spacing = {}
    for a, b in zip(anchors, anchors[1:]):
        spacing.setdefault(b - a, []).append((a, b))
    period = max(spacing, key=lambda k: len(spacing[k]))
    total_gpu = sum(d[anchors[0]:anchors[-1]]) / 1e3
    span = (s[anchors[-1]] - s[anchors[0]]) / 1e3
    print(f"{path}: anchors {anchors[0]}..{anchors[-1]}, gpu {total_gpu:.0f} us over {span:.0f} us")
    for k, v in sorted(spacing.items(), key=lambda kv: -len(kv[1])):
        g = sum(sum(d[a:b]) for a, b in v) / 1e3
        print(f"  spacing {k}: {len(v)} times, gpu {g:.0f} us in all, {g/len(v):.0f} each")
        if k != period:
            for a, b in v[:show]:
                print("     ", [round(x / 1e3) for x in d[a:b]][:60])

def idle(path, big=100e3, show=12):
    comp = sorted(r for r in rows(path) if r[2] == "Compute")
    gaps = []
    for i in range(len(comp) - 1):
        g = comp[i + 1][0] - (comp[i][0] + comp[i][1])
        gaps.append((g, i))
    tot = sum(g for g, _ in gaps if g > 0)
    bigs = [(g, i) for g, i in gaps if g > big]
    span = comp[-1][0] + comp[-1][1] - comp[0][0]
    print(f"{path}: span {span/1e6:.0f} ms, idle {tot/1e6:.1f} ms in {len(gaps)} gaps; over {big/1e3:.0f} us: {len(bigs)} gaps, {sum(g for g,_ in bigs)/1e6:.1f} ms")
    hist = {}
    for g, _ in gaps:
        b = 0 if g < 5e3 else 1 if g < 20e3 else 2 if g < 100e3 else 3 if g < 1e6 else 4
        hist[b] = hist.get(b, 0) + g
    print("  idle by gap size (<5us, <20us, <100us, <1ms, more):", [round(hist.get(k, 0) / 1e6, 1) for k in range(5)], "ms")
    for g, i in sorted(bigs, reverse=True)[:show]:
        ctx = [round(comp[j][1] / 1e3) for j in range(max(0, i - 4), min(len(comp), i + 5))]
        print(f"   gap {g/1e3:.0f} us after #{i}: around {ctx}")

def one_run(path, lo=1000e3, sep=20e6):
    """The submissions between the two longest idle gaps (over `sep` ns): one run of the harness."""
    comp = sorted(r for r in rows(path) if r[2] == "Compute")
    gaps = [(comp[i + 1][0] - (comp[i][0] + comp[i][1]), i) for i in range(len(comp) - 1)]
    cuts = sorted(i for g, i in gaps if g > sep)
    a, b = cuts[0] + 1, cuts[1] + 1
    run = comp[a:b]
    d = [x[1] for x in run]
    wall = (run[-1][0] + run[-1][1] - run[0][0]) / 1e6
    busy = sum(d) / 1e6
    anchors = [i for i in range(len(d) - 2) if d[i] > lo and d[i + 1] < 150e3 and d[i + 2] < 60e3]
    spacing = {}
    for x, y in zip(anchors, anchors[1:]):
        spacing[y - x] = spacing.get(y - x, 0) + 1
    period = max(spacing, key=spacing.get)
    dec = [(x, y) for x, y in zip(anchors, anchors[1:]) if y - x == period]
    dec_gpu = sum(sum(d[x:y]) for x, y in dec) / 1e6
    in_dec = set()
    for x, y in dec:
        in_dec.update(range(x, y))
    other = sum(d[i] for i in range(len(d)) if i not in in_dec) / 1e6
    print(f"{path}: one run {wall:.1f} ms wall, {busy:.1f} ms GPU ({len(run)} submissions); "
          f"{len(dec)} plain decode steps {dec_gpu:.1f} ms ({dec_gpu/len(dec)*1e3:.0f} us each); the rest {other:.1f} ms; idle {wall-busy:.1f} ms")

def all_runs(path, lo=1000e3, sep=20e6):
    """Every complete run between idle gaps over `sep` ns: wall, GPU, plain decode steps and the rest."""
    comp = sorted(r for r in rows(path) if r[2] == "Compute")
    gaps = [(comp[i + 1][0] - (comp[i][0] + comp[i][1]), i) for i in range(len(comp) - 1)]
    cuts = sorted(i for g, i in gaps if g > sep)
    out = []
    for c0, c1 in zip(cuts, cuts[1:]):
        run = comp[c0 + 1:c1 + 1]
        d = [x[1] for x in run]
        wall = (run[-1][0] + run[-1][1] - run[0][0]) / 1e6
        busy = sum(d) / 1e6
        anchors = [i for i in range(len(d) - 2) if d[i] > lo and d[i + 1] < 150e3 and d[i + 2] < 60e3]
        spacing = {}
        for x, y in zip(anchors, anchors[1:]):
            spacing[y - x] = spacing.get(y - x, 0) + 1
        period = max(spacing, key=spacing.get) if spacing else 0
        dec = [(x, y) for x, y in zip(anchors, anchors[1:]) if y - x == period]
        dec_gpu = sum(sum(d[x:y]) for x, y in dec) / 1e6
        in_dec = set()
        for x, y in dec:
            in_dec.update(range(x, y))
        other = [d[i] for i in range(len(d)) if i not in in_dec]
        out.append((wall, busy, len(dec), dec_gpu, sum(other) / 1e6, len(run), period))
        print(f"  run {wall:8.1f} ms wall, GPU {busy:8.1f}, idle {wall - busy:6.1f}; {len(dec)} plain decode steps "
              f"(period {period}) {dec_gpu:7.1f} ms, {dec_gpu / max(1, len(dec)) * 1e3:6.0f} us each; the rest {sum(other) / 1e6:7.1f} ms in {len(other)} submissions")
    return out

def group_positions(path, head=6, group=4):
    period, good, d = steps_summary(path)
    n = len(good)
    groups = (period - head) // group
    pos = [0.0] * group
    for a, _ in good:
        for g in range(groups):
            for k in range(group):
                pos[k] += d[a + head + g * group + k]
    print("  per position in a group (us):", [round(p / n / groups / 1e3, 1) for p in pos], "sum", round(sum(pos) / n / groups / 1e3, 1))
