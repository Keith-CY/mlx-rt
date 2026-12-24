#!/usr/bin/env python3
"""Draws the README's animations from the recordings of record.py.

    render.py short recordings/short-*.json --out docs/media/short-request.gif
    render.py quickstart recordings/quickstart-*.json --out docs/media/quickstart.gif
    render.py chat recordings/chat-*.json --out docs/media/qwen4.gif
    [--frames <dir>]   also writes key frames as PNG files

Every recording names its machine; an animation has a row or a column for each machine it is
given. Of the runs in a recording, the one with the median time to first token is drawn (for
`short`, of each run's first short request, the one sent 2 s after the three clients start).
Every piece of an answer is drawn at the time it arrived in that run, to the nearest frame
(frames are on a grid of 20 ms, the shortest delay browsers keep). Commands are typed at a fixed
pace; that is the only time not taken from a recording. In `short`, the long waits are played
faster, with the factor beside the clock.

Needs Pillow, Helvetica Neue (or Helvetica, or Arial) and Menlo (or SF Mono, or DejaVu Sans Mono).
"""

import argparse
import json
import pathlib
import statistics

from PIL import Image, ImageDraw, ImageFont

PAPER = (247, 247, 245)
INK = (17, 17, 17)
GREY = (124, 124, 120)
HAIR = (208, 208, 203)
RED = (227, 6, 19)

# (file, index of the regular, the medium and the bold face)
SANS = [
    ("/System/Library/Fonts/HelveticaNeue.ttc", 0, 10, 1),
    ("/System/Library/Fonts/Helvetica.ttc", 0, 1, 1),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", 0, 0, 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0, 0, 0),
]
MONO = [
    ("/System/Library/Fonts/Menlo.ttc", 0, 0, 1),
    ("/System/Library/Fonts/SFNSMono.ttf", 0, 0, 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0, 0, 0),
]
WEIGHTS = {"regular": 1, "medium": 2, "bold": 3}
GRID = 2  # hundredths of a second between frames at most this fine
WIDTH, MARGIN, GUTTER = 1200, 56, 24
COLUMN = (WIDTH - 2 * MARGIN - 11 * GUTTER) / 12
_fonts = {}


def face(family, size, weight="regular"):
    key = (id(family), size, weight)
    if key not in _fonts:
        for entry in family:
            if pathlib.Path(entry[0]).exists():
                _fonts[key] = ImageFont.truetype(entry[0], size, index=entry[WEIGHTS[weight]])
                break
        else:
            raise SystemExit("no font found: add one to SANS and MONO")
    return _fonts[key]


def sans(size, weight="regular"):
    return face(SANS, size, weight)


def mono(size, weight="regular"):
    return face(MONO, size, weight)


def column(index):
    """The left edge of one of the grid's twelve columns."""
    return round(MARGIN + index * (COLUMN + GUTTER))


def median_run(runs, key):
    """The run whose `key` is the median of the runs' (the lower middle of an even number)."""
    order = sorted(range(len(runs)), key=lambda i: key(runs[i]))
    return order[(len(order) - 1) // 2]


def machine(record):
    """`M3 Ultra 256 GB` of `Apple M3 Ultra 256 GB, macOS 26.4.1`."""
    return record["machine"].split(",")[0].removeprefix("Apple ").strip()


def shown(pieces, now):
    """How many of the pieces had arrived `now` seconds after the request was sent."""
    return sum(1 for at, _, _ in pieces if at <= now + GRID / 200)


def wrap(text, font, width):
    """`text` in lines no wider than `width`, broken at spaces: (start, end) of each line."""
    lines, start = [], 0
    for paragraph in text.split("\n"):
        end = start + len(paragraph)
        line = start
        while line < end:
            cut = end
            while font.getlength(text[line:cut]) > width:
                space = text.rfind(" ", line, cut)
                cut = space if space > line else cut - 1
            lines.append((line, cut))
            line = cut + (1 if cut < end and text[cut] == " " else 0)
        if start == end:
            lines.append((start, end))
        start = end + 1
    return lines


class Sheet:
    def __init__(self, height):
        self.image = Image.new("RGB", (WIDTH, height), PAPER)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, text, font, colour=INK, right=False):
        """Text with its top left corner (top right with `right`) at x, y; returns its width."""
        width = font.getlength(text)
        self.draw.text((x - width if right else x, y), text, fill=colour, font=font)
        return width

    def head(self, title, under, clock=None, mark=None, progress=None):
        """The title, the line under it, the clock at the right and the rule that fills."""
        self.text(MARGIN, 40, title, sans(34, "bold"))
        self.text(MARGIN, 86, under, sans(19), GREY)
        if clock is not None:
            width = self.text(WIDTH - MARGIN, 40, clock, sans(34, "bold"), right=True)
            if mark:
                self.text(WIDTH - MARGIN - width - 14, 50, mark, sans(24, "bold"), RED, right=True)
        self.rule(128, HAIR)
        if progress is not None:
            x = MARGIN + round((WIDTH - 2 * MARGIN) * min(1.0, max(0.0, progress)))
            self.draw.rectangle((MARGIN, 126, x, 129), fill=INK)

    def rule(self, y, colour=INK, x0=MARGIN, x1=WIDTH - MARGIN):
        self.draw.line((x0, y, x1, y), fill=colour, width=1)

    def figure(self, x, y, number, unit, colour, size=84):
        """A large number with its unit after it, smaller, on the same baseline."""
        big, small = sans(size, "bold"), sans(round(size * 0.4), "bold")
        width = self.text(x, y, number, big, colour)
        self.text(x + width + 8, y + big.getbbox("0")[3] - small.getbbox("0")[3], unit, small, colour)

    def lines(self, x, y, text, upto, font, leading, breaks, colour=INK):
        """The first `upto` characters of `text`, broken where the whole text breaks."""
        for start, end in breaks:
            if start >= upto and start > 0:
                break
            self.text(x, y, text[start:min(end, upto)], font, colour)
            y += leading
        return y


def write(path, total, state_at, draw, frames_dir=None, key_frames=()):
    """One frame per change of `state_at(seconds)`, each held until the next change."""
    states, starts = [], []
    for tick in range(0, total + 1, GRID):
        state = state_at(tick / 100)
        if not states or state != states[-1]:
            states.append(state)
            starts.append(tick)
    images, kept = [], []
    for state, start in zip(states, starts):  # a change of state that changes nothing drawn is no frame
        image = draw(state)
        if not images or image.tobytes() != images[-1].tobytes():
            images.append(image)
            kept.append(start)
    starts = kept
    durations = [(b - a) * 10 for a, b in zip(starts, starts[1:] + [total])]
    # one palette for every frame: the few colours and their blends with the ground
    picked = images[:: max(1, len(images) // 7)][:7] + [images[-1]]
    sample = Image.new("RGB", (images[0].width, images[0].height * len(picked)))
    for i, image in enumerate(picked):
        sample.paste(image, (0, i * image.height))
    palette = sample.quantize(48, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    indexed = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    path.parent.mkdir(parents=True, exist_ok=True)
    indexed[0].save(path, save_all=True, append_images=indexed[1:], duration=durations, loop=0, optimize=True, disposal=1)
    if frames_dir:
        frames_dir.mkdir(parents=True, exist_ok=True)
        written = Image.open(path)  # the key frames are read back from the file
        for name, at in key_frames:
            index = max(i for i, start in enumerate(starts) if start <= round(at * 100))
            for i in range(index + 1):
                written.seek(i)
            written.convert("RGB").save(frames_dir / f"{path.stem}-{name}.png")
    print(f"{path}: {len(images)} frames, {total / 100:.2f} s, {path.stat().st_size} bytes, {images[0].size}")


def by_machine(paths):
    """The recordings, those of the machine with the least memory first."""
    records = [json.loads(pathlib.Path(p).read_text()) for p in paths]
    memory = lambda record: int(machine(record).split()[-2])
    return sorted(records, key=memory)


# ---------------------------------------------------------------------------------------------
# a short request behind long prompts


def short(args):
    records = by_machine(args.recordings)
    rows = {}
    for record in records:
        firsts = [run["short_requests"][0] for run in record["runs"]]
        used = median_run(firsts, lambda probe: probe["first_token_s"])
        print(f"{machine(record)}, {record['server']}: first short request's time to first token, s:",
              [p["first_token_s"] for p in firsts], "used: run", used + 1)
        for i, run in enumerate(record["runs"]):
            times = [p["first_token_s"] for p in run["short_requests"]]
            print(f"  run {i + 1}, all short requests: {times}; median {statistics.median(times):.3f}")
        rows.setdefault(machine(record), {})[record["server"]] = firsts[used]["pieces"]
    servers = [s for s in ("mlx-rt", "mlx-lm", "mlx-swift-lm") if all(s in row for row in rows.values())]
    cells = [(name, server, rows[name][server]) for name in rows for server in servers]
    across = len(servers)
    model = records[0]["model"]

    # the film: a lead-in before the request is sent, then the request's seconds. Real time for
    # the first three seconds, while the first server's answers arrive and around every first token; the
    # stretches between, two seconds or longer, are played faster.
    lead, hold = 0.6, 2.4
    keep = [[0.0, 3.0]]
    for _, server, pieces in cells:
        for at, _, _ in pieces if server == servers[0] else pieces[:1]:
            keep.append([max(0.0, at - 0.5), at + 0.4])
    real = []
    for a, b in sorted(keep):
        if real and a - real[-1][1] < 2.0:
            real[-1][1] = max(real[-1][1], round(b, 1))
        else:
            real.append([round(a, 1), round(b, 1)])
    end = round(max(real[-1][1], max(pieces[-1][0] for _, _, pieces in cells) + 0.3), 1)
    if end > real[-1][1]:
        real.append([end, end])
    gaps = sum(b[0] - a[1] for a, b in zip(real, real[1:]))
    speed = next(s for s in (8, 16, 32) if lead + sum(b - a for a, b in real) + gaps / s + hold <= 14.9)
    spans, at = [], lead  # (film start, request start, request end, speed)
    for i, (a, b) in enumerate(real):
        if i:
            spans.append((at, real[i - 1][1], a, speed))
            at += (a - real[i - 1][1]) / speed
        spans.append((at, a, b, 1))
        at += b - a
    total = round((at + hold) * 50) * 2

    def clock(now):
        """Seconds since the request was sent, and whether the film is playing fast."""
        if now < lead:
            return None, False
        for start, a, b, rate in reversed(spans):
            if now >= start:
                return min(b, a + (now - start) * rate), rate > 1 and a + (now - start) * rate < b
        raise AssertionError(now)

    def state_at(now):
        at, _ = clock(now)
        tenth = int(now * 10 + 1e-6) / 10  # what is drawn as a number moves ten times a second
        drawn, fast = clock(tenth)
        counts = tuple(0 if at is None else shown(pieces, at) for _, _, pieces in cells)
        return (None if drawn is None else round(drawn, 1), fast, counts, int(min(now, total / 100 - hold) * 10 + 1e-6))

    row_height, top = 232, 186
    height = top + row_height * len(rows) + 8
    first_left = column(3) if across < 3 else MARGIN + 244
    lefts = {server: round(first_left + i * (WIDTH - MARGIN - first_left) / across) for i, server in enumerate(servers)}

    def draw(state):
        at, fast, counts, tenths = state
        sheet = Sheet(height)
        sheet.head(
            "A short request behind long prompts",
            f"{model}, three clients sending 8192-token prompts",
            "0.0 s" if at is None else f"{at:.1f} s",
            f"\u00d7{speed}" if fast else None,
            tenths / 10 / (total / 100 - hold),
        )
        sheet.text(column(0), 148, "First token after", sans(19), GREY)
        for server in servers:
            sheet.text(lefts[server], 146, server, sans(22, "bold"))
        for index, (name, server, pieces) in enumerate(cells):
            y = top + (index // across) * row_height
            if index % across == 0:
                sheet.rule(y - 6, INK if index == 0 else HAIR)
                sheet.text(column(0), y + 18, name, sans(26, "bold"))
            x, count, first = lefts[server], counts[index], pieces[0][0]
            if count:
                sheet.figure(x, y + 10, f"{first:.2f}", "s", RED if server == servers[0] else INK)
            else:
                sheet.figure(x, y + 10, f"{at or 0:.1f}", "s", GREY)
            for i in range(len(pieces)):  # a mark for each token of the answer
                sheet.draw.rectangle((x + i * 16, y + 124, x + i * 16 + 9, y + 146), fill=INK if i < count else HAIR)
            sheet.text(x, y + 160, f"{count} of {len(pieces)} tokens", sans(18), GREY)
        return sheet.image

    def film(at):
        return next(start + (at - a) / rate for start, a, b, rate in spans if a <= at <= b and rate == 1)

    for _, _, pieces in cells:  # a piece in a stretch played in real time is drawn within 20 ms
        for at, _, _ in pieces:
            if not any(a <= at <= b and rate == 1 for _, a, b, rate in spans):
                continue
            ideal = film(at)
            frame = next(t for t in range(0, total + 1, GRID) if t / 100 >= lead and at <= clock(t / 100)[0] + GRID / 200)
            assert abs(frame / 100 - ideal) <= 0.02, (frame, ideal)
    assert all(any(a <= pieces[0][0] <= b and rate == 1 for _, a, b, rate in spans) for _, _, pieces in cells)
    slowest = max((pieces[0][0] for _, _, pieces in cells))
    fastest = min((pieces[0][0] for _, _, pieces in cells))
    write(
        pathlib.Path(args.out), total, state_at, draw, args.frames and pathlib.Path(args.frames),
        [("1-start", lead + 0.1), ("2-first-token", film(fastest) + 0.2),
         ("3-faster", spans[1][0] + (spans[2][0] - spans[1][0]) / 2), ("4-end", total / 100 - 0.1)],
    )
    print("first token, s:", {f"{name}, {server}": pieces[0][0] for name, server, pieces in cells})
    print(f"real time in {real}, x{speed} between; the slowest first token after {slowest} s")


# ---------------------------------------------------------------------------------------------
# the quick start


def quickstart(args):
    records = by_machine(args.recordings)
    sides = []
    for record in records:
        runs = record["runs"]
        used = median_run(runs, lambda run: run["first_token_s"])
        run = runs[used]
        print(f"{machine(record)}: time to first token, s:", [r["first_token_s"] for r in runs],
              "ready, s:", [r["ready_s"] for r in runs], "used: run", used + 1)
        listening_at, listening = next((at, text) for at, text in run["server_lines"] if " on http://" in text)
        pieces = [(at, field, text) for at, field, text in run["pieces"] if field == "content"]
        sides.append({
            "name": machine(record),
            "listening_at": listening_at,
            "listening": "On " + listening.split(" (")[0].split(" on ")[1],
            "pieces": pieces,
            "answer": "".join(text for _, _, text in pieces),
            "tokens": run["usage"]["completion_tokens"],
            "run": run,
        })
        print(f"  listening line after {listening_at:.2f} s; first token after {pieces[0][0]:.3f} s; "
              f"{run['usage']['completion_tokens']} tokens, the last after {pieces[-1][0]:.3f} s")
    run, model = sides[0]["run"], records[0]["model"]
    request = run["request"]
    extra = {k: v for k, v in request.items() if k not in ("messages", "max_tokens", "stream")}
    start = f"mlx-rt-serve --model ~/models/{model}"
    curl = [
        f"curl -N http://127.0.0.1:{run['port']}/v1/chat/completions -H 'Content-Type: application/json' -d '{{",
        f'  "messages": {json.dumps(request["messages"])},',
        f'  "max_tokens": {request["max_tokens"]}, "stream": true' + ("," if extra else ""),
        *[f'  "{k}": {json.dumps(v)}' + ("," if i + 1 < len(extra) else "") for i, (k, v) in enumerate(extra.items())],
        "}'",
    ]

    # the film, in seconds: typing, the launch, the paste, the request, a hold
    per_key, typed_from = 0.04, 0.4
    launched = typed_from + len(start) * per_key + 0.3
    pasted = launched + max(side["listening_at"] for side in sides) + 0.9
    sent = pasted + 1.0
    total = round((sent + max(side["pieces"][-1][0] for side in sides) + 3.6) * 50) * 2

    def state_at(now):
        typed = min(len(start), max(0, int(round((now - typed_from) / per_key + 1e-6))))
        return (
            typed,
            now >= launched,
            tuple(now + GRID / 200 >= launched + side["listening_at"] for side in sides),
            now >= pasted,
            now >= sent,
            tuple(shown(side["pieces"], now - sent) if now >= sent else 0 for side in sides),
        )

    code, leading = mono(17), 26
    body, body_leading = mono(15), 22
    wide = (WIDTH - 2 * MARGIN - GUTTER * (len(sides) - 1)) // len(sides)
    text_width = min(wide - 40, 640)
    breaks = [wrap(side["answer"], body, text_width) for side in sides]
    below = 150 + (len(curl) + 1) * leading + 32
    height = below + 196 + max(len(b) for b in breaks) * body_leading + 36

    def draw(state):
        typed, entered, up, has_curl, has_sent, counts = state
        sheet = Sheet(height)
        sheet.head("Quick start", f"mlx-rt-serve, {model}")
        y = 150
        width = sheet.text(MARGIN, y, "$ ", code, GREY)
        typed_width = sheet.text(MARGIN + width, y, start[:typed], code)
        if not entered:
            sheet.draw.rectangle((MARGIN + width + typed_width + 1, y + 1, MARGIN + width + typed_width + 10, y + 20), fill=INK)
        y += leading + 6
        if has_curl:
            for i, line in enumerate(curl):
                x = MARGIN
                if i == 0:
                    x += sheet.text(MARGIN, y, "$ ", code, GREY)
                sheet.text(x, y, line, code)
                y += leading
        elif entered:
            sheet.text(MARGIN, y, "$ ", code, GREY)
        sheet.rule(below)
        for index, side in enumerate(sides):
            x = MARGIN + index * (wide + GUTTER)
            y = below + 20
            sheet.text(x, y, side["name"], sans(26, "bold"))
            if up[index]:
                sheet.text(x, y + 40, f"{side['listening']} after {side['listening_at']:.2f} s", sans(18), GREY)
            count, pieces = counts[index], side["pieces"]
            if count:
                sheet.figure(x, y + 78, f"{pieces[0][0]:.2f}", "s", RED, 64)
                note = "to the first token"
                if count == len(pieces):
                    note = f"to the first token, {side['tokens']} tokens in {pieces[-1][0]:.2f} s"
                sheet.text(x + 190, y + 104, note, sans(18), GREY)
            elif has_sent:
                sheet.figure(x, y + 78, "\u2013", "", HAIR, 64)
            upto = sum(len(text) for _, _, text in pieces[:count])
            sheet.lines(x, y + 164, side["answer"], upto, body, body_leading, breaks[index])
        return sheet.image

    for side in sides:  # every piece within 20 ms of when it arrived
        for at, _, _ in side["pieces"]:
            frame = next(t for t in range(0, total + 1, GRID) if (t / 100 - sent) + GRID / 200 >= at)
            assert abs(frame / 100 - sent - at) <= 0.02, (frame, at)
    middle = max(side["pieces"][len(side["pieces"]) // 2][0] for side in sides)
    write(
        pathlib.Path(args.out), total, state_at, draw, args.frames and pathlib.Path(args.frames),
        [("1-start", typed_from + 0.6), ("2-stream", sent + middle), ("3-end", total / 100 - 0.1)],
    )


# ---------------------------------------------------------------------------------------------
# one stream of a chat answer


def chat(args):
    records = by_machine(args.recordings)
    sides = []
    for record in records:
        runs = record["runs"]
        used = median_run(runs, lambda run: run["first_token_s"])
        run = runs[used]
        pieces = [(at, field, text) for at, field, text in run["pieces"] if field == "content"]
        print(f"{machine(record)}: time to first token, s:", [r["first_token_s"] for r in runs], "used: run", used + 1)
        for i, r in enumerate(runs):
            last, count = r["pieces"][-1][0], len(r["pieces"])
            print(f"  run {i + 1}: {count} pieces and {r['usage']['completion_tokens']} tokens in {last:.3f} s: "
                  f"{count / last:.1f} pieces/s, {r['usage']['completion_tokens'] / last:.1f} tokens/s")
        sides.append({"name": machine(record), "pieces": pieces, "answer": "".join(text for _, _, text in pieces)})
    model = records[0]["model"]
    question = records[0]["runs"][0]["request"]["messages"][-1]["content"]

    lead, hold = 0.8, 3.4
    end = max(side["pieces"][-1][0] for side in sides)
    total = round((lead + end + hold) * 50) * 2

    def state_at(now):
        at = now - lead
        tenth = int(now * 10 + 1e-6) / 10 - lead
        figures = []
        for side in sides:
            last = side["pieces"][-1][0]
            if at + GRID / 200 >= last:  # the answer is whole: what it came to
                figures.append((len(side["pieces"]), round(last, 2)))
            else:  # the pieces and the seconds at the last tenth
                figures.append((shown(side["pieces"], tenth) if tenth >= 0 else 0, round(max(0.0, tenth), 1)))
        counts = tuple(shown(side["pieces"], at) if at >= 0 else 0 for side in sides)
        return (None if at < 0 else round(min(max(0.0, tenth), end), 1), counts, tuple(figures), int(min(now, total / 100 - hold) * 10 + 1e-6))

    body, leading = sans(19), 27
    wide = (WIDTH - 2 * MARGIN - GUTTER * 2 * (len(sides) - 1)) // len(sides) if len(sides) > 1 else round(8 * COLUMN + 7 * GUTTER)
    breaks = [wrap(side["answer"], body, wide - 12) for side in sides]
    asked = wrap(question, sans(21, "medium"), WIDTH - 2 * MARGIN)
    below = 150 + len(asked) * 30 + 18
    height = below + 196 + max(len(b) for b in breaks) * leading + 30

    def draw(state):
        at, counts, figures, tenths = state
        sheet = Sheet(height)
        sheet.head(model, "mlx-rt-serve, one stream", "0.0 s" if at is None else f"{at:.1f} s", None,
                   tenths / 10 / (total / 100 - hold))
        sheet.lines(MARGIN, 150, question, len(question), sans(21, "medium"), 30, asked)
        sheet.rule(below)
        for index, side in enumerate(sides):
            x = MARGIN + index * (wide + 2 * GUTTER)
            y = below + 20
            sheet.text(x, y, side["name"], sans(26, "bold"))
            tokens, seconds = figures[index]
            whole = tokens == len(side["pieces"])
            if tokens and seconds > 0:
                sheet.figure(x, y + 44, f"{tokens / seconds:.0f}", "tokens/s", RED)
                sheet.text(x, y + 140, f"{tokens} tokens in {seconds:.2f} s" if whole else f"{tokens} tokens in {seconds:.1f} s", sans(18), GREY)
            else:
                sheet.figure(x, y + 44, "\u2013", "tokens/s", HAIR)
            upto = sum(len(text) for _, _, text in side["pieces"][:counts[index]])
            sheet.lines(x, y + 180, side["answer"], upto, body, leading, breaks[index])
        return sheet.image

    for side in sides:  # every piece within 20 ms of when it arrived
        for at, _, _ in side["pieces"]:
            frame = next(t for t in range(0, total + 1, GRID) if (t / 100 - lead) + GRID / 200 >= at)
            assert abs(frame / 100 - lead - at) <= 0.02, (frame, at)
    middle = min(side["pieces"][-1][0] for side in sides) * 0.6
    write(
        pathlib.Path(args.out), total, state_at, draw, args.frames and pathlib.Path(args.frames),
        [("1-start", lead + 0.02), ("2-stream", lead + middle), ("3-end", total / 100 - 0.1)],
    )
    for side in sides:
        last, count = side["pieces"][-1][0], len(side["pieces"])
        print(f"{side['name']}: first token after {side['pieces'][0][0]:.3f} s, {count} pieces in {last:.3f} s, {count / last:.1f} a second")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["short", "quickstart", "chat"])
    parser.add_argument("recordings", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", help="a directory for key frames as PNG files")
    args = parser.parse_args()
    {"short": short, "quickstart": quickstart, "chat": chat}[args.what](args)


if __name__ == "__main__":
    main()
