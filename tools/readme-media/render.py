#!/usr/bin/env python3
"""Draws the README's two animations from the recordings of record.py.

    render.py quickstart recordings/quickstart.json --out docs/media/quickstart.gif
    render.py short recordings/short-mlx-rt.json recordings/short-mlx-lm.json \
              --out docs/media/short-request.gif
    [--frames <dir>]   also writes key frames as PNG files

Of the runs in a recording, the one with the median time to first token is drawn (for `short`,
of each run's first short request, the one sent 2 s after the three clients start). Every piece
of an answer is drawn at the time it arrived in that run, to the nearest frame (frames are on a
grid of 20 ms, the shortest delay browsers keep). Commands are typed at a fixed pace; that is the
only time not taken from a recording. In `short`, the wait between the two servers' answers is
played faster, and the frames say so.

Needs Pillow and a monospaced font (Menlo, SF Mono or DejaVu Sans Mono).
"""

import argparse
import json
import pathlib
import statistics

from PIL import Image, ImageDraw, ImageFont

BG = (13, 17, 23)
PANE = (22, 27, 34)
TITLE = (33, 38, 45)
EDGE = (48, 54, 61)
FG = (201, 209, 217)
DIM = (125, 133, 144)
GREEN = (63, 185, 80)
AMBER = (227, 160, 8)
BLUE = (121, 192, 255)

FONTS = [
    ("/System/Library/Fonts/Menlo.ttc", 0, 1),
    ("/System/Library/Fonts/SFNSMono.ttf", 0, 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0, 0),
]
GRID = 2  # hundredths of a second between frames at most this fine


def font(size, bold=False):
    for path, regular, heavy in FONTS:
        if pathlib.Path(path).exists():
            return ImageFont.truetype(path, size, index=heavy if bold else regular)
    raise SystemExit("no monospaced font found: add one to FONTS")


def median_run(runs, key):
    """The run whose `key` is the median of the runs' (the lower middle of an even number)."""
    order = sorted(range(len(runs)), key=lambda i: key(runs[i]))
    return order[(len(order) - 1) // 2]


class Canvas:
    def __init__(self, width, height, size):
        self.image = Image.new("RGB", (width, height), BG)
        self.draw = ImageDraw.Draw(self.image)
        self.regular, self.bold = font(size), font(size, True)
        self.small = font(size - 3)
        self.advance = self.regular.getlength("M")
        self.line = round(size * 1.42)

    def text(self, x, y, text, colour=FG, face=None):
        self.draw.text((x, y), text, fill=colour, font=face or self.regular)

    def pane(self, box, title, note=None, note_colour=DIM):
        """A terminal window: returns where its text starts and how many columns it has."""
        x0, y0, x1, y1 = box
        bar = self.line + 8
        self.draw.rounded_rectangle(box, 9, fill=PANE, outline=EDGE)
        self.draw.rounded_rectangle((x0, y0, x1, y0 + bar), 9, fill=TITLE, outline=EDGE)
        self.draw.rectangle((x0 + 1, y0 + bar - 9, x1 - 1, y0 + bar), fill=TITLE)
        for i in range(3):
            cx = x0 + 18 + i * 18
            self.draw.ellipse((cx - 5, y0 + bar / 2 - 5, cx + 5, y0 + bar / 2 + 5), fill=EDGE)
        self.text(x0 + 76, y0 + 5, title, FG, self.bold)
        if note:
            self.text(x1 - 16 - self.small.getlength(note), y0 + 7, note, note_colour, self.small)
        return x0 + 16, y0 + bar + 10, int((x1 - x0 - 32) // self.advance)

    def lines(self, x, y, columns, spans, cursor=False):
        """Spans of (text, colour) wrapped at `columns` as a terminal wraps; returns the next y."""
        column = 0
        for text, colour in spans:
            for ch in text:
                if ch == "\n" or column == columns:
                    y += self.line
                    column = 0
                    if ch == "\n":
                        continue
                self.text(x + column * self.advance, y, ch, colour)
                column += 1
        if cursor:
            self.draw.rectangle((x + column * self.advance, y + 2, x + (column + 0.6) * self.advance, y + self.line - 6), fill=DIM)
        return y + self.line


def rows(columns, text):
    """How many terminal rows `text` takes."""
    count, column = 1, 0
    for ch in text:
        if ch == "\n" or column == columns:
            count, column = count + 1, 0
            if ch == "\n":
                continue
        column += 1
    return count


def shown(pieces, now):
    """The text of the pieces that had arrived `now` seconds after the request was sent."""
    return "".join(text for at, _, text in pieces if at <= now + GRID / 200)


def write(path, total, state_at, draw, frames_dir=None, key_frames=()):
    """One frame per change of `state_at(hundredths)`, each held until the next change."""
    states, starts = [], []
    for tick in range(0, total + 1, GRID):
        state = state_at(tick / 100)
        if not states or state != states[-1]:
            states.append(state)
            starts.append(tick)
    images = [draw(state) for state in states]
    durations = [(b - a) * 10 for a, b in zip(starts, starts[1:] + [total])]
    # one palette for every frame: the text's few colours and their blends with the backgrounds
    sample = Image.new("RGB", (images[0].width, images[0].height * 4))
    for i, image in enumerate(images[:: max(1, len(images) // 4)][:4]):
        sample.paste(image, (0, i * image.height))
    sample.paste(images[-1], (0, 3 * images[0].height))
    palette = sample.quantize(64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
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


# ---------------------------------------------------------------------------------------------
# the quick start


def quickstart(args):
    record = json.loads(pathlib.Path(args.recordings[0]).read_text())
    runs = record["runs"]
    used = median_run(runs, lambda run: run["first_token_s"])
    run = runs[used]
    print("time to first token, s:", [r["first_token_s"] for r in runs], "used: run", used + 1)
    listening_at, listening = next((at, text) for at, text in run["server_lines"] if " on http://" in text)
    pieces = [(at, field, text) for at, field, text in run["pieces"] if field == "content"]
    request = run["request"]
    extra = {k: v for k, v in request.items() if k not in ("messages", "max_tokens", "stream")}
    start = f"mlx-rt-serve --model ~/models/{record['model']}"
    curl = (
        f"curl -N http://127.0.0.1:{run['port']}/v1/chat/completions \\\n"
        "    -H 'Content-Type: application/json' -d '{\n"
        f'  "messages": {json.dumps(request["messages"])},\n'
        f'  "max_tokens": {request["max_tokens"]}, "stream": true'
        + "".join(f',\n  "{k}": {json.dumps(v)}' for k, v in extra.items())
        + "\n}'"
    )
    answer = "".join(text for _, _, text in pieces)
    tokens = run["usage"]["completion_tokens"]

    canvas = Canvas(1, 1, 19)
    width = 900
    columns = int((width - 32 - 32) // canvas.advance)
    top_rows = rows(columns, "$ " + start) + rows(columns, listening)
    bottom_rows = rows(columns, "$ " + curl) + 1 + rows(columns, answer)
    bar = canvas.line + 8
    top_height = bar + 10 + top_rows * canvas.line + 8
    bottom_height = bar + 10 + bottom_rows * canvas.line + 8
    height = 16 + top_height + 12 + bottom_height + 16

    # the film, in seconds: typing, the launch, the paste, the request, a hold
    per_key = 0.04
    typed_from = 0.4
    launched = typed_from + len(start) * per_key + 0.3
    pasted = launched + listening_at + 0.9
    sent = pasted + 1.0
    total = round((sent + pieces[-1][0] + 3.6) * 50) * 2

    def state_at(now):
        typed = min(len(start), max(0, int(round((now - typed_from) / per_key + 1e-6))))
        return (
            typed,
            now >= launched,
            now + GRID / 200 >= launched + listening_at,
            now >= pasted,
            now >= sent,
            shown(pieces, now - sent) if now >= sent else "",
        )

    def draw(state):
        typed, entered, up, has_curl, has_sent, text = state
        c = Canvas(width, height, 19)
        x, y, cols = c.pane((16, 16, width - 16, 16 + top_height), "server")
        y = c.lines(x, y, cols, [("$ ", GREEN), (start[:typed], FG)], cursor=not entered)
        if up:
            c.lines(x, y, cols, [(listening, DIM)])
        note, colour = None, DIM
        if text:
            note, colour = f"first token after {pieces[0][0]:.2f} s", GREEN
        if text == answer:
            note = f"first token after {pieces[0][0]:.2f} s, {tokens} tokens in {pieces[-1][0]:.2f} s"
        x, y, cols = c.pane((16, 28 + top_height, width - 16, height - 16), "client", note, colour)
        if not has_curl:
            c.lines(x, y, cols, [("$ ", GREEN)], cursor=up)
        else:
            y = c.lines(x, y, cols, [("$ ", GREEN), (curl, FG)], cursor=not has_sent)
            if has_sent:
                y = c.lines(x, y, cols, [("# the text of the stream's chunks, each shown when it arrived", DIM)])
                c.lines(x, y, cols, [(text, BLUE)], cursor=text != answer)
        return c.image

    for at, _, _ in pieces:  # every piece within 20 ms of when it arrived
        frame = next(t for t in range(0, total + 1, GRID) if (t / 100 - sent) + GRID / 200 >= at)
        assert abs(frame / 100 - sent - at) <= 0.02, (frame, at)
    write(
        pathlib.Path(args.out), total, state_at, draw, args.frames and pathlib.Path(args.frames),
        [("1-start", typed_from + 0.6), ("2-first-token", sent + pieces[0][0] + 0.02),
         ("3-mid-stream", sent + pieces[len(pieces) // 2][0]), ("4-end", total / 100 - 0.1)],
    )
    print(f"listening line after {listening_at:.2f} s; first token after {pieces[0][0]:.3f} s; "
          f"{tokens} tokens, the last after {pieces[-1][0]:.3f} s")


# ---------------------------------------------------------------------------------------------
# a short request behind long prompts


# what each pane's server is, beside its name
SERVERS = {"mlx-rt": "examples/serve", "mlx-lm": "python -m mlx_lm server"}


def short(args):
    records = [json.loads(pathlib.Path(p).read_text()) for p in args.recordings]
    sides = []
    for record in records:
        firsts = [run["short_requests"][0] for run in record["runs"]]
        used = median_run(firsts, lambda probe: probe["first_token_s"])
        print(f"{record['server']}: first short request's time to first token, s:",
              [p["first_token_s"] for p in firsts], "used: run", used + 1)
        for i, run in enumerate(record["runs"]):
            times = [p["first_token_s"] for p in run["short_requests"]]
            print(f"  run {i + 1}, all short requests: {times}; median {statistics.median(times):.3f}")
        probe = firsts[used]
        sides.append({
            "title": record["server"],
            "pieces": [(at, field, text) for at, field, text in probe["pieces"]],
            "sent_s": probe["sent_s"],
        })
    left, right = sides
    first_left, first_right = left["pieces"][0][0], right["pieces"][0][0]
    last = max(side["pieces"][-1][0] for side in sides)

    # the film: a lead-in before the request is sent, real time until the faster answer is whole,
    # the wait played faster, real time again from shortly before the slower answer starts to
    # its end, and the last frame held
    lead = 0.8
    cut_in = max(3.0, round(left["pieces"][-1][0] + 0.4, 1))
    cut_out = round(first_right - 0.6, 1)
    assert cut_out > cut_in + 1, "the two answers are too close for a fast-forward"
    end = round(last + 0.2, 1)
    hold = 2.5
    speed = next(s for s in (4, 8, 16, 32) if lead + cut_in + (cut_out - cut_in) / s + (end - cut_out) + hold <= 14.5)
    fast = (cut_out - cut_in) / speed
    total = round((lead + cut_in + fast + (end - cut_out) + hold) * 50) * 2

    def clock(now):
        """Seconds since the request was sent, and whether the film is playing fast."""
        now -= lead
        if now < 0:
            return None, False
        if now < cut_in:
            return now, False
        if now < cut_in + fast:
            return cut_in + (now - cut_in) * speed, True
        return min(end, cut_out + (now - cut_in - fast)), False

    def state_at(now):
        at, _ = clock(now)
        if at is None:
            return (None, False, "", "", int(now * 10 + 1e-6))
        # the clock that is drawn moves ten times a second
        drawn, playing_fast = clock(int(now * 10 + 1e-6) / 10)
        return (
            round(drawn, 1),
            playing_fast,
            shown(left["pieces"], at),
            shown(right["pieces"], at),
            int(min(now, total / 100 - hold) * 10 + 1e-6),
        )

    width, size = 1200, 21
    probe = Canvas(1, 1, size)
    answer_rows = max(rows(40, "".join(t for _, _, t in side["pieces"])) for side in sides)
    bar_y, top = 54, 98
    pane_height = probe.line + 8 + 10 + (3 + answer_rows) * probe.line + 10
    height = top + pane_height + 16

    def draw(state):
        at, playing_fast, text_left, text_right, tenths = state
        c = Canvas(width, height, size)
        c.text(20, 15, "A short request behind long prompts", FG, c.bold)
        label = "before the request" if at is None else f"{at:5.1f} s since it was sent"
        c.text(width - 20 - c.regular.getlength(label), 15, label, AMBER if playing_fast else FG)
        if playing_fast:
            badge = f"\u25b6\u25b6 \u00d7{speed} fast-forward"
            w = c.bold.getlength(badge)
            x1 = width - 20 - c.regular.getlength(label) - 24
            c.draw.rounded_rectangle((x1 - w - 20, 10, x1, 12 + c.line + 2), 7, fill=AMBER)
            c.text(x1 - w - 10, 15, badge, BG, c.bold)
        for i, (side, text, first) in enumerate(((left, text_left, first_left), (right, text_right, first_right))):
            x0 = 16 + i * (width - 16) // 2
            box = (x0, top, x0 + (width - 48) // 2, top + pane_height)
            x, y, cols = c.pane(box, side["title"], SERVERS.get(side["title"]))
            y = c.lines(x, y, cols, [("3 clients sending 8192-token prompts", DIM)])
            if at is None:
                continue
            y = c.lines(x, y, cols, [("> ", GREEN), ("short request (64-token prompt)", FG)])
            whole = "".join(t for _, _, t in side["pieces"])
            if text:
                y = c.lines(x, y, cols, [(f"first token after {first:.2f} s", GREEN)])
                c.lines(x, y, cols, [(text, BLUE)], cursor=text != whole)
            else:
                y = c.lines(x, y, cols, [(f"waiting for the first token  {at:.1f} s", AMBER)])
        # where the film is: real time, the part played faster, real time
        x0, x1 = 20, width - 20
        scale = (x1 - x0) / (total / 100 - hold)
        marks = [lead, lead + cut_in, lead + cut_in + fast, total / 100 - hold]
        c.draw.rectangle((x0, bar_y, x1, bar_y + 8), fill=TITLE)
        c.draw.rectangle((x0 + marks[1] * scale, bar_y, x0 + marks[2] * scale, bar_y + 8), fill=AMBER)
        c.draw.rectangle((x0 + tenths / 10 * scale - 2, bar_y - 5, x0 + tenths / 10 * scale + 2, bar_y + 13), fill=FG)
        c.text(x0 + marks[0] * scale, bar_y + 14, "real time", DIM, c.small)
        middle = f"\u00d7{speed}: {cut_in:.1f} s to {cut_out:.1f} s"
        c.text(x0 + (marks[1] + marks[2]) / 2 * scale - c.small.getlength(middle) / 2, bar_y + 14, middle, AMBER, c.small)
        c.text(x1 - c.small.getlength("real time"), bar_y + 14, "real time", DIM, c.small)
        return c.image

    for side in sides:  # every piece drawn falls in a part played in real time, within 20 ms
        for at, _, _ in side["pieces"]:
            assert at <= cut_in or at >= cut_out, at
            if at > end:
                continue
            ideal = lead + (at if at <= cut_in else cut_in + fast + at - cut_out)
            frame = next(t for t in range(0, total + 1, GRID) if t / 100 >= lead and at <= clock(t / 100)[0] + GRID / 200)
            assert abs(frame / 100 - ideal) <= 0.02, (frame, ideal)
    write(
        pathlib.Path(args.out), total, state_at, draw, args.frames and pathlib.Path(args.frames),
        [("1-start", lead + 0.1), ("2-first-token-left", lead + first_left + 0.03),
         ("3-fast-forward", lead + cut_in + fast / 2), ("4-end", total / 100 - 0.1)],
    )
    print(f"first token: {left['title']} {first_left:.3f} s, {right['title']} {first_right:.3f} s; "
          f"real time to {cut_in} s, x{speed} to {cut_out} s, real time to {end} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["quickstart", "short"])
    parser.add_argument("recordings", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", help="a directory for key frames as PNG files")
    args = parser.parse_args()
    (quickstart if args.what == "quickstart" else short)(args)


if __name__ == "__main__":
    main()
