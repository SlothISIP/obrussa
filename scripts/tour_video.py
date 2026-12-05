#!/usr/bin/env python3
"""Turns a take filmed by scripts/tour.ps1 (obrussa-cad --tour) into a video.

    python scripts/tour_video.py build/intro-video/take3 -o build/intro-video/obrussa-intro.mp4
    python scripts/tour_video.py build/intro-video/take3 --stills 12.5,133.9      # frames of the video as PNG
    python scripts/tour_video.py build/intro-video/take3 --list                   # the captions, numbers filled in
    python scripts/tour_video.py build/intro-video/take3 --no-pointer -o plain.mp4 # the same video without the pointer
    python scripts/tour_video.py build/intro-video/take3 --gif clip.gif --cuts 9.3-17.6,18.9-20.8  # a short GIF

The video is the window as the take saw it, with four things added by this edit:

  - a caption of one or two lines in a band under the window, never on it;
  - a pointer. A tour presses the widgets themselves and no hand is on a mouse, so a take has no pointer in it.
    The edit draws one: it goes to where the next press lands or the next keys go in and rests there, and it
    waits in the 3D view while the camera moves (--no-pointer leaves it out);
  - a zoom on a part of the window (the screenplay's "view");
  - now and then a thin red box around a spot (the screenplay's "highlight").

What a caption says in numbers comes from the take: "{ref.field}" is the value the program showed at the step
with that ref (its HUD, its run table, its checks dock). A number a caption quotes outright is guarded by that
step's "expect" in the screenplay, which stops the tour if the program does not show it, or it is a number the
window does not show, and then the screenplay's "about" names the document it is from.

Time is the take's clock. A step the screenplay shortened ("show_ms") plays fast and the band says how fast;
every other step plays as long as it took. The video starts at the screenplay's {"op": "note", "begin": true}
(what comes before it, an empty window say, is left out), or at the take's start. --from, --to and --stills are
seconds of the video.

1920x1080 at the take's fps: the window (1920x960, filmed at twice that) on top, the band (120 px) below.

--gif writes an animated GIF in place of the video, for a page that shows pictures and plays no video: the window
without the band, 960 px wide, ten frames a second, 128 colours, the last frame held for two seconds before it
starts again. --cuts names the pieces of the video it plays one after the other (a wait cut out of the middle
leaves no mark when nothing moves across the cut). --view shows one fixed part of the window in place of the
screenplay's views.

Needs numpy, opencv-python, Pillow, and ffmpeg (--ffmpeg, or .deps/occt/Library/bin/ffmpeg.exe, or PATH).
"""
import argparse
import bisect
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
APP_W, APP_H = 1920, 960
BAND_H = H - APP_H

BAND_BG = (0, 0, 0)
INK = (240, 240, 240)
DIM = (140, 140, 140)
MARK = (226, 50, 44)

FULL = (0.0, 0.0, float(APP_W), float(APP_H))
CAPTION_PX, CAPTION_MAX_W = 31, 1560
POINTER_SCALE = 1.35  # of a 12x19 px arrow: a pointer a little larger than the system's, as it shows in a video
POINTER_MIN = 1.0  # and never smaller than the arrow itself, however small the picture (a GIF of the whole window)
GIF_COLORS = 128  # half of what a GIF may hold: the window has few colours, and the file is about a sixth smaller

# The arrow and the text beam, in px at scale 1, the hot spot at 0, 0.
ARROW = [(0.0, 0.0), (0.0, 16.5), (3.8, 12.8), (6.6, 19.2), (9.2, 18.1), (6.4, 11.8), (11.6, 11.8)]
BEAM = [((-3.0, -8.0), (3.0, -8.0)), ((0.0, -8.0), (0.0, 8.0)), ((-3.0, 8.0), (3.0, 8.0))]


def die(msg):
    sys.stderr.write("tour_video: " + msg + "\n")
    sys.exit(2)


def ease(x):
    """Cubic in and out, the camera's own curve in tour.cpp."""
    x = min(1.0, max(0.0, x))
    return 4 * x * x * x if x < 0.5 else 1 - pow(-2 * x + 2, 3) / 2


def reach(x):
    """How far a hand has gone at the share x of a reach: slow, fast, slow, with no jerk at either end."""
    x = min(1.0, max(0.0, x))
    return x * x * x * (10 - 15 * x + 6 * x * x)


def bgr(rgb):
    return (rgb[2], rgb[1], rgb[0])


def mix(a, b, k):
    return tuple(int(round(a[i] + (b[i] - a[i]) * k)) for i in range(3))


class Fonts:
    def __init__(self, regular, bold):
        for p in (regular, bold):
            if not os.path.exists(p):
                die("no font " + p)
        self.paths = {False: regular, True: bold}
        self.cache = {}
        self.blank = {}

    def get(self, size, bold=False):
        k = (int(size), bool(bold))
        if k not in self.cache:
            self.cache[k] = ImageFont.truetype(self.paths[k[1]], k[0])
        return self.cache[k]

    def width(self, text, size, bold=False):
        return self.get(size, bold).getlength(text)

    def missing(self, text, bold=False):
        """Characters the font draws as its missing-glyph box."""
        f = self.get(28, bold)

        def glyph(ch):
            im = Image.new("L", (64, 64), 0)
            ImageDraw.Draw(im).text((4, 4), ch, font=f, fill=255)
            return im.tobytes()

        if bold not in self.blank:
            self.blank[bold] = glyph("\uffff")
        return [ch for ch in sorted(set(text)) if not ch.isspace() and glyph(ch) == self.blank[bold]]


def box_down(rgba, ss):
    """An RGBA picture drawn at ss times its size, reduced with alpha weighed in (no dark fringe)."""
    f = rgba.astype(np.float32)
    al = f[:, :, 3:4]
    pm = np.concatenate([f[:, :, :3] * al, al], axis=2)
    h, w = rgba.shape[0] // ss, rgba.shape[1] // ss
    pm = pm[: h * ss, : w * ss].reshape(h, ss, w, ss, 4).mean(axis=(1, 3))
    a2 = pm[:, :, 3:4]
    rgb = np.where(a2 > 0, pm[:, :, :3] / np.maximum(a2, 1e-6), 0)
    out = np.concatenate([rgb, a2], axis=2)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def to_bgra(rgba):
    return np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]])


def blend(dst, spr, x, y, alpha=1.0):
    """A BGRA sprite onto a BGR picture at x, y."""
    if alpha <= 0:
        return
    h, w = spr.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    s = spr[y0 - y : y1 - y, x0 - x : x1 - x]
    a = s[:, :, 3:4].astype(np.float32) * (alpha / 255.0)
    roi = dst[y0:y1, x0:x1]
    roi[:] = np.clip(np.rint(roi * (1.0 - a) + s[:, :, :3] * a), 0, 255).astype(np.uint8)


def within(r, p):
    return r is not None and r[0] <= p[0] < r[0] + r[2] and r[1] <= p[1] < r[1] + r[3]


class Video:
    def __init__(self, take, fonts, pointer=True, canvas=(APP_W, APP_H), view=None):
        """`canvas` is the size the window's picture is made at (the video's 1920x960, or a GIF's). `view` is one
        fixed part of the window, shown in place of the screenplay's views."""
        self.dir = take
        self.cw, self.ch = canvas
        path = os.path.join(take, "timeline.json")
        if not os.path.exists(path):
            die("no timeline.json in " + take)
        with open(path, encoding="utf-8") as f:
            tl = json.load(f)
        if not tl.get("ok"):
            die("the take did not finish: " + str(tl.get("fail", "ok is false")))
        if tl["size"] != [APP_W, APP_H]:
            die("the take's window is %s, this lays out a %dx%d one" % (tl["size"], APP_W, APP_H))
        self.tl = tl
        self.fps = int(tl["fps"])
        self.dpr = float(tl["dpr"])
        self.end = float(tl["duration"])
        self.frames = tl["frames"]
        self.ft = [f["t"] for f in self.frames]
        if any(b < a for a, b in zip(self.ft, self.ft[1:])):
            die("the take's frames are not in time order")
        self.events = tl["events"]
        self.regions = tl.get("regions", {})
        self.by_ref = {}
        for e in self.events:
            if "ref" in e:
                if e["ref"] in self.by_ref:
                    die("two steps are called " + e["ref"])
                self.by_ref[e["ref"]] = e
        self.fonts = fonts
        self.sprites = {}
        self.src_key = None
        self.src_img = None
        self.base_key = None
        self.base_img = None
        self.band_key = None
        self.band_img = None
        self.warnings = []
        self._index()
        if view is not None:
            self.views, self.view_t = [(-1e18, 0.0, tuple(view), tuple(view))], [-1e18]
        self.moves = []
        self.home = None
        if pointer:
            self._plan_pointer()
        self.move_t = [m["t0"] for m in self.moves]

    # ---- the take's notes, in time ---------------------------------------------------------------------------

    def fill(self, text):
        """{ref.field} -> what the program showed at that step."""
        if not text:
            return text

        def one(m):
            ref, name = m.group(1), m.group(2)
            if ref not in self.by_ref:
                die("a caption names {%s.%s}, and no step is called %s" % (ref, name, ref))
            return self.field(self.by_ref[ref], ref, name)

        return re.sub(r"\{(\w+)\.(\w+)\}", one, text)

    def field(self, ev, ref, name):
        counts = ["parts", "ports", "runs", "draft", "stale", "ok", "failed"]
        if name in counts:
            m = re.search(
                r"Parts (\d+) · ports (\d+) · runs (\d+) \(draft (\d+) · stale (\d+) · verified (\d+) · failed (\d+)\)",
                ev.get("hud", ""),
            )
            if not m:
                die("{%s.%s}: that step's HUD is \"%s\"" % (ref, name, ev.get("hud", "")))
            return m.group(counts.index(name) + 1)
        if name in ("pred_n", "checks_n"):
            m = re.search(r"(\d+) predicates · (\d+) checks", ev.get("checks", ""))
            if not m:
                die("{%s.%s}: that step's checks line is \"%s\"" % (ref, name, ev.get("checks", "")))
            return m.group(1 if name == "pred_n" else 2)
        if name == "wall_s" and "wall_ms" in ev:
            return "%.1f" % (ev["wall_ms"] / 1000.0)
        if name == "len_m" and "len_mm" in ev:
            return "{:,.1f}".format(ev["len_mm"] / 1000.0)
        if name == "len_km" and "len_mm" in ev:
            return "%.1f" % (ev["len_mm"] / 1e6)
        if name == "bends" and "bends" in ev:
            return "%d" % round(ev["bends"])
        if name in ("hint", "pack") and name in ev:
            return str(ev[name])
        if name in ("x", "y", "z") and isinstance(ev.get("typed"), list) and len(ev["typed"]) == 3:
            return str(ev["typed"]["xyz".index(name)])
        die("{%s.%s}: that step has no such value" % (ref, name))

    def note_time(self, i, e):
        t = e["t"]
        if e.get("when") == "dialog":
            nxt = next((x for x in self.events[i + 1 :] if x["op"] == "dialog"), None)
            if nxt is None:
                die("a note waits for a dialog (\"when\": \"dialog\") and none comes after it")
            t = nxt["t"]
        return t + e.get("delay_ms", 0) / 1000.0

    def wrap(self, text):
        """A caption's lines: one if it fits the band's width, else two, cut at the space nearest its middle."""
        text = " ".join(text.split())
        if self.fonts.width(text, CAPTION_PX, True) <= CAPTION_MAX_W:
            return [text]
        cuts = [i for i, ch in enumerate(text) if ch == " "]
        if not cuts:
            die("this caption is one word wider than the band: " + text)
        i = min(cuts, key=lambda k: abs(k - len(text) / 2.0))
        lines = [text[:i], text[i + 1 :]]
        for row in lines:
            if self.fonts.width(row, CAPTION_PX, True) > CAPTION_MAX_W:
                die("this caption does not fit two lines of the band: " + text)
        return lines

    def _index(self):
        caps, views, self.highlights, self.fast = [], [], [], []
        self.t0 = 0.0
        begun = False
        for i, e in enumerate(self.events):
            op = e["op"]
            if op == "caption":
                caps.append((self.note_time(i, e), i, e))
            elif op == "view":
                r = e.get("rect")
                rect = FULL if not r else tuple(float(v) for v in r)
                if abs(rect[2] / rect[3] - APP_W / APP_H) > 1e-3:
                    die("a view of %s is not the window's shape (2:1)" % (r,))
                views.append((self.note_time(i, e), i, e.get("ms", 800) / 1000.0, rect))
            elif op == "highlight":
                r = e.get("rect")
                if not r or len(r) != 4 or r[2] <= 0 or r[3] <= 0:
                    die("highlight %d has no place: %s" % (i, {k: e[k] for k in e if k not in ("i", "t", "t_end")}))
                t0 = self.note_time(i, e)
                if "until" in e:
                    if e["until"] not in self.by_ref:
                        die("a highlight lasts until %s, and no step is called that" % e["until"])
                    t1 = self.by_ref[e["until"]]["t_end"] + e.get("ms", 400) / 1000.0
                else:
                    t1 = t0 + e.get("ms", 2000) / 1000.0
                self.highlights.append(dict(t0=t0, t1=t1, rect=[float(v) for v in r], id=i))
            elif op == "note" and e.get("begin") and not begun:
                self.t0, begun = float(e["t"]), True
            # A step shown in less time than it took: the band says how fast it plays.
            if "shown_ms" in e and e.get("wall_ms", 0) > e["shown_ms"] * 1.05:
                ratio = e["wall_ms"] / max(e["shown_ms"], 1e-6)
                label = self.fill(e.get("chip", ""))
                text = ("%s, %.1fx speed" % (label, ratio)) if label else "%.1fx speed" % ratio
                self.fast.append(dict(t0=e["t_end"] - e["shown_ms"] / 1000.0, t1=e["t_end"], text=text))
        self.duration = self.end - self.t0
        if self.duration <= 0:
            die("the video would begin at the take's end")

        # A caption is up for as long as it takes to read, or for its "ms", and no longer than until the next one;
        # "hold" keeps it until the next one. A caption with no text only ends the one before it.
        caps.sort(key=lambda c: (c[0], c[1]))
        self.captions = []
        for n, (t, i, e) in enumerate(caps):
            text = self.fill(e.get("text", ""))
            if not text:
                continue
            nxt = caps[n + 1][0] if n + 1 < len(caps) else self.end
            if e.get("hold"):
                t1 = nxt
            elif "ms" in e:
                t1 = min(nxt, t + e["ms"] / 1000.0)
            else:
                t1 = min(nxt, t + min(9.0, max(2.6, 1.7 + 0.062 * len(text))))
            self.captions.append(dict(t0=t, t1=t1, text=text, lines=self.wrap(text), id=i))
        self.cap_t = [c["t0"] for c in self.captions]

        views.sort(key=lambda v: (v[0], v[1]))
        self.views = []
        for t, _, dur, rect in views:
            self.views.append((t, dur, self.view_at(t), rect))
        self.view_t = [v[0] for v in self.views]

        # Every character the band shows must be in the font.
        text = "".join([c["text"] for c in self.captions] + [f["text"] for f in self.fast])
        gone = sorted(set(self.fonts.missing(text, False) + self.fonts.missing(text, True)))
        if gone:
            die("the font has no glyph for: " + " ".join("%s (U+%04X)" % (ch, ord(ch)) for ch in gone))

    def view_at(self, tau):
        i = bisect.bisect_right([v[0] for v in self.views], tau) - 1
        if i < 0:
            return FULL
        t, dur, a, b = self.views[i]
        k = 1.0 if dur <= 0 else ease((tau - t) / dur)
        return tuple(a[j] + (b[j] - a[j]) * k for j in range(4))

    def caption_at(self, tau):
        """(caption, how much of it shows 0..1)."""
        i = bisect.bisect_right(self.cap_t, tau) - 1
        if i < 0:
            return None, 0.0
        c = self.captions[i]
        if tau >= c["t1"]:
            return None, 0.0
        return c, min(1.0, (tau - c["t0"]) / 0.16, (c["t1"] - tau) / 0.22)

    def fast_at(self, tau):
        for f in self.fast:
            if f["t0"] <= tau < f["t1"]:
                return f
        return None

    # ---- the pointer -----------------------------------------------------------------------------------------

    def _plan_pointer(self):
        """Where the pointer is to be and when: at each press before it lands, at a text field before its keys go
        in, and in the 3D view while the camera moves (it waits there; a tour sets the camera itself, and no drag
        is drawn). Between two of those it rests, then leaves late and reaches as a hand does: longer for a far
        or a small target, quick off the mark and slow onto the target, a little off the straight line, and after
        a long reach a short second move that puts it right. The numbers that vary come from a fixed seed: a take
        gives the same pointer every time."""
        rnd = random.Random(20261204)
        R = self.regions
        fields = [R.get("nl_input")]
        stops = []

        def spot(r, fx, fy, jx, jy):
            return (r[0] + r[2] * fx + rnd.uniform(-jx, jx), r[1] + r[3] * fy + rnd.uniform(-jy, jy))

        # `size` is how much room the target leaves the hand: a row is easy to hit from the side, a check box is
        # not. `leave` is when the hand is free again: a button stays down for 0.2 s (tour.cpp), a row does not.
        for e in self.events:
            op, r = e["op"], e.get("rect")
            has = bool(r) and len(r) == 4 and r[2] > 0 and r[3] > 0
            if op == "type" and R.get("nl_input"):
                f = R["nl_input"]
                at = (f[0] + rnd.uniform(150.0, 430.0), f[1] + f[3] * 0.5 + rnd.uniform(-3.0, 3.0))
                stops.append(dict(t=e["t"], leave=e["t_end"], at=at, size=60.0, i=e["i"], op=op))
            elif op == "mm" and has and R.get("mm"):
                m = R["mm"]
                box = [m[0], m[1], max(r[0] - m[0] - 4.0, 30.0), m[3]]  # the three fields, left of Apply
                if box not in fields:
                    fields.append(box)
                at = (box[0] + box[2] / 3.0 * rnd.uniform(0.3, 0.7), box[1] + box[3] * 0.5 + rnd.uniform(-3.0, 3.0))
                keys_end = e.get("keys_t", e["press_t"] - 0.15)
                stops.append(dict(t=e["t"], leave=keys_end, at=at, size=40.0, i=e["i"], op="mm keys"))
                stops.append(dict(t=e["press_t"], leave=e["press_t"] + 0.22, at=spot(r, 0.5, 0.55, r[2] * 0.2, 4.0),
                                  size=50.0, i=e["i"], op="mm apply"))
            elif "press_t" in e and has and op != "enter":
                leave = e["press_t"] + 0.08
                if op == "tree_check":
                    at, size = (r[0] + 7.0 + rnd.uniform(-2.0, 2.0), r[1] + r[3] * 0.5 + rnd.uniform(-2.0, 2.0)), 13.0
                elif op == "pick":
                    at, size = (r[0] + rnd.uniform(26.0, 110.0), r[1] + r[3] * 0.5 + rnd.uniform(-3.0, 3.0)), 80.0
                elif op == "select_run":
                    at, size = (r[0] + rnd.uniform(40.0, 170.0), r[1] + r[3] * 0.5 + rnd.uniform(-5.0, 5.0)), 120.0
                elif op == "tool":
                    at, size, leave = spot(r, 0.5, 0.42, r[2] * 0.16, r[3] * 0.14), min(r[2], r[3]), e["press_t"] + 0.22
                else:  # Execute, the pack list
                    at, size, leave = spot(r, 0.5, 0.55, r[2] * 0.2, r[3] * 0.15), 55.0, e["press_t"] + 0.22
                stops.append(dict(t=e["press_t"], leave=leave, at=at, size=size, i=e["i"], op=op))
            elif op == "camera" and e.get("t_end", e["t"]) - e["t"] >= 1.2:
                stops.append(dict(t=e["t"], leave=e["t_end"], at=None, size=220.0, i=e["i"], op=op))
        self.fields = [f for f in fields if f]

        stops.sort(key=lambda s: s["t"])
        v = R.get("view") or [0, 0, APP_W, APP_H]
        self.home = (v[0] + v[2] * 0.62, v[1] + v[3] * 0.58)
        pos, free = self.home, -1e9
        for s in stops:
            park = s["at"] is None
            if park:  # the camera moves: the pointer waits in the lower part of the view, off what is shown
                if v[0] + 20 <= pos[0] <= v[0] + v[2] - 20 and v[1] + 20 <= pos[1] <= v[1] + v[3] - 20:
                    free = max(free, s["leave"])
                    continue
                s["at"] = (v[0] + v[2] * rnd.uniform(0.45, 0.75), v[1] + v[3] * rnd.uniform(0.62, 0.80))
            dx, dy = s["at"][0] - pos[0], s["at"][1] - pos[1]
            d = math.hypot(dx, dy)
            if d < 9.0:  # the same button again: the pointer is on it already
                free = s["leave"]
                continue
            need = (0.20 + 0.125 * math.log2(d / max(s["size"], 8.0) + 1.0)) * rnd.uniform(0.92, 1.16)
            arrive = s["t"] - rnd.uniform(0.10, 0.24)
            start = arrive - need
            if park:  # nothing is pressed there, so it may come a little late
                start = max(free, s["t"] + rnd.uniform(-0.20, 0.15) - need)
                arrive = start + need
            elif start < free:
                start = free
                if arrive - start < 0.62 * need:
                    late = start + 0.62 * need
                    self.warnings.append(
                        "step %d (%s): the pointer has %.2f s for a reach of %d px that takes %.2f s%s" % (
                            s["i"], s["op"], max(0.0, s["t"] - free), d, need,
                            "" if late <= s["t"] else " - it lands %.2f s after the press" % (late - s["t"])))
                    arrive = late
            m = dict(t0=start, t1=arrive, a=pos, b=s["at"], aim=None, split=1.0)
            nx, ny = -dy / d, dx / d
            bow = min(60.0, d * rnd.uniform(0.02, 0.07)) * rnd.choice((-1.0, 1.0))
            m["bow"] = (nx * bow, ny * bow)
            if d > 260.0:
                along = max(-16.0, min(16.0, d * rnd.uniform(-0.035, 0.035)))
                across = max(-10.0, min(10.0, d * rnd.uniform(-0.02, 0.02)))
                m["aim"] = (s["at"][0] + dx / d * along + nx * across, s["at"][1] + dy / d * along + ny * across)
                m["split"] = rnd.uniform(0.74, 0.83)
            self.moves.append(m)
            pos, free = s["at"], max(arrive, s["leave"]) + rnd.uniform(0.02, 0.15)

    def pointer_at(self, tau):
        if self.home is None:
            return None
        i = bisect.bisect_right(self.move_t, tau) - 1
        if i < 0:
            return self.home
        m = self.moves[i]
        if tau >= m["t1"]:
            return m["b"]
        u = (tau - m["t0"]) / max(m["t1"] - m["t0"], 1e-6)
        a, b = m["a"], m["b"]
        if m["aim"] is None:
            k = reach(u ** 0.8)
            x, y = a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k
        elif u < m["split"]:
            k = reach((u / m["split"]) ** 0.8)
            x, y = a[0] + (m["aim"][0] - a[0]) * k, a[1] + (m["aim"][1] - a[1]) * k
        else:
            k = reach((u - m["split"]) / (1.0 - m["split"]))
            x, y = m["aim"][0] + (b[0] - m["aim"][0]) * k, m["aim"][1] + (b[1] - m["aim"][1]) * k
        s = math.sin(math.pi * reach(u))
        return (x + m["bow"][0] * s, y + m["bow"][1] * s)

    # ---- sprites ---------------------------------------------------------------------------------------------

    def pointer_sprite(self, beam, scale):
        """(sprite, the hot spot's place in it). An arrow, or the beam a pointer turns into over a text field."""
        key = ("p", beam, scale)
        if key not in self.sprites:
            ss = 4
            k = scale * ss
            if beam:
                m = int(math.ceil(2.5 * scale)) + 2
                w, h = int(math.ceil(6.0 * scale)) + 2 * m, int(math.ceil(16.0 * scale)) + 2 * m
                hot = (w / 2.0, h / 2.0)
                im = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
                d = ImageDraw.Draw(im)
                for width, fill in ((2.6, (255, 255, 255, 200)), (1.15, (20, 20, 20, 255))):
                    for p, q in BEAM:
                        d.line([(hot[0] * ss + p[0] * k, hot[1] * ss + p[1] * k), (hot[0] * ss + q[0] * k, hot[1] * ss + q[1] * k)],
                               fill=fill, width=max(1, int(round(width * k))))
            else:
                m = int(math.ceil(1.6 * scale)) + 2
                w, h = int(math.ceil(12.0 * scale)) + 2 * m, int(math.ceil(19.5 * scale)) + 2 * m
                hot = (float(m), float(m))
                im = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
                d = ImageDraw.Draw(im)
                pts = [(m * ss + x * k, m * ss + y * k) for x, y in ARROW]
                d.line(pts + pts[:2], fill=(0, 0, 0, 255), width=max(2, int(round(2.3 * k))), joint="curve")
                d.polygon(pts, fill=(255, 255, 255, 255))
                d.line(pts + pts[:2], fill=(0, 0, 0, 255), width=max(1, int(round(0.9 * k))), joint="curve")
            self.sprites[key] = (to_bgra(box_down(np.asarray(im), ss)), hot)
        return self.sprites[key]

    def outline(self, w, h, thick=2, radius=4, rgb=MARK):
        """A thin rounded box around a w x h rectangle. The sprite's corner is `m` px up and left of the
        rectangle's."""
        key = ("o", w, h, thick, radius, rgb)
        if key not in self.sprites:
            m, ss = thick + 2, 3
            im = Image.new("RGBA", ((w + 2 * m) * ss, (h + 2 * m) * ss), (0, 0, 0, 0))
            ImageDraw.Draw(im).rounded_rectangle(
                [(m - thick) * ss, (m - thick) * ss, (m + w + thick) * ss - 1, (m + h + thick) * ss - 1],
                radius=(radius + thick) * ss, outline=rgb + (255,), width=thick * ss,
            )
            self.sprites[key] = (to_bgra(box_down(np.asarray(im), ss)), m)
            if len(self.sprites) > 4000:
                self.sprites.clear()
        return self.sprites[key]

    # ---- the window ------------------------------------------------------------------------------------------

    def source(self, tau):
        i = max(0, bisect.bisect_right(self.ft, tau + 1e-6) - 1)
        f = self.frames[i]["file"]
        if self.src_key != f:
            img = cv2.imread(os.path.join(self.dir, "frames", f), cv2.IMREAD_COLOR)
            if img is None:
                die("cannot read frame " + f)
            if img.shape[1] != int(round(APP_W * self.dpr)) or img.shape[0] != int(round(APP_H * self.dpr)):
                die("frame %s is %dx%d" % (f, img.shape[1], img.shape[0]))
            self.src_key, self.src_img = f, img
        return f, self.src_img

    def crop_of(self, view):
        """The view in the frame's pixels, whole numbers, inside the frame."""
        d = self.dpr
        w = int(round(view[2] * d))
        h = int(round(view[3] * d))
        x = min(max(int(round(view[0] * d)), 0), int(APP_W * d) - w)
        y = min(max(int(round(view[1] * d)), 0), int(APP_H * d) - h)
        return x, y, w, h

    def window(self, tau):
        f, src = self.source(tau)
        x, y, w, h = self.crop_of(self.view_at(tau))
        key = (f, x, y, w, h)
        if self.base_key != key:
            part = src[y : y + h, x : x + w]
            if (w, h) == (self.cw, self.ch):
                img = part.copy()
            else:
                img = cv2.resize(part, (self.cw, self.ch), interpolation=cv2.INTER_AREA if w > self.cw else cv2.INTER_CUBIC)
            self.base_key, self.base_img = key, img
        d = self.dpr
        return key, self.base_img, (x / d, y / d, w / d, h / d)

    def overlays(self, tau, view):
        """What is drawn on the window at tau: (key, draw). The key says when two frames are the same."""
        vx, vy, vw, vh = view
        sx, sy = self.cw / vw, self.ch / vh
        todo, key = [], []

        for hl in self.highlights:
            if not (hl["t0"] <= tau < hl["t1"]):
                continue
            a = min(1.0, (tau - hl["t0"]) / 0.15, (hl["t1"] - tau) / 0.25)
            aq = round(a * 12) / 12.0
            pad = 3.0
            r = hl["rect"]
            x0 = int(round((r[0] - pad - vx) * sx))
            y0 = int(round((r[1] - pad - vy) * sy))
            x1 = int(round((r[0] + r[2] + pad - vx) * sx))
            y1 = int(round((r[1] + r[3] + pad - vy) * sy))
            if x1 <= 0 or y1 <= 0 or x0 >= self.cw or y0 >= self.ch:
                continue
            key.append(("h", hl["id"], aq, x0, y0, x1, y1))
            todo.append(("h", aq, x0, y0, x1, y1))

        p = self.pointer_at(tau)
        if p is not None:
            px, py = int(round((p[0] - vx) * sx)), int(round((p[1] - vy) * sy))
            if -40 <= px < self.cw + 40 and -40 <= py < self.ch + 40:
                beam = any(within(f, p) for f in self.fields)
                scale = round(max(POINTER_MIN, POINTER_SCALE * sx) * 20) / 20.0
                key.append(("p", beam, scale, px, py))
                todo.append(("p", beam, scale, px, py))

        def draw(img):
            for it in todo:
                if it[0] == "h":
                    _, a, x0, y0, x1, y1 = it
                    spr, m = self.outline(x1 - x0, y1 - y0)
                    blend(img, spr, x0 - m, y0 - m, a)
                else:
                    _, beam, scale, px, py = it
                    spr, hot = self.pointer_sprite(beam, scale)
                    blend(img, spr, int(round(px - hot[0])), int(round(py - hot[1])))

        return tuple(key), (draw if todo else None)

    # ---- the band under the window ---------------------------------------------------------------------------

    def band(self, tau):
        cap, a = self.caption_at(tau)
        aq = round(a * 8) / 8.0
        fast = self.fast_at(tau)
        key = (None if cap is None else cap["id"], aq, None if fast is None else fast["text"])
        if self.band_key != key:
            im = Image.new("RGB", (W, BAND_H), BAND_BG)
            d = ImageDraw.Draw(im)
            if cap is not None and aq > 0:
                f = self.fonts.get(CAPTION_PX, True)
                step = int(round(CAPTION_PX * 1.32))
                y = BAND_H / 2.0 - step * (len(cap["lines"]) - 1) / 2.0
                for row in cap["lines"]:
                    d.text((W / 2.0, y), row, font=f, fill=mix(BAND_BG, INK, aq), anchor="mm")
                    y += step
            if fast is not None:
                d.text((W - 26, 24), fast["text"], font=self.fonts.get(16, False), fill=DIM, anchor="rs")
            self.band_key = key
            self.band_img = np.ascontiguousarray(np.asarray(im)[:, :, ::-1])
        return key, self.band_img

    # ---- one frame of the video ------------------------------------------------------------------------------

    def frame(self, t, prev_key=None, band=True):
        """(key, picture) at t seconds of the video: the picture is None when the key equals prev_key (the last
        frame again). Without the band it is the window alone, at the canvas' size."""
        tau = self.t0 + t
        wkey, base, view = self.window(tau)
        okey, draw = self.overlays(tau, view)
        if not band:
            key = (wkey, okey)
            if key == prev_key:
                return key, None
            out = base.copy()
            if draw:
                draw(out)
            return key, out
        bkey, strip = self.band(tau)
        key = (wkey, okey, bkey)
        if key == prev_key:
            return key, None
        out = np.empty((H, W, 3), np.uint8)
        out[:APP_H] = base
        if draw:
            draw(out[:APP_H])
        out[APP_H:] = strip
        return key, out


def find_ffmpeg(arg):
    if arg:
        return arg
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".deps", "occt", "Library", "bin", "ffmpeg.exe")
    return here if os.path.exists(here) else "ffmpeg"


def cut_times(cuts, duration, fps):
    """--cuts "a-b,c-d" -> the seconds of the video to draw, `fps` of them a second, piece after piece."""
    times = []
    for piece in cuts.split(","):
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*", piece)
        if not m:
            die("--cuts wants pieces like 9.3-17.6, and got \"%s\"" % piece)
        t0, t1 = float(m.group(1)), min(float(m.group(2)), duration)
        n = int(round((t1 - t0) * fps))
        if n <= 0:
            die("nothing in the piece " + piece.strip())
        times += [t0 + k / fps for k in range(n)]
    return times


def pipe_frames(cmd, frames):
    """Runs ffmpeg with the frames on its standard input; what it says is shown only when it fails."""
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=log)
        try:
            for f in frames:
                p.stdin.write(f)
        except BrokenPipeError:
            pass
        p.stdin.close()
        if p.wait() != 0:
            log.seek(0)
            die("ffmpeg exited with %d: %s" % (p.returncode, log.read().decode("utf-8", "replace")[-1500:]))


def write_gif(v, times, out, fps, hold, ffmpeg):
    """An animated GIF of the window. Its colours are chosen once, from all of its frames, and a frame that equals
    the one before it costs a few bytes, so the waits in a clip are nearly free and what costs is motion (a camera
    move over the 3D view costs about 0.13 MB a frame at 960 px)."""
    t_start = time.time()
    frames, key, last, drawn = [], None, None, 0
    for t in times:
        key, img = v.frame(t, key, band=False)
        if img is not None:
            last, drawn = img.tobytes(), drawn + 1
        frames.append(last)
    frames += [last] * int(round(hold * fps))
    once, seen = [], set()
    for f in frames:
        if id(f) not in seen:
            seen.add(id(f))
            once.append(f)
    src = ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (v.cw, v.ch), "-r", str(fps), "-i", "-"]
    head = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    palette = out + ".palette.png"
    pipe_frames(head + src + ["-vf", "palettegen=stats_mode=full:max_colors=%d" % GIF_COLORS, "-frames:v", "1", "-update", "1", palette], once)
    pipe_frames(head + src + ["-i", palette, "-lavfi", "[0:v][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
                              "-loop", "0", out], frames)
    os.remove(palette)
    print("wrote %s: %dx%d, %d frames (%d drawn), %.1f s, %.2f MB, in %.0f s" % (
        out, v.cw, v.ch, len(frames), drawn, len(frames) / fps, os.path.getsize(out) / 1e6, time.time() - t_start))


def main():
    ap = argparse.ArgumentParser(description="A tour take -> a captioned video, or a GIF of a piece of it.")
    ap.add_argument("take", help="the folder scripts/tour.ps1 wrote (timeline.json and frames/)")
    ap.add_argument("-o", "--out", help="the video (default: <take>/tour.mp4)")
    ap.add_argument("--from", dest="t_from", type=float, default=0.0, help="start, seconds of the video")
    ap.add_argument("--to", dest="t_to", type=float, default=None, help="end, seconds of the video")
    ap.add_argument("--cuts", help='pieces of the video played one after the other, like "9.3-17.6,18.9-20.6", in place of --from and --to')
    ap.add_argument("--gif", help="write an animated GIF of the window to this file, in place of the video")
    ap.add_argument("--view", help='with --gif: one fixed part of the window, "x,y,w,h" in its px, in place of the screenplay\'s views')
    ap.add_argument("--gif-width", type=int, default=960, help="px")
    ap.add_argument("--gif-fps", type=int, default=10)
    ap.add_argument("--gif-hold", type=float, default=2.0, help="seconds the last frame of a GIF stays before it starts again")
    ap.add_argument("--stills", help="comma-separated seconds of the video: write those frames as PNG and stop")
    ap.add_argument("--stills-dir", help="where the stills go (default: <take>/stills)")
    ap.add_argument("--list", action="store_true", help="print the captions with their numbers filled in and stop")
    ap.add_argument("--no-pointer", action="store_true", help="draw no pointer")
    ap.add_argument("--ffmpeg", default=None)
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--preset", default="slow")
    ap.add_argument("--font", default=r"C:\Windows\Fonts\segoeui.ttf")
    ap.add_argument("--font-bold", default=r"C:\Windows\Fonts\seguisb.ttf", help="the captions' font")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    canvas, view = (APP_W, APP_H), None
    if a.view:
        if not a.gif:
            die("--view goes with --gif")
        try:
            view = tuple(float(x) for x in a.view.split(","))
        except ValueError:
            view = ()
        if len(view) != 4 or view[2] <= 0 or view[3] <= 0 or view[0] < 0 or view[1] < 0 or view[0] + view[2] > APP_W or view[1] + view[3] > APP_H:
            die("--view wants x,y,w,h inside the %dx%d window, and got %s" % (APP_W, APP_H, a.view))
    if a.gif:
        if a.gif_width < 16 or a.gif_fps < 1 or a.gif_hold < 0:
            die("--gif-width, --gif-fps and --gif-hold: a width in px, frames a second, seconds")
        shape = view[2:] if view else (APP_W, APP_H)
        canvas = (a.gif_width, int(round(a.gif_width * shape[1] / shape[0])))
    v = Video(a.take, Fonts(a.font, a.font_bold), pointer=not a.no_pointer, canvas=canvas, view=view)
    info = v.tl.get("info", {})
    print("take %s: %.2f s of video (the take's %.2f s from %.2f s on), %d frames, fps %d, llm_key_set=%s, input_dropped=%s, written %s" % (
        a.take, v.duration, v.end, v.t0, len(v.frames), v.fps, info.get("llm_key_set"), info.get("input_dropped"), info.get("written")))
    for w in v.warnings:
        print("warning: " + w)

    if a.list:
        for c in v.captions:
            print("%7.2f .. %6.2f  %s" % (c["t0"] - v.t0, c["t1"] - v.t0, " / ".join(c["lines"])))
        for f in v.fast:
            print("%7.2f .. %6.2f  [%s]" % (f["t0"] - v.t0, f["t1"] - v.t0, f["text"]))
        if v.moves:
            took = [m["t1"] - m["t0"] for m in v.moves]
            print("pointer: %d reaches, %.2f to %.2f s each" % (len(took), min(took), max(took)))
        return 0

    if a.stills:
        out_dir = a.stills_dir or os.path.join(a.take, "stills")
        os.makedirs(out_dir, exist_ok=True)
        for s in a.stills.split(","):
            t = float(s)
            _, img = v.frame(t)
            name = os.path.join(out_dir, "still_%s.png" % ("%.2f" % t).replace(".", "_"))
            cv2.imwrite(name, img)
            print("%.2f -> %s" % (t, name))
        return 0

    fps = a.gif_fps if a.gif else v.fps
    if a.cuts:
        times = cut_times(a.cuts, v.duration, fps)
    else:
        n0 = int(round(max(0.0, a.t_from) * fps))
        n1 = int(round((v.duration if a.t_to is None else min(a.t_to, v.duration)) * fps))
        if n1 <= n0:
            die("nothing between --from and --to")
        times = [n / fps for n in range(n0, n1)]
    if a.gif:
        write_gif(v, times, a.gif, fps, a.gif_hold, find_ffmpeg(a.ffmpeg))
        return 0

    out = a.out or os.path.join(a.take, "tour.mp4")
    log = open(out + ".ffmpeg.log", "wb")
    cmd = [
        find_ffmpeg(a.ffmpeg), "-hide_banner", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H), "-r", str(v.fps), "-i", "-",
        "-an",
        "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        # refs 4: the preset `slow` keeps five reference frames, which at 1920x1080 is more than level 4.x allows
        # and tags the stream level 5.0; four keeps it at level 4.0, which older hardware decoders also take.
        "-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf), "-refs", "4",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", out,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=log)
    t_start = time.time()
    key, last, same = None, None, 0
    try:
        for done, t in enumerate(times, 1):
            key, img = v.frame(t, key)
            if img is None:
                same += 1
            else:
                last = img.tobytes()
            p.stdin.write(last)
            if done % 600 == 0:
                el = time.time() - t_start
                print("  %5d / %d frames  %.0f s  (%.1f fps, %d repeated)" % (done, len(times), el, done / el, same))
                sys.stdout.flush()
    except BrokenPipeError:
        pass
    p.stdin.close()
    rc = p.wait()
    log.close()
    if rc != 0:
        die("ffmpeg exited with %d, see %s.ffmpeg.log" % (rc, out))
    print("wrote %s: %d frames, %.2f s, %.1f MB, in %.0f s" % (
        out, len(times), len(times) / v.fps, os.path.getsize(out) / 1e6, time.time() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
