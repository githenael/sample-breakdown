"""Draw the breakdown video from a project config."""
import os
import subprocess
from pathlib import Path
import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from .auto import match_gain, pick_intro
from .audio import SR, cut, load, pitch, soft_limit

FPS = 30
GAP = 44                               # pixels between separate sections of a waveform
LEAD, REST = 0.5, 0.35                 # silence before the video starts / between stages

# Every position is in pixels. "orig" is [centres, amplitude] while the original plays alone,
# "orig_flip" is where those rows move to once the flip starts.
LAYOUTS = {
    "16:9": dict(size=(1920, 1080), left=193, width=1534, header=(960, 84), name=1760, stage=196,
                 orig_rows=1, bars_per_row=None, orig=([505], 92), orig_flip=([400], 92),
                 chop_label=-150, flip=([628], 88), num=116, dots=146, pit=178, pit_label="SEMITONES",
                 time=(None, -108), small_text=1, outro=(540, 105), title=890),
    # keeps clear of TikTok / Reels / Shorts buttons, captions and the top bar
    "9:16": dict(size=(1080, 1920), left=130, width=820, header=(None, 180), name=None, stage=262,
                 orig_rows=2, bars_per_row=8, orig=([600, 880], 92), orig_flip=([402, 562], 50),
                 chop_label=-84, flip=([732, 928, 1124], 47), num=74, dots=101, pit=127, pit_label="PITCH",
                 time=(-42, 0), small_text=1.2, outro=(760, 110), title=1335),
}
WHITE, MUTED = (255, 255, 255), (150, 150, 152)
GREY, PLAYED = np.array([52, 52, 54]), np.array([112, 112, 114])
FONTS = Path(__file__).parent / "fonts"
# Changes for --short: black, a close-up of a few chops, a zoom out as the sample glides up in pitch,
# black again, the flip, then the song title on the drop.
# "intro" is the centre and amplitude of the close-up. No numbers are drawn in this mode.
SHORT = {
    "16:9": dict(credit=186, flip_label=530, intro=(505, 150), orig_flip=([370], 104), flip=([656], 92)),
    "9:16": dict(credit=330, flip_label=940, intro=(740, 190), orig_flip=([500, 725], 88),
                 flip=([1090], 96), outro=(720, 135)),
}


def ease(x):
    x = min(max(x, 0), 1)
    return x * x * (3 - 2 * x)


def font(weight, size):
    return ImageFont.truetype(str(FONTS / f"HankenGrotesk-{weight}.ttf"), size)


def text(parts, track=0):
    """Text sprite on black. parts = [(string, font, colour), ...]"""
    width = int(sum(f.getlength(t) + track * len(t) for t, f, _ in parts)) + 8
    height = max(f.size for _, f, _ in parts) * 2
    im = Image.new("RGB", (width, height))
    d, x = ImageDraw.Draw(im), 2
    for t, f, c in parts:
        for piece in (t if track else [t]):
            d.text((x, height / 2), piece, font=f, fill=c, anchor="lm")
            x += f.getlength(piece) + track
    return np.array(im)


def put(im, sprite, cx, cy, alpha=1.0):
    if alpha <= .004:
        return
    h, w = sprite.shape[:2]
    x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, im.shape[1]), min(y + h, im.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    area = im[y0:y1, x0:x1]
    cv2.add(area, cv2.convertScaleAbs(sprite[y0 - y:y1 - y, x0 - x:x1 - x], alpha=float(alpha)), dst=area)


def envelope(x, start, end, n):
    x = x.mean(1)
    i = np.clip(np.linspace(start * SR, end * SR, n + 1).astype(int), 0, len(x) - 1)
    return np.array([np.abs(x[a:max(b, a + 1)]).max() * .55 + np.sqrt((x[a:max(b, a + 1)] ** 2).mean()) * .9
                     for a, b in zip(i[:-1], i[1:])])


class Track:
    """A waveform made of time windows, laid out on one or more rows.

    `time` and `play` hold the file time and the playback position of every pixel column
    (NaN in gaps), so highlighting is just a comparison against the clock.
    """

    def __init__(self, rows, left, width):
        """rows = list of rows, each a list of (start, end) windows in playback order."""
        self.left, self.width, self.rows = left, width, rows
        self.time = np.full((len(rows), width), np.nan)
        self.play = self.time.copy()
        self.segments, self.gaps = [], []               # (start, end, played before, row, x, scale)
        played = 0.0
        for r, windows in enumerate(rows):
            scale = (width - GAP * (len(windows) - 1)) / sum(b - a for a, b in windows)
            x = float(left)
            for i, (a, b) in enumerate(windows):
                if i:
                    self.gaps.append((r, x - GAP / 2))
                self.segments.append((a, b, played, r, x, scale))
                i0 = int(round(x - left))
                i1 = min(i0 + int(round((b - a) * scale)), width)
                offset = (np.arange(i0, i1) + .5 - (x - left)) / scale
                self.time[r, i0:i1], self.play[r, i0:i1] = a + offset, played + offset
                played += b - a
                x += (b - a) * scale + GAP
        self.length = played

    def find(self, t):
        """File time -> (row, x)."""
        for a, b, _, r, x, scale in self.segments:
            if a - 1e-6 <= t < b:
                return r, x + (t - a) * scale
        a, b, _, r, x, scale = min(self.segments, key=lambda s: min(abs(t - s[0]), abs(t - s[1])))
        return r, x + (min(max(t, a), b) - a) * scale

    def times(self, row, x):
        """Pixel positions on a row -> file times (NaN in gaps)."""
        out = np.full(len(x), np.nan)
        for a, b, _, r, left, scale in self.segments:
            if r == row:
                t = a + (x - left) / scale
                out = np.where((t >= a) & (t <= b), t, out)
        return out

    def locate(self, played):
        """Seconds played -> (row, x, file time, scale)."""
        for a, b, before, r, x, scale in self.segments:
            if played < before + b - a - 1e-6:
                return r, x + (played - before) * scale, a + played - before, scale
        return r, x + (b - a) * scale, b, scale

    def envelope(self, audio, percentile=99.7):
        e = -np.ones(self.time.shape)
        for a, b, _, r, x, scale in self.segments:
            i = int(round(x - self.left))
            n = min(int(round((b - a) * scale)), self.width - i)
            e[r, i:i + n] = envelope(audio, a, b, n)
        if percentile is None:
            return e
        return np.where(e >= 0, e / max(np.percentile(e[e >= 0], percentile), 1e-6), -1)


def split_rows(windows, count, keep):
    """Spread windows over `count` rows of similar length without cutting any (start, end) in `keep`."""
    if count == 1:
        return [windows]
    total = sum(b - a for a, b in windows)
    best, before = None, 0.0
    for i, (a, b) in enumerate(windows):
        for t in np.arange(a, b, .05):
            if t - a and (t - a < .5 or b - t < .5 or any(p < t < q for p, q in keep)):
                continue
            cost = abs(before + t - a - total / count)
            if before + t - a > 0 and (best is None or cost < best[0]):
                best = (cost, i, float(t))
        before += b - a
    if best is None:                  # one long unbroken chop: give up on keeping it whole
        return split_rows(windows, count, [])
    _, i, t = best
    a, b = windows[i]
    first = windows[:i] + ([(a, t)] if t > a else [])
    return [first] + split_rows([(t, b)] + windows[i + 1:], count - 1, keep)


class Breakdown:
    def __init__(self, cfg, base=".", fmt=None, short=False):
        base = Path(base)
        self.cfg = cfg
        fmt = fmt or cfg.get("format", "16:9")
        if fmt not in LAYOUTS:
            raise SystemExit(f"unknown format {fmt}, use one of: {', '.join(LAYOUTS)}")
        self.lay = lay = {**LAYOUTS[fmt], **(SHORT[fmt] if short else {})}
        self.short = short
        self.w, self.h = lay["size"]
        self.x0, self.pw = lay["left"], lay["width"]
        o, s, a = cfg["original"], cfg["song"], cfg["audio"]
        self.bar = 240 / cfg["bpm"]
        self.s16, self.rate = self.bar / 16, cfg["rate"]
        self.pattern = cfg.get("pattern", [0])
        self.starts, self.bars = cfg["chops"], cfg["bars"]
        self.iso, self.iso_pitch = cfg["isolated"], cfg["isolated_pitch"]
        down = cfg.get("first_downbeat", 0)
        time_of = lambda b: down + (b - 1) * self.bar
        self.sections = [(time_of(q["start_bar"]), time_of(q["start_bar"] + q["bars"])) for q in s["sections"]]
        total = sum(q["bars"] for q in s["sections"])
        if len(self.bars) != total:
            raise SystemExit(f'"bars" has {len(self.bars)} entries but the sections add up to {total} bars')
        for item in self.bars:
            if item and not 1 <= item[0] <= len(self.starts):
                raise SystemExit(f"bar entry {item} points at a chop that is not in \"chops\"")

        self.a_orig, self.a_song = load(base / a["original"]), load(base / a["song"])
        self.a_voc = load(base / a["original_vocals"])
        sections, outro_bars, title_at = s["sections"], s.get("outro_bars", 6), s.get("title_at_bar", 2)
        if short:                     # one run of bars, then straight on into the song
            opts = {"start_bar": sections[0]["start_bar"], "bars": min(sections[0]["bars"], 8), "outro_bars": 8,
                    "extra_seconds": 1, "zoom_seconds": 1.6, "pause": 1, **cfg.get("short", {})}
            shown = [b for q in sections for b in range(q["start_bar"], q["start_bar"] + q["bars"])]
            wanted = range(opts["start_bar"], opts["start_bar"] + opts["bars"])
            if not set(wanted) <= set(shown):
                raise SystemExit('the bars in "short" must be part of song.sections')
            self.bars = [self.bars[shown.index(b)] for b in wanted]
            if "intro" not in opts:
                first = next((self.starts[b[0] - 1] for b in self.bars if b), self.starts[0])
                opts = {**pick_intro(self.a_voc, o["windows"], first, self.iso_pitch), **opts}
            elif opts["intro"]:
                opts.setdefault("zoom_at", opts["intro"][0] + min(3, (opts["intro"][1] - opts["intro"][0]) * .35))
            sections, outro_bars, title_at = [opts], opts["outro_bars"] + opts["extra_seconds"] / self.bar, 0
            self.intro, self.short_opts = opts["intro"], opts
            self.sections = [(time_of(wanted[0]), time_of(wanted[-1] + 1))]

        ends = list(self.pattern[1:]) + [16]
        self.longest = max(b - p for p, b in zip(self.pattern, ends)) * self.s16 * self.rate
        spans = [(t, t + self.longest) for t in self.starts]
        windows = [tuple(w) for w in o["windows"]]
        self.orig = Track(split_rows(windows, lay["orig_rows"], spans), self.x0, self.pw)
        if lay["bars_per_row"]:
            rows = [[(time_of(b), time_of(min(b + lay["bars_per_row"], q["start_bar"] + q["bars"])))]
                    for q in sections
                    for b in range(q["start_bar"], q["start_bar"] + q["bars"], lay["bars_per_row"])]
        else:
            rows = [self.sections]
        if len(rows) > len(lay["flip"][0]):
            raise SystemExit(f"{fmt} has room for {len(lay['flip'][0])} rows of {lay['bars_per_row']} bars, "
                             f"but these sections need {len(rows)}. Show fewer bars.")
        self.flip = Track(rows, self.x0, self.pw)
        self.flip_y = lay["flip"][0][:len(rows)]

        # timeline (video seconds)
        self.t_iso = LEAD + self.orig.length + REST
        self.iso_len = self.iso[1] - self.iso[0]
        self.t_pitch = self.t_iso + self.iso_len + REST
        self.t_flip = self.t_pitch + self.iso_len / self.rate + REST
        if short:
            self.t_iso -= self.t_flip + 1
            self.t_pitch -= self.t_flip + 1
            self.t_flip = 0.0
            if self.intro:
                self._glide()
                self.t_flip = self.t_in + len(self.glide) / SR + self.short_opts["pause"]
        self.t_outro = self.t_flip + self.flip.length
        left = len(self.a_song) / SR - self.sections[-1][1]
        if left < 1:
            raise SystemExit("the bars shown run past the end of the song")
        self.outro_len = min(outro_bars * self.bar, left)
        self.t_title = self.t_outro + title_at * self.bar
        self.end = self.t_outro + self.outro_len

        tail = self.sections[-1][1]
        self.e_orig, self.e_voc = self.orig.envelope(self.a_orig), self.orig.envelope(self.a_voc)
        self.e_flip = self.flip.envelope(self.a_song, 100)
        self.e_outro = envelope(self.a_song, tail, tail + self.outro_len, self.pw)
        self.e_outro /= max(np.percentile(self.e_outro, 99.8), 1e-6)

        self.peaks = [max(np.percentile(e[e >= 0], 99.7), 1e-6) for e in
                      (self.orig.envelope(x, None) for x in (self.a_orig, self.a_voc))]
        self.inside = [(self.orig.time >= p) & (self.orig.time < q) for p, q in spans]
        self.labels = [None] * len(spans)              # (row, x) of each chop number
        where = [(self.orig.find(p), self.orig.find(q - 1e-3)) for p, q in spans]
        for r in range(len(self.orig.rows)):
            mine = [i for i, w in enumerate(where) if w[0][0] == r]
            for i, x in zip(mine, self._spread([(where[i][0][1] + where[i][1][1]) / 2 for i in mine])):
                self.labels[i] = (r, x)
        self._sprites()

    @staticmethod
    def _spread(xs, least=42):
        order, out = np.argsort(xs), np.array(xs, float)
        for _ in range(20):
            for a, b in zip(order[:-1], order[1:]):
                short = least - (out[b] - out[a])
                if short > 0:
                    out[a] -= short / 2
                    out[b] += short / 2
        return out

    def _sprites(self):
        brand = self.cfg.get("brand", {})
        hexa = brand.get("accent", "#FF6A3D").lstrip("#")
        self.acc = np.array([int(hexa[i:i + 2], 16) for i in (0, 2, 4)])
        self.dim, acc = (self.acc * .42).astype(int), tuple(int(v) for v in self.acc)
        self.header = text([(brand.get("header", "SAMPLE BREAKDOWN"), font(800, 30), WHITE)], 1.5)
        self.name = text([(brand.get("name", "") or " ", font(800, 24), WHITE)], 3)
        # portrait puts the header and name at either end of the waveform's width
        self.header_x = self.lay["header"][0] or self.x0 + self.header.shape[1] / 2 - 2
        self.name_x = self.lay["name"] or self.x0 + self.pw - self.name.shape[1] / 2 + 4
        self.title_orig, self.title_song = self._title(self.cfg["original"]), self._title(self.cfg["song"])
        stage = lambda t: text([(t, font(800, 30), acc)], 2)
        self.stage = {"orig": stage("ORIGINAL"), "iso": stage("VOCAL ISOLATED"), "flip": stage("THE FLIP"),
                      "pitch": stage(f"PITCHED {'DOWN' if self.iso_pitch < 0 else 'UP'}  {self.iso_pitch:+d} SEMITONE"
                               + ("" if abs(self.iso_pitch) == 1 else "S") if self.iso_pitch else "CHOPPED")}
        sized = lambda size: round(size * self.lay["small_text"])
        looks = ((24, (105, 105, 108)), (34, WHITE), (24, acc))        # upcoming, active, played
        self.num = [[text([(str(i + 1), font(800, sized(z)), c)]) for z, c in looks] for i in range(len(self.starts))]
        looks = ((600, 20, (95, 95, 98)), (800, 24, WHITE), (600, 20, (185, 185, 188)))
        self.pit = {p: [text([(f"{p:+d}" if p else "0", font(w, sized(z)), c)]) for w, z, c in looks]
                    for p in {b[1] for b in self.bars if b}}
        self.pit_label = text([(self.lay["pit_label"], font(600, sized(16)), (120, 120, 123))], 1.5)
        self.times = [(r, x, text([(f"{round(a) // 60}:{round(a) % 60:02d}", font(600, sized(20)), MUTED)]))
                      for a, _, _, r, x, _ in self.flip.segments]

        if self.short:
            o = self.cfg["original"]
            for size in range(28, 15, -1):    # shrink long credits to fit
                parts = [("SAMPLE   ", font(800, size - 2), acc), (o["title"], font(800, size), WHITE),
                         (" by ", font(400, size), WHITE), (o["artist"], font(600, size), WHITE),
                         (f"  {o.get('line3', '')}", font(400, size - 2), MUTED)]
                self.credit = text(parts)
                if self.credit.shape[1] <= min(self.w - 120, 1100):
                    break

    def _title(self, info):
        size = 48
        while size > 28 and font(800, size).getlength(info["title"]) > self.w - 160:
            size -= 2
        rows = [(text([(info["title"], font(800, size), WHITE)]), 48),
                (text([("by ", font(400, 36), WHITE), (info["artist"], font(600, 36), WHITE)]), 116)]
        if info.get("line3"):
            rows.append((text([(info["line3"], font(600, 28), WHITE)]), 181))
        out = np.zeros((230, max(r.shape[1] for r, _ in rows) + 4, 3), np.uint8)
        for sprite, y in rows:
            h, w = sprite.shape[:2]
            x, y0 = (out.shape[1] - w) // 2, y - h // 2
            out[y0:y0 + h, x:x + w] = np.maximum(out[y0:y0 + h, x:x + w], sprite)
        return out

    # drawing helpers
    def _wave(self, im, env, cy, amp, colour, alpha):
        h = np.where(env < 0, 0, np.maximum(env * amp, 1.0))
        m = int(np.ceil(h.max())) + 2
        y0, y1 = max(0, int(cy) - m), min(self.h, int(cy) + m + 1)
        cover = np.clip(h[None] - np.abs(np.arange(y0, y1)[:, None] - cy) + .5, 0, 1) * alpha
        area = im[y0:y1, self.x0:self.x0 + self.pw]
        np.maximum(area, (cover[..., None] * colour[None]).astype(np.uint8), out=area)

    @staticmethod
    def _head(im, x, cy, h, alpha):
        x = int(round(x))
        im[int(cy - h):int(cy + h), x - 1:x + 2] = int(255 * alpha)

    @staticmethod
    def _breaks(im, track, ys, alpha):
        for r, g in track.gaps if alpha > .01 else []:
            for dx in (-5, 5):
                cv2.line(im, (int(g + dx - 5), int(ys[r] + 13)), (int(g + dx + 5), int(ys[r] - 13)),
                         (int(90 * alpha),) * 3, 2, cv2.LINE_AA)

    def frame(self, t):
        im = np.zeros((self.h, self.w, 3), np.uint8)
        put(im, self.header, self.header_x, self.lay["header"][1])
        put(im, self.name, self.name_x, self.lay["header"][1])
        if self.short:
            return self._outro(im, t) if t > self.t_outro else self._short(im, t)
        return self._outro(im, t) if t > self.t_outro + .45 else self._main(im, t)

    def _outro(self, im, t):
        a = ease((t - self.t_outro - .45) / .7) * (1 - ease((t - self.end + 1.2) / 1.0))
        punch = 0
        if self.short:                # cut hard on the drop instead of fading through black
            a, punch = 1 - ease((t - self.end + .5) / .45), np.exp(-(t - self.t_outro) / .18)
        (cy, amp), done = self.lay["outro"], min((t - self.t_outro) / self.outro_len, 1) * self.pw
        colour = np.tile(GREY, (self.pw, 1)).astype(float)
        colour[np.arange(self.pw) + .5 < done] = self.acc
        self._wave(im, self.e_outro, cy, amp * (1 + .3 * punch), colour, a)
        self._head(im, self.x0 + done, cy, amp * .53, a)
        put(im, self.title_song, self.w / 2, self.lay["title"] + 67, (1 if self.short else ease((t - self.t_title + .05) / .3)) * a)
        return im

    def _main(self, im, t):
        lay, n, clock, played = self.lay, len(self.starts), self.orig.time, self.orig.play
        alpha = ease(t / .4) * (1 - ease((t - self.t_outro + .15) / .6))
        move = ease((t - (self.t_flip - REST - .1)) / .45)       # original slides up to make room
        (y_a, amp_a), (y_b, amp_b) = lay["orig"], lay["orig_flip"]
        ys, amp = [p + (q - p) * move for p, q in zip(y_a, y_b)], amp_a + (amp_b - amp_a) * move
        label_dy = -150 + (lay["chop_label"] + 150) * move
        tf = t - self.t_flip
        k = ease((t - (self.t_iso - REST)) / .3)
        env = np.where(self.e_orig < 0, -1, self.e_orig * (1 - k) + self.e_voc * k)
        colour = np.tile(GREY, clock.shape + (1,)).astype(float)
        state, src = [0] * n, None
        in_orig = t < self.t_iso - REST
        if in_orig:
            stage, since = "orig", 0
            done = np.clip(t - LEAD, 0, self.orig.length)
            src = self.orig.locate(done)[2]
            colour[played < done] = PLAYED
            for i in range(n):
                colour[self.inside[i] & (played < done)] = self.acc
                span = played[self.inside[i]]
                if len(span):
                    state[i] = 2 if done >= span[-1] else int(done >= span[0])
        elif t < self.t_flip - REST:
            pitched = t >= self.t_pitch - REST / 2
            stage, since = ("pitch", self.t_pitch - REST / 2) if pitched else ("iso", self.t_iso - REST)
            begin, speed = (self.t_pitch, self.rate) if pitched else (self.t_iso, 1)
            src = self.iso[0] + np.clip((t - begin) * speed, 0, self.iso_len)
            r = (clock >= self.iso[0]) & (clock < self.iso[1])
            colour[r] = self.dim
            colour[r & (clock < src)] = self.acc
        else:
            stage, since = "flip", self.t_flip - REST
            if tf >= 0:
                now = min(tf, self.flip.length - 1e-4)
                bar = int(now / self.bar)
                pos = (now - bar * self.bar) / self.s16
                hit = max((p for p in self.pattern if p <= pos), default=self.pattern[0])
                for used in {b[0] - 1 for b in self.bars[:bar] if b}:
                    colour[self.inside[used]] = self.dim
                    state[used] = 2
                if self.bars[bar]:
                    i, age = self.bars[bar][0] - 1, max(pos - hit, 0) * self.s16
                    src = self.starts[i] + age * self.rate
                    colour[self.inside[i]] = self.dim
                    colour[self.inside[i] & (clock < src)] = self.acc
                    env = np.where(self.inside[i], env * (1 + .35 * np.exp(-age / .12)), env)
                    state[i] = 1
        for r, y in enumerate(ys):
            self._wave(im, env[r], y, amp, colour[r], alpha)
        self._breaks(im, self.orig, ys, alpha)
        if in_orig or tf >= 0:
            for (r, x), sprites, s in zip(self.labels, self.num, state):
                put(im, sprites[s], x, ys[r] + label_dy, alpha)
        if src is not None:
            r, x = self.orig.find(src)
            self._head(im, x, ys[r], amp / 2, alpha)
        if move > 0:
            self._draw_flip(im, tf, move * alpha, alpha, *((now, bar, hit) if tf >= 0 else (0, -1, 0)))
        put(im, self.stage[stage], self.w / 2, lay["stage"], ease((t - since) / .25) * alpha)
        put(im, self.title_orig, self.w / 2, lay["title"] + 67,
            ease(t / .4) * (1 - ease((t - (self.t_flip - REST - .1)) / .25)))
        put(im, self.title_song, self.w / 2, lay["title"] + 67, ease((tf + .1) / .35) * alpha)
        return im

    def _zoomed(self, row, x, k):
        """Envelope of one row drawn at the given pixel edges, mixed from full track (0) to vocal (1)."""
        t = self.orig.times(row, x)
        out = -np.ones(len(x) - 1)
        for j in np.flatnonzero(~np.isnan(t[:-1]) & ~np.isnan(t[1:])):
            i0 = int(t[j] * SR)
            i1, v = max(int(t[j + 1] * SR), i0 + 1), 0
            for audio, peak, share in ((self.a_orig, self.peaks[0], 1 - k), (self.a_voc, self.peaks[1], k)):
                if share > 0:
                    s = audio[i0:i1].mean(1)
                    if len(s):
                        v += share * (np.abs(s).max() * .55 + np.sqrt((s ** 2).mean()) * .9) / peak
            out[j] = v
        return out

    def _glide(self):
        """Original time of every output sample while the sample plays and glides up to pitch."""
        o, (start, end) = self.short_opts, self.intro
        self.t_in, self.t_zoom = o["pause"], o["pause"] + o["zoom_at"] - start
        t = np.arange(int((end - start) * SR * 4)) / SR
        k = np.clip((t - (o["zoom_at"] - start)) / o["zoom_seconds"], 0, 1)
        where = start + np.cumsum(2 ** (self.iso_pitch * k * k * (3 - 2 * k) / 12)) / SR
        n = int(np.searchsorted(where, end))
        self.glide, self.glide_k = where[:n], (k * k * (3 - 2 * k))[:n]

    def _glide_audio(self, gain_orig, gain_voc):
        """Plays the sample once, speeding up like a record while the band fades out from under the vocal."""
        from scipy.signal import resample_poly
        a, b = int(self.intro[0] * SR), int(self.intro[1] * SR) + SR // 10
        at = np.interp(np.arange(2 * len(self.glide)) / 2, np.arange(len(self.glide)), self.glide) * SR - a
        out = []
        for audio in (self.a_orig, self.a_voc):
            up = resample_poly(audio[a:b], 4, 1, axis=0)
            y = np.stack([np.interp(at * 4, np.arange(len(up)), up[:, c]) for c in (0, 1)], 1)
            out.append(resample_poly(y, 1, 2, axis=0)[:len(self.glide)])
        k = self.glide_k[:, None]
        y = out[0] * (1 - k) * gain_orig + out[1] * k * gain_voc
        return cut(y.astype(np.float32), 0, len(y) / SR, .45, .12)

    def _short(self, im, t):
        lay, tf = self.lay, t - self.t_flip
        move, zoom_row, src, active = 1.0, None, None, None
        age, now, bar, hit = 0, 0, -1, 0
        light = 1.0                                   # fades to and from black
        if self.intro and tf < -.1:
            i = int((t - self.t_in) * SR)
            stop = self.t_in + len(self.glide) / SR
            light = ease((t - self.t_in) / .5) * (1 - ease((t - stop) / .3))
            i = min(max(i, 0), len(self.glide) - 1)
            src, move = self.glide[i], float(self.glide_k[i])
            zoom_row, xa = self.orig.find(self.intro[0] - .3)
            xb = self.orig.find(self.short_opts["zoom_at"] + 1.2)[1]
            pa, pb = xa + (self.x0 - xa) * move, xb + (self.x0 + self.pw - xb) * move
        elif self.intro:
            light = ease((tf + .1) / .4)
        if light <= 0:
            im[:] = 0
            return im
        if tf >= 0:
            now = min(tf, self.flip.length - 1e-4)
            bar = int(now / self.bar)
            pos = (now - bar * self.bar) / self.s16
            hit = max((p for p in self.pattern if p <= pos), default=self.pattern[0])
            if self.bars[bar]:
                active, age = self.bars[bar][0] - 1, max(pos - hit, 0) * self.s16
                src = self.starts[active] + age * self.rate
        ys, amp = lay["orig_flip"]
        for r, y in enumerate(ys):
            clock, env, height, a = self.orig.time[r], self.e_voc[r], amp, ease(move * 2 - 1)
            if r == zoom_row:
                y, height, a = lay["intro"][0] + (y - lay["intro"][0]) * move, \
                    lay["intro"][1] + (amp - lay["intro"][1]) * move, 1
                if move < 1:
                    x = np.linspace(pa, pb, self.pw + 1)
                    clock, env = self.orig.times(r, (x[1:] + x[:-1]) / 2), self._zoomed(r, x, move)
            colour = np.tile(GREY, (self.pw, 1)).astype(float)
            playing = tf < 0 and src is not None
            if playing:
                colour[(clock >= self.intro[0]) & (clock < src)] = PLAYED
            for s in self.starts:                     # every chop stays visible the whole time
                colour[(clock >= s) & (clock < s + self.longest)] = self.dim
            if playing:
                for s in self.starts:
                    colour[(clock >= max(s, self.intro[0])) & (clock < min(s + self.longest, src))] = self.acc
            if active is not None:
                s = self.starts[active]
                chop = (clock >= s) & (clock < s + self.longest)
                colour[chop & (clock < src)] = self.acc
                env = np.where(chop, env * (1 + .35 * np.exp(-age / .12)), env)
            self._wave(im, env, y, height, colour, a)
            if src is not None and self.orig.find(src)[0] == r:
                x = self.orig.find(src)[1]
                if r == zoom_row:
                    x = self.x0 + (x - pa) / (pb - pa) * self.pw
                self._head(im, x, y, height / 2, a)
        self._breaks(im, self.orig, ys, ease((move - .8) / .2))
        if tf >= -.1:
            self._draw_flip(im, tf, 1, 1, now, bar, hit)
            put(im, self.credit, self.w / 2, lay["credit"])
            put(im, self.stage["flip"], self.w / 2, lay["flip_label"])
        else:
            put(im, self.stage["orig"], self.w / 2, lay["credit"], 1 - ease(move * 4))
            put(im, self.stage["pitch"], self.w / 2, lay["credit"], ease(move * 4 - 1))
            put(im, self.title_orig, self.w / 2, lay["title"] + 67)
        if light < 1:
            im[:] = cv2.convertScaleAbs(im, alpha=light)
        return im

    def _draw_flip(self, im, tf, a, alpha, now, bar, hit):
        lay, ys, play = self.lay, self.flip_y, self.flip.play
        amp = lay["flip"][1]
        colour = np.tile(GREY, play.shape + (1,)).astype(float)
        if tf >= 0:
            colour[play < now] = self.dim
            colour[(play >= bar * self.bar) & (play < now)] = self.acc * .7
            colour[(play >= bar * self.bar + hit * self.s16) & (play < now)] = self.acc
        for r, y in enumerate(ys):
            self._wave(im, self.e_flip[r], y, amp, colour[r], a)
            if not self.short:
                put(im, self.pit_label, self.x0 - self.pit_label.shape[1] / 2 - 14, y + lay["pit"], a)
        self._breaks(im, self.flip, ys, a)
        dx, dy = lay["time"]
        for r, x, sprite in [] if self.short else self.times:
            put(im, sprite, x + (dx if dx is not None else sprite.shape[1] / 2 - 2), ys[r] + dy, a)
        for b, item in enumerate(self.bars):
            if not item or self.short:
                continue
            st = 0 if tf < 0 or b > bar else (1 if b == bar else 2)
            r, left, _, scale = self.flip.locate(b * self.bar + 1e-6)
            mid = left + self.bar * scale / 2
            put(im, self.num[item[0] - 1][st], mid, ys[r] + lay["num"], a)
            put(im, self.pit[item[1]][st], mid, ys[r] + lay["pit"], a)
            for p in self.pattern:
                on = tf >= b * self.bar + p * self.s16
                centre = (int((left + (p + .9) * self.s16 * scale) * 16), int((ys[r] + lay["dots"]) * 16))
                cv2.circle(im, centre, (5 if on and b == bar else 3) * 16,
                           tuple(int(v * a) for v in (self.acc if on else GREY * 1.6)), -1, cv2.LINE_AA, 4)
        if tf >= 0:
            r, x = self.flip.locate(now)[:2]
            self._head(im, x, ys[r], amp * .6, alpha)

    def mix(self):
        gain, (a, b) = self.cfg.get("gain", {}), self.sections[0]
        flip, (p, q) = cut(self.a_song, a, b), self.cfg["original"]["windows"][0]
        go = gain.get("original") or match_gain(flip, cut(self.a_orig, p, q))
        gv = gain.get("vocals") or match_gain(flip, cut(self.a_voc, p, q))
        out = np.zeros((int(self.end * SR) + 1, 2), np.float32)

        def add(y, t):
            i = int(round(t * SR))
            y = y[:len(out) - i]
            out[i:i + len(y)] += y

        if not self.short:
            windows = self.cfg["original"]["windows"]
            t, last = LEAD, len(windows) - 1
            for i, (a, b) in enumerate(windows):
                add(cut(self.a_orig, a, b, .05 if i else .25, .05 if i < last else .25) * go, t)
                t += b - a
            phrase = cut(self.a_voc, *self.iso, .02, .12)
            add(phrase * gv, self.t_iso)
            add(pitch(phrase, self.iso_pitch, self.rate) * gv, self.t_pitch)
            head = int(self.t_flip * SR)
            out[:head] = soft_limit(out[:head])
        elif self.intro:
            add(soft_limit(self._glide_audio(go, gv)), self.t_in)
        t, last, x = self.t_flip, len(self.sections) - 1, .006
        for i, (a, b) in enumerate(self.sections):       # short crossfades where sections join
            pre, post = (x if i else 0), (self.outro_len if i == last else x)
            add(cut(self.a_song, a - pre, b + post, .012 if i else .0005,
                    (.5 if self.short else 1.3) if i == last else .012), t - pre)
            t += b - a
        return out

    def preview(self, path):
        if self.short:
            first = [self.t_in + 2, self.t_zoom + 2] if self.intro else [0, self.flip.length * .2]
            times = first + [self.t_flip + self.flip.length * .55, self.t_outro + self.outro_len * .6]
        else:
            times = [LEAD + self.orig.length / 2, self.t_pitch + self.iso_len / self.rate * .6,
                     self.t_flip + self.flip.length * .6, self.t_title + 1.5]
        ims = [cv2.resize(self.frame(t), (self.w // 2, self.h // 2), interpolation=cv2.INTER_AREA) for t in times]
        sheet = np.hstack(ims) if self.h > self.w else np.vstack([np.hstack(ims[:2]), np.hstack(ims[2:])])
        cv2.imwrite(str(path), sheet[..., ::-1])

    def render(self, path):
        path = Path(path)
        wav, tmp = path.with_suffix(".mix.wav"), path.with_suffix(".tmp.mp4")
        sf.write(wav, self.mix(), SR, subtype="PCM_24")
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}",
               "-r", str(FPS), "-i", "-", "-i", str(wav), "-c:v", "libx264", "-crf", "17", "-preset",
               "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart",
               "-shortest", str(tmp)]
        p, total = subprocess.Popen(cmd, stdin=subprocess.PIPE), int(self.end * FPS)
        for i in range(total):
            p.stdin.write(self.frame((i + .5) / FPS).tobytes())
            if i % FPS == 0:
                print(f"\r  {100 * i // total}%", end="", flush=True)
        p.stdin.close()
        if p.wait():
            raise SystemExit("ffmpeg failed")
        os.replace(tmp, path)
        wav.unlink()
        print(f"\r  wrote {path}")
