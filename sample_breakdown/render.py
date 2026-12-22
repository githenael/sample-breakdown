"""Draw the breakdown video from a project config."""
import os
import subprocess
from pathlib import Path
import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from .audio import SR, cut, load, pitch, soft_limit

W, H, FPS = 1920, 1080, 30
X0, PW, GAP = 193, 1534, 44            # waveform left edge, width, and gap between sections
LEAD, REST = 0.5, 0.35                 # silence before the video starts / between stages
WHITE, MUTED = (255, 255, 255), (150, 150, 152)
GREY, PLAYED = np.array([52, 52, 54]), np.array([112, 112, 114])
FONTS = Path(__file__).parent / "fonts"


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
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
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
    """One waveform made of one or more time windows with gaps between them."""

    def __init__(self, windows):
        self.windows = [tuple(w) for w in windows]
        self.length = sum(b - a for a, b in self.windows)
        self.scale = (PW - GAP * (len(self.windows) - 1)) / self.length
        self.left, x = [], float(X0)
        for a, b in self.windows:
            self.left.append(x)
            x += (b - a) * self.scale + GAP
        self.gaps = [x - GAP / 2 for x in self.left[1:]]

    def x(self, t):
        """File time -> pixel."""
        for i, (a, b) in enumerate(self.windows):
            if t <= b + .01 or i == len(self.windows) - 1:
                return self.left[i] + (max(t, a) - a) * self.scale

    def at(self, played):
        """Seconds played -> file time."""
        for a, b in self.windows:
            if played < b - a:
                return a + played
            played -= b - a
        return self.windows[-1][1]

    def draw_data(self, audio, percentile=99.7):
        e = -np.ones(PW)
        for (a, b), left in zip(self.windows, self.left):
            i, n = int(round(left - X0)), int(round((b - a) * self.scale))
            n = min(n, PW - i)
            e[i:i + n] = envelope(audio, a, b, n)
        return np.where(e >= 0, e / max(np.percentile(e[e >= 0], percentile), 1e-6), -1)


class Breakdown:
    def __init__(self, cfg, base="."):
        base = Path(base)
        self.cfg = cfg
        o, s, a = cfg["original"], cfg["song"], cfg["audio"]
        self.bar = 240 / cfg["bpm"]
        self.s16, self.rate = self.bar / 16, cfg["rate"]
        self.pattern = cfg.get("pattern", [0])
        self.starts, self.bars = cfg["chops"], cfg["bars"]
        self.iso, self.iso_pitch = cfg["isolated"], cfg["isolated_pitch"]
        down = cfg.get("first_downbeat", 0)
        time_of = lambda b: down + (b - 1) * self.bar
        sections = [(time_of(q["start_bar"]), time_of(q["start_bar"] + q["bars"])) for q in s["sections"]]
        total = sum(q["bars"] for q in s["sections"])
        if len(self.bars) != total:
            raise SystemExit(f'"bars" has {len(self.bars)} entries but the sections add up to {total} bars')
        for item in self.bars:
            if item and not 1 <= item[0] <= len(self.starts):
                raise SystemExit(f"bar entry {item} points at a chop that is not in \"chops\"")

        self.orig, self.flip = Track(o["windows"]), Track(sections)
        # timeline (video seconds)
        self.t_iso = LEAD + self.orig.length + REST
        self.iso_len = self.iso[1] - self.iso[0]
        self.t_pitch = self.t_iso + self.iso_len + REST
        self.t_flip = self.t_pitch + self.iso_len / self.rate + REST
        self.t_outro = self.t_flip + self.flip.length
        self.outro_len = s.get("outro_bars", 6) * self.bar
        self.t_title = self.t_outro + s.get("title_at_bar", 2) * self.bar
        self.end = self.t_outro + self.outro_len

        self.a_orig, self.a_song = load(base / a["original"]), load(base / a["song"])
        self.a_voc = load(base / a["original_vocals"])
        tail = sections[-1][1]
        self.e_orig, self.e_voc = self.orig.draw_data(self.a_orig), self.orig.draw_data(self.a_voc)
        self.e_flip = self.flip.draw_data(self.a_song, 100)
        self.e_outro = envelope(self.a_song, tail, tail + self.outro_len, PW)
        self.e_outro /= max(np.percentile(self.e_outro, 99.8), 1e-6)

        ends = list(self.pattern[1:]) + [16]
        self.longest = max(b - p for p, b in zip(self.pattern, ends)) * self.s16 * self.rate
        self.px = X0 + np.arange(PW) + .5
        self.regions = [(self.orig.x(t), self.orig.x(t + self.longest)) for t in self.starts]
        self.inside = [(self.px >= p) & (self.px < q) for p, q in self.regions]
        self.label_x = self._spread([(p + q) / 2 for p, q in self.regions])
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
        self.title_orig, self.title_song = self._title(self.cfg["original"]), self._title(self.cfg["song"])
        stage = lambda t: text([(t, font(800, 30), acc)], 2)
        self.stage = {"orig": stage("ORIGINAL"), "iso": stage("VOCAL ISOLATED"), "flip": stage("THE FLIP"),
                      "pitch": stage(f"PITCHED {'DOWN' if self.iso_pitch < 0 else 'UP'}  {self.iso_pitch:+d} SEMITONES")}
        looks = ((24, (105, 105, 108)), (34, WHITE), (24, acc))        # upcoming, active, played
        self.num = [[text([(str(i + 1), font(800, z), c)]) for z, c in looks] for i in range(len(self.starts))]
        looks = ((600, 20, (95, 95, 98)), (800, 24, WHITE), (600, 20, (185, 185, 188)))
        self.pit = {p: [text([(f"{p:+d}" if p else "0", font(w, z), c)]) for w, z, c in looks]
                    for p in {b[1] for b in self.bars if b}}
        self.semitones = text([("SEMITONES", font(600, 16), (120, 120, 123))], 1.5)
        self.times = [text([(f"{round(a) // 60}:{round(a) % 60:02d}", font(600, 20), MUTED)]) for a, _ in self.flip.windows]

    @staticmethod
    def _title(info):
        rows = [(text([(info["title"], font(800, 48), WHITE)]), 48),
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
        y0, y1 = max(0, int(cy) - m), min(H, int(cy) + m + 1)
        cover = np.clip(h[None] - np.abs(np.arange(y0, y1)[:, None] - cy) + .5, 0, 1) * alpha
        area = im[y0:y1, X0:X0 + PW]
        np.maximum(area, (cover[..., None] * colour[None]).astype(np.uint8), out=area)

    @staticmethod
    def _head(im, x, cy, h, alpha):
        x = int(round(x))
        im[int(cy - h):int(cy + h), x - 1:x + 2] = int(255 * alpha)

    @staticmethod
    def _breaks(im, track, cy, alpha):
        for g in track.gaps:
            for dx in (-5, 5):
                cv2.line(im, (int(g + dx - 5), int(cy + 13)), (int(g + dx + 5), int(cy - 13)),
                         (int(90 * alpha),) * 3, 2, cv2.LINE_AA)

    def _plain(self):
        return np.tile(GREY, (PW, 1)).astype(float)

    def frame(self, t):
        im = np.zeros((H, W, 3), np.uint8)
        put(im, self.header, W / 2, 84)
        put(im, self.name, W - 160, 84)
        return self._outro(im, t) if t > self.t_outro + .45 else self._main(im, t)

    def _outro(self, im, t):
        a = ease((t - self.t_outro - .45) / .7) * (1 - ease((t - self.end + 1.2) / 1.0))
        x = X0 + min((t - self.t_outro) / self.outro_len, 1) * PW
        colour = self._plain()
        colour[self.px < x] = self.acc
        self._wave(im, self.e_outro, 540, 105, colour, a)
        self._head(im, min(x, X0 + PW), 540, 56, a)
        put(im, self.title_song, W / 2, 957, ease((t - self.t_title + .05) / .3) * a)
        return im

    def _main(self, im, t):
        px, n = self.px, len(self.starts)
        alpha = ease(t / .4) * (1 - ease((t - self.t_outro + .15) / .6))
        move = ease((t - (self.t_flip - REST - .1)) / .45)       # top wave slides up for the flip
        top, bottom, tf = 505 - 105 * move, 628, t - self.t_flip
        k = ease((t - (self.t_iso - REST)) / .3)
        env = np.where(self.e_orig < 0, -1, self.e_orig * (1 - k) + self.e_voc * k)
        colour, state, src = self._plain(), [0] * n, None
        in_orig = t < self.t_iso - REST
        if in_orig:
            stage, since = "orig", 0
            src = self.orig.at(np.clip(t - LEAD, 0, self.orig.length))
            x = self.orig.x(src)
            colour[px < x] = PLAYED
            for i, (p, q) in enumerate(self.regions):
                colour[self.inside[i] & (px < x)] = self.acc
                state[i] = 2 if x >= q else int(x >= p)
        elif t < self.t_flip - REST:
            pitched = t >= self.t_pitch - REST / 2
            stage, since = ("pitch", self.t_pitch - REST / 2) if pitched else ("iso", self.t_iso - REST)
            begin, speed = (self.t_pitch, self.rate) if pitched else (self.t_iso, 1)
            src = self.iso[0] + np.clip((t - begin) * speed, 0, self.iso_len)
            r = (px >= self.orig.x(self.iso[0])) & (px < self.orig.x(self.iso[1]))
            colour[r] = self.dim
            colour[r & (px < self.orig.x(src))] = self.acc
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
                    colour[self.inside[i] & (px < self.orig.x(src))] = self.acc
                    env = np.where(self.inside[i], env * (1 + .35 * np.exp(-age / .12)), env)
                    state[i] = 1
        self._wave(im, env, top, 92, colour, alpha)
        self._breaks(im, self.orig, top, alpha)
        if in_orig or tf >= 0:
            for i in range(n):
                put(im, self.num[i][state[i]], self.label_x[i], top - 150, alpha)
        if src is not None:
            self._head(im, self.orig.x(src), top, 46, alpha)

        if move > 0:
            a, colour = move * alpha, self._plain()
            fx = lambda s: self.flip.x(self.flip.at(s))
            if tf >= 0:
                x = fx(now)
                colour[px < x] = self.dim
                colour[(px >= fx(bar * self.bar + 1e-6)) & (px < x)] = self.acc * .7
                colour[(px >= fx(bar * self.bar + hit * self.s16 + 1e-6)) & (px < x)] = self.acc
            self._wave(im, self.e_flip, bottom, 88, colour, a)
            self._breaks(im, self.flip, bottom, a)
            for sprite, left in zip(self.times, self.flip.left):
                put(im, sprite, left + sprite.shape[1] / 2 - 2, bottom - 108, a)
            for b, item in enumerate(self.bars):
                if not item:
                    continue
                st = 0 if tf < 0 or b > bar else (1 if b == bar else 2)
                left = fx(b * self.bar + 1e-6)
                mid = left + self.bar * self.flip.scale / 2
                put(im, self.num[item[0] - 1][st], mid, bottom + 116, a)
                put(im, self.pit[item[1]][st], mid, bottom + 178, a)
                for p in self.pattern:
                    on = tf >= b * self.bar + p * self.s16
                    centre = (int((left + (p + .9) * self.s16 * self.flip.scale) * 16), int((bottom + 146) * 16))
                    cv2.circle(im, centre, (5 if on and b == bar else 3) * 16,
                               tuple(int(v * a) for v in (self.acc if on else GREY * 1.6)), -1, cv2.LINE_AA, 4)
            put(im, self.semitones, X0 - self.semitones.shape[1] / 2 - 14, bottom + 178, a)
            if tf >= 0:
                self._head(im, x, bottom, 52, alpha)
        put(im, self.stage[stage], W / 2, 196, ease((t - since) / .25) * alpha)
        put(im, self.title_orig, W / 2, 957, ease(t / .4) * (1 - ease((t - (self.t_flip - REST - .1)) / .25)))
        put(im, self.title_song, W / 2, 957, ease((tf + .1) / .35) * alpha)
        return im

    def mix(self):
        gain = self.cfg.get("gain", {})
        go, gv = gain.get("original", 1.0), gain.get("vocals", 1.0)
        out = np.zeros((int(self.end * SR) + 1, 2), np.float32)

        def add(y, t):
            i = int(round(t * SR))
            y = y[:len(out) - i]
            out[i:i + len(y)] += y

        t, last = LEAD, len(self.orig.windows) - 1
        for i, (a, b) in enumerate(self.orig.windows):
            add(cut(self.a_orig, a, b, .05 if i else .25, .05 if i < last else .25) * go, t)
            t += b - a
        phrase = cut(self.a_voc, *self.iso, .02, .12)
        add(phrase * gv, self.t_iso)
        add(pitch(phrase, self.iso_pitch, self.rate) * gv, self.t_pitch)
        head = int(self.t_flip * SR)
        out[:head] = soft_limit(out[:head])
        t, last, x = self.t_flip, len(self.flip.windows) - 1, .006
        for i, (a, b) in enumerate(self.flip.windows):       # short crossfades where sections join
            pre, post = (x if i else 0), (self.outro_len if i == last else x)
            add(cut(self.a_song, a - pre, b + post, .012 if i else .0005, 1.3 if i == last else .012), t - pre)
            t += b - a
        return out

    def preview(self, path):
        times = [LEAD + self.orig.length / 2, self.t_pitch + self.iso_len / self.rate * .6,
                 self.t_flip + self.flip.length * .6, self.t_title + 1.5]
        ims = [cv2.resize(self.frame(t), (960, 540), interpolation=cv2.INTER_AREA) for t in times]
        sheet = np.vstack([np.hstack(ims[:2]), np.hstack(ims[2:])])
        cv2.imwrite(str(path), sheet[..., ::-1])

    def render(self, path):
        path = Path(path)
        wav, tmp = path.with_suffix(".mix.wav"), path.with_suffix(".tmp.mp4")
        sf.write(wav, self.mix(), SR, subtype="PCM_24")
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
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
