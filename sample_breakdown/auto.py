"""Work out a whole project from the audio: chops, bars to show, and where the sample breathes."""
import json
import os
from pathlib import Path
import numpy as np
from .audio import SR, load


def breaths(vocal, start, end, least=.1):
    """Quiet gaps in a vocal as (start, end) times."""
    hop = SR // 40
    x = vocal[int(start * SR):int(end * SR)].mean(1)
    n = len(x) // hop
    if n < 4:
        return []
    level = 20 * np.log10(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-6)
    level = np.convolve(np.pad(level, 1, mode="edge"), np.ones(3) / 3, "valid")
    quiet = np.r_[False, level < np.percentile(level, 80) - 11, False]
    edges = np.flatnonzero(np.diff(quiet.astype(int)))
    return [(start + a * hop / SR, start + b * hop / SR) for a, b in zip(edges[::2], edges[1::2])
            if (b - a) * hop / SR >= least]


def pick_intro(vocal, windows, first_chop, semitones=0):
    """The stretch of the original to play in --short, and where to start the zoom.

    Aims for about 3 seconds of close-up and 5 more on screen once the zoom starts, moved to
    the nearest breath (or the quietest moment nearby) so nothing is cut in the middle of a word.
    """
    a, b = next((w for w in windows if w[0] <= first_chop < w[1]), windows[0])
    b = min(b + 1, len(vocal) / SR)
    start = max(a, first_chop - .15)
    room, speed = b - start, 2 ** (semitones / 12)
    gaps = breaths(vocal, start + .5, b)

    def nearest(target, low, high):
        options = [g[0] for g in gaps if low <= g[0] <= high]
        if options:
            return min(options, key=lambda t: abs(t - target))
        lo, hop = max(low, target - 1), SR // 20
        x = vocal[int(lo * SR):int(min(high, target + 1, b) * SR)].mean(1)
        x = x[:len(x) // hop * hop].reshape(-1, hop)
        return lo + float((x ** 2).mean(1).argmin()) * hop / SR if len(x) else min(target, b)

    zoom = nearest(start + min(3, room * .35), start + min(2, room * .2), start + min(4.5, room * .5))
    left = b - zoom
    end = nearest(zoom + min(5 * speed, left), zoom + min(3 * speed, left * .5), zoom + min(6.2 * speed, left))
    return {"intro": [round(float(start), 2), round(float(min(end + .06, b)), 2)], "zoom_at": round(float(zoom), 2)}


def match_gain(section, part):
    """Gain that brings `part` to about the same loudness as `section`."""
    loud = lambda x: np.sqrt(np.mean(np.sort((x.mean(1)[:len(x) // 2048 * 2048].reshape(-1, 2048) ** 2).mean(1))
                                     [-max(1, len(x) // 4096):]))
    return float(np.clip(loud(section) / max(loud(part), 1e-6), .5, 2.5))


def align(song, beat, bar, downbeat, beat_downbeat, least=.3):
    """For each bar of the song, the bar of the beat that it reuses (or None)."""
    sr, reach = SR / 4, int(.06 * SR / 4)
    from scipy.signal import resample_poly
    prep = lambda p: np.diff(resample_poly(load(p, SR, 1)[:, 0], 1, 4))
    s, b, n = prep(song), prep(beat), int(bar * sr)
    size = 2 ** int(np.ceil(np.log2(2 * n + 2 * reach)))

    def cut(x, first, pad):
        out, k = [], 0
        while (first + k * bar) * sr + n * .75 < len(x):
            i = int((first + k * bar) * sr) - pad
            piece = np.zeros(n + 2 * pad)
            lo, hi = max(i, 0), min(i + len(piece), len(x))
            piece[lo - i:hi - i] = x[lo:hi]
            out.append(piece / (np.linalg.norm(piece) + 1e-9))
            k += 1
        return np.array(out)

    fb = np.fft.rfft(cut(b, beat_downbeat, reach), size)
    result = []
    for piece in cut(s, downbeat, 0):
        c = np.fft.irfft(fb * np.conj(np.fft.rfft(piece, size)), size)[:, :2 * reach + 1].max(1)
        k = int(c.argmax())
        result.append(k + 1 if c[k] >= least else None)
    return result


def runs(bars, least=4):
    """Runs of consecutive bars with chops, allowing single empty bars inside a run."""
    out = []
    for i, b in enumerate(bars):
        if b is None:
            continue
        if out and i - out[-1][1] <= 1:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return [(a, b) for a, b in out if b - a >= least] or [(a, b) for a, b in out][:1]


def make_windows(chops, longest, total, first):
    """Stretches of the original around the chops, joined where they are close together."""
    out = []
    for c in sorted(chops):
        a, b = max(0, c - 1.1), min(total, c + longest + (11 if c == first else 1.2))
        if out and a - out[-1][1] < 4:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [[round(a, 2), round(b, 2)] for a, b in out]


def build(original, song, out, bpm, beat=None, original_vocals=None, flip_vocals=None, downbeat=0.0,
          beat_downbeat=0.0, pattern=None, bars=None, rate=None, info=None):
    from . import analyze, separate
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source = beat or song                       # chops are easier to hear without new vocals on top
    source_downbeat = beat_downbeat if beat else downbeat
    if not original_vocals:
        print("Isolating the original's vocals")
        original_vocals = out / "original_vocals.wav"
        separate.run(original, original_vocals)
    if not flip_vocals:
        print("Isolating the vocals in the " + ("beat" if beat else "song"))
        flip_vocals = out / "flip_vocals.wav"
        separate.run(source, flip_vocals)
    print("Finding the chops")
    bar = 240 / bpm
    length = len(load(source)) / SR
    every = bars or list(range(1, int((length - source_downbeat) / bar) + 1))
    r = analyze.run(original_vocals, flip_vocals, bpm, every, pattern, source_downbeat, rate=rate)
    found = dict(zip(r["analyzed"], r["bars"]))
    if beat:
        print("Lining the song up with the beat")
        chart = [found.get(b) if b else None for b in align(song, beat, bar, downbeat, beat_downbeat)]
    else:
        chart = [found.get(b) for b in range(1, max(every) + 1)]
    groups = runs(chart)
    if not groups:
        raise SystemExit("No chops found. Check --bpm and --downbeat, or give --pattern.")

    sections, shown, room = [], [], 24          # 24 bars is what fits in 9:16
    for i, (a, b) in enumerate(groups[:3]):
        b = min(b, a + (8 if i == 0 else 16), a + room)
        if b - a < 1:
            break
        sections.append({"start_bar": a + 1, "bars": b - a})
        shown += chart[a:b]
        room -= (b - a + 7) // 8 * 8
    used = list(dict.fromkeys(x[0] for x in shown if x))
    chops = [r["chops"][i - 1] for i in used]    # number chops in the order they are first heard
    shown = [[used.index(x[0]) + 1, x[1]] if x else None for x in shown]
    pitches = [x[1] for x in shown if x]
    main_pitch = max(set(pitches), key=pitches.count)
    gaps = [q - p for p, q in zip(r["pattern"], r["pattern"][1:] + [16])]
    longest = max(gaps) * bar / 16 * r["rate"]
    vocal = load(original_vocals)
    windows = make_windows(chops, longest, len(vocal) / SR, chops[0])
    short = pick_intro(vocal, windows, chops[0], main_pitch)
    iso_end = short["zoom_at"] if short["zoom_at"] - chops[0] > 2 else chops[0] + 3.5
    rel = lambda p: os.path.relpath(p, out)
    info = info or {}
    cfg = {
        "audio": {"original": rel(original), "original_vocals": rel(original_vocals), "song": rel(song)},
        "bpm": bpm, "first_downbeat": downbeat, "rate": r["rate"],
        "original": {"title": info.get("sample_title") or "Original Title",
                     "artist": info.get("sample_artist") or "Original Artist",
                     "line3": info.get("sample_line") or "", "windows": windows},
        "song": {"title": info.get("title") or "Your Song", "artist": info.get("artist") or "Your Name",
                 "line3": info.get("line") or "", "sections": sections, "outro_bars": 6, "title_at_bar": 2},
        "isolated": [chops[0], round(iso_end, 2)], "isolated_pitch": main_pitch,
        "pattern": r["pattern"], "chops": chops, "bars": shown, "short": short,
        "brand": {"header": "SAMPLE BREAKDOWN", "name": info.get("artist") or "", "accent": info.get("accent") or "#FF6A3D"},
    }
    text = json.dumps(cfg, indent=2)
    (out / "config.json").write_text(text)
    print(f"Wrote {out / 'config.json'}: {len(chops)} chops, "
          + ", ".join(f"bars {q['start_bar']}-{q['start_bar'] + q['bars'] - 1}" for q in sections))
    return cfg
