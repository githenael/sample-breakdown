"""Known-answer benchmark for the chop finder (sample_breakdown.analyze.run).

Builds a synthetic "original" vocal, then a flip made from it the same way a
producer would: a few chops, each pitched by a known number of semitones and
sped up by a known rate, played on a 16th-note pattern. Because we made the
flip, we know the right answer for every bar, so we can score the finder and
time it.

    python -m bench.known_chops            # accuracy + time
    python -m bench.known_chops --repeat 3 # median of 3 runs
"""
import argparse
import os
import statistics
import tempfile
import time

import numpy as np
import soundfile as sf

from sample_breakdown import analyze
from sample_breakdown.audio import SR, pitch

BPM, RATE, PATTERN = 96, 1.15, [0, 4, 8, 12]
CHOPS = [(4.2, +3), (11.6, -2), (19.3, +5)]         # (time in original, semitones)
BARS = [0, 0, 1, 1, 2, 2, 0, 1]                      # which chop each bar uses


def synth_vocal(seconds=30.0, seed=7):
    """A stand-in vocal: sung 'syllables' with harmonics, vibrato and gaps."""
    rng = np.random.default_rng(seed)
    y = np.zeros(int(seconds * SR), np.float32)
    t = 0.2
    while t < seconds - 0.6:
        dur = rng.uniform(0.15, 0.45)
        f0 = 261.63 * 2 ** (rng.integers(0, 19) / 12)   # C4 up to F#5
        n = int(dur * SR)
        tt = np.arange(n) / SR
        phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.006 * np.sin(2 * np.pi * 5.5 * tt))) / SR
        note = sum(np.sin(k * phase) / k for k in range(1, 7))
        env = np.minimum(1, tt / 0.02) * np.minimum(1, (dur - tt) / 0.05)
        i = int(t * SR)
        y[i:i + n] += 0.3 * note * env
        t += dur + rng.uniform(0.03, 0.2)
    return np.stack([y, y], 1)


def make_flip(orig):
    s16 = 60 / BPM / 4
    bar_len = 16 * s16
    out = np.zeros((int(len(BARS) * bar_len * SR) + SR, 2), np.float32)
    ends = PATTERN[1:] + [16]
    for b, c in enumerate(BARS):
        t0, semis = CHOPS[c]
        for hit, end in zip(PATTERN, ends):
            length = (end - hit) * s16                  # how long this hit plays in the flip
            src = orig[int(t0 * SR):int((t0 + length * RATE) * SR)]
            y = pitch(src, semis, RATE)[: int(length * SR)]
            i = int((b * bar_len + hit * s16) * SR)
            out[i:i + len(y)] += y
    return out


def score(result):
    """Fraction of bars where the right chop (by time) and pitch were found."""
    right = 0
    for b, found in enumerate(result["bars"]):
        if not found:
            continue
        chop_t = result["chops"][found[0] - 1]
        t0, semis = CHOPS[BARS[b]]
        right += abs(chop_t - t0) < 0.1 and found[1] == semis
    return right / len(BARS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=30.0, help="length of the original")
    ap.add_argument("--auto", action="store_true", help="let it find the hit pattern too")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp()
    orig = synth_vocal(a.seconds)
    o, f = os.path.join(tmp, "orig.wav"), os.path.join(tmp, "flip.wav")
    sf.write(o, orig, SR)
    sf.write(f, make_flip(orig), SR)
    times, result = [], None
    for _ in range(a.repeat):
        t = time.perf_counter()
        result = analyze.run(o, f, BPM, list(range(1, len(BARS) + 1)), pattern=None if a.auto else PATTERN)
        times.append(time.perf_counter() - t)
    print(f"\nbars right: {score(result):.0%}   speed found: {result['rate']}x (true {RATE}x)")
    print(f"time: {statistics.median(times):.2f}s (median of {len(times)})")


if __name__ == "__main__":
    main()
