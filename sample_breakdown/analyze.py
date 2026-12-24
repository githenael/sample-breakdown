"""Work out which slices of the original each bar of a flip uses, and at what pitch.

Both inputs should be isolated vocals. For every bar the hit pattern (for example 16ths
0, 4, 10) is matched against the whole original at each pitch and speed. Bars that start
from the same place in the original are grouped into one chop.
"""
import numpy as np
from .audio import load

SR, HOP, BPS = 22050, 256, 3          # BPS = pitch bins per semitone
FR = SR / HOP


def features(y):
    import librosa
    from scipy.ndimage import uniform_filter1d
    c = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C4"),
                           n_bins=36 * 4 + 18, bins_per_octave=12 * BPS))
    energy = np.sqrt((c ** 2).sum(0))
    logc = np.log1p(30 * c / (c.max(0) + 1e-6 * c.max()))
    return ((logc - uniform_filter1d(logc, 31, axis=0)).astype(np.float32),
            energy / np.percentile(energy, 95))


def shifted_original(orig, o_energy, shift):
    """The original's features lined up for a pitch shift, unit-normalized per frame.

    Depends only on the shift, so run() computes it once per shift and every bar
    reuses it (it used to be recomputed for every bar, pattern and rate).
    """
    b = int(round(shift * BPS))
    n = orig.shape[0] - abs(b)
    z = orig[:n] if b >= 0 else orig[-b:]
    return z / (np.linalg.norm(z, axis=0) + 1e-6) * (o_energy > .05)


def bar_scores(flip, f_energy, orig, o_energy, start, s16, patterns, shifts, rates, views=None):
    """Best (score, semitones, rate, original time) for one bar, for every (pattern, rate).

    For each pitch shift, m[f, t] is the cosine similarity of bar frame f and
    original frame t. m depends only on the bar and the shift, so it is computed
    once here and every candidate hit pattern and playback rate is scored
    against it. (Before, every pattern and every rate tried in the fine speed
    search recomputed it: the matrix product was over half the run time.)
    `views` caches shifted_original() per shift across bars.
    """
    i0, i1 = int(start * FR), int((start + 16 * s16) * FR)
    bar, w = flip[:, i0:i1], np.minimum(f_energy[i0:i1], 1)
    keys = [(tuple(p), r) for p in patterns for r in rates]
    best = {k: (-1, 0, 0, 0) for k in keys}
    for shift in shifts:
        b = int(round(shift * BPS))
        n = bar.shape[0] - abs(b)
        q = bar[b:] if b >= 0 else bar[:n]
        q = q / (np.linalg.norm(q, axis=0) + 1e-6)
        z = views[shift] if views is not None and shift in views else shifted_original(orig, o_energy, shift)
        m = q.T @ z                                    # once per (bar, shift)
        for pattern, rate in keys:
            ends = list(pattern[1:]) + [16]
            acc, weight = np.zeros(m.shape[1], np.float32), 1e-6
            for hit, end in zip(pattern, ends):
                for f in range(int(hit * s16 * FR) + 2, min(int((end - .3) * s16 * FR), len(w))):
                    o = int(round((f / FR - hit * s16) * rate * FR))
                    acc[:m.shape[1] - o] += w[f] * m[f, o:]
                    weight += w[f]
            j = int(acc.argmax())
            if acc[j] / weight > best[(pattern, rate)][0]:
                best[(pattern, rate)] = (float(acc[j] / weight), float(shift), float(rate), j / FR)
    return best


def match_bar(flip, f_energy, orig, o_energy, start, s16, pattern, shifts, rates, views=None):
    """Best (score, semitones, rate, original time) for one bar and one hit pattern."""
    found = bar_scores(flip, f_energy, orig, o_energy, start, s16, [pattern], shifts, rates, views)
    return max(found.values(), key=lambda x: x[0])


PATTERNS = [[0], [0, 8], [0, 4, 8, 12], [0, 4, 10], [0, 6, 12], [0, 6, 10], [0, 3, 6, 12], [0, 12], [0, 4]]


def run(orig_path, flip_path, bpm, bars, pattern=None, downbeat=0.0, threshold=.6,
        shifts=range(-12, 13), rate=None, tolerance=.12):
    s16 = 60 / bpm / 4
    orig, oe = features(load(orig_path, SR, 1)[:, 0])
    flip, fe = features(load(flip_path, SR, 1)[:, 0])
    at = lambda b: downbeat + (b - 1) * 16 * s16
    bars = [b for b in bars if at(b + 1) * FR <= flip.shape[1]]
    views = {sh: shifted_original(orig, oe, sh) for sh in shifts}   # once per shift, shared by every bar
    match = lambda b, pat, sh, rates: match_bar(flip, fe, orig, oe, at(b), s16, pat, sh, rates, views)
    energy = {b: float(np.minimum(fe[int(at(b) * FR):int(at(b + 1) * FR)], 1).mean()) for b in bars}
    busy = [b for b in bars if energy[b] > .1][:8] or bars[:8]      # bars that actually have a vocal
    coarse = [rate] if rate else np.arange(.7, 2.05, .15)
    top = lambda found: sorted(found, reverse=True)[:max(3, len(found) // 2)]
    scan = lambda b, pats, sh, rates: bar_scores(flip, fe, orig, oe, at(b), s16, pats, sh, rates, views)
    if pattern is None:              # every pattern scored from one similarity matrix per bar and shift
        per_bar = [scan(b, PATTERNS, shifts, coarse) for b in busy]
        best_of = lambda found, p: max((v for (pp, _), v in found.items() if pp == tuple(p)), key=lambda x: x[0])
        scores = {tuple(p): np.mean([f[0] for f in top([best_of(fb, p) for fb in per_bar])])
                  for p in PATTERNS}
        pattern = list(max(scores, key=scores.get))
        print("hit pattern (16ths): " + ", ".join(str(p) for p in pattern))
    pattern = [int(p) if p == int(p) else p for p in pattern]
    if rate is None:                  # one speed for the whole flip
        good = top([match(b, pattern, shifts, coarse) for b in busy])
        centre, pitch = np.median([g[2] for g in good]), {g[1] for g in good}
        fine = np.arange(centre - .15, centre + .16, .025)
        per_bar = [scan(b, [pattern], pitch, fine) for b in busy]    # all fine rates in one pass per bar
        score = [sum(f[0] for f in top([fb[(tuple(pattern), q)] for fb in per_bar])) for q in fine]
        rate = round(float(fine[int(np.argmax(score))]), 3)
    print(f"speed: {rate}x")
    chops, result = [], []
    for b in bars:
        score, shift, _, t = match(b, pattern, shifts, [rate]) if energy[b] > .03 else (0, 0, 0, 0)
        if score < threshold:
            result.append(None)
            print(f"bar {b:3d}  -")
            continue
        for i, c in enumerate(chops):
            if abs(np.mean(c) - t) < tolerance:
                c.append(t)
                break
        else:
            i = len(chops)
            chops.append([t])
        result.append([i + 1, int(shift)])
        print(f"bar {b:3d}  chop {i + 1}  {int(shift):+d} st  original {t:7.2f}s  score {score:.2f}")
    return {"rate": rate, "pattern": pattern, "analyzed": bars,
            "chops": [round(float(np.mean(c)), 2) for c in chops], "bars": result}
