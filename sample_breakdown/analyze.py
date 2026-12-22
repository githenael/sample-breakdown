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


def match_bar(flip, f_energy, orig, o_energy, start, s16, pattern, shifts, rates):
    """Best (score, semitones, rate, original time) for one bar."""
    i0, i1 = int(start * FR), int((start + 16 * s16) * FR)
    bar, w = flip[:, i0:i1], np.minimum(f_energy[i0:i1], 1)
    ends = list(pattern[1:]) + [16]
    best = (-1, 0, 0, 0)
    for shift in shifts:
        b = int(round(shift * BPS))
        n = bar.shape[0] - abs(b)
        q, z = (bar[b:], orig[:n]) if b >= 0 else (bar[:n], orig[-b:])
        q = q / (np.linalg.norm(q, axis=0) + 1e-6)
        z = z / (np.linalg.norm(z, axis=0) + 1e-6) * (o_energy > .05)
        m = q.T @ z
        for rate in rates:
            acc, weight = np.zeros(m.shape[1], np.float32), 1e-6
            for hit, end in zip(pattern, ends):
                for f in range(int(hit * s16 * FR) + 2, min(int((end - .3) * s16 * FR), len(w))):
                    o = int(round((f / FR - hit * s16) * rate * FR))
                    acc[:m.shape[1] - o] += w[f] * m[f, o:]
                    weight += w[f]
            j = int(acc.argmax())
            if acc[j] / weight > best[0]:
                best = (float(acc[j] / weight), float(shift), float(rate), j / FR)
    return best


def run(orig_path, flip_path, bpm, bars, pattern, downbeat=0.0, threshold=.6,
        shifts=range(-12, 13), rate=None, tolerance=.12):
    s16 = 60 / bpm / 4
    orig, oe = features(load(orig_path, SR, 1)[:, 0])
    flip, fe = features(load(flip_path, SR, 1)[:, 0])
    at = lambda b: downbeat + (b - 1) * 16 * s16
    bars = [b for b in bars if at(b + 1) * FR <= flip.shape[1]]
    if rate is None:                  # rough pass to find one speed for the whole flip
        coarse = np.arange(.7, 2.05, .15)
        first = [match_bar(flip, fe, orig, oe, at(b), s16, pattern, shifts, coarse) for b in bars[:8]]
        good = sorted(first, reverse=True)[:4]
        centre, pitch = np.median([g[2] for g in good]), {g[1] for g in good}
        fine = np.arange(centre - .12, centre + .13, .025)
        score = [sum(match_bar(flip, fe, orig, oe, at(b), s16, pattern, pitch, [r])[0]
                     for b in bars[:8]) for r in fine]
        rate = round(float(fine[int(np.argmax(score))]), 3)
    print(f"speed: {rate}x")
    chops, result = [], []
    for b in bars:
        score, shift, _, t = match_bar(flip, fe, orig, oe, at(b), s16, pattern, shifts, [rate])
        if score < threshold:
            result.append(None)
            print(f"bar {b:3d}  no confident match (best {score:.2f})")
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
    return {"rate": rate, "chops": [round(float(np.mean(c)), 2) for c in chops], "bars": result}
