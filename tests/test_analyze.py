"""The vectorized chop matcher must give the same answers as the original loop."""
import numpy as np

from sample_breakdown import analyze
from sample_breakdown.analyze import BPS, FR


def match_bar_loop(flip, f_energy, orig, o_energy, start, s16, pattern, shifts, rates):
    """The original implementation (Python loop over frames), kept as the reference."""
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


def test_vectorized_matches_the_loop():
    rng = np.random.default_rng(0)
    bins = 36 * 4 + 18
    orig = rng.standard_normal((bins, 900)).astype(np.float32)
    flip = rng.standard_normal((bins, 700)).astype(np.float32)
    oe, fe = rng.uniform(0, 1.2, 900), rng.uniform(0, 1.2, 700)
    # Plant a chop: bar frames copy the original from frame 300 on, shifted 2 semitones.
    flip[:, 100:280] = np.roll(orig[:, 300:480], 2 * BPS, axis=0)
    s16 = 60 / 96 / 4
    shifts, rates = range(-3, 4), [0.85, 1.0, 1.15]
    views = {sh: analyze.shifted_original(orig, oe, sh) for sh in shifts}
    for pattern in ([0], [0, 4, 8, 12], [0, 4, 10]):
        for start in (100 / FR, 200 / FR):
            want = match_bar_loop(flip, fe, orig, oe, start, s16, pattern, shifts, rates)
            got = analyze.match_bar(flip, fe, orig, oe, start, s16, pattern, shifts, rates, views)
            assert got[1:] == want[1:], (pattern, start, got, want)
            assert abs(got[0] - want[0]) < 1e-4


def test_views_are_optional():
    rng = np.random.default_rng(1)
    bins = 36 * 4 + 18
    orig = rng.standard_normal((bins, 400)).astype(np.float32)
    flip = rng.standard_normal((bins, 300)).astype(np.float32)
    oe, fe = np.ones(400), np.ones(300)
    args = (flip, fe, orig, oe, 0.5, 60 / 96 / 4, [0, 8], range(-2, 3), [1.0])
    assert analyze.match_bar(*args) == analyze.match_bar(*args, views=None)
