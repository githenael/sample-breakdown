"""Loading, cutting and pitching audio (needs ffmpeg on PATH)."""
import subprocess
import numpy as np

SR = 44100


def load(path, sr=SR, channels=2):
    """Decode any file ffmpeg can read to a float array of shape (samples, channels)."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", str(channels),
                        "-ar", str(sr), "-f", "f32le", "-"], stdout=subprocess.PIPE, check=True)
    return np.frombuffer(p.stdout, np.float32).reshape(-1, channels).copy()


def cut(x, start, end, fade_in=0.02, fade_out=0.04):
    y = x[max(0, int(start * SR)):int(end * SR)].copy()
    a, b = min(int(fade_in * SR), len(y)), min(int(fade_out * SR), len(y))
    if a:
        y[:a] *= np.linspace(0, 1, a)[:, None]
    if b:
        y[-b:] *= np.linspace(1, 0, b)[:, None]
    return y


def pitch(x, semitones, rate):
    """Shift by `semitones` while playing `rate` times faster."""
    k = 2 ** (semitones / 12)
    p = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                        "-af", f"asetrate={SR * k},aresample={SR},atempo={rate / k}",
                        "-f", "f32le", "-"], input=x.astype(np.float32).tobytes(),
                       stdout=subprocess.PIPE, check=True)
    return np.frombuffer(p.stdout, np.float32).reshape(-1, 2).copy()


def soft_limit(x, knee=0.7):
    over = np.abs(x) > knee
    y = x.copy()
    y[over] = np.sign(x[over]) * (knee + 0.28 * np.tanh((np.abs(x[over]) - knee) / 0.28))
    return y
