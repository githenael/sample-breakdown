"""Vocal isolation with the UVR MDX-Net Voc_FT model (downloaded on first use, runs on CPU)."""
import urllib.request
from pathlib import Path
import numpy as np
import soundfile as sf
from .audio import SR, load

URL = ("https://github.com/TRvlvr/model_repo/releases/download/"
       "all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx")
MODEL = Path.home() / ".cache" / "sample-breakdown" / "UVR-MDX-NET-Voc_FT.onnx"
N, HOP, BINS, FRAMES = 7680, 1024, 3072, 256


def model_path():
    if not MODEL.exists():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading vocal model (about 67 MB)...")
        tmp = MODEL.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.rename(MODEL)
    return MODEL


def isolate(x):
    import librosa
    import onnxruntime as ort
    net = ort.InferenceSession(str(model_path()), providers=["CPUExecutionProvider"])
    x = x.T
    length, chunk, trim = x.shape[1], HOP * (FRAMES - 1), N // 2
    step = chunk - 2 * trim
    pad = step - length % step
    x = np.concatenate([np.zeros((2, trim)), x, np.zeros((2, pad + trim))], 1).astype(np.float32)
    out = []
    for i in range(0, length + pad, step):
        z = librosa.stft(x[:, i:i + chunk], n_fft=N, hop_length=HOP, pad_mode="reflect")[:, :BINS]
        inp = np.stack([z[0].real, z[0].imag, z[1].real, z[1].imag])[None].astype(np.float32)
        inp[:, :, :3] = 0
        o = net.run(None, {"input": inp})[0][0]
        w = np.zeros((2, N // 2 + 1, FRAMES), np.complex64)
        w[0, :BINS], w[1, :BINS] = o[0] + 1j * o[1], o[2] + 1j * o[3]
        out.append(librosa.istft(w, hop_length=HOP, length=chunk)[:, trim:-trim])
        print(f"\r  {min(100, round(100 * (i + step) / (length + pad)))}%", end="", flush=True)
    print()
    return np.concatenate(out, 1)[:, :length].T * 1.021


def run(src, dst):
    sf.write(dst, isolate(load(src)), SR)
