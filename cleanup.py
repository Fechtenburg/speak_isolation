"""AI cleanup of a Residual: Demucs keeps the voice, DeepFilterNet quiets the pauses."""

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from demucs.api import Separator
from scipy.signal import resample_poly

SR = 48_000
CHUNK = 60 * SR
OVERLAP = 4 * SR
FADE = SR
# More attenuation makes pauses quieter but starts to eat the voice (measured in tests)
ATTENUATION_DB = 14
DEEP_FILTER = Path(__file__).parent / "bin" / "deep-filter"

_separator = None


def _demucs(x):
    global _separator
    if _separator is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _separator = Separator("htdemucs", device=device, shifts=1)
    stereo = np.repeat(x, 2 // x.shape[1], axis=1)
    low = resample_poly(stereo, 147, 160).astype(np.float32)
    _, stems = _separator.separate_tensor(torch.from_numpy(low.T.copy()), 44_100)
    voice = resample_poly(stems["vocals"].cpu().numpy().T, 160, 147)[:len(x)]
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return voice if x.shape[1] == 2 else voice.mean(1, keepdims=True)


def _deep_filter(x, folder):
    peak = float(np.abs(x).max())
    if peak < 1e-5:
        return x
    source, target = folder / "chunk.wav", folder / "filtered"
    sf.write(source, x * (0.9 / peak), SR, "PCM_16")  # the tool only reads 16 bit
    run = subprocess.run([DEEP_FILTER, "-D", "-a", str(ATTENUATION_DB), "-o", target, source],
                         capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f"deep-filter failed: {run.stderr.strip()[-300:]}")
    y = sf.read(target / "chunk.wav", dtype="float32", always_2d=True)[0]
    # delay compensation drops the last few milliseconds
    y = np.pad(y, ((0, max(0, len(x) - len(y))), (0, 0)))[:len(x)]
    return y * (peak / 0.9)


def clean(read, total, out, folder, progress=lambda f: None):
    """Write the Clean Residual into `out`; read(start, stop) returns the Residual."""
    starts = list(range(0, max(1, total - OVERLAP), CHUNK - OVERLAP))
    for i, start in enumerate(starts):
        stop = min(total, start + CHUNK)
        y = _deep_filter(_demucs(read(start, stop)), Path(folder))
        if i == 0:
            out[start:stop] = y
        else:
            # skip the first seconds, where the models have no context yet
            skip = OVERLAP - FADE
            ramp = np.linspace(0, 1, FADE, dtype=np.float32)[:, None]
            a, b = start + skip, start + OVERLAP
            out[a:b] = out[a:b] * (1 - ramp) + y[skip:OVERLAP] * ramp
            out[b:stop] = y[OVERLAP:]
        progress((i + 1) / len(starts))
