"""Cleanup of a Residual.

Demucs keeps the voice, the known music guides removal of what is left of it,
DeepFilterNet quiets the pauses.
"""

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from demucs.api import Separator
from scipy.signal import resample_poly

from engine import SR, _istft, _smooth, _stft

CHUNK = 60 * SR
OVERLAP = 4 * SR
FADE = SR
# More attenuation makes pauses quieter but starts to eat the voice (measured in tests)
ATTENUATION_DB = 13
PASSES_ALONE = 6  # Demucs runs averaged when no Reference helped; sounds better, takes about 4 times as long
LEAK_PERCENTILE = 3  # the quietest moments hold no voice; higher eats the voice when pauses are few
LEAK_MARGIN = 8  # leftovers vary around the learned level; more margin costs voice
MUSIC_FLOOR = 10 ** (-25 / 20)  # never mute fully, that sounds like warbling
DEEP_FILTER = Path(__file__).parents[1] / "bin" / "deep-filter"

_separator = None


def _demucs(x, passes=1):
    global _separator
    if _separator is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _separator = Separator("htdemucs", device=device)
    _separator.update_parameter(shifts=passes)
    stereo = np.repeat(x, 2 // x.shape[1], axis=1)
    low = resample_poly(stereo, 147, 160).astype(np.float32)
    _, stems = _separator.separate_tensor(torch.from_numpy(low.T.copy()), 44_100)
    voice = resample_poly(stems["vocals"].cpu().numpy().T, 160, 147)[:len(x)]
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return voice if x.shape[1] == 2 else voice.mean(1, keepdims=True)


def _suppress_leftovers(voice, music):
    """Turn `voice` down where it is no louder than the leftovers `music` is expected to cause.

    The leftovers are taken as the music times one leakage factor per frequency.
    """
    out = np.empty_like(voice)
    for c in range(voice.shape[1]):
        spec = _stft(voice[:, c])
        power = np.abs(spec) ** 2
        loud = _smooth(_smooth(np.abs(_stft(music[:, c])) ** 2, 9, 1), 9, 0)
        ratio = _smooth(_smooth(power, 9, 1), 9, 0) / (loud + 1e-12)
        # moments with little or no music say nothing about leakage
        enough = np.maximum(np.median(loud, 1), 0.1 * loud.mean(1))[:, None]
        ratio[loud < enough] = np.nan
        leak = np.minimum(np.nanpercentile(ratio, LEAK_PERCENTILE, axis=1), 1)
        leftovers = LEAK_MARGIN * _smooth(leak, 9)[:, None] * loud
        gain = 1 - leftovers / (_smooth(_smooth(power, 5, 1), 5, 0) + 1e-12)
        out[:, c] = _istft(spec * np.maximum(gain, MUSIC_FLOOR).astype(np.float32), len(voice))
    return out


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


def clean(mix, music, out, folder, progress=lambda f: None, passes=1):
    """Write the Clean Residual into `out`; `music` is the estimated music inside `mix`."""
    total = len(mix)
    starts = list(range(0, max(1, total - OVERLAP), CHUNK - OVERLAP))
    for i, start in enumerate(starts):
        stop = min(total, start + CHUNK)
        known = np.asarray(music[start:stop])
        voice = _demucs(mix[start:stop] - known, passes)
        y = _deep_filter(_suppress_leftovers(voice, known), Path(folder))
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
