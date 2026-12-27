"""The music must be gone right up to where the sound starts and stops. Needs no recordings."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
import engine
from engine import SR

GAP = int(0.025 * SR)  # sound tracks in video often end, or start, with a moment of silence


def level(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)


@pytest.mark.parametrize("silent", ["nothing", "start", "end", "middle"])
def test_removes_music_at_the_edges_of_the_sound(silent):
    rng = np.random.default_rng(5)
    n = 8 * SR
    ref = np.cumsum(rng.standard_normal((n + 2 * SR, 2)), 0)
    ref = 0.1 * (ref[200:] - ref[:-200]) / 14  # music-like: more bass than treble
    ref = ref.astype(np.float32)
    lag = -SR
    speech = 0.05 * rng.standard_normal((n, 1)) * (np.sin(np.arange(n) / SR * 5) > 0.3)[:, None]
    speech[:SR] = speech[-SR:] = speech[n // 2 - SR // 4:n // 2 + SR // 4] = 0  # only music is measured there
    mix = (0.8 * ref[SR:SR + n] + speech).astype(np.float32)
    gap = {"nothing": slice(0, 0), "start": slice(0, GAP), "end": slice(n - GAP, n),
           "middle": slice(n // 2, n // 2 + GAP)}[silent]
    mix[gap] = 0
    music = np.zeros_like(mix)
    engine.estimate_music(mix, ref, [(0, n, lag, 0.0)], engine.SHORT_TAPS, music)
    left = mix - music - speech
    around = {"nothing": [0, n], "start": [0, GAP], "end": [n - GAP, n], "middle": [n // 2, n // 2 + GAP]}[silent]
    for at in [0, n, *around]:
        near = left[max(0, at - SR // 10):at + SR // 10]
        assert level(near) < level(mix) - 30, f"music left around {at / SR:.2f} s"
