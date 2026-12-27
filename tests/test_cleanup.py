"""Leftover music removal, on synthetic sound: no recordings or AI models needed."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
import cleanup

SR = cleanup.SR


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))))


def make():
    """Voice that is silent every other second, and music."""
    rng = np.random.default_rng(0)
    n = 12 * SR
    voice = rng.standard_normal((n, 1)) * 0.1 * ((np.arange(n) // SR) % 2)[:, None]
    return voice.astype(np.float32), (rng.standard_normal((n, 1)) * 0.3).astype(np.float32)


def test_leftover_music_goes_and_voice_stays():
    voice, music = make()
    dirty = voice + 0.03 * music
    out = cleanup._suppress_leftovers(dirty, music)
    pause, speech = slice(int(2.2 * SR), int(2.8 * SR)), slice(int(3.2 * SR), int(3.8 * SR))
    assert rms_db(out[pause]) < rms_db(dirty[pause]) - 10
    assert abs(rms_db(out[speech]) - rms_db(voice[speech])) < 0.5


def test_sound_without_music_is_untouched():
    voice, music = make()
    music[6 * SR:] = 0
    out = cleanup._suppress_leftovers(voice, music)
    assert np.abs(out - voice)[7 * SR:].max() < 1e-5
    assert np.abs(cleanup._suppress_leftovers(voice, music * 0) - voice).max() < 1e-5
