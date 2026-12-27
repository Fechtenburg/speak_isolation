"""Run with: uv run pytest. Uses real recordings; set SPEECH, MUSIC, OTHER_MUSIC to use your own."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / "app"), str(Path(__file__).parent)]
import engine
import pairs

pytestmark = pytest.mark.skipif(
    not all(Path(p).exists() for p in (pairs.SPEECH, pairs.MUSIC, pairs.OTHER)), reason="test recordings missing")
SECONDS = 30


def removed_db(pair):
    places, taps = engine.locate(pair["mix"], pair["ref"])
    music = np.zeros_like(pair["mix"])
    engine.estimate_music(pair["mix"], pair["ref"], places, taps, music)
    return 20 * np.log10(pairs.rms(pair["music"]) / pairs.rms(pair["music"] - music)), places


@pytest.mark.parametrize("song", ["MUSIC", "OTHER"])  # full-range song, bass-heavy song
@pytest.mark.parametrize("kind,minimum,drift", [("digital", 35, 0), ("digital_aac", 23, 0), ("acoustic", 21, 40e-6)])
def test_removes_music(monkeypatch, kind, minimum, drift, song):
    monkeypatch.setattr(pairs, "MUSIC", getattr(pairs, song))
    removed, found = removed_db(pairs.make(kind, SECONDS))
    assert removed > minimum
    assert len(found) == 1
    assert abs(found[0][3] - drift) < 0.5e-6


def test_finds_quiet_music_when_a_repeated_bar_gets_more_votes(monkeypatch):
    monkeypatch.setattr(pairs, "MUSIC", pairs.OTHER)
    removed, found = removed_db(pairs.make("acoustic", SECONDS, 0))
    assert removed > 10
    assert len(found) == 1
    assert abs(found[0][3] - 40e-6) < 0.5e-6


# sections of different length, some from the middle of the Reference, silence after the third
REPEATS = [(0, 0), (6.31, 0), (12.5, 2.2), (21.127, 0), (28.5, 1.4)]


@pytest.mark.parametrize("song", ["MUSIC", "OTHER"])
@pytest.mark.parametrize("kind,minimum", [("digital", 30), ("acoustic", 15)])
def test_follows_a_repeating_reference(monkeypatch, kind, minimum, song):
    monkeypatch.setattr(pairs, "MUSIC", getattr(pairs, song))
    removed, found = removed_db(pairs.make(kind, SECONDS, repeats=REPEATS))
    assert np.allclose([p[0] / pairs.SR for p in found[:3]], [at for at, _ in REPEATS[:3]], atol=0.03)
    lags = [p[2] / pairs.SR for p in found]
    assert np.allclose(lags, [at - source for at, source in REPEATS], atol=0.02)
    assert removed > minimum


@pytest.mark.parametrize("kind", ["digital", "acoustic"])
def test_refuses_wrong_reference(kind):
    pair = pairs.make(kind, SECONDS)
    pair["ref"] = pairs.load(pairs.OTHER, 0, SECONDS * 2).astype(np.float32)
    with pytest.raises(engine.IsolationError, match="not found"):
        removed_db(pair)
