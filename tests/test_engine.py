"""Run with: uv run pytest. Uses real recordings; set SPEECH, MUSIC, OTHER_MUSIC to use your own."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
import engine
import pairs

pytestmark = pytest.mark.skipif(
    not all(Path(p).exists() for p in (pairs.SPEECH, pairs.MUSIC, pairs.OTHER)), reason="test recordings missing")
SECONDS = 30


def removed_db(pair):
    lag, drift, taps = engine.locate(pair["mix"], pair["ref"])
    music = np.zeros_like(pair["mix"])
    engine.estimate_music(pair["mix"], pair["ref"], lag, drift, taps, music)
    return 20 * np.log10(pairs.rms(pair["music"]) / pairs.rms(pair["music"] - music)), drift


@pytest.mark.parametrize("song", ["MUSIC", "OTHER"])  # full-range song, bass-heavy song
@pytest.mark.parametrize("kind,minimum,drift", [("digital", 35, 0), ("digital_aac", 23, 0), ("acoustic", 21, 40e-6)])
def test_removes_music(monkeypatch, kind, minimum, drift, song):
    monkeypatch.setattr(pairs, "MUSIC", getattr(pairs, song))
    removed, found = removed_db(pairs.make(kind, SECONDS))
    assert removed > minimum
    assert abs(found - drift) < 0.5e-6


def test_finds_quiet_music_when_a_repeated_bar_gets_more_votes(monkeypatch):
    monkeypatch.setattr(pairs, "MUSIC", pairs.OTHER)
    removed, found = removed_db(pairs.make("acoustic", SECONDS, 0))
    assert removed > 10
    assert abs(found - 40e-6) < 0.5e-6


@pytest.mark.parametrize("kind", ["digital", "acoustic"])
def test_refuses_wrong_reference(kind):
    pair = pairs.make(kind, SECONDS)
    pair["ref"] = pairs.load(pairs.OTHER, 0, SECONDS * 2).astype(np.float32)
    with pytest.raises(engine.IsolationError, match="not found"):
        removed_db(pair)
