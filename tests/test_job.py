"""A whole Job without a Reference, with the real AI tools. Set SPEECH to use your own recording."""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path[:0] = [str(Path(__file__).parents[1] / "app"), str(Path(__file__).parent)]
import cleanup
import pairs
from job import Job

pytestmark = pytest.mark.skipif(
    not (Path(pairs.SPEECH).exists() and cleanup.DEEP_FILTER.exists()), reason="test recording or deep-filter missing")


def snr(x, speech):
    x, s = x.mean(1).astype(float), speech.mean(1)
    s = s * (x @ s) / (s @ s)
    return 20 * np.log10(pairs.rms(s) / pairs.rms(x - s))


def test_removes_noise_without_a_reference(tmp_path):
    speech = pairs.load(pairs.SPEECH, 0, 10, 1)
    noise = np.random.default_rng(0).standard_normal(speech.shape)
    noise *= pairs.rms(speech) * 10 ** (-5 / 20) / pairs.rms(noise)
    job = Job(tmp_path)
    sf.write(job.add("mix", "noisy.wav"), (speech + noise) * 0.5, pairs.SR, "FLOAT")
    job.run()
    assert job.state == "ready", job.error
    assert job.info["music"] is None
    mix, residual, clean = job.tracks(0, len(job.mix))
    assert np.array_equal(mix, residual)
    assert snr(clean, speech) > snr(mix, speech) + 5
    path, name = job.export([0, 0, 1])
    assert name == "noisy_isolated.wav" and len(sf.read(path)[0]) == len(mix)
