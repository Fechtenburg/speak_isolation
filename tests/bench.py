"""Score Residual and Clean Residual against known speech.

    .venv/bin/python tests/bench.py [digital digital_aac acoustic] [--song OTHER]

snr    speech over everything that is wrong, dB, higher is better
voice  change in voice level, dB, should stay near 0
pause  level in speech pauses relative to the voice, dB, lower is better
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
import cleanup
import engine
import pairs

SR = engine.SR


def score(x, speech):
    x, s = (v[SR:-SR].mean(1).astype(float) for v in (x, speech))
    level = np.sqrt(np.convolve(s**2, np.ones(4800) / 4800, "same"))
    pause = level < level.max() * 0.01
    gain = x @ s / (s @ s)
    db = lambda a, b: 20 * np.log10(pairs.rms(a) / pairs.rms(b))
    return f"snr {db(gain * s, x - gain * s):6.1f}  voice {20 * np.log10(abs(gain)):5.2f}  pause {db(x[pause], s):6.1f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kinds", nargs="*", default=["digital", "digital_aac", "acoustic"])
    parser.add_argument("--song", choices=["MUSIC", "OTHER"], default="MUSIC")
    parser.add_argument("--seconds", type=int, default=30)
    args = parser.parse_args()
    pairs.MUSIC = getattr(pairs, args.song)
    for kind in args.kinds:
        p = pairs.make(kind, args.seconds)
        lag, drift = engine.locate(p["mix"], p["ref"])
        music, clean = np.zeros_like(p["mix"]), np.zeros_like(p["mix"])
        engine.estimate_music(p["mix"], p["ref"], lag, drift, music)
        residual = p["mix"] - music
        with tempfile.TemporaryDirectory() as folder:
            cleanup.clean(lambda a, b: residual[a:b], len(residual), clean, folder)
        for name, x in (("mix", p["mix"]), ("residual", residual), ("clean", clean)):
            print(f"{args.song:6}{kind:12}{name:9}{score(x, p['speech'])}", flush=True)
