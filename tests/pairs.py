"""Synthetic Mix/Reference pairs where the true speech and music are known."""

import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

SR = 48_000
# Not in the repo: clean speech, a full-range song and a bass-heavy song. Bring your own.
D = Path(__file__).parent / "recordings"
SPEECH = os.environ.get("SPEECH", str(D / "speech.wav"))
MUSIC = os.environ.get("MUSIC", str(D / "music.mp3"))
OTHER = os.environ.get("OTHER_MUSIC", str(D / "other.mp3"))


def load(path, start=0, dur=60, ch=2):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path,
                          "-ac", str(ch), "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True)
    return np.frombuffer(raw.stdout, np.float32).reshape(-1, ch).astype(np.float64)


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def room(rng, rt60=0.4, delay=0.008):
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    h = rng.standard_normal(n) * 10 ** (-3 * t / rt60) * 0.03
    h[0] = 1.0
    for _ in range(12):
        k = rng.integers(60, int(0.05 * SR))
        h[k] += rng.choice([-1, 1]) * 0.5 * 10 ** (-3 * k / SR / rt60)
    return np.r_[np.zeros(int(delay * SR)), h]


def aac(x, rate="128k"):
    p = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", str(x.shape[1]), "-i", "-",
                        "-c:a", "aac", "-b:a", rate, "-f", "matroska", "-"],
                       input=x.astype(np.float32).tobytes(), capture_output=True, check=True)
    q = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "f32le", "-ar", str(SR), "-"],
                       input=p.stdout, capture_output=True, check=True)
    y = np.frombuffer(q.stdout, np.float32).reshape(-1, x.shape[1]).astype(np.float64)
    y = y[1024:]  # encoder delay, not trimmed on a raw pipe
    y = np.pad(y, ((0, max(0, len(x) - len(y))), (0, 0)))
    return y[:len(x)]


def make(kind, dur=60, music_over_speech_db=10, repeats=None):
    """Return dict(mix, ref, speech, music) with mix = speech + music.

    repeats: (second in the Mix, second in the 9 s Reference) where each section starts, ending the previous one.
    """
    rng = np.random.default_rng(1)
    speech = load(SPEECH, 0, dur, 1)
    n = len(speech)
    ref = load(MUSIC, 20, dur + 20)
    lead = int(7.3 * SR)  # Reference starts 7.3 s before the Mix does
    played = ref
    if repeats:
        ref, lead = ref[:9 * SR], 0
        played = np.zeros((n + SR, 2))
        ends = [at for at, _ in repeats[1:]] + [dur + 1]
        for (a, source), b in zip(repeats, ends):
            a, b, source = int(a * SR), int(b * SR), int(source * SR)
            part = ref[source:source + b - a].copy()
            fade = np.linspace(0, 1, SR // 500)[:, None]  # as editors do
            part[:len(fade)] *= fade
            part[-len(fade):] *= fade[::-1]
            played[a:a + len(part)] = part
    if kind == "digital" or kind == "digital_aac":
        music = played[lead:lead + n].copy()
        t = np.arange(n) / SR
        duck = np.interp(t, [0, 9, 9.5, 20, 20.5, 40, 44], [1, 1, .4, .4, 1, 1, .6])
        music = fftconvolve(music, np.array([1, .25, -.1])[:, None], axes=0)[:n] * duck[:, None]
        speech = np.repeat(speech, 2, 1)
    elif kind == "acoustic":
        drift = 40e-6
        pos = np.arange(n) * (1 + drift) + lead + 0.37
        up = np.stack([_interp(played[:, c], pos) for c in range(2)], 1)
        up = np.tanh(1.2 * up / np.abs(up).max()) / 1.2  # loudspeaker distortion
        music = sum(fftconvolve(up[:, c], room(rng, delay=.008 + .002 * c))[:n] for c in range(2))[:, None]
        speech = fftconvolve(speech[:, 0], room(rng, .3, 0))[:n, None]
    else:
        raise ValueError(kind)
    music *= rms(speech) * 10 ** (music_over_speech_db / 20) / rms(music)
    scale = 0.7 / np.abs(speech + music).max()
    speech, music = speech * scale, music * scale
    mix = speech + music
    if kind == "acoustic":
        mix = mix + rng.standard_normal(mix.shape) * 10 ** (-70 / 20)
    if kind == "digital_aac":
        mix = aac(mix)
    return {k: v.astype(np.float32) for k, v in dict(mix=mix, ref=ref, speech=speech, music=music).items()}


def _interp(x, pos):
    """Band-limited fractional read, independent of the engine's own resampler."""
    up = 8
    spec = np.fft.rfft(x)
    big = np.fft.irfft(np.r_[spec, np.zeros(len(x) * up // 2 + 1 - len(spec))], len(x) * up) * up
    return np.interp(pos * up, np.arange(len(big)), big)
