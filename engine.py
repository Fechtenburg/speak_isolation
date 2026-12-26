"""Removes a known piece of music (Reference) from a recording (Mix).

Pipeline: decode -> locate the Reference in the Mix -> correct offset and clock
drift -> estimate how the music sounds inside the Mix -> subtract it.
All audio is 48 kHz float32, shaped (samples, channels).
"""

import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy.linalg import solveh_banded
from scipy.ndimage import convolve1d
from scipy.signal import resample_poly

SR = 48_000
N_FFT = 2048
HOP = 512
BAND = 64  # frequency bins handled at a time
WINDOW_S = 30.0  # music path is treated as constant within one window
GAIN_SMOOTH_FRAMES = 19  # ~200 ms, first guess of the volume curve
GAIN_STIFFNESS = 1e4  # evidence needed to bend the volume curve; more misses fast ducking, less lets speech shake it
SHORT_TAPS = 2  # Digital Mix: gain and EQ
LONG_TAPS = 24  # Acoustic Mix: ~250 ms of room
CANDIDATES = 5  # places in the Reference to try before giving up
MIN_REMOVED_DB = 1.5  # below this the Reference is not in the Mix (wrong songs reach 0.4, right ones 2+)

NOT_FOUND = "The music was not found in the Mix. Check that the Reference is the same recording."


class IsolationError(Exception):
    """A problem the user can act on; the message is shown as is."""


# ---------------------------------------------------------------- decoding


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    if out.returncode:
        raise IsolationError(f"Cannot read the {Path(path).stem.capitalize()}: not an audio or video file.")
    info = json.loads(out.stdout)
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if not audio:
        raise IsolationError(f"The {Path(path).stem.capitalize()} has no sound.")
    video = [s for s in info["streams"]
             if s["codec_type"] == "video" and not s["disposition"].get("attached_pic")]
    return {"channels": 1 if int(audio[0]["channels"]) == 1 else 2, "video": bool(video)}


def decode(path, raw_path):
    """Decode to a raw float32 file on disk and return it memory-mapped."""
    channels = probe(path)["channels"]
    # first_pts=0 keeps the sound in sync when the audio track starts after the picture
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-map", "0:a:0", "-ac", str(channels),
         "-af", f"aresample={SR}:async=1:first_pts=0", "-f", "f32le", str(raw_path)],
        capture_output=True, text=True,
    )
    if out.returncode or Path(raw_path).stat().st_size == 0:
        raise IsolationError(f"Cannot decode the {Path(path).stem.capitalize()}: {out.stderr.strip()[-300:]}")
    return np.memmap(raw_path, dtype=np.float32, mode="r").reshape(-1, channels)


# --------------------------------------------------------------- alignment


def _phat(mix, ref_spec, size):
    cross = sfft.rfft(mix, size, workers=-1) * np.conj(ref_spec)
    return sfft.irfft(cross / (np.abs(cross) + 1e-9 * np.abs(cross).max() + 1e-20), size, workers=-1)


def _coarse_lags(mix, ref):
    """Likely lags in seconds, best first, such that mix(t) matches ref(t - lag), each with its score."""
    sr = 8000
    ref8 = resample_poly(np.asarray(ref).mean(1), 1, SR // sr).astype(np.float32)
    chunk = min(10 * sr, len(mix) // (SR // sr))
    size = sfft.next_fast_len(len(ref8) + chunk, real=True)
    ref_spec = sfft.rfft(ref8, size, workers=-1)
    mix_len = len(mix) / SR
    starts = np.linspace(0, max(0.0, mix_len - chunk / sr), min(40, max(1, int(mix_len // 5))))
    found = []
    for start in starts:
        begin = int(start * SR)
        piece = np.asarray(mix[begin:begin + chunk * (SR // sr)]).mean(1)
        if np.sqrt(np.mean(piece**2)) < 1e-5:
            continue
        corr = np.abs(_phat(resample_poly(piece, 1, SR // sr).astype(np.float32), ref_spec, size))
        noise = np.sqrt(np.mean(corr**2)) + 1e-20
        for _ in range(3):
            k = int(corr.argmax())
            shift = k if k < chunk else k - size
            found.append((start + shift / sr, corr[k] / noise))
            corr[max(0, k - 80):k + 80] = 0
    if not found:
        raise IsolationError("The Mix is silent.")
    lags, scores = np.array(found).T
    # repeated bars give false peaks; the true lag is usually the one most chunks agree on
    votes = np.array([scores[np.abs(lags - lag) < 0.05].sum() for lag in lags])
    likely = []
    while len(likely) < CANDIDATES and votes.max() > 0:
        top = lags[int(votes.argmax())]
        near = np.abs(lags - top) < 0.05
        likely.append((float(np.median(lags[near])), float(scores[near].max())))
        votes[np.abs(lags - top) < 0.1] = 0
    return likely


def _measure_lags(mix, ref, lag, drift, margin, windows):
    """Remaining misalignment (samples) in windows along the Mix, after applying lag and drift."""
    size = 4 * SR
    taper = np.hanning(size).astype(np.float32)  # hard edges would give a false peak at zero
    first = max(0, int(lag))
    last = min(len(mix), int(len(ref) + lag)) - size
    times, lags = [], []
    if last <= first:
        return np.zeros(0), np.zeros(0)
    for begin in np.linspace(first, last, min(windows, max(3, (last - first) // SR))).astype(int):
        r = aligned_reference(ref, begin, begin + size, lag, drift).mean(1) * taper
        m = np.asarray(mix[begin:begin + size]).mean(1) * taper
        if min(np.abs(r).max(), np.abs(m).max()) < 1e-4:
            continue
        corr = _phat(m, sfft.rfft(r, 2 * size, workers=-1), 2 * size)
        noise = np.sqrt(np.mean(corr**2))
        corr = np.r_[corr[-margin:], corr[:margin]]
        mag = np.abs(corr)
        k = int(mag.argmax())
        if 8 <= k < len(mag) - 8 and mag[k] > 8 * noise:
            fine = resample_poly(corr[k - 8:k + 9], 64, 1)
            times.append(begin + size / 2)
            lags.append(k - 8 + np.abs(fine).argmax() / 64 - margin)
    return np.array(times), np.array(lags)


def _consensus_line(t, y, tolerance):
    """Line through the points most measurements agree on; clocks differ by at most ~0.05 %."""
    i, j = np.triu_indices(len(t), 1)
    far = t[j] - t[i] > 0.2 * np.ptp(t)
    slopes = (y[j] - y[i])[far] / (t[j] - t[i])[far]
    slopes = slopes[np.abs(slopes) < 5e-4]
    if len(slopes) > 3000:
        slopes = np.random.default_rng(0).choice(slopes, 3000, replace=False)
    best = (-1, 0.0, 0.0)
    for slope in np.r_[0.0, slopes]:
        rest = y - slope * t
        base = np.median(rest)
        hits = int((np.abs(rest - base) < tolerance).sum())
        if hits > best[0]:
            best = (hits, slope, base)
    keep = np.abs(y - best[1] * t - best[2]) < tolerance
    if keep.sum() < 3:
        return best[1], best[2]
    return tuple(np.polyfit(t[keep], y[keep], 1))


def locate(mix, ref):
    """Return (lag, drift, taps): music at Mix sample n is Reference sample n*(1+drift) - lag.

    Votes alone can prefer a repeated bar, so a place counts only if removing the music
    there makes the Mix quieter. taps is the filter length that did so best.
    """
    for coarse, score in _coarse_lags(mix, ref):
        refined = _refine_lag(mix, ref, coarse, score)
        if refined:
            taps, removed = _pick_taps(mix, ref, *refined)
            if removed >= MIN_REMOVED_DB:
                return *refined, taps
    raise IsolationError(NOT_FOUND)


def _refine_lag(mix, ref, lag, score):
    """Exact (lag, drift) in samples from a lag in seconds, or None if the music does not line up."""
    lag, drift = float(round(lag * SR)), 0.0
    # clock drift blurs the first measurement, so measure again on the corrected Reference
    for margin, tolerance, windows in ((SR // 10, 2.0, 120), (480, 0.5, 30), (48, 0.25, 30)):
        t, y = _measure_lags(mix, ref, lag, drift, margin, windows)
        if len(t) < 3:
            if score < 10:
                return None
            break
        slope, base = _consensus_line(t, y, tolerance)
        lag, drift = lag + base, drift - slope
    if abs(drift) * len(mix) < 0.05:
        lag, drift = lag - drift * len(mix) / 2, 0.0
    return float(lag), float(drift)


_HALF, _PHASES = 24, 2048
_X = np.arange(_PHASES + 1)[:, None] / _PHASES - np.arange(-_HALF + 1, _HALF + 1)
_SINC = np.sinc(_X) * np.i0(9.0 * np.sqrt(np.clip(1 - (_X / _HALF) ** 2, 0, 1))) / np.i0(9.0)


def aligned_reference(ref, start, stop, lag, drift):
    """Reference samples as they line up with Mix samples start..stop (windowed sinc)."""
    pos = np.arange(start, stop) * (1.0 + drift) - lag
    base = np.floor(pos).astype(np.int64)
    out = np.zeros((stop - start, ref.shape[1]), np.float32)
    lo, hi = base[0] - _HALF, base[-1] + _HALF + 2
    a, b = max(0, lo), min(len(ref), hi)
    if b <= a:
        return out
    src = np.zeros((hi - lo, ref.shape[1]), np.float32)
    src[a - lo:b - lo] = ref[a:b]
    if drift == 0 and lag == int(lag):  # whole-sample shift, nothing to interpolate
        return src[_HALF:_HALF + len(pos)]
    offsets = np.arange(-_HALF + 1, _HALF + 1)
    for s in range(0, len(pos), SR):
        q = base[s:s + SR]
        phase = (pos[s:s + SR] - q) * _PHASES
        p = phase.astype(np.int64)
        f = (phase - p)[:, None]
        w = _SINC[p] * (1 - f) + _SINC[p + 1] * f
        out[s:s + SR] = np.einsum("ij,ijk->ik", w, src[(q - lo)[:, None] + offsets])
    return out


# ------------------------------------------------------------- subtraction

_WIN = np.sqrt(np.hanning(N_FFT + 1)[:-1])


def _stft(x):
    """(samples,) -> (bins, frames); padded so every sample is fully covered."""
    pad = N_FFT - HOP
    x = np.pad(x, (pad, pad + (-len(x)) % HOP))
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    return sfft.rfft(frames * _WIN, axis=1, workers=-1).T.astype(np.complex64)


def _istft(spec, length):
    frames = sfft.irfft(spec.T, N_FFT, axis=1, workers=-1) * _WIN
    out = np.zeros((frames.shape[0] - 1) * HOP + N_FFT)
    for k in range(N_FFT // HOP):
        part = frames[k::N_FFT // HOP]
        flat = part.reshape(-1)
        out[k * HOP:k * HOP + len(flat)] += flat
    return out[N_FFT - HOP:N_FFT - HOP + length] / (N_FFT / HOP / 2)


def _smooth(x, n, axis=-1):
    kernel = np.hanning(n + 2)[1:-1].astype(x.dtype)
    return convolve1d(x, kernel / kernel.sum(), axis, mode="constant")


def _regressors(ref_specs, taps):
    """(bins, frames, channels*taps): current, one future and older Reference frames."""
    columns = []
    for spec in ref_specs:
        for tap in range(-1, taps - 1):
            shifted = np.zeros_like(spec)
            if tap < 0:
                shifted[:, :tap] = spec[:, -tap:]
            elif tap == 0:
                shifted[:] = spec
            else:
                shifted[:, tap:] = spec[:, :-tap]
            columns.append(shifted)
    return np.stack(columns, -1)


def _volume_curve(num, den, start):
    """Volume per frame as few straight lines: constant, fades and ducking, but no wobble from speech.

    Least squares on num/den with a penalty on bends (L1 trend filter, solved by reweighting).
    """
    gain = start.astype(float)
    tiny = 1e-6 * den.mean() + 1e-9  # frames without music follow their neighbours
    num, den = num + tiny * gain, den + tiny
    for _ in range(25):
        weight = GAIN_STIFFNESS / (np.abs(np.diff(gain, 2)) + 1e-5)
        bands = np.zeros((3, len(gain)))
        bands[2] = den
        bands[2, :-2] += weight
        bands[2, 1:-1] += 4 * weight
        bands[2, 2:] += weight
        bands[1, 1:-1] -= 2 * weight
        bands[1, 2:] -= 2 * weight
        bands[0, 2:] = weight
        gain = solveh_banded(bands, num)
    return np.clip(gain, 0, 8).astype(np.float32)


def _fit(mix_spec, ref_specs, taps, frames=None, rounds=4):
    """Estimate the music inside mix_spec.

    Weighted least squares: moments where speech is loud count little, so the
    filter is learned from the pauses and does not eat the voice.
    """
    bins, count = mix_spec.shape
    energy = np.mean(np.abs(mix_spec) ** 2, 1, keepdims=True) + 1e-12
    noise = np.repeat(energy, count, 1)
    gain = np.ones(count, np.float32)
    use = np.ones(count, np.float32) if frames is None else frames.astype(np.float32)
    eye = np.eye(taps * len(ref_specs))
    shape = np.empty_like(mix_spec)
    for _ in range(rounds):
        for lo in range(0, bins, BAND):  # slices keep memory low
            band = slice(lo, lo + BAND)
            regs = _regressors([s[band] for s in ref_specs], taps)
            x = regs * gain[None, :, None]
            weighted = np.conj(x) * (use / noise[band])[..., None].astype(np.float32)
            cov = np.swapaxes(weighted, 1, 2) @ x
            vec = np.swapaxes(weighted, 1, 2) @ mix_spec[band][..., None]
            load = np.trace(cov, axis1=1, axis2=2).real / len(eye)
            filt = np.linalg.solve(cov + (1e-5 * load + 1e-9)[:, None, None] * eye, vec)
            shape[band] = (regs @ filt.astype(np.complex64))[..., 0]
        # the added term stops a few near-silent bins from steering the volume of all others
        trust = 1 / (noise + 0.01 * np.abs(shape) ** 2)
        num = np.sum((np.conj(shape) * mix_spec).real * trust, 0).astype(float)
        den = np.sum(np.abs(shape) ** 2 * trust, 0).astype(float)
        prior = 1e-3 * den.mean() + 1e-9
        guess = (_smooth(num, GAIN_SMOOTH_FRAMES) + prior * gain) / (_smooth(den, GAIN_SMOOTH_FRAMES) + prior)
        gain = _volume_curve(num, den, np.clip(guess, 0, 8))
        music = shape * gain
        power = _smooth(_smooth(np.abs(mix_spec - music) ** 2, 3, 1), 3, 0)
        noise = np.maximum(power, 1e-6 * energy) + 1e-12
    return music


def _windows(total):
    """Window starts and length; neighbours overlap by half."""
    size = int(WINDOW_S * SR)
    return list(range(0, max(1, total - size // 2), size // 2)), size


def _pick_taps(mix, ref, lag, drift):
    """Digital or Acoustic Mix? Keep the filter length that best predicts unseen frames.

    Returns it with how much quieter those frames got, in dB.

    A Reference that does not make unseen frames quieter is not the music in the Mix.
    """
    starts, size = _windows(len(mix))

    def loudness(start):
        a, b = max(0, int(start - lag)), min(len(ref), int(start - lag) + size)
        return 0.0 if b <= a else float(np.sum(np.square(ref[a:b:16], dtype=np.float64)))

    start = max(starts, key=loudness)
    stop = min(len(mix), start + size)
    r = aligned_reference(ref, start, stop, lag, drift)
    ref_specs = [_stft(r[:, c])[4::5] for c in range(r.shape[1])]  # every fifth bin is plenty
    mix_spec = _stft(np.asarray(mix[start:stop]).mean(1))[4::5]
    seen = (np.arange(mix_spec.shape[1]) // 94) % 2 == 0  # alternate seconds
    floor = 1e-6 * np.mean(np.abs(mix_spec) ** 2, 1, keepdims=True) + 1e-12

    def level_db(spec):
        return np.mean(10 * np.log10(np.abs(spec[:, ~seen]) ** 2 + floor), 1)

    before = level_db(mix_spec)
    drop = {taps: before - level_db(mix_spec - _fit(mix_spec, ref_specs, taps, seen, 3))
            for taps in (SHORT_TAPS, LONG_TAPS)}
    # music may be bass only, so judge by the tenth of the spectrum where it is clearest
    clearest = np.argsort(np.maximum(*drop.values()))[-len(before) // 10:]
    removed = {taps: float(np.mean(d[clearest])) for taps, d in drop.items()}
    taps = max(removed, key=removed.get)
    return taps, removed[taps]


def estimate_music(mix, ref, lag, drift, taps, out, progress=lambda f: None):
    """Write the music as heard in the Mix into `out` (same shape as mix)."""
    total = len(mix)
    starts, size = _windows(total)
    hop = size // 2
    ramp = np.sin((np.arange(hop) + 0.5) / hop * np.pi / 2) ** 2
    out[:] = 0
    for i, start in enumerate(starts):
        stop = min(total, start + size)
        r = aligned_reference(ref, start, stop, lag, drift)
        fade = np.ones(stop - start)
        if i > 0:
            fade[:hop] = ramp
        if i < len(starts) - 1:
            fade[hop:] = ramp[::-1][:len(fade) - hop]
        if np.abs(r).max() > 1e-5:
            specs = [_stft(r[:, c]) for c in range(r.shape[1])]
            for c in range(mix.shape[1]):
                music = _fit(_stft(np.asarray(mix[start:stop, c])), specs, taps)
                out[start:stop, c] += (_istft(music, stop - start) * fade).astype(np.float32)
        progress((i + 1) / len(starts))
