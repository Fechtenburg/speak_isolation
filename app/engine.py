"""Removes a known piece of music (Reference) from a recording (Mix).

Pipeline: decode -> locate the Reference in the Mix -> correct offset and clock
drift -> estimate how the music sounds inside the Mix -> subtract it.
All audio is 48 kHz float32, shaped (samples, channels).
"""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy.linalg import solveh_banded
from scipy.ndimage import binary_propagation, convolve1d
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
EDGE = SR // 250  # fade where the sound of the Mix starts and stops
SILENT = 0.01  # the Mix is this much quieter than the music should be: the music does not play there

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


def _parallel(work, items):
    """[work(item) for item in items] on all cores; numpy and scipy release the interpreter lock."""
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(work, items))


def _measure_lags(mix, ref, lag, drift, margin, windows, span=None, size=4 * SR, spread=_parallel):
    """Remaining misalignment (samples) in windows along the Mix, or a span of it, after applying lag and drift."""
    span = span or (0, len(mix))
    taper = np.hanning(size).astype(np.float32)  # hard edges would give a false peak at zero
    first = max(span[0], int(lag))
    last = min(span[1], int(len(ref) + lag)) - size
    if last < first:
        return np.zeros(0), np.zeros(0)
    begins = np.linspace(first, last, min(windows, max(3, (last - first) // SR))).astype(int)

    def measure(begin):
        r = aligned_reference(ref, begin, begin + size, lag, drift).mean(1) * taper
        m = np.asarray(mix[begin:begin + size]).mean(1) * taper
        if min(np.abs(r).max(), np.abs(m).max()) < 1e-4:
            return None
        corr = _phat(m, sfft.rfft(r, 2 * size, workers=-1), 2 * size)
        noise = np.sqrt(np.mean(corr**2))
        corr = np.r_[corr[-margin:], corr[:margin]]
        mag = np.abs(corr)
        k = int(mag.argmax())
        if 8 <= k < len(mag) - 8 and mag[k] > 8 * noise:
            fine = resample_poly(corr[k - 8:k + 9], 64, 1)
            return begin + size / 2, k - 8 + np.abs(fine).argmax() / 64 - margin
        return None

    # a span no longer than one window gives the same window several times
    each = dict(zip(np.unique(begins), spread(measure, np.unique(begins))))
    found = [each[b] for b in begins if each[b]]
    return np.array([t for t, _ in found]), np.array([y for _, y in found])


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
    """Return (places, taps): where the Reference plays, and the filter length that removes it best.

    A place is (start, stop, lag, drift): between Mix samples start and stop, the music at
    sample n is Reference sample n*(1+drift) - lag. Several places mean the Reference repeats.
    Votes alone can prefer a repeated bar, so a place counts only if removing the music
    there makes the Mix quieter.
    """
    lags = _coarse_lags(mix, ref)
    starts = None
    for coarse, score in lags:
        refined = _refine_lag(mix, ref, coarse, score)
        if refined:
            starts = starts or _likely_starts(mix, ref)
            places = _find_repeats(mix, ref, *refined, starts)
            taps, removed = _pick_taps(mix, ref, places)
            if removed >= MIN_REMOVED_DB:
                return places, taps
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


def placed_reference(ref, start, stop, places):
    """Reference samples as they line up with Mix samples start..stop, silent where it does not play."""
    if len(places) == 1:
        return aligned_reference(ref, start, stop, *places[0][2:])
    out = np.zeros((stop - start, ref.shape[1]), np.float32)
    for i, (first, last, lag, drift) in enumerate(places):
        a, b = max(start, first), min(stop, last)
        if a >= b:
            continue
        level = np.ones(b - a, np.float32)
        # editors fade a cut for a moment; a hard one here would add a click the Mix does not have
        if i > 0:
            level = np.minimum(level, (np.arange(a, b, dtype=np.float32) - first) / JOIN)
        if i < len(places) - 1:
            level = np.minimum(level, (last - np.arange(a, b, dtype=np.float32)) / JOIN)
        out[a - start:b - start] = aligned_reference(ref, a, b, lag, drift) * level[:, None]
    return out


# ----------------------------------------------------------------- repeats

PIECE = SR  # the Mix is searched for repeats in pieces of this length
JOIN = SR // 500  # fade out and in where the Reference starts over
CLEAR = 1.3  # a match counts when it stands out this much from the next best
SWITCH = 1.2  # evidence needed to believe the Reference starts over, in fifths of a second of clear match


def _match(cross, size):
    """Correlation from a cross spectrum. Whitened only partly, so bass-heavy music keeps its say."""
    mag = np.abs(cross)
    return np.abs(sfft.irfft(cross / (mag + 1e-9 * mag.max() + 1e-20) ** 0.7, size, workers=-1))


def _find_repeats(mix, ref, lag, drift, starts):
    """Places where the Reference plays, given the first one found. Usually only that one."""
    whole = [(0, len(mix), lag, drift)]
    lags = [lag]
    mono = np.asarray(ref).mean(1)
    for begin, size, positions in starts:
        new = [begin * (1 + drift) + p for p in positions]
        new = [n for n in new if min(abs(n - known) for known in lags) > SR // 20]  # reflections are not repeats
        if new:
            score = _scores(mix, mono, begin, size, [*lags, *new], drift)
            best = int(score.argmax())
            if best >= len(lags) and score[best] > CLEAR * np.delete(score, best).max():
                lags.append(new[best - len(lags)])
    if len(lags) == 1:
        return whole
    places = _refine_places(mix, ref, _best_lag_over_time(mix, mono, lags, drift), drift)
    return _exact_cuts(mix, ref, places) if len(places) > 1 else whole


def _scores(mix, mono, begin, size, lags, drift):
    """How well the piece of the Mix at `begin` matches the Reference at each lag; 0 where it does not play."""
    taper = np.hanning(size).astype(np.float32)
    spec = sfft.rfft(_cut(np.asarray(mix[max(0, begin):begin + size]).mean(1), min(0, begin), size) * taper, 2 * size)
    out = np.zeros(len(lags))
    for i, lag in enumerate(lags):
        at = int(round((begin + size / 2) * (1 + drift) - lag)) - size // 2  # drift within a piece is negligible
        if -size < at < len(mono):
            corr = _match(spec * np.conj(sfft.rfft(_cut(mono, at, size) * taper, 2 * size)), 2 * size)
            out[i] = max(corr[:SR // 100].max(), corr[-SR // 100:].max())
    return out


def _cut(x, at, size):
    """x[at:at + size], with silence where that reaches past the ends."""
    part = x[max(0, at):max(0, at + size)]
    before = max(0, -at)
    return np.pad(part, (before, size - before - len(part)))


def _likely_starts(mix, ref):
    """(begin, size, positions) per piece of the Mix: the piece of `size` samples at `begin` probably hears
    the Reference start at one of `positions`, counted in samples from `begin`."""
    sr, down = 8000, SR // 8000
    length = sfft.next_fast_len(len(ref) // down + 1 + PIECE // down, real=True)
    ref_spec = np.conj(sfft.rfft(resample_poly(np.asarray(ref).mean(1), 1, down).astype(np.float32), length, workers=-1))
    near = sr // 20
    pieces = [(begin, size) for size in (PIECE, PIECE // 2) if size <= len(mix)  # short pieces catch short repeats
              for begin in (*range(0, len(mix) - size, size // 2), len(mix) - size)]

    def search(piece):
        begin, size = piece
        x = resample_poly(np.asarray(mix[begin:begin + size]).mean(1), 1, down).astype(np.float32)
        if np.abs(x).max() < 1e-4:
            return None
        taper = np.hanning(size // down).astype(np.float32)
        corr = _match(sfft.rfft(x * taper, length) * ref_spec, length)
        positions = []
        for _ in range(3):
            k = int(corr.argmax())
            positions.append((k if k < size // down else k - length) * down)
            corr[np.arange(k - near, k + near) % length] = 0
        return begin, size, positions

    return [found for found in _parallel(search, pieces) if found]


def _best_lag_over_time(mix, mono, lags, drift):
    """Which lag plays when: strongest match in each piece, without needless switching."""
    hop = PIECE // 5
    middles = np.arange(hop // 2, len(mix), hop)
    score = np.array(_parallel(lambda m: _scores(mix, mono, int(m) - PIECE // 2, PIECE, lags, drift), middles))
    score /= score.max(1, keepdims=True) + 1e-20
    total, back = score[0], np.zeros(score.shape, int)
    for j in range(1, len(middles)):
        best = int(total.argmax())
        switch = total[best] - SWITCH > total
        back[j] = np.where(switch, best, np.arange(len(lags)))
        total = np.where(switch, total[best] - SWITCH, total) + score[j]
    path = [int(total.argmax())]
    for j in range(len(middles) - 1, 0, -1):
        path.append(back[j, path[-1]])
    path = np.array(path[::-1])
    cuts = np.flatnonzero(np.diff(path)) + 1
    edges = [0, *(int(middles[c]) - hop // 2 for c in cuts), len(mix)]
    return [(a, b, lags[path[c]], drift) for a, b, c in zip(edges[:-1], edges[1:], [0, *cuts])]


def _refine_places(mix, ref, places, drift):
    """Exact lag per place and one drift for all; places that do not line up are dropped."""
    middle = [(a + b) / 2 for a, b, _, _ in places]
    # a drift measured inside one short Reference is mostly noise, so start without any
    lags = [lag - drift * m for (_, _, lag, _), m in zip(places, middle)]
    drift = 0.0
    for margin in (SR // 50, 480, 48):
        def measure(i):
            a, b = places[i][:2]
            a, b = max(a, int(lags[i])), min(b, int(lags[i] + len(ref)))
            size = min(4 * SR, (b - a) // 480 * 480)  # lengths with large prime factors transform slowly
            if size < SR // 4:
                return np.zeros((3, 0))
            t, y = _measure_lags(mix, ref, lags[i], drift, margin, 30, (a, b), size, map)
            return np.stack([t, y, np.full(len(t), i)])

        t, y, owner = np.concatenate(_parallel(measure, range(len(places))), 1)
        if not len(t):
            return []
        owner = owner.astype(int)
        base = {i: np.median(y[owner == i]) for i in set(owner)}
        good = np.array([abs(v - base[i]) < 3 for v, i in zip(y, owner)])
        t, y, owner = t[good], y[good], owner[good]
        base = sorted(set(owner))
        centred = [np.r_[v[owner == i] - v[owner == i].mean()] for v in (t, y) for i in base]
        dt, dy = np.concatenate(centred[:len(base)]), np.concatenate(centred[len(base):])
        slope = float(dt @ dy / (dt @ dt)) if dt @ dt > 0 else 0.0
        if abs(slope) * max(np.ptp(t[owner == i]) for i in base) < 0.15:
            slope = 0.0
        for i in base:
            mine = owner == i
            lags[i] += float(np.median(y[mine] - slope * t[mine]))
        drift -= slope
        places = [p for i, p in enumerate(places) if i in base]
        lags = [v for i, v in enumerate(lags) if i in base]
    lags = _same_room(mix, ref, places, lags, drift)
    if drift == 0:  # copies on one timeline sit a whole number of samples apart
        lags = [lags[0] + round(v - lags[0]) for v in lags]
    return _joined((a, b, v, drift) for (a, b, _, _), v in zip(places, lags))


def _joined(places):
    """Neighbours with the same lag made one: there the music just goes on."""
    out = []
    for start, stop, lag, drift in places:
        if out and abs(out[-1][2] - lag) < 1:
            out[-1] = (out[-1][0], stop, *out[-1][2:])
        else:
            out.append((start, stop, lag, drift))
    return out


def _same_room(mix, ref, places, lags, drift):
    """Lags corrected so every place hears the same room as the longest one.

    A short piece can line up with a loud reflection instead of the direct sound. Its room response
    is then the same as the others', only shifted.
    """
    margin = SR // 50

    def listen(i):
        a, b = max(places[i][0], int(lags[i])), min(places[i][1], int(lags[i] + len(ref)))
        size = min(4 * SR, (b - a) // 480 * 480)  # lengths with large prime factors transform slowly
        taper = np.hanning(size).astype(np.float32)
        total = np.zeros(2 * margin)
        for begin in range(a, b - size + 1, size // 2):
            r = aligned_reference(ref, begin, begin + size, lags[i], drift).mean(1) * taper
            corr = _phat(np.asarray(mix[begin:begin + size]).mean(1) * taper, sfft.rfft(r, 2 * size), 2 * size)
            total += np.r_[corr[-margin:], corr[:margin]]
        return total, b - a

    responses, lengths = zip(*_parallel(listen, range(len(places))))
    model = responses[int(np.argmax(lengths))]
    fixed = []
    for response, lag in zip(responses, lags):
        match = np.correlate(response, model, "full")
        k = int(match.argmax())
        others = np.r_[match[:max(0, k - 8)], match[k + 9:]]
        shift = k - (2 * margin - 1)
        clear = abs(shift) > 3 and match[k] > CLEAR * others.max()
        fixed.append(lag + shift if clear else lag)
    return fixed


def _exact_cuts(mix, ref, places):
    """Move each change of place to the sample where the next one starts to fit better."""
    cuts = [0, *(p[0] for p in places[1:]), len(mix)]
    for i in range(1, len(places)):
        one, two = places[i - 1][2:], places[i][2:]
        lo, hi = max(cuts[i - 1], cuts[i] - PIECE), min(cuts[i + 1], cuts[i] + PIECE)
        size = sfft.next_fast_len(2 * (hi - lo), real=True)
        heard = np.asarray(mix[lo:hi]).mean(1)
        before, after = _parallel(lambda place: aligned_reference(ref, lo, hi, *place).mean(1), (one, two))
        for _ in range(3):
            c = cuts[i] - lo
            spec, played = sfft.rfft(heard, size), sfft.rfft(np.r_[before[:c], after[c:]], size)
            power = _smooth(np.abs(played) ** 2, 401)
            cross = spec * np.conj(played)
            path = (_smooth(cross.real, 401) + 1j * _smooth(cross.imag, 401)) / (power + 1e-6 * power.max() + 1e-20)
            # weigh down frequencies where speech is loud
            weight = 1 / np.sqrt(_smooth(np.abs(spec - path * played) ** 2, 401) + 1e-6 * np.mean(np.abs(spec) ** 2) + 1e-20)
            x, a, b = (sfft.irfft(z * weight, size)[:hi - lo] for z in
                       (spec, path * sfft.rfft(before, size), path * sfft.rfft(after, size)))
            misfit = np.cumsum((x - a) ** 2 - (x - b) ** 2)
            cuts[i] = lo + 1 + int(np.argmin(misfit))
    kept = [i for i in range(len(places)) if cuts[i + 1] - cuts[i] > SR // 20]  # a sliver is no section
    ends = [*(cuts[i] for i in kept[1:]), len(mix)]
    return _joined((a, b, *places[i][2:]) for a, b, i in zip([0, *ends[:-1]], ends, kept))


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


def _silences(mix, r):
    """Mark samples where the Mix is silent although the Reference plays on.

    Sound tracks in video often start or end with a moment of silence.
    """
    def quiet(size):
        blocks = np.arange(0, len(mix), size)
        heard, played = (np.sqrt(np.add.reduceat(np.mean(np.square(x, dtype=np.float64), 1), blocks)) for x in (mix, r))
        plays = played > 0.01 * played.max()
        usual = np.median(heard[plays] / played[plays])
        return np.repeat(plays & (heard < SILENT * usual * played), size)[:len(mix)]

    silent = quiet(SR // 200)
    # one millisecond alone can be quiet by chance, but next to a silence it shows where that begins
    return binary_propagation(silent, mask=silent | quiet(SR // 1000)) if silent.any() else silent


def _soften_edges(mix, music, silent):
    """Fade what is left of the Mix where its sound starts and stops, as editors do.

    The Mix often has such a fade of its own, which would leave a tick of music.
    """
    ends = np.flatnonzero(np.diff(np.r_[True, silent, True]))
    for at in ends:
        a, b = max(0, at - EDGE), min(len(mix), at + EDGE)
        keep = (np.abs(np.arange(a, b) + 0.5 - at) / EDGE)[:, None].astype(np.float32)
        music[a:b] += (mix[a:b] - music[a:b]) * (1 - keep)


def _whole_frames(silent):
    """Frames of _stft that hold sound all the way through."""
    pad = N_FFT - HOP
    gaps = np.pad(silent, (pad, pad + (-len(silent)) % HOP), constant_values=True)
    count = np.r_[0, np.cumsum(gaps)]
    return (count[N_FFT:] == count[:-N_FFT])[::HOP]


def _fit(mix_spec, ref_specs, taps, frames=None, rounds=4, whole=None):
    """Estimate the music inside mix_spec.

    Weighted least squares: moments where speech is loud count little, so the
    filter is learned from the pauses and does not eat the voice. Only `whole`
    frames set the volume: one cut by silence would bend it for its neighbours.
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
        if whole is not None and whole.any():
            num, den = num * whole, den * whole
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


def _pick_taps(mix, ref, places):
    """Digital or Acoustic Mix? Keep the filter length that best predicts unseen frames.

    Returns it with how much quieter those frames got, in dB.

    A Reference that does not make unseen frames quieter is not the music in the Mix.
    """
    starts, size = _windows(len(mix))

    def loudness(start):
        total = 0.0
        for first, last, lag, _ in places:
            a = max(0, int(max(start, first) - lag))
            b = min(len(ref), int(min(start + size, last) - lag))
            total += 0.0 if b <= a else float(np.sum(np.square(ref[a:b:16], dtype=np.float64)))
        return total

    start = max(starts, key=loudness)
    stop = min(len(mix), start + size)
    r = placed_reference(ref, start, stop, places)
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


def estimate_music(mix, ref, places, taps, out, progress=lambda f: None):
    """Write the music as heard in the Mix into `out` (same shape as mix)."""
    total = len(mix)
    starts, size = _windows(total)
    hop = size // 2
    ramp = np.sin((np.arange(hop) + 0.5) / hop * np.pi / 2) ** 2
    out[:] = 0
    gone = np.zeros(total, bool)
    for i, start in enumerate(starts):
        stop = min(total, start + size)
        r = placed_reference(ref, start, stop, places)
        fade = np.ones(stop - start)
        if i > 0:
            fade[:hop] = ramp
        if i < len(starts) - 1:
            fade[hop:] = ramp[::-1][:len(fade) - hop]
        if np.abs(r).max() > 1e-5:
            silent = _silences(np.asarray(mix[start:stop]), r)
            r[silent] = 0
            gone[start:stop] |= silent
            whole = _whole_frames(silent)
            specs = [_stft(r[:, c]) for c in range(r.shape[1])]
            for c in range(mix.shape[1]):
                music = _fit(_stft(np.asarray(mix[start:stop, c])), specs, taps, whole=whole)
                out[start:stop, c] += (_istft(music, stop - start) * fade).astype(np.float32)
        progress((i + 1) / len(starts))
    _soften_edges(mix, out, gone)
