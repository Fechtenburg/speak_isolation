"""One Mix, with or without a Reference, from files to Export."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import cleanup
import engine
from engine import SR, IsolationError

BLOCK = 10 * SR
TARGET_LUFS = -16  # usual loudness for speech on the web
AUDIO_FOR = {  # sound format per video container; the picture is never re-encoded
    ".mp4": ["-c:a", "aac", "-b:a", "320k"],
    ".m4v": ["-c:a", "aac", "-b:a", "320k"],
    ".mov": ["-c:a", "pcm_s24le"],
    ".webm": ["-c:a", "libopus", "-b:a", "256k"],
    ".mkv": ["-c:a", "flac"],
}


class Job:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.files, self.names = {}, {}
        self.state, self.step, self.progress = "waiting", "", 0.0
        self.error = None
        self.info = {}
        self.transcript = {"state": "none"}

    def add(self, role, name):
        path = self.folder / (role + Path(name).suffix.lower())
        self.files[role], self.names[role] = path, Path(name).name
        return path

    def _stage(self, step, start, end):
        self.step, self.progress = step, start
        return lambda f: setattr(self, "progress", start + (end - start) * f)

    def _array(self, name):
        return np.memmap(self.folder / name, np.float32, "w+", shape=self.mix.shape)

    def run(self):
        self.state = "working"
        try:
            self._stage("Reading files", 0, 0.05)
            self.video = engine.probe(self.files["mix"])["video"]
            self.mix = engine.decode(self.files["mix"], self.folder / "mix.f32")
            ref = (engine.decode(self.files["reference"], self.folder / "reference.f32")
                   if "reference" in self.files else None)
            if min(len(x) for x in (self.mix, ref) if x is not None) < 5 * SR:
                raise IsolationError("Files must be at least 5 seconds long.")
            if shutil.disk_usage(self.folder).free < 2.5 * self.mix.nbytes:
                raise IsolationError("Not enough free disk space for this recording.")
            self.music = self._array("music.f32")  # silent until estimated, so without a Reference the Residual is the Mix
            found = None
            if ref is not None:
                self._stage("Finding the music in the Mix", 0.05, 0.15)
                places, taps = engine.locate(self.mix, ref)
                engine.estimate_music(
                    self.mix, ref, places, taps, self.music, self._stage("Removing the music", 0.15, 0.7))
                _, _, lag, drift = places[0]
                found = {"plays": len(places), "offset": lag / SR, "drift_ppm": drift * 1e6,
                         "kind": "Digital Mix" if taps == engine.SHORT_TAPS else "Acoustic Mix"}
            self.clean = self._array("clean.f32")
            cleanup.clean(self.mix, self.music, self.clean, self.folder,
                          self._stage("Cleaning the voice", 0.7 if found else 0.05, 0.98),
                          passes=1 if found else cleanup.PASSES_ALONE)
            self._stage("Drawing the waveform", 0.98, 1)
            self.info = {
                "name": self.names["mix"], "channels": self.mix.shape[1], "samples": len(self.mix),
                "rate": SR, "video": self.video, "music": found,
                "peaks": self._peaks(1000), "level": self._level(),
            }
            self.state, self.progress = "ready", 1.0
        except IsolationError as error:
            self.state, self.error = "failed", str(error)
        except Exception as error:
            self.state, self.error = "failed", f"Unexpected error: {error}"
            raise

    def tracks(self, start, stop):
        """Mix, Residual and Clean Residual for the same samples."""
        mix = np.asarray(self.mix[start:stop])
        return mix, mix - self.music[start:stop], np.asarray(self.clean[start:stop])

    def _peaks(self, count):
        edges = np.linspace(0, len(self.mix), count + 1).astype(int)
        rows = [[round(float(np.abs(t).max(initial=0)), 4) for t in self.tracks(a, b)]
                for a, b in zip(edges[:-1], edges[1:])]
        return [list(column) for column in zip(*rows)]

    def _level(self):
        """Gain that brings the voice, as heard in the Clean Residual, to the target loudness."""
        run = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(SR), "-ac", str(self.mix.shape[1]),
             "-i", self.folder / "clean.f32", "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
            capture_output=True, text=True)
        found = re.findall(r"I:\s+(-?[\d.]+) LUFS", run.stderr)
        if run.returncode or not found:
            raise RuntimeError(f"Could not measure loudness: {run.stderr.strip()[-300:]}")
        loudness = float(found[-1])
        return 1.0 if loudness < -60 else 10 ** ((TARGET_LUFS - loudness) / 20)  # near silence: leave it

    def export(self, gains):
        """Save the three tracks blended with the gains the player is using."""
        def blend(a):
            return sum(g * t for g, t in zip(gains, self.tracks(a, a + BLOCK)))

        starts = range(0, len(self.mix), BLOCK)
        peak = max(float(np.abs(blend(a)).max()) for a in starts)
        scale = min(1.0, 0.99 / peak) if peak else 1.0
        wav = self.folder / "export.wav"
        with sf.SoundFile(wav, "w", SR, self.mix.shape[1], "PCM_24", format="RF64" if self.mix.size > 6e8 else "WAV") as f:
            for a in starts:
                f.write(blend(a) * scale)
        stem = Path(self.names["mix"]).stem + "_isolated"
        if not self.video:
            return wav, stem + ".wav"
        suffix = self.files["mix"].suffix
        if suffix not in AUDIO_FOR:
            suffix = ".mkv"  # holds any picture format unchanged
        target = self.folder / ("export" + suffix)
        run = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", self.files["mix"], "-i", wav, "-map", "0:V", "-map", "1:a",
             "-c:v", "copy", *AUDIO_FOR[suffix], "-map_metadata", "0", target],
            capture_output=True, text=True)
        if run.returncode:
            raise IsolationError(f"Could not write the video: {run.stderr.strip()[-300:]}")
        return target, stem + suffix

    def transcribe(self):
        """Write the speech down. Uses the Clean Residual: quiet pauses give Whisper nothing to invent from."""
        sound, cues = self.folder / "speech.wav", self.folder / "cues.json"
        script = Path(__file__).parent / "transcript.py"
        try:
            for command in (
                ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", str(self.mix.shape[1]),
                 "-i", self.folder / "clean.f32", "-ac", "1", "-ar", "16000", sound],
                [sys.executable, script, sound, cues],
            ):
                run = subprocess.run(command, capture_output=True, text=True)
                if run.returncode:
                    raise IsolationError(run.stderr.strip()[-300:])
            self.transcript = {"state": "ready", **json.loads(cues.read_text(encoding="utf-8"))}
        except Exception as error:
            self.transcript = {"state": "failed", "error": f"Could not write the transcript: {error}"}
