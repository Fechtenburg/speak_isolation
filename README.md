# Speak Isolation

Recovers speech from a noisy recording. If loud music covers it and you have that music on its own, it removes the music exactly.

Double-click `start.command` (or run `./start.command`). A page opens in your browser:

1. Drop in the **Mix** (speech with noise or music, sound or video). If music plays in it, also drop in the **Reference** (only the music).
2. Press **Isolate speech**.
3. Play, and move the **Isolation** slider: 0 is the original, 50 has the music removed, 100 adds AI cleanup. Without a Reference it goes straight from the original (0) to AI cleanup (100).
4. **Export** saves what you hear, with the voice at -16 LUFS, the usual loudness for the web (less if peaks would clip). Video in gives video out with an untouched picture; sound in gives WAV.
5. **Write transcript** (optional) turns the speech into text. Click a line to hear it; save it as SRT or TXT.

Needs an Apple Silicon Mac, `uv` and `ffmpeg`. The first start downloads the AI tools, and the first transcript downloads Whisper (1.6 GB). Your files never leave the computer.

## Limits

- The Reference must be the same recording as in the Mix. It may play once, or several times in shortened sections, as room tone laid under a voice does.
- Without a Reference only the AI separates voice from noise. Steady noise works best. It is never as clean as with a Reference, and the cleanup takes about 4 times as long. A room tone sample was tested and did not help, see `HANDOFF.md`.
- Slow and quick volume changes are followed. Other versions of the song, and different songs in one Mix, are not.
- Only the latest recording is kept, in `work/`, and it is deleted when the program starts or stops.

## How it works

| File | Job |
|---|---|
| `engine.py` | Finds the music in the Mix, corrects offset and clock drift, learns volume, EQ and room, subtracts |
| `cleanup.py` | Demucs, then removal of leftover music guided by the known music, then DeepFilterNet limited to 13 dB |
| `transcript.py` | Whisper speech to text, subtitles |
| `job.py` | Runs one recording from files to Export |
| `server.py`, `web/index.html` | Local page |

Work in progress and next steps: `HANDOFF.md`. Scores: `.venv/bin/python tests/bench.py`.

Words used in the code are defined in `CONTEXT.md`. Tests: `uv run pytest`.
