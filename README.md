# Speak Isolation

Recovers speech buried under loud music, when you also have the music on its own.

Double-click `start.command` (or run `./start.command`). A page opens in your browser:

1. Drop in the **Mix** (speech + music, sound or video) and the **Reference** (only the music).
2. Press **Isolate speech**.
3. Play, and move the **Isolation** slider: 0 is the original, 50 has the music removed, 100 adds AI cleanup.
4. **Export** saves what you hear. Video in gives video out with an untouched picture; sound in gives WAV.

Needs an Apple Silicon Mac, `uv` and `ffmpeg`. The first start downloads the AI tools. Your files never leave the computer.

## Limits

- The Reference must be the same recording as in the Mix, playing once without cuts.
- Slow and quick volume changes are followed. Loops, cuts and other versions of the song are not.
- Only the latest recording is kept, in `work/`, and it is deleted when the program starts or stops.

## How it works

| File | Job |
|---|---|
| `engine.py` | Finds the music in the Mix, corrects offset and clock drift, learns volume, EQ and room, subtracts |
| `cleanup.py` | Demucs, then DeepFilterNet limited to 14 dB |
| `job.py` | Runs one recording from files to Export |
| `server.py`, `web/index.html` | Local page |

Words used in the code are defined in `CONTEXT.md`. Tests: `uv run pytest`.
