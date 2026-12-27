# Speak Isolation

Recovers speech from a noisy recording, on your own Mac.

If music or room tone covers the voice and you have that same sound as a separate file, Speak Isolation finds it in the recording, works out how it sounds there, and subtracts it. What is left is the voice itself, not an AI's guess at it. AI cleanup is an optional step on top. Without the separate file, only the AI cleanup runs.

It is a small local web page with a Python program behind it. Your recordings never leave the computer.

![Speak Isolation after a recording is processed: the voice in orange in front of the original waveform, the Isolation slider at "Music removed", and the transcript below](docs/screenshot.png)

*The original is blue-grey, and what you hear is orange. Made with a computer voice and generated music.*

## What it does

- **Removes known music** from sound or video, whether it was mixed in digitally or played from speakers in the room.
- **Aligns by itself.** It finds where the music starts, follows clock drift between two devices, and follows volume changes.
- **Handles repeats**, such as one short room tone clip laid many times under a voice, also in shortened sections.
- **Cleans up with AI**: Demucs keeps the voice and DeepFilterNet quiets the pauses.
- **One slider** from the original to the cleaned voice, while you listen.
- **Exports** WAV, or video with the picture untouched.
- **Writes a transcript** with Whisper, saved as SRT subtitles or plain text.

## Requirements

- A Mac with Apple Silicon
- [`uv`](https://docs.astral.sh/uv/) and [`ffmpeg`](https://ffmpeg.org/): `brew install uv ffmpeg`
- Internet the first time, for these downloads:

| When | What |
|---|---|
| First start | Python packages and DeepFilterNet (checked against a fixed SHA-256) |
| First recording | The Demucs model |
| First transcript | The Whisper model, 1.6 GB |

## Install and start

```sh
git clone https://github.com/Fechtenburg/speak_isolation.git
cd speak_isolation
./start.command
```

You can also double-click `start.command` in Finder. The page opens in your browser at `http://127.0.0.1:8765`. Press Ctrl+C in the terminal to stop.

Options: `./start.command --port 8766` uses another port, and `--no-browser` does not open the page.

## Use

1. Drop in the **Mix**: the speech with noise or music, sound or video, at least 5 seconds long.
2. If you have the music on its own, drop it in as the **Reference**.
3. Press **Isolate speech**.
4. Press Play and move the **Isolation** slider:

   | Slider | With a Reference | Without |
   |---|---|---|
   | 0 | Original | Original |
   | 50 | Music removed, no AI | Halfway blend |
   | 100 | Music removed and AI cleanup | AI cleanup |

5. Press **Export** to save what you hear. The voice is set to -16 LUFS, the usual loudness for the web, or less if peaks would clip. Sound in gives a 24-bit WAV. Video in gives video.
6. Press **Write transcript** if you want text. Click a line to hear it, and save it as SRT or TXT.

With a Reference, start at 50. Go higher only if you still hear noise, since the AI step costs a little of the voice.

Keyboard: Space plays and pauses. With the waveform focused, the left and right arrows jump 5 seconds.

**Only the latest recording is kept, in `work/`, and that folder is deleted when the program starts or stops. Export before you close it.**

## Limits

- The Reference must be the same recording as in the Mix. Another version of the song will not work.
- One Reference per Mix. It may play once or repeat, but several different songs are not supported.
- Quiet music in an echoing room may not be found.
- Without a Reference the result is never as clean, and the AI step takes about 4 times as long. Steady noise works best.
- Room recordings have only been tested as simulations, and nothing longer than 3 minutes has been tested.

## How it works

1. **Decode.** ffmpeg turns both files into 48 kHz sound.
2. **Find the music.** Phase correlation suggests where the Reference plays. The position is then refined to a fraction of a sample, together with the clock drift. A suggestion is accepted only if subtracting the music makes parts of the Mix it was not fitted on quieter, so a wrong song is refused.
3. **Learn how it sounds.** For each frequency, a filter describes EQ and room, and one curve describes the volume. Moments with loud speech count little, so the voice is not removed with the music. A short filter suits digital mixes and one of about 250 ms suits rooms. The program picks the better one.
4. **Subtract.** This is the sound at slider position 50.
5. **Clean up.** Demucs extracts the voice, the known music shows where faint leftovers should be turned down, and DeepFilterNet lowers remaining noise by at most 13 dB.

### Measured results

Signal-to-noise ratio in dB, higher is better. These are 30-second synthetic mixes with music 10 dB louder than the speech, for two songs:

| Mix | Music removed | With AI cleanup |
|---|---|---|
| Digital | 41 / 34 | 22 / 22 |
| Digital, compressed as AAC | 12 / 18 | 17 / 19 |
| Simulated room | 14 / 16 | 14 / 14 |

AI cleanup makes the pauses quieter in every case, but changes the voice slightly. That is why 50 often wins for digital mixes.

## Code

| File | Job |
|---|---|
| `start.command` | Installs what is missing and starts the server |
| `app/server.py` | Local web server, reachable from this computer only |
| `app/web/index.html` | The whole page: player, slider, waveform, transcript |
| `app/job.py` | Runs one recording from files to Export |
| `app/engine.py` | Finds, models and subtracts the Reference |
| `app/cleanup.py` | AI cleanup |
| `app/transcript.py` | Whisper speech to text, SRT and TXT |
| `tests/` | Tests and `bench.py`, which produced the numbers above |

`CONTEXT.md` defines the words used in the code, such as Mix, Reference and Residual.

## Tests

```sh
uv run pytest
```

Most tests need recordings that are not in the repo, and are skipped without them. Put your own in `tests/recordings/`:

| File | Content |
|---|---|
| `speech.wav` | Clean speech, at least 30 seconds |
| `music.mp3` | A full-range song, at least 80 seconds |
| `other.mp3` | A bass-heavy song, at least 80 seconds |

The paths can also be set with `SPEECH`, `MUSIC` and `OTHER_MUSIC`. The pass limits were tuned on the author's recordings, so other files may miss some of them. `tests/test_job.py` also needs DeepFilterNet, which `start.command` downloads.

Quality scores: `.venv/bin/python tests/bench.py`

## Built with

[Demucs](https://github.com/adefossez/demucs), [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), [Whisper](https://github.com/openai/whisper) through [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper), NumPy, SciPy and ffmpeg.

## License

[MIT](LICENSE). The tools and models it downloads have their own licenses.
