"""Turns isolated speech into timed text with Whisper, running on this Mac.

Run as its own process (python app/transcript.py sound.wav cues.json) so the model's
memory is given back when it is done.
"""

import json
import sys

MODEL = "mlx-community/whisper-large-v3-turbo"
MAX_CHARS = 84  # two subtitle lines
MAX_SECONDS = 6.0
PAUSE = 0.8  # a longer silence starts a new cue
PARAGRAPH = 1.5


def to_cues(words):
    """Group timed words into cues short enough for subtitles."""
    cues = []
    for word in words:
        text = word["word"]
        last = cues[-1] if cues else None
        if (last is None or word["start"] - last["end"] > PAUSE
                or len(last["text"] + text) > MAX_CHARS
                or word["end"] - last["start"] > MAX_SECONDS
                or last["text"].endswith((".", "?", "!")) and text.startswith(" ")):
            cues.append({"start": word["start"], "end": word["end"], "text": text.strip()})
        else:
            last["text"] += text
            last["end"] = word["end"]
    return [c for c in cues if c["text"]]


def _stamp(seconds):
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def _two_lines(text):
    if len(text) <= MAX_CHARS // 2 or " " not in text:
        return text
    cut = min((i for i, c in enumerate(text) if c == " "), key=lambda i: abs(i - len(text) / 2))
    return text[:cut] + "\n" + text[cut + 1:]


def to_srt(cues):
    return "\n".join(f"{n}\n{_stamp(c['start'])} --> {_stamp(c['end'])}\n{_two_lines(c['text'])}\n"
                     for n, c in enumerate(cues, 1))


def to_txt(cues):
    out = ""
    for before, cue in zip([None, *cues], cues):
        if before:
            out += "\n\n" if cue["start"] - before["end"] > PARAGRAPH else " "
        out += cue["text"]
    return out + "\n"


if __name__ == "__main__":
    import mlx_whisper

    result = mlx_whisper.transcribe(
        sys.argv[1], path_or_hf_repo=MODEL, word_timestamps=True,
        condition_on_previous_text=False,  # stops one mistake from repeating
        hallucination_silence_threshold=2.0,
    )
    words = [{"word": w["word"], "start": float(w["start"]), "end": float(w["end"])}
             for s in result["segments"] for w in s["words"]]
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"language": result["language"], "cues": to_cues(words)}, f)
