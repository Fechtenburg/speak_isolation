import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
from transcript import MAX_CHARS, to_cues, to_srt, to_txt


def words(text, start=0.0, step=0.3):
    return [{"word": " " + w, "start": start + i * step, "end": start + (i + 1) * step} for i, w in enumerate(text.split())]


def test_cues_break_at_sentences_pauses_and_length():
    cues = to_cues(words("Hej med dig. Næste sætning") + words("efter pause", 10) + words("meget lange ord " * 20, 20, 0.05))
    assert [c["text"] for c in cues[:3]] == ["Hej med dig.", "Næste sætning", "efter pause"]
    assert all(len(c["text"]) <= MAX_CHARS for c in cues)


def test_numbers_are_not_split():
    parts = [{"word": w, "start": i * .2, "end": i * .2 + .2} for i, w in enumerate([" version", " 2.", "5", " er"])]
    assert to_cues(parts)[0]["text"] == "version 2.5 er"


def test_files():
    cues = [{"start": 3661.5, "end": 3662.0, "text": "Hej"}, {"start": 3665.0, "end": 3666.0, "text": "igen"}]
    assert to_srt(cues).startswith("1\n01:01:01,500 --> 01:01:02,000\nHej\n\n2\n")
    assert to_txt(cues) == "Hej\n\nigen\n"
