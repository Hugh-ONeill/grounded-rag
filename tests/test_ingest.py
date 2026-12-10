"""Chunking (api/ingest.py): windows cover each section once, overlapping, with no extra
tail, and are cut between words.

No database, no GPU.
Run:  .venv/bin/pytest tests/test_ingest.py
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

from corpora.base import SECTION_BREAK  # noqa: E402
from ingest import chunk_text  # noqa: E402

SIZE, OVERLAP = 900, 150
STEP = SIZE - OVERLAP


def _text(n: int) -> str:
    """n characters in which every window is different (a running five-digit counter)."""
    return "".join(f"{i:05d}" for i in range(n // 5 + 1))[:n]


def test_short_section_is_one_chunk() -> None:
    assert chunk_text(_text(SIZE), SIZE, OVERLAP) == [_text(SIZE)]


# 1650 is the case that used to grow a third chunk: the second window (750 to 1650)
# already ends the section, and the loop stepped on to emit 1500 to 1650 again
@pytest.mark.parametrize("length, windows", [
    (SIZE + 1, 2), (1650, 2), (1651, 3), (2400, 3), (2401, 4), (5000, 7),
])
def test_windows_cover_the_section_once(length: int, windows: int) -> None:
    text = _text(length)
    chunks = chunk_text(text, SIZE, OVERLAP)
    assert len(chunks) == windows
    assert chunks[0] == text[:SIZE]
    for n, chunk in enumerate(chunks):
        assert chunk == text[n * STEP:n * STEP + SIZE]
    # each window after the first repeats exactly the overlap, so dropping it rebuilds the text
    assert chunks[0] + "".join(c[OVERLAP:] for c in chunks[1:]) == text


@pytest.mark.parametrize("length", range(SIZE + 1, 4 * SIZE, 37))
def test_no_chunk_repeats_the_end_of_the_one_before(length: int) -> None:
    chunks = chunk_text(_text(length), SIZE, OVERLAP)
    for prev, chunk in zip(chunks, chunks[1:]):
        assert not prev.endswith(chunk)


def test_sections_are_windowed_independently() -> None:
    head, body = "identity block", _text(1650)
    chunks = chunk_text(head + SECTION_BREAK + body, SIZE, OVERLAP)
    assert chunks == [head, body[:SIZE], body[STEP:]]


# -------------------- Word boundaries --------------------


def _prose(words: int) -> str:
    """Numbered words of mixed length, so a split word cannot pass for a whole one."""
    return " ".join(f"{'w' * (1 + i % 9)}{i:04d}" for i in range(words))


_WORD = re.compile(r"(w+)(\d{4})")


def _numbers(chunk: str) -> list[int]:
    """The word numbers in a chunk; fails if any token is not a whole word."""
    out = []
    for token in chunk.split():
        m = _WORD.fullmatch(token)
        assert m and len(m.group(1)) == 1 + int(m.group(2)) % 9, f"split word: {token!r}"
        out.append(int(m.group(2)))
    return out


@pytest.mark.parametrize("words", [120, 173, 400, 1000])
def test_windows_are_cut_between_words(words: int) -> None:
    text = _prose(words)
    chunks = chunk_text(text, SIZE, OVERLAP)
    assert len(chunks) > 1
    seen: list[int] = []
    for prev, chunk in zip([None, *chunks], chunks):
        assert len(chunk) <= SIZE
        assert chunk == chunk.strip()
        nums = _numbers(chunk)
        assert nums == list(range(nums[0], nums[-1] + 1))      # consecutive, none dropped
        if prev is not None:
            last = _numbers(prev)[-1]
            assert nums[0] <= last, "windows must overlap"
            assert last < nums[-1], "each window must add words"
            # the repeated text is close to the overlap asked for, never much more
            repeated = len(" ".join(f"{'w' * (1 + i % 9)}{i:04d}" for i in range(nums[0], last + 1)))
            assert OVERLAP - 20 <= repeated <= OVERLAP
        seen += nums
    assert sorted(set(seen)) == list(range(words))             # nothing lost


def test_newlines_count_as_word_boundaries() -> None:
    text = "\n".join(f"line{i:04d} " + "x" * 40 for i in range(60))
    for chunk in chunk_text(text, SIZE, OVERLAP):
        for token in chunk.split():
            assert re.fullmatch(r"line\d{4}|x{40}", token), f"split word: {token!r}"
