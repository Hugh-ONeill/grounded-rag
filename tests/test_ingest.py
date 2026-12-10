"""Chunking (api/ingest.py): windows cover each section once, overlapping, with no extra tail.

No database, no GPU.
Run:  .venv/bin/pytest tests/test_ingest.py
"""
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
