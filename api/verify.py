"""Does a cited passage contain what the sentence citing it claims?

The grounded generator is the system's real refusal layer (see min_rerank_score in
config.py), and the citation check only confirms that "[2]" points at a passage that
exists. This checks the next thing: every number and every known Pokemon, move, item or
ability name in a sentence must occur in a passage that sentence cites.

Deterministic on purpose. Entailment models were measured first (2026-12-07, 323 cited
sentences from real answers plus corrupted copies): nli-deberta-v3-small and -base
supported only 75-80% of the real sentences (they cannot read "Commonly held items:
airballoon (44%)" as "its most common item is Air Balloon") and still passed 22-24% of
sentences whose entity had been swapped. This check supported 321 of 323 real sentences,
passed 0% of entity swaps and 6% of number swaps (a changed number that happens to occur
in the passage). Its two flags were one formatting difference, since fixed, and one real
slip: an answer opening "In Gen 9 OU" on a move fact whose passages name no format.

What it cannot see: a relation stated wrongly between things that are all present ("X is
faster than Y" when the passage says the reverse).
"""
import re
from functools import lru_cache
from typing import Any

import names

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_FRACTIONS = str.maketrans({"¼": "1/4", "½": "1/2", "¾": "3/4", "⅛": "1/8", "⅓": "1/3",
                            "⅔": "2/3", "⅙": "1/6", "⅕": "1/5", "×": "x"})


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@lru_cache(maxsize=1)
def _entity_names() -> list[str]:
    """Display names of every known Pokemon, move, item and ability, longest first.
    Names of 3 letters or fewer are skipped: too many are also ordinary tokens."""
    v = names._vocab()
    return sorted({n for bucket in v.values() for n in bucket.values() if len(n) > 3},
                  key=len, reverse=True)


def sentences(answer: str) -> list[tuple[str, list[int]]]:
    """(sentence without its citation markers, the passage numbers it cites), in order."""
    out = []
    # split on sentence ends and line breaks; "1/16" and "44.6%" stay whole
    for raw in re.split(r"(?<=[.!?])\s+(?=[A-Z*\-\[])|\n+", answer.strip()):
        cites = [int(n) for g in _CITE.findall(raw) for n in g.split(",")]
        text = re.sub(r"\s+", " ", _CITE.sub("", raw)).replace("**", "").strip(" *-•:")
        text = re.sub(r"\s+([.,;:])", r"\1", text)
        if len(text) >= 8:
            out.append((text, cites))
    return out


def _numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text.translate(_FRACTIONS).replace(",", ""))]


def _names_in(text: str) -> list[str]:
    """Known names in the text, case-sensitively (the move is "Rest", not "the rest"),
    longest first so "Great Tusk" is not also read as a shorter name inside it."""
    found = []
    for n in _entity_names():
        pat = rf"(?<!\w){re.escape(n)}(?!\w)"
        if re.search(pat, text):
            found.append(n)
            text = re.sub(pat, " ", text)
    return found


def missing_anchors(sentence: str, cited_text: str) -> list[str]:
    """The numbers and names in the sentence that occur in none of its cited text. A
    whole number matches a passage value it rounds from (45 for 44.6)."""
    have = _squash(cited_text.translate(_FRACTIONS))
    have_nums = _numbers(cited_text)
    out = [n for n in _names_in(sentence) if _squash(n) not in have]
    for v in _numbers(sentence):
        tol = 0.5 if v == int(v) else 0.05
        if not any(abs(v - p) <= tol for p in have_nums):
            out.append(f"{v:g}")
    return out


def check(answer: str, passages: list[dict], question: str = "") -> list[dict[str, Any]]:
    """Per cited sentence: its text, the passages it cites and the anchors (numbers,
    names) found in none of them. Anchors the question itself supplies are not flagged
    ("after a Swords Dance" reaches the calc tool as +2, so no passage names the move).
    Sentences with no citation are not checked here; the citation check covers an answer
    that cites nothing."""
    rows = []
    for text, cites in sentences(answer):
        cited = " ".join(passages[n - 1]["content"] for n in cites if 1 <= n <= len(passages))
        if cited:
            rows.append({"sentence": text, "cites": cites,
                         "missing": missing_anchors(text, cited + " " + question)})
    return rows
