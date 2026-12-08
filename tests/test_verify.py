"""The anchor check (api/verify.py): numbers and known names in a cited sentence must be
in a passage it cites. No database, GPU or Ollama.
Run:  .venv/bin/pytest tests/test_verify.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))

import verify  # noqa: E402

USAGE = {"content": "Kingambit (Dark / Steel-type) — Gen 9 OU (gen9ou) usage data.\n"
                    "Commonly held items: leftovers (44.6%), blackglasses (23%)."}
MOVE = {"content": "Earthquake (move). Ground-type, physical. Power 100, accuracy 100, PP 10."}
SALT = {"content": "If a Steel and/or Water type is affected by Salt Cure, the amount of "
                   "damage per turn is ¼ of its maximum HP."}


def _missing(answer: str, passages: list[dict], question: str = "") -> list[list[str]]:
    return [r["missing"] for r in verify.check(answer, passages, question)]


def test_supported_sentence_with_rounding_and_squashed_names() -> None:
    assert _missing("In Gen 9 OU, Kingambit most commonly holds Leftovers (45%) [1].", [USAGE]) == [[]]


def test_swapped_entity_and_number_are_flagged() -> None:
    assert _missing("In Gen 9 OU, Gholdengo most commonly holds Leftovers (45%) [1].", [USAGE]) == [["Gholdengo"]]
    assert _missing("In Gen 9 OU, Kingambit most commonly holds Leftovers (71%) [1].", [USAGE]) == [["71"]]


def test_format_not_in_the_cited_passage_is_flagged() -> None:
    """The real slip this check found: "In Gen 9 OU" on a move fact."""
    assert _missing("In Gen 9 OU, Earthquake has a base power of 100 [1].", [MOVE]) == [["9"]]
    assert _missing("Earthquake has a base power of 100 [1].", [MOVE]) == [[]]


def test_only_the_cited_passages_count() -> None:
    assert _missing("Earthquake has a base power of 100 [2].", [USAGE, MOVE]) == [[]]
    assert _missing("Earthquake has a base power of 100 [1].", [USAGE, MOVE]) == [["Earthquake", "100"]]


def test_unicode_fractions_and_question_anchors() -> None:
    assert _missing("Salt Cure deals 1/4 of a Water type's maximum HP per turn [1].", [SALT]) == [[]]
    ans = "After a Swords Dance, Earthquake has 100 base power [1]."
    assert _missing(ans, [MOVE]) == [["Swords Dance"]]
    assert _missing(ans, [MOVE], "How strong is Earthquake after a Swords Dance?") == [[]]


def test_uncited_sentences_are_not_checked_and_lowercase_words_are_not_names() -> None:
    assert verify.check("I don't know based on the available sources.", [USAGE]) == []
    assert _missing("Kingambit holds leftovers on the rest of its sets [1].", [USAGE]) == [[]]
