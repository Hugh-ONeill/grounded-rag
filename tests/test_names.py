"""Entity-name repair (api/names.py): typos and nicknames rewritten, real words left alone.

Reads Postgres (the corpus-presence check), like test_router.py.
Run:  .venv/bin/pytest tests/test_names.py
"""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))

from names import ALIASES, _fold, _vocab, resolve_names  # noqa: E402


@pytest.mark.parametrize("question, expected", [
    # typos: one word, multi-word, hyphenated form, transposition
    ("Does Kingambitt outspeed Garchmop?", "Does Kingambit outspeed Garchomp?"),
    ("What does a Citrus Berry do when held?", "What does a Sitrus Berry do when held?"),
    ("What item is most common on Landorous-Theriun?",
     "What item is most common on Landorus-Therian?"),
    ("What is the base power of Earthqauke?", "What is the base power of Earthquake?"),
    # a stemmer collision: "dragapult" stems to "dragapul", and chunk edges cut the word
    ("Which item does Dragapul run most often?", "Which item does Dragapult run most often?"),
    # nicknames, possessive kept
    ("What is Pult's most common item?", "What is Dragapult's most common item?"),
    ("How do I beat Zama with Lando-T?", "How do I beat Zamazenta with Landorus-Therian?"),
])
def test_rewrites(question: str, expected: str) -> None:
    assert resolve_names(question) == expected


@pytest.mark.parametrize("question", [
    "Who learns Final Gambit?",                      # alias inside a known name is masked
    "Which Pokemon have the most base Speed?",       # stopwords are not typos (most -> Mist)
    "What are some good counters to Great Tusk?",    # a plural is a corpus word (Counter)
    "How many Fire-type Pokemon, not counting Megas or alternate forms?",  # not Mega Sol
    "Wich pokemon is fastest?",                      # short lone word: not the move Wish
    "What is the Pokédex entry for Ho-Oh?",          # accented and hyphenated names
])
def test_leaves_alone(question: str) -> None:
    assert resolve_names(question) == question


def test_alias_targets_are_known_names() -> None:
    known = {**_vocab()[1], **_vocab()[2], **_vocab()[3]}
    assert [a for a, name in ALIASES.items() if _fold(name) not in known] == []


def test_gold_questions_untouched() -> None:
    """No correctly-spelled eval question or paraphrase is rewritten."""
    qs = [it["question"] for it in yaml.safe_load((ROOT / "eval/questions.yaml").read_text())]
    for e in yaml.safe_load((ROOT / "eval/paraphrases.yaml").read_text()):
        qs += e["paraphrases"]
    assert [q for q in qs if resolve_names(q) != q] == []
