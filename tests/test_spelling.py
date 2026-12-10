"""The miscopied-name check (api/verify.py: misspelled): a capitalized word in a cited
sentence that is a letter or two off one in the cited passage and occurs nowhere in the
corpus.

Reads Postgres (the corpus-presence test), like test_names.py.
Run:  .venv/bin/pytest tests/test_spelling.py
"""
import sys
from pathlib import Path

import psycopg
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

import verify  # noqa: E402
from config import settings  # noqa: E402

PASSAGE = ("Gliscor Swords Dance set (Gen 9 Monotype): Ursaluna-B can additionally tackle Hex "
           "Dragapult and Spectrier, which are otherwise very deadly to Gliscor. Kingambit and "
           "Garchomp are raised as partners. Pawniard evolves into Bisharp.")


@pytest.fixture(scope="module", autouse=True)
def _need_postgres() -> None:
    try:
        with psycopg.connect(settings.database_url, connect_timeout=3) as conn:
            conn.execute("SELECT 1 FROM chunks LIMIT 1")
    except Exception as e:
        pytest.skip(f"Postgres with an ingested corpus is required: {e}")


def test_the_miscopy_the_blind_set_found() -> None:
    sentence = "In Gen 9 Monotype, Ursuna-B can additionally tackle Hex Dragapult and Spectrier."
    assert verify.misspelled(sentence, PASSAGE) == [("Ursuna-B", "Ursaluna-B")]


@pytest.mark.parametrize(("sentence", "found"), [
    ("Kingabit is a good partner for Gliscor.", [("Kingabit", "Kingambit")]),          # a dropped letter
    ("Garhcomp is raised as a partner.", [("Garhcomp", "Garchomp")]),                  # two swapped
    ("Kingambit and Garchomp are partners for Gliscor.", []),                          # copied right
    ("Garchomp's partners include Kingambit.", []),                                    # a possessive
    ("Pawniards gather around Bisharp.", []),                                          # a plural
    ("Raising Speed helps Dragapult.", []),                                            # an ordinary word
    ("Tyranitar is not mentioned for Gliscor.", []),                                   # another real name
])
def test_only_miscopies_are_reported(sentence: str, found: list[tuple[str, str]]) -> None:
    assert verify.misspelled(sentence, PASSAGE) == found


def test_a_name_the_question_spells_is_not_a_miscopy() -> None:
    # the question is part of what the sentence may draw on, as for the anchor check
    assert verify.misspelled("Kingabit is a good partner.", PASSAGE, "Is Kingabit a good partner?") == []
