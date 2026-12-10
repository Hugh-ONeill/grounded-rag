"""Gold expectations written as expressions (eval/derived.py): every one in the gold
files computes, and a verdict written for an entity the data no longer gives is called
stale. Reads the usage data and the PokeAPI tables; no database, GPU or Ollama.
Run:  .venv/bin/pytest tests/test_derived.py
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT))

from eval import derived  # noqa: E402

GOLD = ["questions.yaml", "unnamed.yaml", "multistep.yaml", "multistep_paraphrases.yaml"]


@pytest.mark.parametrize("name", GOLD)
def test_every_expression_in_the_gold_computes(name: str) -> None:
    items = derived.load(ROOT / "eval" / name)
    values = [v for it in items for v in it.get("derived", {}).values()]
    assert values, f"{name} has no expressions"
    for v in values:
        assert v and (isinstance(v, str) or all(isinstance(x, str) and x for x in v))
    # nothing unresolved is left where an answer will be matched against it
    for it in items:
        for key in ("expect_keywords", "expect"):
            flat = str(it.get(key, ""))
            assert "'=" not in flat and '"=' not in flat, (it["question"], flat)


def test_a_list_valued_expression_is_spliced_into_its_list() -> None:
    seen: dict = {}
    out = derived.resolve(["literal", "=outspeeds('gen9ou', 'Garchomp')"], seen)
    assert out[0] == "literal" and all(isinstance(x, str) for x in out)
    assert out[1:] == seen["=outspeeds('gen9ou', 'Garchomp')"]


def test_nested_calls_and_plain_values() -> None:
    second = derived.rank("gen9ou", 2)
    assert derived.resolve("=base(rank('gen9ou', 2), 'Speed')", {}) == derived.base(second, "Speed")
    assert derived.resolve("84", {}) == "84" and derived.resolve(["a", ["b"]], {}) == ["a", ["b"]]


def test_an_expression_can_only_call_the_listed_functions() -> None:
    with pytest.raises(Exception):
        derived.resolve("=__import__('os').getcwd()", {})
    with pytest.raises(Exception):
        derived.resolve("=open('/etc/passwd').read()", {})


def test_stale_when_the_entity_moved() -> None:
    item = {"question": "q", "expect": [["=rank('gen9ou')"], ["weak"]], "verdict_for": ["Nobody"]}
    derived._resolve_item(item)
    assert "written for ['Nobody']" in (derived.stale(item) or "")
    item = {"question": "q", "expect": [["=rank('gen9ou')"], ["weak"]],
            "verdict_for": [derived.rank("gen9ou")]}
    derived._resolve_item(item)
    assert derived.stale(item) is None
    assert derived.stale({"question": "no verdict_for", "expect": [["x"]]}) is None


def test_the_shipped_verdicts_match_the_shipped_data() -> None:
    """Fails right after a stats refresh that moves an entity: the alarm to re-read
    those verdicts. run_multistep says which ones."""
    assert [it["question"] for it in derived.load(ROOT / "eval" / "multistep.yaml")
            if derived.stale(it)] == []
