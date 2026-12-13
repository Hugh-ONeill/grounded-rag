"""Routing tests that need no GPU or Ollama.

The gold questions and their frozen paraphrases decide which path a question takes:
a deterministic tool, or hybrid retrieval. Hybrid retrieval is stubbed here, so these
tests exercise only `route()` and `tools.py` and run in seconds. The tools still read
Postgres (usage rankings, provenance docs), so a reachable database is required.

Two directions:
  - tool questions (an expect_source naming `tool#...`) and their paraphrases must
    reach that tool;
  - every other single-turn question and paraphrase must fall through to retrieval,
    or reach a tool whose passages still carry the gold source (the counters tool
    cites the chaos usage doc it read). A tool answering without it is a hijack.

Follow-up items are skipped: condensing them needs the LLM.
Run:  .venv/bin/pytest tests
"""
import asyncio
import sys
from pathlib import Path
from typing import Any

import psycopg
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT))

import router  # noqa: E402
from config import settings  # noqa: E402
from eval.run_eval import _src_hit  # noqa: E402

STUB_SOURCE = "retrieval#stub"
# these tests need no Ollama: shape detection is the regexes only (needs_agent)
settings.multistep_classifier = False
settings.llm_tool_args = False   # calculator arguments by the regex parse, not the LLM


# ============================================================
# GOLD SET
# ============================================================

def _cases() -> tuple[list[Any], list[Any]]:
    gold = yaml.safe_load((ROOT / "eval/questions.yaml").read_text())
    paras = {e["question"]: e["paraphrases"]
             for e in yaml.safe_load((ROOT / "eval/paraphrases.yaml").read_text())}
    tool_cases: list[Any] = []
    rag_cases: list[Any] = []
    for item in gold:
        if item.get("history"):
            continue
        want = item.get("expect_source", "")
        wants = want if isinstance(want, list) else [want]
        is_tool = any(w.startswith("tool#") for w in wants)
        for i, q in enumerate([item["question"], *paras.get(item["question"], [])]):
            case = pytest.param(item, q, id=f"{q[:60]}{'' if i == 0 else ' [para]'}")
            (tool_cases if is_tool else rag_cases).append(case)
    return tool_cases, rag_cases


TOOL_CASES, RAG_CASES = _cases()


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(scope="session", autouse=True)
def _need_postgres() -> None:
    try:
        with psycopg.connect(settings.database_url, connect_timeout=3) as conn:
            conn.execute("SELECT 1 FROM chunks LIMIT 1")
    except Exception as e:
        pytest.skip(f"Postgres with an ingested corpus is required: {e}")


@pytest.fixture(autouse=True)
def _stub_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace hybrid retrieval with one passage that clears the refusal gate,
    so the scoped usage-stats branch returns it rather than falling through."""
    async def fake(question: str, corpus: str | None = None,
                   allow_monotype: bool = False) -> list[dict[str, Any]]:
        return [{"corpus": corpus or "any", "source": STUB_SOURCE, "title": "stub",
                 "content": "", "similarity": 1.0, "kw_rank": 1.0, "rerank_score": 1.0}]
    monkeypatch.setattr(router, "retrieve_hybrid", fake)


def _route(question: str) -> list[dict[str, Any]]:
    return asyncio.run(router.route(question))


# ============================================================
# TESTS
# ============================================================

@pytest.mark.parametrize(("item", "question"), TOOL_CASES)
def test_tool_question_reaches_its_tool(item: dict[str, Any], question: str) -> None:
    passages = _route(question)
    assert _src_hit(item, passages), \
        f"expected {item['expect_source']}, got {[p['source'] for p in passages][:4]}"


@pytest.mark.parametrize(("item", "question"), RAG_CASES)
def test_retrieval_question_is_not_hijacked(item: dict[str, Any], question: str) -> None:
    passages = _route(question)
    sources = [p["source"] for p in passages]
    if STUB_SOURCE in sources:
        return
    assert _src_hit(item, passages), \
        f"a tool answered without {item.get('expect_source')}: {sources[:4]}"


# ---- Usage-stats scoping: only for a question about a Pokemon or a format ----

@pytest.mark.parametrize(("question", "scoped"), [
    ("Which item does Dragapult run most often?", True),             # names a Pokemon
    ("Which Pokemon appears on almost every Gen 2 OU team?", True),   # names a format
    # ordinary English, no Pokemon, no format: the item's own pages must be searched
    ("What usually happens to a Pokemon holding a Choice Scarf?", False),
    ("What does Leftovers often get compared to?", False),
])
def test_usage_scoping_needs_a_pokemon_or_a_format(question: str, scoped: bool) -> None:
    passages = _route(question)
    assert [p["source"] for p in passages] == [STUB_SOURCE]
    assert (passages[0]["corpus"] == "crystal_battle") is scoped


# ---- Tools whose trigger words also appear in questions about what a text says ----

@pytest.mark.parametrize("question", [
    "In Gen 9 OU, which Pokemon are mentioned as beneficial teammates for Skarmory "
    "because they can pivot, unlike Corviknight?",
    "According to the Smogon analysis, what are good teammates for Kingambit?",
    "Why is Great Tusk a good partner for Kingambit?",
    "Which Pokemon is noted as a check to Walking Wake in its analysis?",
])
def test_a_question_about_what_a_text_says_is_read_from_the_corpus(question: str) -> None:
    assert [p["source"] for p in _route(question)] == [STUB_SOURCE]


@pytest.mark.parametrize(("question", "tool"), [
    ("Recommend OU teammates for Kingambit.", "tool#recommend_teammates"),
    ("What counters Kingambit?", "tool#counters"),
])
def test_recommendations_still_come_from_the_tools(question: str, tool: str) -> None:
    assert _route(question)[0]["source"].startswith(tool)


@pytest.mark.parametrize("question", [
    "How much healing does a Pokemon receive when a Water-type move hits it if it has the Dry Skin ability?",
    "What happens when a Pokemon holding a Chilan Berry is hit by a Normal-type attack?",
])
def test_an_ability_or_item_question_is_not_a_type_matchup(question: str) -> None:
    assert [p["source"] for p in _route(question)] == [STUB_SOURCE]


@pytest.mark.parametrize("question", [
    "What is Water weak to?",                       # one type, nothing else named
    "Is Fire super effective against Grass?",       # two types
    "Is Bronzong weak to Fire?",                    # a Pokemon to be hit
])
def test_plain_matchups_still_reach_the_type_chart(question: str) -> None:
    assert _route(question)[0]["source"].startswith("tool#")


# ---- Formats the competitive data does not cover (router.out_of_scope) ----

@pytest.mark.parametrize("question, fmt", [
    ("What is Kingambit's usage rate in Gen 9 Ubers?", "Ubers"),
    ("What was the most used Pokemon in Gen 5 OU?", "Gen 5"),
    ("What EV spread does Flutter Mane usually run in VGC Regulation H?", "VGC"),
    ("What is Great Tusk's usage rate in Gen 9 National Dex?", "National Dex"),
    ("What is a good team for Reg G?", "Reg G"),
    ("Which sets does Garchomp run in UU?", "UU"),
    ("What are the best teammates for Incineroar in doubles?", "doubles"),
    ("Is Gardevoir viable in Balanced Hackmons?", "Balanced Hackmons"),
    ("What is the gen 9 uu metagame like?", "gen 9 uu"),
    ("What is a good hazards setter for singles (Reg M-B)?", "Reg M-B"),
    ("Is Trick Room good in doubles?", "doubles"),
])
def test_data_for_a_format_the_corpus_lacks_is_out_of_scope(question: str, fmt: str) -> None:
    assert router.out_of_scope(question) == fmt
    assert _route(question) == []


@pytest.mark.parametrize("question", [
    "How does Trick Room work in double battles?",              # a mechanic, whatever the format
    "What happens when Intimidate is used in doubles?",
    "How does Counter work in a double battle?",                # the move, not "what counters"
    "Why was Flutter Mane banned to Ubers?",                    # about OU's own history
    "What was the most used Pokemon in Gen 2 OU?",              # a covered format
    "What item does Kingambit usually hold in Gen 9 OU?",
    "What are the core Pokemon on a Fairy monotype team?",
    "What is the win rate of rain teams on the Gen 9 OU ladder?",   # covered format, absent data
    "What does Leftovers do?",
])
def test_covered_formats_and_mechanics_stay_in_scope(question: str) -> None:
    assert router.out_of_scope(question) is None


def test_no_answerable_eval_question_is_out_of_scope() -> None:
    """Every question an eval expects an answer to passes the scope check."""
    gold = yaml.safe_load((ROOT / "eval/questions.yaml").read_text())
    answerable = {it["question"] for it in gold if not it.get("no_answer")}
    qs = sorted(answerable)
    for e in yaml.safe_load((ROOT / "eval/paraphrases.yaml").read_text()):
        if e["question"] in answerable:
            qs += e["paraphrases"]
    for name in ("unnamed.yaml", "multistep.yaml", "blind.yaml"):
        qs += [it["question"] for it in yaml.safe_load((ROOT / "eval" / name).read_text())]
    for e in yaml.safe_load((ROOT / "eval/multistep_paraphrases.yaml").read_text()):
        qs += [p["question"] if isinstance(p, dict) else p for p in e.get("paraphrases", [])]
    assert [(q, router.out_of_scope(q)) for q in qs if router.out_of_scope(q)] == []


# ---- Multi-step shape rules (router.needs_agent) ----

def test_multistep_originals_are_detected() -> None:
    items = yaml.safe_load((ROOT / "eval/multistep.yaml").read_text())
    assert [it["question"] for it in items if not router.needs_agent(it["question"])] == []


@pytest.mark.parametrize("question, counts", [
    ("How many Ghost-type Pokemon have a base Speed over 100?", True),
    ("How many dual-type Steel/Flying Pokemon are there?", True),
    ("What is the number of fully evolved Fire-type Pokemon with Levitate?", True),
    # something else is counted, and a Pokemon is only mentioned
    ("How many turns does the Slow Start ability last when a Pokemon enters battle?", False),
    ("How many copies did Pokemon Scarlet and Violet sell worldwide?", False),
    ("How many times can a Pokemon use Protect in a row?", False),
])
def test_a_count_is_a_count_of_pokemon(question: str, counts: bool) -> None:
    assert router.needs_agent(question) is counts


def test_single_step_gold_stays_on_the_router() -> None:
    """A false positive hands a question the router answers to the agent."""
    qs = [it["question"] for it in yaml.safe_load((ROOT / "eval/questions.yaml").read_text())]
    for e in yaml.safe_load((ROOT / "eval/paraphrases.yaml").read_text()):
        qs += e["paraphrases"]
    qs += [it["question"] for it in yaml.safe_load((ROOT / "eval/unnamed.yaml").read_text())]
    assert [q for q in qs if router.needs_agent(q)] == []


# ---- Calculator arguments filled by the LLM (agent._ground keeps them honest) ----

def test_ground_drops_unasked_modifiers_and_applies_the_nature_convention() -> None:
    import agent
    args = {"attacker": "Garchomp", "attacker_nature": "Adamant", "attacker_item": "Choice Band",
            "attacker_standard_set": True, "defender": "Garganacl"}
    agent._ground(args, "What would Garganacl need to survive Choice Band Garchomp's Earthquake?")
    assert args == {"attacker": "Garchomp", "attacker_item": "Choice Band", "defender": "Garganacl"}

    args = {"defender": "Milotic", "defender_nature": "bold", "defender_evs": {"hp": 252}}
    agent._ground(args, "Does Garchomp's Earthquake OHKO a bold max hp Milotic?")
    assert args["defender_evs"] == {"hp": 252, "defense": 252} and args["defender_nature"] == "bold"

    args = {"attacker_standard_set": True, "defender_standard_set": True}
    agent._ground(args, "Does standard Kingambit's Sucker Punch OHKO standard Dragapult?")
    assert args == {"attacker_standard_set": True, "defender_standard_set": True}


@pytest.mark.parametrize("question, moved", [
    # the setup phrase hangs free of any name: the attacker's, as the router's parse has it
    ("After a Swords Dance, does Kingambit get OHKO'd by Dragonite's Earthquake?", True),
    ("Does Kingambit get OHKO'd by Dragonite's Earthquake after a Swords Dance?", True),
    ("Is Kingambit knocked out by a boosted Earthquake from Dragonite?", True),
    # the question gives the boost to the defender, where it changes nothing: left there
    ("Does +2 Kingambit get OHKO'd by Dragonite's Earthquake?", False),
    ("Does Kingambit at +2 survive Dragonite's Earthquake?", False),
    ("After Kingambit's Swords Dance, does Dragonite's Earthquake knock it out?", False),
    ("Does Dragonite's Earthquake OHKO Kingambit after a Swords Dance from Kingambit?", False),
    ("Can Kingambit after a Swords Dance take Dragonite's Earthquake?", False),
    ("Does Dragonite's Earthquake OHKO a Swords Dance Kingambit?", False),
    ("If Kingambit uses Swords Dance, does Dragonite's Earthquake still OHKO it?", False),
])
def test_ground_gives_an_unattributed_attack_boost_to_the_attacker(question: str, moved: bool) -> None:
    import agent
    args = {"attacker": "Dragonite", "move": "Earthquake", "defender": "Kingambit",
            "defender_boosts": {"attack": 2}}
    agent._ground(args, question)
    if moved:
        assert args.get("attacker_boosts") == {"attack": 2} and "defender_boosts" not in args
    else:
        assert args.get("defender_boosts") == {"attack": 2} and "attacker_boosts" not in args


def test_ground_leaves_boosts_that_are_where_they_matter() -> None:
    import agent
    # the attacker already has one: the model placed both on purpose
    args = {"attacker": "Dragonite", "move": "Earthquake", "defender": "Kingambit",
            "attacker_boosts": {"attack": 1}, "defender_boosts": {"attack": 2}}
    agent._ground(args, "After a Swords Dance, does Kingambit get OHKO'd by +1 Dragonite's Earthquake?")
    assert args["attacker_boosts"] == {"attack": 1} and args["defender_boosts"] == {"attack": 2}
    # Foul Play reads the target's Attack
    args = {"attacker": "Tornadus-Therian", "move": "Foul Play", "defender": "Kingambit",
            "defender_boosts": {"attack": 2}}
    agent._ground(args, "After a Swords Dance, how much does Foul Play from Tornadus-Therian do to Kingambit?")
    assert args["defender_boosts"] == {"attack": 2} and "attacker_boosts" not in args
    # a boost that raises a defense changes the result where it is: the model's reading stays
    args = {"attacker": "Dragonite", "move": "Earthquake", "defender": "Kingambit",
            "defender_boosts": {"attack": 1, "defense": 1}}
    agent._ground(args, "After a Bulk Up, does Dragonite's Earthquake OHKO Kingambit?")
    assert args["defender_boosts"] == {"attack": 1, "defense": 1} and "attacker_boosts" not in args
    # Dragon Dance is Attack and Speed, neither of which changes what the defender takes
    args = {"attacker": "Dragonite", "move": "Earthquake", "defender": "Kingambit",
            "defender_boosts": {"attack": 1, "speed": 1}}
    agent._ground(args, "After a Dragon Dance, is Kingambit OHKO'd by Dragonite's Earthquake?")
    assert args["attacker_boosts"] == {"attack": 1, "speed": 1} and "defender_boosts" not in args


def test_fill_schema_helpers_tighten_stat_maps_and_drop_defaults() -> None:
    import agent
    schema = {"required": ["attacker"], "properties": {
        "attacker": {"type": "string", "title": "Attacker", "description": "Attacking Pokemon"},
        "attacker_item": {"type": "string", "default": ""},
        "attacker_evs": {"type": "object", "additionalProperties": {"type": "integer"}, "default": {}},
        "attacker_burned": {"type": "boolean", "default": False},
        "weather": {"type": "string", "enum": ["none", "sun"], "default": "none"}}}
    strict = agent._strict(schema)
    assert strict["required"] == ["attacker"] and strict["additionalProperties"] is False
    assert strict["properties"]["attacker"] == {"type": "string"}
    # a stat map can only carry the six stat names: no key with a space, no unknown stat
    evs = strict["properties"]["attacker_evs"]
    assert evs["additionalProperties"] is False and set(evs["properties"]) == set(agent._STAT_KEYS)
    assert strict["properties"]["weather"] == {"type": "string", "enum": ["none", "sun"]}
    # constrained output spells every optional argument out; the defaults are dropped again
    spelled = {"attacker": "Garchomp", "attacker_item": "", "attacker_evs": {"hp": 0, "attack": 252},
               "attacker_burned": False, "weather": "none"}
    assert agent._unset_defaults(spelled, schema) == {"attacker": "Garchomp",
                                                      "attacker_evs": {"attack": 252}}
    kept = {"attacker": "Garchomp", "attacker_item": "Choice Band", "attacker_evs": {"hp": 0},
            "attacker_burned": True, "weather": "sun"}
    assert agent._unset_defaults(kept, schema) == {"attacker": "Garchomp", "attacker_item": "Choice Band",
                                                   "attacker_burned": True, "weather": "sun"}
    assert agent._argument_lines(schema).splitlines()[0] == "- attacker (string): Attacking Pokemon"
