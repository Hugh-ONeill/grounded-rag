"""The poke-expert MCP tools (api/mcp_server.py), called as plain functions.

find_pokemon is checked against every count/filter question in eval/multistep.yaml: the
arguments below are what a client model should send for each, and the counts and names
are that file's ground truth. Needs Postgres for search_corpus only.
Run:  .venv/bin/pytest tests/test_mcp.py
"""
import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))

pytest.importorskip("mcp")
import mcp_server as m  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

# ============================================================
# FIND_POKEMON vs THE COUNT/FILTER GOLD
# ============================================================

COUNTS: list[tuple[dict[str, Any], int, list[str]]] = [
    ({"types": ["Ghost"], "min_stats": {"Speed": 101}}, 9, ["Dragapult", "Spectrier"]),
    ({"types": ["Steel", "Flying"], "exact_types": True}, 3, ["Celesteela", "Corviknight", "Skarmory"]),
    ({"types": ["Water"], "min_stats": {"Special Attack": 121}}, 8, ["Kyogre", "Walking Wake"]),
    ({"types": ["Fairy"], "min_stats": {"HP": 100}}, 6, ["Xerneas", "Scream Tail"]),
    ({"types": ["Fire"], "min_stats": {"Attack": 101, "Speed": 101}}, 3, ["Blacephalon", "Cinderace", "Infernape"]),
    ({"types": ["Electric"], "ability": "Levitate"}, 5, ["Rotom", "Vikavolt"]),
    ({"types": ["Ice"], "min_stats": {"Defense": 120}}, 3, ["Avalugg", "Cloyster", "Glastrier"]),
    ({"types": ["Bug"], "min_stats": {"Speed": 120}}, 4, ["Accelgor", "Ninjask", "Pheromosa", "Ribombee"]),
    ({"types": ["Poison", "Dark"], "exact_types": True}, 4, ["Drapion", "Overqwil", "Skuntank", "Stunky"]),
    ({"types": ["Psychic"], "min_stats": {"Special Defense": 130}}, 5, ["Cosmoem", "Lugia"]),
    ({"types": ["Rock"], "min_stats": {"Speed": 100}}, 6, ["Aerodactyl", "Iron Boulder"]),
    ({"types": ["Ground"], "min_stats": {"HP": 110}}, 9, ["Great Tusk", "Ting-Lu"]),
]


@pytest.mark.parametrize("args, total, names", COUNTS, ids=[str(c[0]) for c in COUNTS])
def test_find_pokemon_matches_gold(args: dict[str, Any], total: int, names: list[str]) -> None:
    out = m.find_pokemon(**args)
    assert out["total_matches"] == total
    assert set(names) <= {r["name"] for r in out["matches"]}


def test_stat_keys_need_no_spaces() -> None:
    """Gemma cannot emit an object key with a space; every spelling means the same."""
    for key in ("special_attack", "Special Attack", "SpA", "sp_atk"):
        assert m.find_pokemon(types=["Water"], min_stats={key: 121})["total_matches"] == 8
    assert m.find_pokemon(types=["Ghost"], sort_by="speed")["matches"][0]["name"] == "Dragapult"


def test_find_pokemon_counts_past_the_limit() -> None:
    out = m.find_pokemon(types=["Water"], limit=5)
    assert out["listed"] == 5 and out["total_matches"] > 100


def test_find_pokemon_treats_empty_optionals_as_unset() -> None:
    """Some models fill every optional field with "" / 0; those must not filter."""
    filled = m.find_pokemon(types=["Ghost", ""], ability="", min_stats={"Speed": 101, "HP": 0},
                            max_stats={"Attack": 0}, sort_by="")
    assert filled["total_matches"] == 9


def test_alternate_forms_are_opt_in() -> None:
    base = m.find_pokemon(types=["Dragon"])["total_matches"]
    assert m.find_pokemon(types=["Dragon"], base_forms_only=False)["total_matches"] > base


# ============================================================
# LOOKUPS AND CALCULATORS
# ============================================================


def test_usage_chain_for_a_two_hop_question() -> None:
    """'Is the most used Pokemon in Gen 9 OU weak to Water?' as two calls."""
    top = m.usage_rankings(top=1)["rankings"][0]["name"]
    assert "super effective" in m.type_matchup(defender=top, attacking_type="Water")["result"]


def test_get_usage_names_and_counters() -> None:
    u = m.get_usage("Kingambit")
    assert u["moves"][0]["name"] == "Sucker Punch" and u["items"][0]["name"] == "Leftovers"
    assert u["teammates"][0]["name"] == "Great Tusk"
    assert u["checks_and_counters"][0]["name"] == "Dondozo"


def test_names_resolve_or_fail_with_suggestions() -> None:
    assert m.get_pokemon("Garchmop")["name"] == "Garchomp"       # typo
    assert m.speed_check("Pult", "Garchomp")["base_speed"]["Dragapult"] == 142  # nickname
    with pytest.raises(ToolError, match="Did you mean: Garchomp"):
        m.get_pokemon("Garchompp x")
    with pytest.raises(ToolError, match="Unknown type"):
        m.find_pokemon(types=["Sound"])
    with pytest.raises(ToolError, match="Unknown stat"):
        m.find_pokemon(min_stats={"Spd": 100})


def test_type_matchup_modes() -> None:
    assert "Ground-type move" in m.type_matchup(defender="Gholdengo", move="Earthquake")["result"]
    assert "immune to" in m.type_matchup(defender="Gholdengo")["result"]
    assert "super effective" in m.type_matchup(defender="Grass", attacking_type="Fire")["result"]


def test_damage_calc_empty_mods_keep_the_baseline() -> None:
    plain = m.damage_calc("Garchomp", "Earthquake", "Heatran")["result"]
    filled = m.damage_calc("Garchomp", "Earthquake", "Heatran", attacker_item="",
                           attacker_boosts={"Attack": 0}, defender_evs={"HP": 0},
                           attacker_tera="")["result"]
    assert plain == filled and "guaranteed OHKO" in plain
    assert "+2 Attack" in m.damage_calc("Dragonite", "Earthquake", "Kingambit",
                                        attacker_boosts={"Attack": 2})["result"]


def test_usage_for_a_pokemon_outside_the_format() -> None:
    with pytest.raises(ToolError, match="no usage data"):
        m.get_usage("Great Tusk", "gen2ou")


def test_damage_calc_field_and_set_modifiers() -> None:
    plain = m.damage_calc("Garchomp", "Earthquake", "Heatran")["result"]
    grassy = m.damage_calc("Garchomp", "Earthquake", "Heatran", terrain="grassy")["result"]
    assert "Terrain: grassyterrain" in grassy and grassy != plain   # engine's own name
    assert m.damage_calc("Garchomp", "Earthquake", "Heatran", doubles_spread=True)["result"] != plain
    bold = m.damage_calc("Garchomp", "Earthquake", "Milotic", defender_nature="Bold",
                         defender_evs={"hp": 252})["result"]
    assert bold != m.damage_calc("Garchomp", "Earthquake", "Milotic")["result"]
    std = m.damage_calc("Kingambit", "Sucker Punch", "Dragapult", attacker_standard_set=True,
                        defender_standard_set=True)
    assert "tool#damage_calc" in std["sources"]
    with pytest.raises(ToolError, match="Unknown nature"):
        m.damage_calc("Garchomp", "Earthquake", "Heatran", attacker_nature="Angry")


def test_search_tools_carry_the_router_tools_sources() -> None:
    """Each wrapper returns the source its tools.py function emits, which is what the
    gold set's expect_source names."""
    assert m.ohko_search("Garchomp", "Earthquake", "Corviknight")["sources"][0] == "tool#ohko_search"
    assert m.survive_search("Heatran", "Flamethrower", "Skarmory")["sources"][0] == "tool#survive_search"
    assert m.speed_tiers("Garchomp")["sources"][0] == "tool#speed_tiers"
    assert m.monotype_stat_ranking("Steel", "speed")["sources"][0] == "tool#monotype_stat_query"
    assert m.get_pokemon("Scizor")["source"].startswith("pokedex#Scizor ")


def test_get_pokemon_carries_its_type_matchups() -> None:
    v = m.get_pokemon("Venusaur")
    assert set(v["weak_to"]) == {"Fire", "Flying", "Ice", "Psychic"}
    assert set(v["resists"]) == {"Water", "Electric", "Grass (0.25x)", "Fighting", "Fairy"}
    assert v["immune_to"] == []
    g = m.get_pokemon("Garchomp")
    assert set(g["weak_to"]) == {"Ice (4x)", "Dragon", "Fairy"} and g["immune_to"] == ["Electric"]


def test_monotype_ranking_keeps_to_the_commonly_used() -> None:
    """Every ranked Pokemon is on at least tools.MONO_USAGE_FLOOR percent of the type's
    teams (each type has 13 or more above it today), and a rarer one is only ever named
    in the sentence that calls it rare. Read off the printed shares, which are rounded."""
    import re

    import tools
    from corpora import monotype_data as md
    share = re.compile(r"\(base \d+, (\d+)% usage\)")
    for typ in md.TYPES:
        for lowest in (False, True):
            text = m.monotype_stat_ranking(typ, "speed", lowest_first=lowest)["result"]
            ranked, _, rare = text.partition(" Rarely used on ")
            assert share.findall(ranked), typ
            assert all(int(x) >= tools.MONO_USAGE_FLOOR for x in share.findall(ranked)), (typ, ranked)
            assert all(int(x) <= tools.MONO_USAGE_FLOOR for x in share.findall(rare)), (typ, rare)


def test_team_tools_both_formats() -> None:
    assert m.recommend_teammates(["Kingambit"])["sources"][0] == "tool#recommend_teammates"
    assert "gen9monotype_usage#Steel" in m.recommend_teammates(["Heatran"], monotype_type="Steel")["sources"]
    assert m.analyze_team(["Great Tusk", "Kingambit", "Gholdengo"])["sources"][0] == "tool#analyze_team"
    assert m.team_speed_chart(["Kingambit", "Gholdengo", "Great Tusk"])["sources"][0] == "tool#speed_tiers"
    assert m.build_team(monotype_type="Fairy", archetype="hyper offense")["sources"][0] == "tool#generate_team"
    with pytest.raises(ToolError, match="Unknown archetype"):
        m.build_team(archetype="aggro")
    with pytest.raises(ToolError, match="at least two"):
        m.analyze_team(["Kingambit"])
    with pytest.raises(ToolError, match="pokepast.es link"):
        m.analyze_pokepaste("https://example.com/x")


def test_stat_superlatives_through_find_pokemon() -> None:
    assert m.find_pokemon(sort_by="speed", limit=1, base_forms_only=False)["matches"][0]["name"]
    top = m.find_pokemon(sort_by="total", limit=3)["matches"]
    assert top[0]["base_stat_total"] >= top[1]["base_stat_total"] >= top[2]["base_stat_total"]
    slow = m.find_pokemon(types=["Ghost"], sort_by="speed", lowest_first=True, limit=2)["matches"]
    assert slow[0]["Speed"] <= slow[1]["Speed"]


def test_showdown_form_names() -> None:
    """Usage data says Ogerpon-Wellspring; the dex says Ogerpon-Wellspring-Mask."""
    for name in ("Ogerpon-Wellspring", "Ogerpon-Wellspring-Mask"):
        u = m.get_usage(name)
        assert u["pokemon"] == "Ogerpon-Wellspring" and u["items"][0]["name"] == "Wellspring Mask"
    assert m.get_pokemon("Ogerpon-Wellspring")["name"] == "Ogerpon-Wellspring-Mask"
    assert m.get_usage("Landorus-Therian")["pokemon"] == "Landorus-Therian"
    assert m.get_pokemon("Ogerpon-W")["name"] == "Ogerpon-Wellspring-Mask"  # one form extends it
    with pytest.raises(ToolError, match="Unknown Pokemon"):
        m.get_pokemon("Urshifu-Rapid")  # two do (Rapid-Strike and its Gmax): no guess


def test_get_move_has_power() -> None:
    assert m.get_move("Earthquake")["base_power"] == 100
    assert m.get_move("Earth Power")["base_power"] == 90
    assert m.get_move("Swords Dance")["base_power"] is None
    assert m.get_move("Sucker Punch")["priority"] == 1


def test_ranking_notes_a_stronger_alternate_form() -> None:
    top = m.find_pokemon(sort_by="attack", limit=1)
    assert top["matches"][0]["name"] == "Kartana" and "Mewtwo-Mega-X" in top["note"]
    assert "note" not in m.find_pokemon(sort_by="attack", limit=1, base_forms_only=False)


def test_item_and_ability_records() -> None:
    scarf = m.get_item("choice scarf")
    assert scarf["name"] == "Choice Scarf" and "Speed" in scarf["effect"]
    assert scarf["source"].startswith("item#Choice Scarf ")
    assert m.get_item("Poke Ball")["name"] == "Poké Ball"          # accents ignored
    assert "Paradox" in m.get_item("Booster Energy")["effect"]      # hand-written Gen 9 item
    with pytest.raises(ToolError, match="Did you mean"):
        m.get_item("Choice Scraf x")
    lev = m.get_ability("levitate")
    assert lev["name"] == "Levitate" and "Ground" in lev["effect"]
    assert lev["pokemon_count"] == len(lev["pokemon"]) and "Bronzong" in lev["pokemon"]


def test_learnset_lookups_agree_with_the_learnset_documents() -> None:
    """can_learn and who_learns read what the learnset documents are written from."""
    yes = m.can_learn("Garchomp", "Earthquake")
    assert yes["can_learn"] and yes["how"] and yes["source"].startswith("learnset#Garchomp ")
    no = m.can_learn("Garchomp", "Moonblast")
    assert no["can_learn"] is False and no["how"] == []
    rocks = m.who_learns("Stealth Rock", types=["Steel"])
    assert rocks["total_matches"] == len(m.who_learns("Stealth Rock", types=["Steel"], limit=500)["matches"])
    assert "Heatran" in rocks["matches"] and rocks["total_matches"] < m.who_learns("Stealth Rock")["total_matches"]
    # the same Pokemon, asked both ways
    for name in rocks["matches"][:5]:
        assert m.can_learn(name, "Stealth Rock")["can_learn"]


def test_settings_read_the_repo_env_from_any_directory() -> None:
    """The stdio server is started by its client, from the client's directory."""
    from config import Settings
    files = Settings.model_config.get("env_file")
    assert isinstance(files, tuple) and str(ROOT / ".env") in files


def test_tool_list() -> None:
    names = {t.name for t in asyncio.run(m.mcp.list_tools())}
    assert names == {"get_pokemon", "find_pokemon", "get_usage", "usage_rankings", "get_move",
                     "get_item", "get_ability", "can_learn", "who_learns",
                     "type_matchup", "speed_check", "speed_tiers", "damage_calc", "ohko_search",
                     "survive_search", "counters", "monotype_stat_ranking",
                     "recommend_teammates", "build_team", "analyze_team", "team_speed_chart",
                     "analyze_pokepaste", "search_corpus"}
