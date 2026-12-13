"""poke-expert MCP server: grounded-rag's data and calculators as typed tools.

A second front door beside /ask. /ask dispatches one question with regexes and runs once,
so it cannot chain lookups or count across the dex (eval/multistep.yaml). Here the client
model fills structured arguments and may call as many tools as it needs; it is also the
narrator, so every result carries the facts and where they came from, nothing else.

Entity names are validated server-side: an unknown name is an error listing close
matches, never a silent empty result. Optional arguments left empty ("" or 0 where 0 is
not meaningful) are treated as unset, since some models fill every optional field.

Run:  mounted at /mcp by main.py (Streamable HTTP), or
      .venv/bin/python api/mcp_server.py          (stdio, for Claude Code / Desktop)
"""
import difflib
import json
import logging
import re
import sys
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

import tools
from config import settings
from corpora import ou_data
from names import _fold, resolve_names
from retrieve import passes_threshold, retrieve_hybrid
from router import _MONOTYPE, _TYPE_TEAM

# the argument log: its own stderr handler, so it works under stdio (stdout is the
# protocol) and doesn't depend on the SDK's logging setup
log = logging.getLogger("poke-expert")
log.setLevel(logging.INFO)
log.propagate = False
if not log.handlers:
    _h = logging.StreamHandler(sys.stderr)
    _h.setFormatter(logging.Formatter("%(asctime)s poke-expert %(message)s"))
    log.addHandler(_h)

mcp = MCPServer(
    "poke-expert",
    log_level="WARNING",  # INFO turns on httpx request logs and model progress bars
    instructions=(
        "Pokemon data and battle calculators, computed from PokeAPI base data, Smogon "
        "usage statistics and a battle engine. Prefer the typed tools for anything with "
        "a definite answer (stats, types, usage numbers, matchups, damage); use "
        "search_corpus for prose (lore, strategy write-ups, item and ability text). "
        "Chain calls when a question needs it: look an entity up first, then use the "
        "names it returns. Never answer a Pokemon question from memory, including "
        "follow-ups and simple type or speed facts: call a tool for every fact, even "
        "when sure. State only what the results say; if search_corpus reports "
        "answerable=false, or no tool covers the question, say you don't know."),
)

Format = Literal["gen9ou", "gen2ou"]
ARCHETYPES = ["hyper offense", "bulky offense", "balance", "fat", "stall"]
ROLES = ["hazard setter", "hazard control", "speed control", "wall / staller", "pivot",
         "setup sweeper", "wallbreaker", "cleric", "screens", "status spreader"]
CORPORA = ["bulbapedia", "smogon", "pokeapi", "crystal_battle"]
STATS = ["HP", "Attack", "Defense", "Special Attack", "Special Defense", "Speed"]
# Argument keys are space-free (hp, attack, defense, special_attack, special_defense,
# speed): Gemma's tool-call syntax cannot carry an object key containing a space, so
# {"Special Attack": 121} never reached the server (Ollama returned a parse error on
# every attempt). Spaced, cased and abbreviated forms are still accepted.
STAT_KEYS = "hp, attack, defense, special_attack, special_defense, speed"
_STAT_ALIASES = {"hp": "HP", "attack": "Attack", "atk": "Attack", "defense": "Defense",
                 "def": "Defense", "specialattack": "Special Attack", "spatk": "Special Attack",
                 "spa": "Special Attack", "specialdefense": "Special Defense",
                 "spdef": "Special Defense", "speed": "Speed", "spe": "Speed"}
# "spd" is deliberately absent: it is written for both Speed and Special Defense


def _stat(key: str) -> str:
    hit = _STAT_ALIASES.get(re.sub(r"[^a-z]", "", key.lower()))
    if not hit:
        raise ToolError(f"Unknown stat {key!r}. Stats: {STAT_KEYS}.")
    return hit


def _stats(d: dict[str, int]) -> dict[str, int]:
    """A stat-keyed argument with canonical names; zero and empty entries dropped
    (models fill unused optionals with 0)."""
    return {_stat(k): v for k, v in d.items() if v}

# ============================================================
# VALIDATION
# ============================================================


def _suggest(name: str, known: list[str]) -> str:
    close = difflib.get_close_matches(_fold(name), [_fold(k) for k in known], n=4, cutoff=0.6)
    by_fold = {_fold(k): k for k in known}
    return f" Did you mean: {', '.join(by_fold[c] for c in close)}?" if close else ""


def _mon(name: str) -> dict[str, Any]:
    """A known Pokemon's record. Accepts nicknames and near-miss spellings the name
    resolver is sure about; anything else is an error with suggestions."""
    mons = tools.known_pokemon()
    for cand in (name, resolve_names(name)):
        hit = mons.get(_fold(cand).strip())
        if hit:
            return hit
    # a form named the Showdown way: "Ogerpon-Wellspring" is PokeAPI's
    # "Ogerpon-Wellspring-Mask". Accepted only when exactly one form extends the name.
    stem = tools._toid(name)
    longer = [m for m in mons.values() if "-" in name and tools._toid(m["name"]).startswith(stem)]
    if len(longer) == 1:
        return longer[0]
    raise ToolError(f"Unknown Pokemon {name!r}."
                    + _suggest(name, [m["name"] for m in mons.values()]))


def _move(name: str) -> tuple[str, str, str]:
    moves = tools.known_moves()
    for cand in (name, resolve_names(name)):
        hit = moves.get(_fold(cand).strip())
        if hit:
            return hit
    raise ToolError(f"Unknown move {name!r}." + _suggest(name, [m[0] for m in moves.values()]))


def _entry(name: str, table: dict[str, dict[str, str]], what: str) -> dict[str, str]:
    """An item's or an ability's record, by a name folded the way Pokemon and move
    names are (case and accents ignored, near-miss spellings resolved)."""
    by_fold = {_fold(k): v for k, v in table.items()}
    for cand in (name, resolve_names(name)):
        hit = by_fold.get(_fold(cand).strip())
        if hit:
            return hit
    raise ToolError(f"Unknown {what} {name!r}." + _suggest(name, [v["name"] for v in table.values()]))


def _type(name: str) -> str:
    t = name.strip().capitalize()
    if t not in tools.known_types():
        raise ToolError(f"Unknown type {name!r}. Types: {', '.join(tools.known_types())}.")
    return t


def _usage_entry(pokemon: str, fmt: str) -> tuple[str, dict[str, Any]]:
    """The usage record under the name the usage data uses. Showdown and PokeAPI name
    some forms differently (usage "Ogerpon-Wellspring", dex "Ogerpon-Wellspring-Mask"),
    so match by id, then by the longest usage name the dex name extends."""
    sets = ou_data.movesets(settings.crystal_battle_path, fmt)
    by_id = {tools._toid(n): n for n in sets}
    dex = _mon(pokemon)["name"]
    for cand in (tools._toid(pokemon), tools._toid(dex)):
        if cand in by_id:
            return by_id[cand], sets[by_id[cand]]
    stems = [i for i in by_id if tools._toid(dex).startswith(i) and "-" in by_id[i]]
    if stems:
        name = by_id[max(stems, key=len)]
        return name, sets[name]
    raise ToolError(f"{dex} has no usage data in {fmt}: it is unused or not legal "
                    f"there. usage_rankings lists what is.")


def _text(passages: list[dict], what: str) -> dict[str, Any]:
    """A calculator's passages as one result: the computed statement, plus every source
    it read. Empty means the tool could not run it."""
    if not passages:
        raise ToolError(f"Could not compute {what}; check the names and arguments.")
    return {"result": passages[0]["content"], "sources": [p["source"] for p in passages]}


def _names(mons: list[str]) -> list[str]:
    """Validated lowercase names, as tools.py keys them; empty strings dropped."""
    return [_mon(m)["name"].lower() for m in mons if m.strip()]


def _archetype(name: str) -> str:
    a = name.strip().lower() or "balance"
    if a not in ARCHETYPES:
        raise ToolError(f"Unknown archetype {name!r}. Archetypes: {', '.join(ARCHETYPES)}.")
    return a


def _log(tool: str, **args: Any) -> None:
    log.info("%s %s", tool, json.dumps(args, default=str))


# ============================================================
# LOOKUPS
# ============================================================


def _record(m: dict[str, Any]) -> dict[str, Any]:
    return {"name": m["name"], "types": m["types"], "base_stats": m["stats"],
            "base_stat_total": sum(m["stats"].values()), "abilities": m["abilities"],
            "weight_kg": m["weight_kg"], "is_base_form": m["default"]}


@mcp.tool()
def get_pokemon(name: Annotated[str, Field(description="Pokemon name, e.g. 'Great Tusk'")]) -> dict[str, Any]:
    """One Pokemon's types, base stats, abilities and weight, and the attacking types
    its typing is weak to, resists and is immune to."""
    _log("get_pokemon", name=name)
    rec = _record(_mon(name))
    # the matchups ride along because the usual next question about a Pokemon just
    # looked up is what hits it: a two-hop that stopped here ("does X's top counter
    # resist Moonblast?") left the narrator holding its types and no type chart
    return {**rec, **tools.type_profile(rec["types"]),
            "source": f"pokedex#{rec['name']} (PokeAPI base data)"}


@mcp.tool()
def find_pokemon(
    types: Annotated[list[str], Field(description="Types the Pokemon must ALL have; one for 'Water-type', two for a dual type. Empty = any.")] = [],
    exact_types: Annotated[bool, Field(description="True = its types are exactly `types` (use for 'Steel/Flying dual types').")] = False,
    ability: Annotated[str, Field(description="An ability it can have. Empty = any.")] = "",
    min_stats: Annotated[dict[str, int], Field(description=f"Inclusive lower bounds by base stat, e.g. {{'speed': 101}} for 'Speed over 100'. Keys: {STAT_KEYS}.")] = {},
    max_stats: Annotated[dict[str, int], Field(description=f"Inclusive upper bounds by base stat, same keys.")] = {},
    base_forms_only: Annotated[bool, Field(description="True = skip Megas, regional and other alternate forms (the usual meaning of 'how many Pokemon').")] = True,
    sort_by: Annotated[str, Field(description=f"A base stat to rank by ({STAT_KEYS}), or 'total' for base stat total; use with limit for 'fastest', 'highest Attack', 'highest base stat total'. Empty = alphabetical.")] = "",
    lowest_first: Annotated[bool, Field(description="With sort_by: True ranks lowest first ('slowest').")] = False,
    limit: Annotated[int, Field(description="How many matches to list; total_matches always counts all of them.")] = 50,
) -> dict[str, Any]:
    """Filter the whole Pokedex and COUNT the matches. The only reliable way to answer
    'how many' or 'which Pokemon have' questions: total_matches is exact, and matches
    lists the names (up to limit) with the stats that were filtered on."""
    _log("find_pokemon", types=types, exact_types=exact_types, ability=ability,
         min_stats=min_stats, max_stats=max_stats, base_forms_only=base_forms_only,
         sort_by=sort_by, lowest_first=lowest_first, limit=limit)
    want = [_type(t) for t in types if t.strip()]
    lo, hi = _stats(min_stats), _stats(max_stats)
    total = re.sub(r"[^a-z]", "", sort_by.lower()) in ("total", "bst", "basestattotal")
    by = "" if total or not sort_by.strip() else _stat(sort_by)
    abil = _fold(ability).strip()
    if abil and abil not in {_fold(a) for m in tools.known_pokemon().values() for a in m["abilities"]}:
        raise ToolError(f"No Pokemon has an ability named {ability!r}."
                        + _suggest(ability, sorted({a for m in tools.known_pokemon().values() for a in m["abilities"]})))
    hits = []
    for m in tools.known_pokemon().values():
        if not m["stats"] or (base_forms_only and not m["default"]):
            continue
        if any(t not in m["types"] for t in want) or (exact_types and sorted(want) != sorted(m["types"])):
            continue
        if abil and abil not in {_fold(a) for a in m["abilities"]}:
            continue
        if any(m["stats"].get(k, 0) < v for k, v in lo.items()):
            continue
        if any(m["stats"].get(k, 0) > v for k, v in hi.items()):
            continue
        hits.append(m)
    sign = 1 if lowest_first else -1
    if total:
        hits.sort(key=lambda m: sign * sum(m["stats"].values()))
    elif by:
        hits.sort(key=lambda m: sign * m["stats"].get(by, 0))
    else:
        hits.sort(key=lambda m: m["name"])
    shown = set(lo) | set(hi) | ({by} if by else set())
    # a ranking over base forms can be beaten by a Mega or other alternate form
    # ("highest base Attack": Kartana 181, but Mewtwo-Mega-X 190); say so, not hide it
    note = None
    if (by or total) and base_forms_only and hits:
        alt = find_pokemon(types=types, exact_types=exact_types, ability=ability,
                           min_stats=min_stats, max_stats=max_stats, base_forms_only=False,
                           sort_by=sort_by, lowest_first=lowest_first, limit=1)["matches"]
        if alt and alt[0]["name"] != hits[0]["name"]:
            key = "base_stat_total" if total else by
            note = (f"Counting alternate forms (Megas, regional and special forms), the "
                    f"leader is {alt[0]['name']} ({alt[0][key]}); set base_forms_only=false "
                    f"to rank all forms.")
    return {"total_matches": len(hits),
            "matches": [{"name": m["name"], "types": m["types"],
                         **{k: m["stats"][k] for k in STATS if k in shown},
                         **({"base_stat_total": sum(m["stats"].values())} if total else {})}
                        for m in hits[:limit or 50]],
            "listed": min(len(hits), limit or 50),
            "scope": "base forms only" if base_forms_only else "all forms",
            **({"note": note} if note else {}),
            "source": "tool#find_pokemon (PokeAPI base data)"}


def _named(pairs: list[tuple[str, float]], by_id: dict[str, str], n: int) -> list[dict[str, Any]]:
    return [{"name": by_id.get(k, k.title() if k.islower() else k), "percent": round(p, 1)}
            for k, p in pairs[:n]]


@mcp.tool()
def get_usage(
    pokemon: Annotated[str, Field(description="Pokemon name")],
    format: Annotated[Format, Field(description="Smogon format; gen9ou unless the question says otherwise")] = "gen9ou",
) -> dict[str, Any]:
    """How a Pokemon is actually played on the ladder: usage share, and its most common
    moves, items, abilities, Tera types and teammates (each most-common first, percent of
    that Pokemon's sets), plus its statistical checks and counters (percent of matchups
    where the counter KOs it or forces it out, most reliable first)."""
    _log("get_usage", pokemon=pokemon, format=format)
    name, s = _usage_entry(pokemon, format)
    d = tools._data()
    cb = settings.crystal_battle_path
    rank = {m: i for i, (m, _) in enumerate(ou_data.usage(cb, format), 1)}
    share = dict(ou_data.usage(cb, format))
    return {
        "pokemon": name, "format": format,
        "usage_percent": round(share.get(name, 0.0), 1), "usage_rank": rank.get(name),
        "moves": _named(s["moves"], d["moves_by_id"], 8),
        "items": _named(s["items"], d["items_by_id"], 5),
        "abilities": _named(s["abilities"], d["abilities_by_id"], 3),
        "tera_types": [{"name": k.capitalize(), "percent": round(p, 1)} for k, p in s["tera"]],
        "teammates": [{"name": k, "percent": round(p, 1)} for k, p in s["teammates"][:8]],
        "checks_and_counters": [{"name": k, "percent": round(p)}
                                for k, p in ou_data.counters_of(cb, format, name)[:8]],
        "source": f"{format}_chaos#{name} (Smogon usage statistics)",
    }


@mcp.tool()
def usage_rankings(
    format: Annotated[Format, Field(description="Smogon format")] = "gen9ou",
    top: Annotated[int, Field(description="How many to list, most used first")] = 10,
) -> dict[str, Any]:
    """The most used Pokemon in a format, rank 1 first, with usage percent."""
    _log("usage_rankings", format=format, top=top)
    rows = ou_data.usage(settings.crystal_battle_path, format)
    if not rows:
        raise ToolError(f"No usage data loaded for {format}.")
    return {"format": format,
            "rankings": [{"rank": i, "name": m, "usage_percent": round(p, 1)}
                         for i, (m, p) in enumerate(rows[:top or 10], 1)],
            "source": f"{format}_chaos#usage_rankings (Smogon usage statistics)"}


@mcp.tool()
def get_move(name: Annotated[str, Field(description="Move name, e.g. 'Make It Rain'")]) -> dict[str, Any]:
    """A move's type, damage class (physical, special or status), base power, accuracy,
    PP and priority. For its effect text use search_corpus; for who learns it, who_learns."""
    _log("get_move", name=name)
    n, typ, cls = _move(name)
    st = tools._data()["move_stats"].get(n.lower(), {})
    return {"name": n, "type": typ, "damage_class": cls, "base_power": st.get("power"),
            "accuracy": st.get("accuracy"), "pp": st.get("pp"), "priority": st.get("priority", 0),
            "source": f"move#{n} (PokeAPI base data)"}


@mcp.tool()
def get_item(name: Annotated[str, Field(description="Item name, e.g. 'Choice Scarf'")]) -> dict[str, Any]:
    """What an item does, and its category (held item, berry, medicine, ...)."""
    _log("get_item", name=name)
    rec = _entry(name, tools.known_items(), "item")
    return {**{k: v for k, v in rec.items() if v},
            "source": f"item#{rec['name']} (PokeAPI base data)"}


@mcp.tool()
def get_ability(name: Annotated[str, Field(description="Ability name, e.g. 'Intimidate'")]) -> dict[str, Any]:
    """What an ability does, and every Pokemon that can have it (alternate forms such
    as Megas included, by their own names)."""
    _log("get_ability", name=name)
    rec = _entry(name, tools.known_abilities(), "ability")
    holders = sorted(m["name"] for m in tools.known_pokemon().values() if rec["name"] in m["abilities"])
    return {**{k: v for k, v in rec.items() if v}, "pokemon_count": len(holders),
            "pokemon": holders, "source": f"ability#{rec['name']} (PokeAPI base data)"}


def _learnset(pokemon: str) -> tuple[str, str, dict[str, list[str]]]:
    """(the Pokemon's name, the games its learnset is from, {move: [how]})."""
    name = _mon(pokemon)["name"]
    hit = tools.learnsets().get(name.lower())
    if not hit:
        raise ToolError(f"There is no learnset on record for {name}.")
    return name, hit[0], hit[1]


@mcp.tool()
def can_learn(
    pokemon: Annotated[str, Field(description="Pokemon name")],
    move: Annotated[str, Field(description="Move name")],
) -> dict[str, Any]:
    """Whether a Pokemon can learn a move, and how (the level, TM/machine, egg move or
    tutor). Read from the most recent games the Pokemon has a learnset in, which `games`
    names; a move it could only learn in older games counts as no."""
    _log("can_learn", pokemon=pokemon, move=move)
    name, games, moves = _learnset(pokemon)
    n = _move(move)[0]
    how = moves.get(n, [])
    return {"pokemon": name, "move": n, "can_learn": bool(how), "how": how, "games": games,
            "source": f"learnset#{name} (PokeAPI base data)"}


@mcp.tool()
def who_learns(
    move: Annotated[str, Field(description="Move name, e.g. 'Stealth Rock'")],
    types: Annotated[list[str], Field(description="Only Pokemon that have ALL of these types. Empty = any.")] = [],
    base_forms_only: Annotated[bool, Field(description="True = skip Megas, regional and other alternate forms.")] = True,
    limit: Annotated[int, Field(description="How many to list; total_matches always counts all of them.")] = 60,
) -> dict[str, Any]:
    """Every Pokemon that can learn a move, counted exactly, optionally only those of
    given types ('which Steel types learn Stealth Rock'). Each Pokemon is read from the
    most recent games it has a learnset in."""
    _log("who_learns", move=move, types=types, base_forms_only=base_forms_only, limit=limit)
    n = _move(move)[0]
    want = [_type(t) for t in types if t.strip()]
    sets = tools.learnsets()
    hits = sorted(m["name"] for m in tools.known_pokemon().values()
                  if not (base_forms_only and not m["default"])
                  and all(t in m["types"] for t in want)
                  and n in sets.get(m["name"].lower(), ("", {}))[1])
    return {"move": n, "total_matches": len(hits), "matches": hits[:limit or 60],
            "listed": min(len(hits), limit or 60),
            "scope": "base forms only" if base_forms_only else "all forms",
            "source": "tool#who_learns (PokeAPI base data)"}


# ============================================================
# CALCULATORS
# ============================================================


@mcp.tool()
def type_matchup(
    defender: Annotated[str, Field(description="Defending Pokemon name, or a single type")],
    attacking_type: Annotated[str, Field(description="Attacking type. Leave empty when giving `move`, or when asking for the defender's full weakness profile.")] = "",
    move: Annotated[str, Field(description="Attacking move; its type is looked up. Empty = unset.")] = "",
) -> dict[str, Any]:
    """Type effectiveness against a defender, from the type chart, including ability
    immunities (Levitate) where they apply. Give `move` or `attacking_type` for one
    matchup ('is Water super effective against Great Tusk'); give neither for everything
    the defender is weak to, resists and is immune to."""
    _log("type_matchup", defender=defender, attacking_type=attacking_type, move=move)
    dfn = defender.strip()
    target = _type(dfn) if dfn.capitalize() in tools.known_types() else _mon(dfn)["name"]
    if move.strip():
        n, typ, _ = _move(move)
        return _text(tools.type_matchup(typ, target, via_move=n), "that matchup")
    if attacking_type.strip():
        return _text(tools.type_matchup(_type(attacking_type), target), "that matchup")
    return _text(tools.defensive_profile(target), "that profile")


@mcp.tool()
def speed_check(
    pokemon_a: Annotated[str, Field(description="First Pokemon")],
    pokemon_b: Annotated[str, Field(description="Second Pokemon")],
) -> dict[str, Any]:
    """Which of two Pokemon is faster at base Speed."""
    _log("speed_check", pokemon_a=pokemon_a, pokemon_b=pokemon_b)
    a, b = _mon(pokemon_a), _mon(pokemon_b)
    out = _text(tools.speed_check(a["name"].lower(), b["name"].lower()), "that comparison")
    return {**out, "base_speed": {a["name"]: a["stats"]["Speed"], b["name"]: b["stats"]["Speed"]}}


@mcp.tool()
def damage_calc(
    attacker: Annotated[str, Field(description="Attacking Pokemon (required)")],
    move: Annotated[str, Field(description="Move used (required)")],
    defender: Annotated[str, Field(description="Defending Pokemon (required)")],
    attacker_item: Annotated[str, Field(description="e.g. 'Choice Band'. Empty = none.")] = "",
    defender_item: Annotated[str, Field(description="e.g. 'Assault Vest'. Empty = none.")] = "",
    attacker_boosts: Annotated[dict[str, int], Field(description=f"Stat stages, e.g. {{'attack': 2}} after Swords Dance. Keys: {STAT_KEYS}. Empty = none.")] = {},
    defender_boosts: Annotated[dict[str, int], Field(description="Stat stages on the defender. Empty = none.")] = {},
    attacker_evs: Annotated[dict[str, int], Field(description="e.g. {'attack': 252}. Empty = 0 EVs.")] = {},
    defender_evs: Annotated[dict[str, int], Field(description="e.g. {'hp': 252, 'defense': 252}. Empty = 0 EVs.")] = {},
    attacker_nature: Annotated[str, Field(description="e.g. 'Adamant'. Changes the stats only; give EVs separately. Empty = neutral.")] = "",
    defender_nature: Annotated[str, Field(description="e.g. 'Bold'. Empty = neutral.")] = "",
    attacker_standard_set: Annotated[bool, Field(description="True = use the attacker's standard Smogon set (nature, EVs, item, ability) as the baseline; for 'standard'/'typical' in the question.")] = False,
    defender_standard_set: Annotated[bool, Field(description="True = use the defender's standard Smogon set as the baseline.")] = False,
    attacker_burned: Annotated[bool, Field(description="Attacker is burned (halves physical damage)")] = False,
    attacker_tera: Annotated[str, Field(description="Attacker's Tera type if Terastallized. Empty = not.")] = "",
    defender_tera: Annotated[str, Field(description="Defender's Tera type if Terastallized. Empty = not.")] = "",
    weather: Annotated[Literal["none", "sun", "rain", "sand", "snow"], Field(description="Active weather")] = "none",
    terrain: Annotated[Literal["none", "electric", "grassy", "psychic", "misty"], Field(description="Active terrain")] = "none",
    doubles_spread: Annotated[bool, Field(description="True = a doubles battle where the move hits both opponents (0.75x for spread moves)")] = False,
) -> dict[str, Any]:
    """Damage range of one attack through a battle engine, as a percent of the defender's
    HP, with whether it is a OHKO. Baseline unless set: level 100, 31 IVs, 0 EVs, neutral
    natures, no items or abilities. Every modifier is optional; leave it empty to keep the
    baseline rather than guessing a value."""
    _log("damage_calc", attacker=attacker, move=move, defender=defender,
         attacker_item=attacker_item, defender_item=defender_item,
         attacker_boosts=attacker_boosts, defender_boosts=defender_boosts,
         attacker_evs=attacker_evs, defender_evs=defender_evs, attacker_burned=attacker_burned,
         attacker_nature=attacker_nature, defender_nature=defender_nature,
         attacker_standard_set=attacker_standard_set, defender_standard_set=defender_standard_set,
         attacker_tera=attacker_tera, defender_tera=defender_tera, weather=weather,
         terrain=terrain, doubles_spread=doubles_spread)
    a, b, mv = _mon(attacker), _mon(defender), _move(move)
    return _text(tools.damage_calc(
        a["name"].lower(), mv[0].lower(), b["name"].lower(),
        _mods(attacker_item, attacker_boosts, attacker_evs, attacker_tera, attacker_nature,
              attacker_standard_set, attacker_burned),
        _mods(defender_item, defender_boosts, defender_evs, defender_tera, defender_nature,
              defender_standard_set),
        weather, _TERRAIN[terrain], doubles_spread),
        "that damage roll (the move may be a status move)")


_TERRAIN = {"none": "none", "electric": "electricterrain", "grassy": "grassyterrain",
            "psychic": "psychicterrain", "misty": "mistyterrain"}


def _mods(item: str = "", boosts: dict[str, int] = {}, evs: dict[str, int] = {},
          tera: str = "", nature: str = "", standard: bool = False,
          burned: bool = False) -> dict[str, Any]:
    """One side's battle modifiers in tools.py's shape; empty values stay unset."""
    m: dict[str, Any] = {}
    if item.strip():
        m["item"] = item.strip()
    if _stats(boosts):
        m["boosts"] = _stats(boosts)
    if _stats(evs):
        m["evs"] = _stats(evs)
    if tera.strip():
        m["tera"] = _type(tera)
    if nature.strip():
        n = nature.strip().capitalize()
        if n not in tools.NATURE_EFFECTS and n not in _NEUTRAL_NATURES:
            raise ToolError(f"Unknown nature {nature!r}.")
        if n in tools.NATURE_EFFECTS:
            m["nature"] = tools.NATURE_EFFECTS[n]
    if standard:
        m["standard"] = True
    if burned:
        m["status"] = "brn"
    return m


_NEUTRAL_NATURES = {"Hardy", "Docile", "Serious", "Bashful", "Quirky"}


@mcp.tool()
def ohko_search(
    attacker: Annotated[str, Field(description="Attacking Pokemon (required)")],
    move: Annotated[str, Field(description="Move used (required)")],
    defender: Annotated[str, Field(description="Defending Pokemon (required)")],
) -> dict[str, Any]:
    """What the attacker would NEED for this move to OHKO: escalates nature, EVs, item
    and battle state step by step and reports the first rung that kills, or that nothing
    does. For 'what would it take', 'how can X OHKO Y'. For a plain 'does it OHKO', use
    damage_calc."""
    _log("ohko_search", attacker=attacker, move=move, defender=defender)
    a, b, mv = _mon(attacker), _mon(defender), _move(move)
    return _text(tools.ohko_search(a["name"].lower(), mv[0].lower(), b["name"].lower()),
                 "that search (the move may be a status move)")


@mcp.tool()
def survive_search(
    attacker: Annotated[str, Field(description="Attacking Pokemon (required)")],
    move: Annotated[str, Field(description="Move used (required)")],
    defender: Annotated[str, Field(description="The Pokemon that wants to survive the hit (required)")],
    attacker_item: Annotated[str, Field(description="e.g. 'Choice Band'. Empty = none.")] = "",
    attacker_nature: Annotated[str, Field(description="Empty = neutral.")] = "",
    attacker_evs: Annotated[dict[str, int], Field(description="e.g. {'attack': 252}. Empty = 0 EVs.")] = {},
    attacker_boosts: Annotated[dict[str, int], Field(description="Stat stages. Empty = none.")] = {},
) -> dict[str, Any]:
    """What the DEFENDER would need to survive this move: escalates defensive nature,
    EVs, item and Tera step by step and reports the first rung that lives. For 'what
    would X need to survive', 'how can X live'."""
    _log("survive_search", attacker=attacker, move=move, defender=defender,
         attacker_item=attacker_item, attacker_nature=attacker_nature,
         attacker_evs=attacker_evs, attacker_boosts=attacker_boosts)
    a, b, mv = _mon(attacker), _mon(defender), _move(move)
    return _text(tools.survive_search(
        a["name"].lower(), mv[0], b["name"].lower(),
        _mods(attacker_item, attacker_boosts, attacker_evs, nature=attacker_nature)),
        "that search (the move may be a status move)")


@mcp.tool()
def speed_tiers(pokemon: Annotated[str, Field(description="The Pokemon to compare against")]) -> dict[str, Any]:
    """What outspeeds a Pokemon in Gen 9 OU: the commonly used Pokemon faster than it,
    speed ties, and what a Choice Scarf changes. For 'what outspeeds X', 'who is faster
    than X'. For two named Pokemon, use speed_check."""
    _log("speed_tiers", pokemon=pokemon)
    return _text(tools.speed_tiers(_mon(pokemon)["name"].lower()), "speed tiers")


@mcp.tool()
def monotype_stat_ranking(
    type: Annotated[str, Field(description="The monotype team's type, e.g. 'Steel'")],
    stat: Annotated[str, Field(description=f"Base stat to rank by: {STAT_KEYS}")],
    lowest_first: Annotated[bool, Field(description="True = slowest/lowest first")] = False,
) -> dict[str, Any]:
    """Rank the Pokemon actually used on a Gen 9 Monotype team of one type by a base
    stat ('fastest Pokemon on a Steel monotype team'). For the whole Pokedex, use
    find_pokemon with sort_by."""
    _log("monotype_stat_ranking", type=type, stat=stat, lowest_first=lowest_first)
    return _text(tools.monotype_stat_query(_type(type), _stat(stat), lowest=lowest_first),
                 "that ranking (no monotype usage data for the type)")


# ============================================================
# TEAMS
# ============================================================

Monotype = Annotated[str, Field(description="For Gen 9 Monotype: the team's single type, e.g. 'Steel'. Empty = Gen 9 OU.")]
Archetype = Annotated[str, Field(description=f"Team style: {', '.join(ARCHETYPES)}. Empty = balance.")]


@mcp.tool()
def recommend_teammates(
    team: Annotated[list[str], Field(description="Pokemon already on the team; empty for the format's general core")] = [],
    monotype_type: Monotype = "",
    role: Annotated[str, Field(description=f"Only teammates filling this role: {', '.join(ROLES)}. Empty = any.")] = "",
) -> dict[str, Any]:
    """Teammates that pair well with the given Pokemon, ranked by how often they are used
    together, each tagged with the roles it fills, plus the roles the core still lacks."""
    _log("recommend_teammates", team=team, monotype_type=monotype_type, role=role)
    want = role.strip().lower() or None
    if want and want not in ROLES:
        raise ToolError(f"Unknown role {role!r}. Roles: {', '.join(ROLES)}.")
    have = _names(team)
    out = (tools.recommend_teammates(_type(monotype_type), have=have, want_role=want)
           if monotype_type.strip() else tools.recommend_ou_teammates(have=have, want_role=want))
    return _text(out, "teammates (no usage data for that team or type)")


@mcp.tool()
def build_team(
    core: Annotated[list[str], Field(description="Pokemon the team must include; empty to build from scratch")] = [],
    monotype_type: Monotype = "",
    archetype: Archetype = "",
    variant: Annotated[int, Field(description="0 for the first build; 1, 2, ... for a different team from the same request")] = 0,
) -> dict[str, Any]:
    """Build a full six-Pokemon team with sets (moves, item, ability, EVs, nature, Tera),
    checked by the Showdown team validator, with a critique appended. Returns an
    importable paste; show it as given."""
    _log("build_team", core=core, monotype_type=monotype_type, archetype=archetype, variant=variant)
    have, arch = _names(core), _archetype(archetype)
    out = (tools.generate_team(_type(monotype_type), have=have, archetype=arch, variant=variant)
           if monotype_type.strip()
           else tools.generate_ou_team(have=have, archetype=arch, variant=variant))
    return _text(out, "a team (no usage data for that type)")


@mcp.tool()
def analyze_team(
    team: Annotated[list[str], Field(description="The team's Pokemon, two to six names")],
    monotype_type: Monotype = "",
    archetype: Archetype = "",
) -> dict[str, Any]:
    """Critique a team by its members: shared type weaknesses, missing roles (hazards,
    removal, speed control, walls) and what to add."""
    _log("analyze_team", team=team, monotype_type=monotype_type, archetype=archetype)
    mons, arch = _names(team), _archetype(archetype)
    if len(mons) < 2:
        raise ToolError("analyze_team needs at least two Pokemon.")
    out = (tools.analyze_team(_type(monotype_type), mons, archetype=arch)
           if monotype_type.strip() else tools.analyze_ou_team(mons, archetype=arch))
    return _text(out, "that analysis")


@mcp.tool()
def team_speed_chart(
    team: Annotated[list[str], Field(description="The team's Pokemon, two to six names")],
) -> dict[str, Any]:
    """A team's speed profile in Gen 9 OU: which top-usage Pokemon each member
    outspeeds, and which threats outrun the whole team."""
    _log("team_speed_chart", team=team)
    mons = _names(team)
    if len(mons) < 2:
        raise ToolError("team_speed_chart needs at least two Pokemon.")
    return _text(tools.team_speed_chart(mons), "that chart")


@mcp.tool()
def analyze_pokepaste(
    url: Annotated[str, Field(description="A https://pokepast.es/... link")],
    mode: Annotated[Literal["analyze", "speed_chart"], Field(description="analyze = critique by the team's actual sets; speed_chart = its speed profile")] = "analyze",
    archetype: Archetype = "",
) -> dict[str, Any]:
    """Read a team from a pokepast.es link and critique it or chart its speed, using the
    sets in the paste (items, EVs, natures) instead of assumed ones."""
    _log("analyze_pokepaste", url=url, mode=mode, archetype=archetype)
    if not re.fullmatch(r"https?://pokepast\.es/\w+/?", url.strip()):
        raise ToolError("Give a pokepast.es link, e.g. https://pokepast.es/abc123.")
    out = (tools.paste_speed_chart(url.strip()) if mode == "speed_chart"
           else tools.analyze_paste(url.strip(), archetype=_archetype(archetype)))
    return _text(out, "that paste (could not fetch or parse it)")


@mcp.tool()
def counters(pokemon: Annotated[str, Field(description="The Pokemon to beat")]) -> dict[str, Any]:
    """What beats a Pokemon in Gen 9 OU: statistical checks and counters from ladder
    matchups, its type weaknesses with common carriers of those types, and Smogon's
    written advice. For the ranked numbers alone, get_usage is lighter."""
    _log("counters", pokemon=pokemon)
    passages = tools.counters(_mon(pokemon)["name"].lower())
    if not passages:
        raise ToolError(f"No Gen 9 OU counter data for {pokemon}.")
    return {"result": "\n\n".join(p["content"] for p in passages),
            "sources": [p["source"] for p in passages]}


# ============================================================
# SEARCH
# ============================================================


@mcp.tool()
async def search_corpus(
    query: Annotated[str, Field(description="A question or topic in plain words; name the Pokemon, move or item it is about")],
    corpus: Annotated[str, Field(description="Restrict to one corpus: bulbapedia (lore, mechanics), smogon (strategy sets), pokeapi (dex entries, moves, items, abilities, learnsets), crystal_battle (usage statistics). Empty = all.")] = "",
) -> dict[str, Any]:
    """Search the knowledge base (Bulbapedia, Smogon analyses, Pokedex, move, item and
    ability text, learnsets). Returns the best passages with their sources. answerable
    is the refusal gate's verdict: false means nothing retrieved actually addresses the
    query, so say the knowledge base doesn't cover it rather than answering from the
    passages. Search again with different words if a first try misses."""
    _log("search_corpus", query=query, corpus=corpus)
    scope = corpus.strip() or None
    if scope and scope not in CORPORA:
        raise ToolError(f"Unknown corpus {corpus!r}. Corpora: {', '.join(CORPORA)}.")
    # monotype docs are opt-in, as in /ask: only when the query asks about monotype
    mono = bool(_MONOTYPE.search(query) or _TYPE_TEAM.search(query))
    passages = await retrieve_hybrid(resolve_names(query), corpus=scope, allow_monotype=mono)
    if not passes_threshold(passages):
        # no passages: the near-misses that fail the gate read as plausible evidence
        return {"answerable": False, "passages": [],
                "note": "Nothing in the knowledge base addresses this query."}
    return {"answerable": True,
            "passages": [{"source": p["source"], "title": p["title"], "text": p["content"]}
                         for p in passages]}


if __name__ == "__main__":
    mcp.run("stdio")
