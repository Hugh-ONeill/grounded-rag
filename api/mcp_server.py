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
        "names it returns. State only what the results say; if search_corpus reports "
        "answerable=false, say the knowledge base does not cover it."),
)

Format = Literal["gen9ou", "gen2ou"]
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
    raise ToolError(f"Unknown Pokemon {name!r}."
                    + _suggest(name, [m["name"] for m in mons.values()]))


def _move(name: str) -> tuple[str, str, str]:
    moves = tools.known_moves()
    for cand in (name, resolve_names(name)):
        hit = moves.get(_fold(cand).strip())
        if hit:
            return hit
    raise ToolError(f"Unknown move {name!r}." + _suggest(name, [m[0] for m in moves.values()]))


def _type(name: str) -> str:
    t = name.strip().capitalize()
    if t not in tools.known_types():
        raise ToolError(f"Unknown type {name!r}. Types: {', '.join(tools.known_types())}.")
    return t


def _usage_entry(pokemon: str, fmt: str) -> tuple[str, dict[str, Any]]:
    name = _mon(pokemon)["name"]
    sets = ou_data.movesets(settings.crystal_battle_path, fmt)
    if name not in sets:
        raise ToolError(f"{name} has no usage data in {fmt}: it is unused or not legal "
                        f"there. usage_rankings lists what is.")
    return name, sets[name]


def _text(passages: list[dict], what: str) -> dict[str, Any]:
    """A calculator's passages as one result. Empty means the engine could not run it."""
    if not passages:
        raise ToolError(f"Could not compute {what}; check the names and arguments.")
    return {"result": "\n".join(p["content"] for p in passages[:1]),
            "source": passages[0]["source"]}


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
    """One Pokemon's types, base stats, abilities and weight."""
    _log("get_pokemon", name=name)
    return {**_record(_mon(name)), "source": "PokeAPI base data"}


@mcp.tool()
def find_pokemon(
    types: Annotated[list[str], Field(description="Types the Pokemon must ALL have; one for 'Water-type', two for a dual type. Empty = any.")] = [],
    exact_types: Annotated[bool, Field(description="True = its types are exactly `types` (use for 'Steel/Flying dual types').")] = False,
    ability: Annotated[str, Field(description="An ability it can have. Empty = any.")] = "",
    min_stats: Annotated[dict[str, int], Field(description=f"Inclusive lower bounds by base stat, e.g. {{'speed': 101}} for 'Speed over 100'. Keys: {STAT_KEYS}.")] = {},
    max_stats: Annotated[dict[str, int], Field(description=f"Inclusive upper bounds by base stat, same keys.")] = {},
    base_forms_only: Annotated[bool, Field(description="True = skip Megas, regional and other alternate forms (the usual meaning of 'how many Pokemon').")] = True,
    sort_by: Annotated[str, Field(description=f"A base stat to sort by, highest first ({STAT_KEYS}). Empty = alphabetical.")] = "",
    limit: Annotated[int, Field(description="How many matches to list; total_matches always counts all of them.")] = 50,
) -> dict[str, Any]:
    """Filter the whole Pokedex and COUNT the matches. The only reliable way to answer
    'how many' or 'which Pokemon have' questions: total_matches is exact, and matches
    lists the names (up to limit) with the stats that were filtered on."""
    _log("find_pokemon", types=types, exact_types=exact_types, ability=ability,
         min_stats=min_stats, max_stats=max_stats, base_forms_only=base_forms_only)
    want = [_type(t) for t in types if t.strip()]
    lo, hi = _stats(min_stats), _stats(max_stats)
    by = _stat(sort_by) if sort_by.strip() else ""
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
    hits.sort(key=(lambda m: -m["stats"].get(by, 0)) if by else (lambda m: m["name"]))
    shown = set(lo) | set(hi) | ({by} if by else set())
    return {"total_matches": len(hits),
            "matches": [{"name": m["name"], "types": m["types"],
                         **{k: m["stats"][k] for k in STATS if k in shown}} for m in hits[:limit or 50]],
            "listed": min(len(hits), limit or 50),
            "scope": "base forms only" if base_forms_only else "all forms",
            "source": "PokeAPI base data"}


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
    """A move's type and damage class (physical, special or status). For its power,
    effect text or who learns it, use search_corpus."""
    _log("get_move", name=name)
    n, typ, cls = _move(name)
    return {"name": n, "type": typ, "damage_class": cls, "source": "PokeAPI base data"}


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
    attacker: Annotated[str, Field(description="Attacking Pokemon")],
    move: Annotated[str, Field(description="Move used")],
    defender: Annotated[str, Field(description="Defending Pokemon")],
    attacker_item: Annotated[str, Field(description="e.g. 'Choice Band'. Empty = none.")] = "",
    defender_item: Annotated[str, Field(description="e.g. 'Assault Vest'. Empty = none.")] = "",
    attacker_boosts: Annotated[dict[str, int], Field(description=f"Stat stages, e.g. {{'attack': 2}} after Swords Dance. Keys: {STAT_KEYS}. Empty = none.")] = {},
    defender_boosts: Annotated[dict[str, int], Field(description="Stat stages on the defender. Empty = none.")] = {},
    attacker_evs: Annotated[dict[str, int], Field(description="e.g. {'attack': 252}. Empty = 0 EVs.")] = {},
    defender_evs: Annotated[dict[str, int], Field(description="e.g. {'hp': 252, 'defense': 252}. Empty = 0 EVs.")] = {},
    attacker_burned: Annotated[bool, Field(description="Attacker is burned (halves physical damage)")] = False,
    attacker_tera: Annotated[str, Field(description="Attacker's Tera type if Terastallized. Empty = not.")] = "",
    defender_tera: Annotated[str, Field(description="Defender's Tera type if Terastallized. Empty = not.")] = "",
    weather: Annotated[Literal["none", "sun", "rain", "sand", "snow"], Field(description="Active weather")] = "none",
    terrain: Annotated[Literal["none", "electric", "grassy", "psychic", "misty"], Field(description="Active terrain")] = "none",
) -> dict[str, Any]:
    """Damage range of one attack through a battle engine, as a percent of the defender's
    HP, with whether it is a OHKO. Baseline unless set: level 100, 31 IVs, 0 EVs, neutral
    natures, no items or abilities. Every modifier is optional; leave it empty to keep the
    baseline rather than guessing a value."""
    _log("damage_calc", attacker=attacker, move=move, defender=defender,
         attacker_item=attacker_item, defender_item=defender_item,
         attacker_boosts=attacker_boosts, defender_boosts=defender_boosts,
         attacker_evs=attacker_evs, defender_evs=defender_evs, attacker_burned=attacker_burned,
         attacker_tera=attacker_tera, defender_tera=defender_tera, weather=weather, terrain=terrain)

    def mods(item: str, boosts: dict[str, int], evs: dict[str, int], tera: str,
             burned: bool = False) -> dict[str, Any]:
        m: dict[str, Any] = {}
        if item.strip():
            m["item"] = item.strip()
        if _stats(boosts):
            m["boosts"] = _stats(boosts)
        if _stats(evs):
            m["evs"] = _stats(evs)
        if tera.strip():
            m["tera"] = _type(tera)
        if burned:
            m["status"] = "brn"
        return m

    a, b, mv = _mon(attacker), _mon(defender), _move(move)
    return _text(tools.damage_calc(
        a["name"].lower(), mv[0].lower(), b["name"].lower(),
        mods(attacker_item, attacker_boosts, attacker_evs, attacker_tera, attacker_burned),
        mods(defender_item, defender_boosts, defender_evs, defender_tera),
        weather, terrain), "that damage roll (the move may be a status move)")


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
