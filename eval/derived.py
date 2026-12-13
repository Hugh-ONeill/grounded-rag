"""Expected answers computed from the data, so a stats refresh cannot stale them.

Many gold answers quote the monthly usage snapshot: Kingambit's most common item, the
second most used Pokemon, what outspeeds Garchomp. When the November 2026 data was
applied, nine of them had to be re-derived by hand, and until that was done the eval
failed on answers that were right. Here a gold expectation can be an expression instead
of a literal: a string that starts with "=".

    expect_keywords: ["=top('gen9ou', 'Kingambit', 'Items')"]
    expect: [["=rank('gen9ou', 2)"], ["=base(rank('gen9ou', 2), 'Speed')"]]

load() reads a gold file and replaces every expression with its value, computed from
the files the tools read (the chaos JSON, the monotype dumps, the PokeAPI tables) but not
from the tools' own rendered output, so the eval still checks the tools and the narrator
against an independent reading of the data. An expression that yields a list is spliced
into the list it stands in.

What cannot be computed is the verdict of a two-hop question ("is it weak to Water?"
needs an answer in words). Those stay hand-written, with the entity they were written
for recorded beside them:

    expect: [["=counter('gen9ou', 'Iron Valiant')"], ["yes", "resists"]]
    verdict_for: ["Venusaur"]

When the data moves the entity, stale() says so, and the harness reports the question as
stale instead of failing it or, worse, passing it on the old verdict.

The expressions are evaluated with Python's eval over the functions below and nothing
else. They are part of the repo's own gold files, not input.
"""
from pathlib import Path
from typing import Any

import yaml

import tools
from config import settings
from corpora import crystal_battle as cb_docs
from corpora import monotype_data as md
from corpora import ou_data as ou

_CB = settings.crystal_battle_path
_NONE = {"", "nothing", "noability", "Other", "Nothing"}

# ============================================================
# WHAT AN EXPRESSION CAN CALL
# ============================================================


def rank(fmt: str, n: int = 1) -> str:
    """The nth most used Pokemon in the format."""
    return ou.usage(_CB, fmt)[n - 1][0]


def usage(fmt: str, mon: str) -> str:
    """The Pokemon's usage percentage as the usage document prints it ("30.8")."""
    return f"{dict(ou.usage(_CB, fmt))[mon]:.1f}"


def top(fmt: str, mon: str, what: str, n: int = 1) -> str:
    """The Pokemon's nth most common move, item, ability, Tera type or teammate
    (`what` is the chaos key: Moves, Items, Abilities, "Tera Types", Teammates), by the
    name the usage document shows."""
    counts = ou._load(_CB, fmt)[mon][what]
    ranked = [k for k, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
              if k not in _NONE]
    return cb_docs._name(what, ranked[n - 1])


def counter(fmt: str, mon: str, n: int = 1) -> str:
    """The Pokemon's nth statistical counter (share of matchups where it KOs or forces
    the Pokemon out, entries under 250 encounters dropped)."""
    return ou.counters_of(_CB, fmt, mon)[n - 1][0]


def base(mon: str, stat: str) -> str:
    """A base stat, as a string."""
    return str(tools._data()["mons"][mon.lower()]["stats"][stat])


def _speed(mon: str) -> int:
    return tools._data()["mons"][mon.lower()]["stats"].get("Speed", 0)


def outspeeds(fmt: str, mon: str) -> list[str]:
    """What an answer to "what outspeeds X?" must name: the fastest Pokemon in the
    format's usage top 30 with a higher base Speed. When none has one, the fastest that
    outspeeds with a Choice Scarf (1.5 x Speed at level 100, full investment on both
    sides), and the word "scarf"."""
    mine = _speed(mon)
    pool = [(n, _speed(n)) for n, _ in ou.usage(_CB, fmt)[:30]
            if n != mon and n.lower() in tools._data()["mons"]]
    faster = sorted((x for x in pool if x[1] > mine), key=lambda x: -x[1])
    if faster:
        return [faster[0][0]]
    floor = int(((2 * mine + 99) / 1.5 - 99) / 2) + 1
    scarfed = sorted((x for x in pool if floor <= x[1] <= mine), key=lambda x: -x[1])
    return ["scarf", scarfed[0][0]] if scarfed else ["scarf"]


def mono_top(typ: str, n: int = 1, without: list[str] | None = None) -> str:
    """The nth most used Pokemon on teams of that type in Gen 9 Monotype, optionally
    leaving some out (the ones a teammate question already has)."""
    names = [m for m, _ in md.type_usage(_CB, typ.lower()) if m not in (without or [])]
    return names[n - 1]


def mono_fastest(typ: str) -> str:
    """The highest base Speed among the commonly used Pokemon on teams of that type: the
    20 most used that are on at least tools.MONO_USAGE_FLOOR percent of them."""
    names = [m for m, u in md.type_usage(_CB, typ.lower())[:20]
             if u >= tools.MONO_USAGE_FLOOR and m.lower() in tools._data()["mons"]]
    return max(names, key=_speed)


def mono_move(typ: str, mon: str, n: int = 1) -> str:
    """The Pokemon's nth most common move on teams of that type."""
    return md.type_moveset(_CB, typ.lower())[mon]["moves"][n - 1][0]


def _mono_rates(typ: str) -> list[tuple[str, float]]:
    row = md.matchup_chart(_CB)[typ.lower()]
    return [(o, w) for o, w in row.items() if o != typ.lower() and o in md.TYPES]


def mono_best_matchup(typ: str) -> str:
    """The opposing type that teams of this type beat most often."""
    return max(_mono_rates(typ), key=lambda x: x[1])[0].capitalize()


def mono_worst_matchup(typ: str) -> str:
    """The opposing type that teams of this type lose to most often."""
    return min(_mono_rates(typ), key=lambda x: x[1])[0].capitalize()


def mono_strongest() -> str:
    """The type with the highest average win rate across its monotype matchups."""
    def avg(t: str) -> float:
        rates = _mono_rates(t)
        return sum(w for _, w in rates) / len(rates)
    return max((t for t in md.TYPES if md.matchup_chart(_CB).get(t)), key=avg).capitalize()


def super_effective_move(fmt: str, mon: str, target: str, among: int = 2) -> str:
    """Of the Pokemon's `among` most common moves, the one that is super effective
    against the target."""
    d = tools._data()
    types = d["mons"][target.lower()]["types"]
    for n in range(1, among + 1):
        name = top(fmt, mon, "Moves", n)
        move = d["moves"].get(name.lower())
        if move and tools._type_mult(move[1], types, d["chart"]) > 1:
            return name
    raise LookupError(f"none of {mon}'s top {among} moves is super effective against {target}")


FUNCTIONS: dict[str, Any] = {f.__name__: f for f in (
    rank, usage, top, counter, base, outspeeds, mono_top, mono_fastest, mono_move,
    mono_best_matchup, mono_worst_matchup, mono_strongest, super_effective_move)}

# ============================================================
# RESOLVING A GOLD FILE
# ============================================================


def _value(expr: str) -> Any:
    return eval(expr[1:], {"__builtins__": {}}, FUNCTIONS)  # noqa: S307 (the repo's own gold)


def resolve(node: Any, seen: dict[str, Any]) -> Any:
    """`node` with every "=..." string replaced by its value; a list-valued expression is
    spliced into the list it stands in. Each expression met is recorded in `seen`."""
    if isinstance(node, str) and node.startswith("="):
        seen[node] = _value(node)
        return seen[node]
    if isinstance(node, list):
        out: list[Any] = []
        for x in node:
            v = resolve(x, seen)
            if isinstance(x, str) and x.startswith("=") and isinstance(v, list):
                out.extend(v)
            else:
                out.append(v)
        return out
    return node


def _resolve_item(item: dict[str, Any]) -> None:
    seen: dict[str, Any] = {}
    for key in ("expect_keywords", "expect"):
        if key in item:
            item[key] = resolve(item[key], seen)
    for p in item.get("paraphrases") or []:
        if isinstance(p, dict) and "expect" in p:
            p["expect"] = resolve(p["expect"], seen)
    if seen:
        item["derived"] = seen


def load(path: Path) -> list[dict[str, Any]]:
    """A gold file with its expressions resolved. Each entry that had any carries them
    and their values under "derived"."""
    items = yaml.safe_load(path.read_text())
    for item in items:
        _resolve_item(item)
    return items


def stale(item: dict[str, Any]) -> str | None:
    """Why the entry's hand-written verdict can no longer be trusted, or None. An entry
    with `verdict_for` lists the values its expressions had when the verdict words were
    written, in order of first appearance."""
    want = item.get("verdict_for")
    if not want:
        return None
    now = [v for v in item.get("derived", {}).values() if isinstance(v, str)]
    if now[:len(want)] == list(want):
        return None
    return f"the verdict was written for {want}, the data now gives {now[:len(want)]}"
