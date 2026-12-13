"""Sort questions by what they ask for, so one set's mix can be held against another's.

The gold questions were written around what the system was built to do, and a pass rate
over them says nothing about how often people ask that kind of question. Sorting both
the gold and a sample of real questions (eval/fetch_real.py, or the question log) into
the same kinds gives the two numbers that belong side by side: each kind's share of what
people ask, and how the system does on it.

The sorting is done by the narrator's model, one constrained call per question (about
0.2 s). It is a rough instrument: it reads a title with no context, and the kinds
overlap at their edges ("which is better on Garchomp, Scale Shot or Outrage?" is a set
question that leans on a calculation). Good enough for shares of a few percent or more;
read a sample before trusting a difference smaller than that.

Run:  python -m eval.qtypes        (the mix of the hand-written gold questions)
"""
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from config import settings  # noqa: E402
from llm import options  # noqa: E402

# ============================================================
# THE KINDS
# ============================================================

# kind -> what it covers, as the sorting prompt states it. Order matters twice: the
# prompt tells the model to take the first that fits, and the report prints them so.
TYPES: dict[str, str] = {
    "needs_context": "cannot be answered as written: it points at \"this team\", a picture, "
                     "a save file or the rest of a post that is not there",
    "other_game": "Pokemon GO, the trading card game, spin-off games, the anime's "
                  "merchandise, consoles and accounts, or a website such as Pokemon Showdown itself",
    "lore": "the anime, films, manga, story lore, a Pokemon's design or name, trivia",
    "ingame": "playing the main games themselves: where or how to catch, obtain, evolve, "
              "breed, train or trade something, shiny odds, story progress, glitches, "
              "differences between versions",
    "usage": "what is commonly used, or how popular something is, in a competitive format",
    "set": "what moves, item, ability, nature or EVs to run on one Pokemon, or which of two "
           "options suits it better",
    "team": "building or fixing a team, teammates and cores, or how to beat a given "
            "Pokemon, team or strategy",
    "strategy": "why something is good or bad in competitive play, tiers, bans and what is "
                "legal in a format, or a general battling concept",
    "matchup_calc": "something computed: type effectiveness, weaknesses and resistances, "
                    "damage, whether an attack knocks out, who is faster",
    "list": "every Pokemon, move or item with some property, how many there are, or the "
            "highest or lowest among all of them",
    "learnset": "whether or how a Pokemon gets a move, or which Pokemon can learn it",
    "mechanic": "how a move, ability, item, status condition or battle rule works, "
                "including how two of them interact",
    "data": "a stored fact about one Pokemon, move, item or ability: stats, type, "
            "abilities, power, evolution method, Pokedex text",
}

# which battle format a question is about, when it is about battling at all
FORMATS: dict[str, str] = {
    "doubles": "double battles: VGC, a Regulation set, Battle Stadium Doubles, 2v2",
    "singles": "single battles, or competitive battling with no format named",
    "none": "not about competitive battling",
}

SYSTEM = ("You sort questions that people ask about Pokemon. You are given one question, "
          "usually the title of a forum post, and reply with the kind of question it is and "
          "the battle format it concerns.\n\nKinds, in order. Take the first one that fits:\n"
          + "\n".join(f"- {k}: {v}" for k, v in TYPES.items())
          + "\n\nFormats:\n" + "\n".join(f"- {k}: {v}" for k, v in FORMATS.items())
          + "\n\nReply as JSON: {\"type\": one of the kinds, \"format\": one of the formats}.")
SCHEMA: dict[str, Any] = {
    "type": "object", "required": ["type", "format"],
    "properties": {"type": {"type": "string", "enum": list(TYPES)},
                   "format": {"type": "string", "enum": list(FORMATS)}}}

# ============================================================
# SORTING
# ============================================================


async def classify(client: httpx.AsyncClient, question: str) -> tuple[str, str]:
    """(kind, format) for one question. The reply is decoded under SCHEMA, so both are
    always one of the listed values."""
    r = await client.post("/api/chat", json={
        "model": settings.llm_model, "stream": False, "think": False, "format": SCHEMA,
        "options": options(num_predict=40),
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": f"Question: {question}"}]})
    r.raise_for_status()
    out = json.loads(r.json()["message"]["content"])
    return out["type"], out["format"]


async def mix(questions: list[str]) -> Counter[str]:
    """How many of the questions are of each kind."""
    counts: Counter[str] = Counter()
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=120) as client:
        for q in questions:
            counts[(await classify(client, q))[0]] += 1
    return counts


def gold_questions() -> list[str]:
    """The hand-written gold: questions.yaml without its follow-ups, and the multi-step
    originals."""
    here = Path(__file__).parent
    out = [i["question"] for i in yaml.safe_load((here / "questions.yaml").read_text())
           if not i.get("history")]
    out += [i["question"] for i in yaml.safe_load((here / "multistep.yaml").read_text())]
    return out


def main() -> None:
    qs = gold_questions()
    counts = asyncio.run(mix(qs))
    print(f"{len(qs)} hand-written gold questions\n\n| Kind | Questions | Share |\n|---|---|---|")
    for kind in TYPES:
        if counts[kind]:
            print(f"| {kind} | {counts[kind]} | {counts[kind] / len(qs):.0%} |")


if __name__ == "__main__":
    main()
