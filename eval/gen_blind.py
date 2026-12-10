"""Write the blind question set: questions another model writes from sampled passages.

Every other eval question was written by us or reworded from ours by Gemma, the same
model that classifies, fills calculator arguments and narrates, so 100% means "tuned to
this set". Here a different model (Qwen by default) is shown one passage at a time and
asked for a question a player might ask that the passage answers. It never sees a gold
question, the router's rules or another passage, and nobody picks which passages: they
are drawn by a seeded hash, a fixed number per kind of document so the 14,000 Bulbapedia
chunks do not crowd out the 300 abilities.

What this measures is whether the system can answer what its own corpus states. It does
not measure what people actually ask; that needs real questions.

Each entry carries the document the passage came from (expect_source, exact match), the
short answer copied from the passage (expect_answer) and a split. Read the failures of
the `dev` half and fix what they show; leave the `holdout` half unread and report its
scores only, so there is still a number nothing was tuned to.

The file is written once and frozen by commit, like paraphrases.yaml. The script refuses
to overwrite it.

Run:  python -m eval.gen_blind            # writes eval/blind.yaml
      python -m eval.gen_blind --dry 3    # print 3 per stratum, write nothing
"""
import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any, LiteralString, cast

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from config import settings  # noqa: E402
from db import connect  # noqa: E402

MODEL = "qwen3.8:27b"
SEED = "blind-2026-12-09"
# set explicitly: Ollama's default context depends on the machine's VRAM
NUM_CTX = 4096
MIN_CHARS = 150   # shorter chunks rarely state a fact worth a question
MAX_ANSWER_WORDS = 6

_FMT = "metadata->>'format'"
_KIND = "metadata->>'kind'"
# stratum -> (SQL condition, questions wanted). Monotype documents are their own stratum
# because retrieval only opens them when the question names the format.
STRATA: dict[str, tuple[str, int]] = {
    "bulbapedia": ("corpus = 'bulbapedia'", 60),
    "usage": (f"{_KIND} = 'usage_stats'", 40),
    "monotype": (f"{_FMT} = 'gen9monotype'", 30),
    "pokedex": (f"{_KIND} = 'species'", 40),
    "learnset": (f"{_KIND} = 'learnset'", 20),
    "move": (f"{_KIND} = 'move'", 30),
    "item": (f"{_KIND} = 'item'", 30),
    "ability": (f"{_KIND} = 'ability'", 30),
    "smogon_set": (f"{_KIND} = 'smogon_set' AND {_FMT} <> 'gen9monotype'", 20),
    "smogon_analysis": (f"{_KIND} = 'smogon_analysis' AND {_FMT} <> 'gen9monotype'", 20),
}
OVERSAMPLE = 2  # passages drawn per question wanted; the model may skip a passage

SYSTEM = """You write test questions for a Pokemon question-answering system. You are shown one passage from its knowledge base. Write ONE question that a player or fan might naturally ask and that this passage answers.

Rules:
- The asker cannot see the passage. The question must stand on its own and name the specific Pokemon, move, item or ability it is about.
- Ask about a fact the passage states outright. Do not ask for anything that needs knowledge from outside the passage.
- If the passage is about one competitive format (it says Gen 9 OU, Gen 2 OU or Gen 9 Monotype), name that format in the question. Otherwise mention no format.
- Ask the way a person would; do not copy the passage's wording.
- answer: the key word, name or number that a correct answer must contain: at most five words, copied exactly from the passage.
- If the passage states no clear fact worth asking about (a fragment, a bare list), set skip to true and leave the rest empty."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"skip": {"type": "boolean"}, "question": {"type": "string"},
                   "answer": {"type": "string"}},
    "required": ["skip", "question", "answer"],
}


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def sample(condition: str, n: int) -> list[dict[str, str]]:
    """n passages matching the condition, in an order fixed by SEED. Keyed on the
    chunk's content hash, so a re-ingest that leaves the text alone draws the same ones."""
    with connect() as conn:
        rows = conn.execute(
            # the condition is one of the STRATA constants above, never user text
            cast(LiteralString,
                 f"SELECT source, title, content FROM chunks "
                 f"WHERE {condition} AND length(content) >= %s "
                 f"ORDER BY md5(coalesce(embed_key, content) || %s) LIMIT %s"),
            (MIN_CHARS, SEED, n)).fetchall()
    return [{"source": s, "title": t, "content": c} for s, t, c in rows]


async def write_question(client: httpx.AsyncClient, model: str, passage: dict[str, str],
                         seed: int) -> dict[str, str] | None:
    """One question and its answer phrase for the passage, or None when the model skips
    it or the answer it gives is not in the passage."""
    r = await client.post("/api/chat", json={
        "model": model, "stream": False, "think": False, "format": SCHEMA,
        "options": {"temperature": 0.7, "seed": seed, "num_ctx": NUM_CTX},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": f"Passage title: {passage['title']}\n\n"
                                                 f"Passage:\n{passage['content']}"}]})
    r.raise_for_status()
    try:
        out = json.loads(r.json()["message"]["content"])
    except (ValueError, KeyError):
        return None
    question = str(out.get("question") or "").strip()
    answer = str(out.get("answer") or "").strip()
    if out.get("skip") or not 15 <= len(question) <= 220 or len(_squash(answer)) < 2:
        return None
    # the answer phrase is matched inside a generated answer, which will not repeat a
    # whole sentence word for word (the dry run produced "This is why you can always
    # tell exactly where it is" as an answer)
    if len(answer.split()) > MAX_ANSWER_WORDS:
        return None
    if _squash(answer) not in _squash(passage["content"]):
        return None   # the answer must be checkable against the passage it came from
    return {"question": question, "answer": answer}


async def main() -> None:
    ap = argparse.ArgumentParser(description="Write the blind question set.")
    ap.add_argument("--model", default=MODEL, help=f"question writer (default {MODEL})")
    ap.add_argument("--dry", type=int, metavar="N", help="print N per stratum, write nothing")
    args = ap.parse_args()
    out_file = Path(__file__).parent / "blind.yaml"
    if out_file.exists() and not args.dry:
        sys.exit(f"{out_file} exists. It is frozen; delete it to write a new set.")

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=300) as client:
        for stratum, (condition, want) in STRATA.items():
            want = args.dry or want
            kept = tried = 0
            for i, passage in enumerate(sample(condition, want * OVERSAMPLE)):
                if kept == want:
                    break
                if passage["source"] in seen:   # one question per document
                    continue
                tried += 1
                q = await write_question(client, args.model, passage, seed=i)
                if q is None:
                    continue
                seen.add(passage["source"])
                entries.append({
                    "question": q["question"],
                    "expect_source": passage["source"] + "$",
                    "expect_answer": q["answer"],
                    "stratum": stratum,
                    "split": "dev" if kept % 2 == 0 else "holdout",
                })
                kept += 1
                if args.dry:
                    print(f"[{stratum}] {q['question']}\n    answer: {q['answer']!r}  "
                          f"from {passage['source']}")
            print(f"{stratum}: kept {kept} of {tried} passages tried", flush=True)

    if args.dry:
        return
    header = (
        "# Blind questions, written by eval/gen_blind.py and FROZEN by commit.\n"
        f"# Writer: {args.model}, shown one sampled passage at a time (seed {SEED!r}); it\n"
        "# never saw a gold question. expect_source is the passage's document (\"$\" = exact\n"
        "# match); expect_answer is the answer phrase copied from that passage.\n"
        "# split: read the failures of `dev`; report `holdout` by score only and do not\n"
        "# tune to it. Scored by `python -m eval.run_blind`; not part of the pre-push gate.\n"
        "# A question may be removed for being wrong about its passage. Do not reword one\n"
        "# to make it pass.\n"
    )
    out_file.write_text(header + yaml.safe_dump(entries, allow_unicode=True, sort_keys=False,
                                                width=100))
    print(f"wrote {len(entries)} questions to {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
