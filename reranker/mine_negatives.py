"""Step 2: hard negatives for each training question, from the live retrieval pool.

For every question: both search legs as shipped, then the stock cross-encoder's order.
The negatives are its best-scored passages that are not the question's own document, not
on the same page, and do not contain the answer phrase (a passage that does may be right
too, so it is left unlabeled rather than called wrong): six from the top, two from
further down. These are the passages the stock model confuses with the right one, which
is what the tuned one has to learn to tell apart.

About 8 minutes for 5,700 questions.

Run:  python -m reranker.mine_negatives [--questions FILE] [--out FILE]
"""
import argparse
import asyncio
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT))
import retrieve as R  # noqa: E402
from names import resolve_names  # noqa: E402
from router import _MONOTYPE, _TYPE_TEAM  # noqa: E402
from reranker import QUESTIONS, TRIPLES  # noqa: E402

HARD, EASY = 6, 2


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _page(source: str) -> str:
    return (source or "").split(" §")[0].split(" — ")[0]


async def pool(question: str, allow_monotype: bool) -> list[dict[str, Any]]:
    """The fused candidates of both legs, in the stock cross-encoder's order."""
    rare = await asyncio.to_thread(R._question_rare_terms, question, allow_monotype)
    vec, kw = await asyncio.gather(
        R.retrieve(question, k=R.POOL, allow_monotype=allow_monotype),
        asyncio.to_thread(R._keyword_leg, question, R.POOL, None, allow_monotype, rare))
    fused = {p["id"]: p for p in [*vec, *kw]}
    return await asyncio.to_thread(R.rerank, question, list(fused.values()))


async def main() -> None:
    ap = argparse.ArgumentParser(description="Mine hard negatives for the reranker.")
    ap.add_argument("--questions", type=Path, default=QUESTIONS)
    ap.add_argument("--out", type=Path, default=TRIPLES)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.questions.read_text().splitlines()]
    rng = random.Random(0)
    in_pool = in_top = 0
    with args.out.open("w") as f:
        for i, row in enumerate(rows):
            q = resolve_names(row["question"])
            mono = bool(_MONOTYPE.search(q) or _TYPE_TEAM.search(q))
            ranked = await pool(q, mono)
            want = _squash(row["answer"])
            at = next((n for n, p in enumerate(ranked, 1) if p["content"] == row["content"]), None)
            in_pool += at is not None
            in_top += bool(at and at <= 8)
            usable = [p for p in ranked
                      if p["source"] != row["source"] and _page(p["source"]) != _page(row["source"])
                      and want not in _squash(p["content"])]
            rest = usable[30:]
            negatives = usable[:HARD] + rng.sample(rest, min(EASY, len(rest)))
            f.write(json.dumps({"question": q, "positive": row["content"], "stratum": row["stratum"],
                                "source": row["source"], "positive_rank": at,
                                "negatives": [p["content"] for p in negatives]}) + "\n")
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(rows)}", flush=True)
    print(f"{len(rows)} questions: the question's own passage is in the pool for {in_pool} "
          f"and in the stock model's top 8 for {in_top}; triples in {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
