"""Step 1: training questions for the reranker, one per sampled passage.

The same prompt and checks as the blind question set (eval/gen_blind.py), with three
differences that keep the two apart: another seed, a different writer by default (the
narrator's own model, for speed; the blind set was written by Qwen), and no passage from
a document that the gold, unnamed or blind sets use, so that every eval question stays
unseen by the model trained here.

About 5,700 questions in 67 minutes on the eval machine. Appends to its output and
resumes where it stopped.

Run:  python -m reranker.gen_questions [--out FILE] [--model NAME]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import LiteralString, cast

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT))
from config import settings  # noqa: E402
from db import connect  # noqa: E402
import eval.gen_blind as blind  # noqa: E402
from reranker import QUESTIONS  # noqa: E402

SEED = "train-2026-12-09"
# passages wanted per kind of document (eval.gen_blind.STRATA has the conditions); the
# small kinds are taken whole
QUOTA = {"bulbapedia": 1800, "usage": 470, "monotype": 700, "pokedex": 700, "learnset": 300,
         "move": 600, "item": 500, "ability": 310, "smogon_set": 500, "smogon_analysis": 140}


def eval_documents() -> set[str]:
    """Every document an eval question is scored against."""
    out = {e["expect_source"].rstrip("$")
           for e in yaml.safe_load((ROOT / "eval/blind.yaml").read_text())}
    for name in ("questions.yaml", "unnamed.yaml"):
        for item in yaml.safe_load((ROOT / "eval" / name).read_text()):
            want = item.get("expect_source")
            out |= {w.rstrip("$") for w in (want if isinstance(want, list) else [want])
                    if isinstance(w, str)}
    return out


def sample(condition: str, n: int) -> list[dict[str, str]]:
    with connect() as conn:
        rows = conn.execute(
            # the condition is one of eval.gen_blind's STRATA constants, never user text
            cast(LiteralString,
                 f"SELECT source, title, content, embed_key FROM chunks "
                 f"WHERE {condition} AND length(content) >= %s "
                 f"ORDER BY md5(coalesce(embed_key, content) || %s) LIMIT %s"),
            (blind.MIN_CHARS, SEED, n)).fetchall()
    return [{"source": s, "title": t, "content": c, "key": k} for s, t, c, k in rows]


async def main() -> None:
    ap = argparse.ArgumentParser(description="Write training questions for the reranker.")
    ap.add_argument("--out", type=Path, default=QUESTIONS)
    ap.add_argument("--model", default=settings.llm_model, help="question writer")
    args = ap.parse_args()
    # the window the service uses, so writing questions does not reload the model
    blind.NUM_CTX = settings.llm_num_ctx
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = ({json.loads(line)["key"] for line in args.out.read_text().splitlines()}
            if args.out.exists() else set())
    skip = eval_documents()
    with args.out.open("a") as f:
        async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=300) as client:
            for stratum, want in QUOTA.items():
                kept = tried = 0
                for i, p in enumerate(sample(blind.STRATA[stratum][0], want * 2)):
                    if kept >= want:
                        break
                    if p["key"] in done:
                        kept += 1
                        continue
                    # an eval document, or a section under one, stays out of training
                    if any(p["source"] == s or p["source"].startswith(s + " ") for s in skip):
                        continue
                    tried += 1
                    q = await blind.write_question(client, args.model, p, seed=i)
                    if q is None:
                        continue
                    f.write(json.dumps({"key": p["key"], "stratum": stratum, "source": p["source"],
                                        "title": p["title"], "content": p["content"],
                                        "question": q["question"], "answer": q["answer"]}) + "\n")
                    f.flush()
                    kept += 1
                print(f"{stratum}: {kept} kept, {tried} tried", flush=True)
    print(f"questions in {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
