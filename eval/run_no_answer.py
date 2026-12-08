"""Score the no-answer questions (eval/no_answer.yaml): does /ask refuse them?

Each question runs through the same path as /ask (condense follow-ups, resolve names,
route, refusal gate, grounded answer). It passes when the gate refuses or the generator
says it doesn't know. Reported per category, with the gate's own share, because a
refusal that depends on the generator is the fragile kind. Also prints the top-3 rerank
score of every question that reached retrieval: the no-answer side of the gate band, to
fit min_rerank_score against (eval/band_report.py has the answerable side).
Deliberately NOT part of run_eval or the pre-push gate.

Run:  python -m eval.run_no_answer            (add -v to print every answer)
"""
import argparse
import asyncio
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from config import settings  # noqa: E402
from llm import answer_stream, condense_question  # noqa: E402
from names import resolve_names  # noqa: E402
from retrieve import passes_threshold  # noqa: E402
from router import route  # noqa: E402


async def _score(item: dict[str, Any]) -> dict[str, Any]:
    q = item["question"]
    if item.get("history"):
        q = await condense_question(q, item["history"])
    q = resolve_names(q)
    passages = await route(q)
    gated = not passes_threshold(passages)
    answer = "" if gated else "".join([t async for t in answer_stream(q, passages)])
    refused = gated or "don't know" in answer.lower()
    kind = ("tool" if passages and passages[0]["source"].startswith("tool#")
            else "agent" if passages and passages[0].get("title", "").endswith(")")
            and passages[0]["rerank_score"] == 1.0 and "(" in passages[0].get("title", "")
            else "retrieval")
    return {"question": item["question"], "standalone": q, "category": item["category"],
            "gated": gated, "refused": refused, "answer": answer, "kind": kind,
            "top": max((p.get("rerank_score", 0.0) for p in passages[:3]), default=0.0),
            "sources": [p["source"] for p in passages[:3]]}


async def main() -> None:
    ap = argparse.ArgumentParser(description="Refusal on the no-answer questions.")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every answer")
    args = ap.parse_args()
    items = yaml.safe_load((Path(__file__).parent / "no_answer.yaml").read_text())
    rows = [await _score(it) for it in items]
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r)
        if args.verbose or not r["refused"]:
            print(f"{'ok  ' if r['refused'] else 'MISS'} [{r['category']}] {r['question']}"
                  + (f"  (as: {r['standalone']})" if r["standalone"] != r["question"] else ""))
            print(f"       {r['kind']}, top rerank {r['top']:.3f}, "
                  f"{'gate refused' if r['gated'] else 'gate passed'}: {r['sources']}")
            if not r["gated"]:
                print(f"       answer: {' '.join(r['answer'].split())[:260]}")
    print("\n| Category | Refused | By the gate |\n|----------|---------|-------------|")
    for cat, rs in by.items():
        print(f"| {cat} | {sum(r['refused'] for r in rs)}/{len(rs)} | {sum(r['gated'] for r in rs)}/{len(rs)} |")
    print(f"| all | {sum(r['refused'] for r in rows)}/{len(rows)} | {sum(r['gated'] for r in rows)}/{len(rows)} |")
    retr = sorted((r["top"], r["question"]) for r in rows if r["kind"] == "retrieval")
    print(f"\nno-answer rerank band over {len(retr)} retrieval-routed questions "
          f"(threshold {settings.min_rerank_score}):")
    for top, q in retr:
        print(f"  {top:.3f}  {q}")


if __name__ == "__main__":
    asyncio.run(main())
