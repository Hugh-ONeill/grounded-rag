"""Score the unnamed-entity questions (eval/unnamed.yaml): typos, descriptions, nicknames.

These give the keyword leg no clean hook, so they measure what the embedder adds in
practice. Per question it reports three things:
  - hit    : the gold source is in the final passages /ask would use (route + gate)
  - vec    : the gold's rank in the vector leg alone (k=POOL), as eval.vector_recall does
  - answer : the grounded answer contains every expect_keyword (skipped when [])
Deliberately NOT part of run_eval or the pre-push gate.

Run:  python -m eval.run_unnamed            (add -v to print every answer)
      python -m eval.run_unnamed --save FILE  (per-question JSON, for diffing embedders)
"""
import argparse
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from pipeline import answer_text  # noqa: E402
from names import resolve_names  # noqa: E402
from retrieve import POOL, passes_threshold, retrieve  # noqa: E402
from router import _MONOTYPE, _TYPE_TEAM, route  # noqa: E402
from eval import derived  # noqa: E402
from eval.run_eval import _missing_keywords, _src_hit, _squash  # noqa: E402
from eval.vector_recall import _rank  # noqa: E402


async def _score(item: dict[str, Any], verbose: bool) -> dict[str, Any]:
    # as /ask does: names resolved first, so the vector leg and the answer prompt see
    # the corrected question too
    q = resolve_names(item["question"])
    passages = await route(q)
    gated = passes_threshold(passages)
    hit = gated and _src_hit(item, passages)
    mono = bool(_MONOTYPE.search(q) or _TYPE_TEAM.search(q))
    vec = _rank(item, await retrieve(q, k=POOL, allow_monotype=mono))
    answer_ok: bool | None = None
    if item["expect_keywords"]:
        answer = (await answer_text(q, passages))[0] if gated else ""
        answer_ok = not _missing_keywords(answer, item["expect_keywords"], _squash)
        if verbose:
            print(f"    {answer.strip()[:300]!r}")
    return {"question": item["question"], "resolved": q, "category": item["category"], "hit": hit, "gated": gated,
            # where the gold source sits in the final passages (None: refused or absent)
            "rank": _rank(item, passages) if gated else None,
            "vec_rank": vec, "answer_ok": answer_ok,
            "top3": [p["source"] for p in passages[:3]]}


def _pct(xs: list[bool]) -> str:
    return f"{sum(xs)}/{len(xs)}" if xs else "-"


async def main() -> None:
    ap = argparse.ArgumentParser(description="Unnamed-entity retrieval and answers.")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every answer")
    ap.add_argument("--save", type=Path, help="write per-question results as JSON")
    args = ap.parse_args()

    items = derived.load(Path(__file__).parent / "unnamed.yaml")
    rows: list[dict[str, Any]] = []
    for item in items:
        r = await _score(item, args.verbose)
        rows.append(r)
        mark = "✓" if r["hit"] else "✗"
        ans = {True: "ans ✓", False: "ans ✗", None: "     "}[r["answer_ok"]]
        print(f"  {mark} vec {str(r['vec_rank'] or '-'):>3}  {ans}  [{r['category']}] {r['question']}")
        if not r["hit"]:
            print(f"      top3: {r['top3']}{'' if r['gated'] else '  (refused by gate)'}")

    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r)
    print("\n| Category | Retrieval hit | Gold first | Final MRR | Vector top 8 | Vector in pool | Answer |")
    print("|---|---|---|---|---|---|---|")
    for cat, rs in [*by.items(), ("all", rows)]:
        print(f"| {cat} | {_pct([r['hit'] for r in rs])} "
              f"| {_pct([r['rank'] == 1 for r in rs])} "
              f"| {sum(1 / r['rank'] for r in rs if r['rank']) / len(rs):.3f} "
              f"| {_pct([bool(r['vec_rank'] and r['vec_rank'] <= 8) for r in rs])} "
              f"| {_pct([r['vec_rank'] is not None for r in rs])} "
              f"| {_pct([r['answer_ok'] for r in rs if r['answer_ok'] is not None])} |")
    if args.save:
        args.save.write_text(json.dumps(rows, indent=1))
        print(f"saved {len(rows)} rows to {args.save}")


if __name__ == "__main__":
    asyncio.run(main())
