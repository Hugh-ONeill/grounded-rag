"""Vector-leg-only retrieval quality: how well the EMBEDDER alone finds the gold source.

The main eval's retrieval row checks the final top 8, after keyword fusion, the
cross-encoder and the title-anchor boost. Those layers hide the embedder's own
quality, so that row sits at 100% whatever the embedder does. This script asks the
vector leg alone (`retrieve(q, k=60)`, the pool hybrid retrieval draws from) where the
gold source ranks, for every retrieval gold question and its frozen paraphrases.

Scope: single-turn answerable questions whose gold source is a corpus document.
Tool-routed questions (expect_source `tool#...`), no-answer questions and follow-ups
never reach the embedder's judgment, so they are skipped.

Reports recall@60 (in the pool at all), recall@8 (would be top-k on its own) and MRR,
for canonical questions and paraphrases separately, plus a per-corpus breakdown.
`--save FILE` writes every question's rank as JSON, so two embedders can be diffed
question by question:  python -m eval.vector_recall --save /tmp/nomic.json

Run:  python -m eval.vector_recall
"""
import argparse
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from retrieve import POOL, retrieve  # noqa: E402
from router import _MONOTYPE, _TYPE_TEAM  # noqa: E402
from eval.run_eval import _src_hit  # noqa: E402

TOP_K = 8


def _wants(item: dict[str, Any]) -> list[str]:
    want = item.get("expect_source", "")
    return want if isinstance(want, list) else [want]


def _in_scope(item: dict[str, Any]) -> bool:
    return (not item.get("no_answer") and not item.get("history")
            and bool(item.get("expect_source"))
            and not any(w.startswith("tool#") for w in _wants(item)))


def _rank(item: dict[str, Any], passages: list[dict[str, Any]]) -> int | None:
    """1-based rank of the first passage matching the gold source, else None."""
    for i, p in enumerate(passages, 1):
        if _src_hit(item, [p]):
            return i
    return None


def _corpus_of(item: dict[str, Any]) -> str:
    """Coarse family of the gold source, for the breakdown ("gen9ou_chaos#X" -> usage stats)."""
    head = _wants(item)[0].split("#")[0]
    if head.startswith("gen9monotype"):
        return "monotype"
    if head.endswith("_chaos"):
        return "usage stats"
    # "#Gholdengo": any of the entity's documents counts
    return head or "any entity doc"


def _summary(ranks: list[int | None]) -> str:
    n = len(ranks)
    if not n:
        return "n=0"
    r60 = sum(r is not None for r in ranks)
    r8 = sum(r is not None and r <= TOP_K for r in ranks)
    mrr = sum(1 / r for r in ranks if r) / n
    return (f"n={n:3d}  recall@{POOL} {r60 / n:6.1%}  recall@{TOP_K} {r8 / n:6.1%}  "
            f"MRR {mrr:.3f}")


async def main() -> None:
    ap = argparse.ArgumentParser(description="Vector-leg-only retrieval quality.")
    ap.add_argument("--save", type=Path, help="write per-question ranks as JSON")
    args = ap.parse_args()

    root = Path(__file__).parent
    gold = yaml.safe_load((root / "questions.yaml").read_text())
    paras = {e["question"]: e["paraphrases"]
             for e in yaml.safe_load((root / "paraphrases.yaml").read_text())}

    rows: list[dict[str, Any]] = []
    for item in filter(_in_scope, gold):
        for kind, q in [("canonical", item["question"]),
                        *(("paraphrase", p) for p in paras.get(item["question"], []))]:
            # same monotype gate the router applies, so the pool matches production
            mono = bool(_MONOTYPE.search(q) or _TYPE_TEAM.search(q))
            passages = await retrieve(q, k=POOL, corpus=item.get("corpus"),
                                      allow_monotype=mono)
            rows.append({"kind": kind, "question": q, "of": item["question"],
                         "gold": item["expect_source"], "family": _corpus_of(item),
                         "rank": _rank(item, passages),
                         "top1": passages[0]["source"] if passages else None,
                         "top8": [{"id": p["id"], "source": p["source"]}
                                  for p in passages[:TOP_K]]})

    print(f"Vector leg only (k={POOL}), gold source rank:")
    for kind in ("canonical", "paraphrase"):
        print(f"  {kind:11s} {_summary([r['rank'] for r in rows if r['kind'] == kind])}")
    print(f"  {'all':11s} {_summary([r['rank'] for r in rows])}")
    print("By gold-source family (canonical + paraphrase):")
    fams: dict[str, list[int | None]] = defaultdict(list)
    for r in rows:
        fams[r["family"]].append(r["rank"])
    for fam, ranks in sorted(fams.items()):
        print(f"  {fam:16s} {_summary(ranks)}")
    misses = [r for r in rows if r["rank"] is None]
    if misses:
        print(f"Not in the top {POOL} at all ({len(misses)}):")
        for r in misses:
            print(f"  {r['question']!r}  gold={r['gold']}  top1={r['top1']}")

    if args.save:
        args.save.write_text(json.dumps(rows, indent=1))
        print(f"saved {len(rows)} ranks to {args.save}")


if __name__ == "__main__":
    asyncio.run(main())
