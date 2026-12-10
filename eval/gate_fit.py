"""Fit the refusal gate: which signal, and which threshold, separates the questions the
corpus can answer from the ones it cannot.

band_report shows the gold set's bands for the signal the gate uses. This asks the wider
question that has to be asked again whenever the ordering of the final passages changes
(a new reranker, a new selection rule): over every answerable question there is (gold,
paraphrases, unnamed, blind) and every no-answer question (the gold's own, their
paraphrases, no_answer.yaml), how many would each candidate rule refuse?

Candidate signals, each read off the final passages of a retrieval-routed question:
  stock top 3   the stock cross-encoder's best score among the first three (the shipped
                gate: retrieve.passes_threshold)
  stock all     its best score among all of them
  order top 3   the ordering model's best score among the first three, when one is set
                (settings.rerank_order_model)
  order top 1   the ordering model's score for the first passage

For each signal and threshold: answerable questions refused (should be none) and
no-answer questions caught (the more the better; the ones about a neighboring topic
score like answerable ones on any relevance model and are the narrator's to refuse).

The routing LLM calls are switched off (the gate only ever sees retrieval's output, and
this keeps the run to about a minute), and follow-ups that need their history condensed
are left out.

Run:  python -m eval.gate_fit [--save FILE]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from config import settings  # noqa: E402

settings.multistep_agent = False
settings.multistep_classifier = False
settings.llm_tool_args = False

from names import resolve_names  # noqa: E402
from router import route  # noqa: E402
from eval.run_eval import _retrieved  # noqa: E402

THRESHOLDS = (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70)


def _questions() -> list[tuple[str, str, str]]:
    """(set, "answerable" or "no_answer", question) for everything there is."""
    here = Path(__file__).parent
    out: list[tuple[str, str, str]] = []
    paras = {e["question"]: e["paraphrases"]
             for e in yaml.safe_load((here / "paraphrases.yaml").read_text())}
    for item in yaml.safe_load((here / "questions.yaml").read_text()):
        if item.get("history"):
            continue
        kind = "no_answer" if item.get("no_answer") else "answerable"
        out.append(("gold", kind, item["question"]))
        out += [("paraphrase", kind, p) for p in paras.get(item["question"], [])]
    out += [("unnamed", "answerable", i["question"])
            for i in yaml.safe_load((here / "unnamed.yaml").read_text())]
    blind = here / "blind.yaml"
    if blind.exists():
        out += [(f"blind-{i['split']}", "answerable", i["question"])
                for i in yaml.safe_load(blind.read_text())]
    out += [("no_answer.yaml", "no_answer", i["question"])
            for i in yaml.safe_load((here / "no_answer.yaml").read_text()) if not i.get("history")]
    return out


SIGNALS: dict[str, Any] = {
    "stock top 3": lambda r: max(r["stock"][:3], default=0.0),
    "stock all": lambda r: max(r["stock"], default=0.0),
    "order top 3": lambda r: max(r["order"][:3], default=0.0) if r["order"] else None,
    "order top 1": lambda r: r["order"][0] if r["order"] else None,
}


async def main() -> None:
    ap = argparse.ArgumentParser(description="Fit the refusal gate's signal and threshold.")
    ap.add_argument("--save", type=Path, help="write every question's scores as JSON")
    args = ap.parse_args()

    rows: list[dict[str, Any]] = []
    for name, kind, q in _questions():
        passages = await route(resolve_names(q))
        if not _retrieved(passages):
            continue   # a tool or nothing: the gate is not what decides
        has_order = any("order_score" in p for p in passages)
        rows.append({"set": name, "kind": kind, "question": q,
                     "stock": [p.get("rerank_score", 0.0) for p in passages],
                     "order": [p.get("order_score", 0.0) for p in passages] if has_order else None})
    ans = [r for r in rows if r["kind"] == "answerable"]
    noa = [r for r in rows if r["kind"] == "no_answer"]
    print(f"{len(ans)} answerable and {len(noa)} no-answer questions reach the gate "
          f"(order model: {settings.rerank_order_model or 'none'}; threshold now "
          f"{settings.min_rerank_score} on stock top 3)\n")

    for label, signal in SIGNALS.items():
        if signal(rows[0]) is None:
            continue
        a = sorted((signal(r), r["question"]) for r in ans)
        n = sorted(((signal(r), r["question"]) for r in noa), reverse=True)
        print(f"{label}: lowest answerable {a[0][0]:.3f}, {a[1][0]:.3f}, {a[2][0]:.3f}; "
              f"highest no-answer {n[0][0]:.3f}, {n[1][0]:.3f}, {n[2][0]:.3f}")
        print("  | Threshold | Answerable refused | No-answer caught |")
        print("  |---|---|---|")
        for t in THRESHOLDS:
            print(f"  | {t:.2f} | {sum(s < t for s, _ in a)}/{len(a)} | {sum(s < t for s, _ in n)}/{len(n)} |")
        print(f"  lowest answerable: {a[0][1]!r} ({a[0][0]:.3f}), {a[1][1]!r} ({a[1][0]:.3f})\n")

    if args.save:
        args.save.write_text(json.dumps(rows, indent=1))
        print(f"saved {len(rows)} rows to {args.save}")


if __name__ == "__main__":
    asyncio.run(main())
