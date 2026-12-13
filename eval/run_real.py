"""Run questions real people asked through the system, and report by kind of question.

The other harnesses score answers against gold that we wrote. This one takes questions
nobody here wrote (eval/fetch_real.py collects a sample) and has no gold at all, so it
cannot say whether an answer is right. What it does say, for each kind of question
(eval/qtypes.py sorts them):

  share     of the sample, beside the same kind's share of the hand-written gold: where
            the two differ most is where the gold is blind
  routes    how many went to retrieval, to a tool, to the tool-calling agent
  refused   by the gate, and by the narrator after the gate let them through
  answered  and how many of those answers carry a sentence the post-answer check could
            not confirm against the passage it cites

Each question takes the same path as /ask (resolve names, route, gate, narrate with the
agent retry, check), and every answer is saved with its question, so the reading that
decides right from wrong can be done afterwards, kind by kind. For a kind the corpus
does not cover (where to catch something, the anime), the right outcome is a refusal,
and an answer is what needs reading.

Not part of run_eval or the pre-push gate. The sample itself is not in the repo.

Run:  python -m eval.run_real [FILE] [--limit N] [--save FILE] [--resume] [--no-gold]
"""
import argparse
import asyncio
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
import asklog  # noqa: E402
import verify  # noqa: E402
from config import settings  # noqa: E402
from names import resolve_names  # noqa: E402
from pipeline import answer_text  # noqa: E402
from retrieve import passes_threshold  # noqa: E402
from router import route  # noqa: E402
from eval import qtypes  # noqa: E402
from eval.fetch_real import OUT  # noqa: E402

# ============================================================
# ONE QUESTION
# ============================================================


async def _run(client: httpx.AsyncClient, item: dict[str, Any]) -> dict[str, Any]:
    """The question-log record /ask would write for this question, plus its kind, the
    format it concerns and where it came from."""
    kind, fmt = await qtypes.classify(client, item["question"])
    clock = asklog.Stopwatch()
    q = resolve_names(item["question"])
    passages = await route(q)
    route_ms = clock.ms()
    answerable = passes_threshold(passages)
    answer, final, checks = "", passages, None
    if answerable:
        answer, final = await answer_text(q, passages)
        if settings.post_answer_check and not asklog.is_refusal(answer):
            rows = await verify.check_answer(answer, final, q)
            checks = {"checked": len(rows), "flagged": verify.flagged(rows)}
    rec = asklog.record(endpoint="ask", question=item["question"], standalone=q, passages=final,
                        answerable=answerable, tag="real", answer=answer,
                        retried=final is not passages, checks=checks, route_ms=route_ms,
                        total_ms=clock.ms())
    rec.update(kind=kind, format=fmt, source=item.get("source"), id=item.get("id"))
    return rec


# ============================================================
# THE REPORT
# ============================================================


def report(rows: list[dict[str, Any]], gold: Counter[str] | None) -> None:
    done = [r for r in rows if "error" not in r]
    n = len(done)
    gold_n = sum(gold.values()) if gold else 0
    print(f"{n} questions" + (f" ({len(rows) - n} failed to run)" if len(rows) != n else ""))
    print("\n| Kind | Questions | Share | Gold share | Retrieval / tool / agent "
          "| Refused by gate | by narrator | Answered | with a flagged sentence |")
    print("|---|---|---|---|---|---|---|---|---|")

    def line(label: str, rs: list[dict[str, Any]], gold_share: str) -> str:
        routes = Counter(r["route"] for r in rs)
        gate = sum(not r["answerable"] for r in rs)
        narrator = sum(r["answerable"] and r["refused"] for r in rs)
        answered = [r for r in rs if not r["refused"]]
        return (f"| {label} | {len(rs)} | {len(rs) / n:.0%} | {gold_share} "
                f"| {routes['retrieval']} / {routes['tool']} / {routes['agent']} "
                f"| {gate} | {narrator} | {len(answered)} | {sum(bool(r.get('flagged')) for r in answered)} |")

    for kind in qtypes.TYPES:
        rs = [r for r in done if r["kind"] == kind]
        if rs or (gold and gold[kind]):
            share = f"{gold[kind] / gold_n:.0%}" if gold else "-"
            print(line(kind, rs, share) if rs else f"| {kind} | 0 | 0% | {share} | | | | | |")
    print(line("**all**", done, "100%" if gold else "-"))

    battling = [r for r in done if r["format"] != "none"]
    if battling:
        fmts = Counter(r["format"] for r in battling)
        print(f"\nAbout competitive battling: {len(battling)} of {n} "
              f"({fmts['singles']} singles or unnamed, {fmts['doubles']} doubles)")
    total = sorted(r["total_ms"] for r in done if r.get("total_ms") is not None)
    if total:
        print(f"Median time per question: {total[len(total) // 2] / 1000:.1f} s")


# ============================================================
# MAIN
# ============================================================


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _key(item: dict[str, Any]) -> tuple[Any, Any]:
    return item.get("source"), item.get("id") or item["question"]


async def main() -> None:
    ap = argparse.ArgumentParser(description="Run real questions through the system, by kind.")
    ap.add_argument("file", nargs="?", type=Path, default=OUT / "questions.jsonl",
                    help="questions, one JSON object a line with at least \"question\"")
    ap.add_argument("--limit", type=int, help="a random sample of this many")
    ap.add_argument("--seed", type=int, default=0, help="for --limit")
    ap.add_argument("--save", type=Path, help="results file (default: results.jsonl beside the questions)")
    ap.add_argument("--resume", action="store_true", help="keep what the results file already holds")
    ap.add_argument("--no-gold", action="store_true", help="skip sorting the gold for the share column")
    ap.add_argument("--report", action="store_true", help="only print the report for a results file")
    args = ap.parse_args()

    save = args.save or args.file.with_name("results.jsonl")
    rows: list[dict[str, Any]] = _load(save) if (args.resume or args.report) and save.exists() else []
    if not args.report:
        items = _load(args.file)
        if args.limit and args.limit < len(items):
            items = random.Random(args.seed).sample(items, args.limit)
        have = {_key(r) for r in rows}
        todo = [i for i in items if _key(i) not in have]
        async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=120) as client:
            with save.open("a" if rows else "w", encoding="utf-8") as f:
                for item in todo:
                    try:
                        rec = await _run(client, item)
                    except Exception as e:  # one question must not end the run
                        rec = {"question": item["question"], "source": item.get("source"),
                               "id": item.get("id"), "error": repr(e)[:300]}
                    rows.append(rec)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
    gold = None if args.no_gold else await qtypes.mix(qtypes.gold_questions())
    report(rows, gold)
    print(f"\nEvery answer is in {save}")


if __name__ == "__main__":
    asyncio.run(main())
