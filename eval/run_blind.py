"""Score the blind question set (eval/blind.yaml, written by gen_blind.py).

Each question was written by another model from one sampled passage, so its gold is that
passage's document and the answer phrase copied from it. Three things are reported, per
kind of document and per split:

  - source hit   : the gold document is among the final passages (and the gate passed)
  - answer found : the answer phrase occurs in some final passage. A question about a
                   plain fact is often answered by a different document than the one it
                   was written from, so this is the fairer retrieval number; short
                   answers ("100") can match by chance, so read it beside the first
  - MRR          : of the gold document in the final passages
  - with --answers, phrase: the generated answer contains the answer phrase word for
    word; refused: it said it does not know
  - with --judge as well, correct: the phrase is there, or the question writer's model
    reads the answer as giving it. The phrase test alone is too literal for a set nobody
    hand-curates: of the first 26 dev answers it failed, about 18 were right in other
    words ("Yellow Apricorn" for "Yellow Apricorns", "one quarter" for "1/4", "Timid or
    Naive" for "Timid / Naive"). The judge is a different model from the narrator and
    only sees answers the phrase test rejected

Failures are listed for the `dev` split only. The `holdout` split is there to give a
number nothing was tuned to: do not read its failures to decide a change
(--show-holdout exists for a final look, not for tuning).

Not part of run_eval or the pre-push gate.

Run:  python -m eval.run_blind [--answers [--judge]] [--save FILE]
"""
import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from config import settings  # noqa: E402
from names import resolve_names  # noqa: E402
from pipeline import answer_text  # noqa: E402
from retrieve import passes_threshold  # noqa: E402
from router import route  # noqa: E402
from eval.gen_blind import MODEL as JUDGE_MODEL, NUM_CTX  # noqa: E402
from eval.run_eval import _gold_rank, _retrieved, _squash  # noqa: E402

JUDGE_SYSTEM = """You grade answers from a Pokemon question-answering system. You are given a question, the expected answer (a short phrase copied from the source text) and the system's answer. Decide whether the system's answer gives the expected answer to the question.

Differences of wording do not matter: plural or singular, "1/4" or "one quarter", "A / B" or "A or B", a longer answer that includes the expected one along with other correct detail.

It is not correct if it gives a different answer, leaves the expected one out, says it does not know, or misspells a name the expected answer consists of.

Reply as JSON: {"correct": true} or {"correct": false}."""
JUDGE_SCHEMA: dict[str, Any] = {"type": "object", "properties": {"correct": {"type": "boolean"}},
                                "required": ["correct"]}


async def _judge(client: httpx.AsyncClient, row: dict[str, Any]) -> bool:
    """The judge model's reading of one answer the phrase test rejected. False on any
    failure, so a judge outage can only lower the score."""
    try:
        r = await client.post("/api/chat", json={
            "model": JUDGE_MODEL, "stream": False, "think": False, "format": JUDGE_SCHEMA,
            "options": {"temperature": 0, "seed": 0, "num_ctx": NUM_CTX},
            "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                         {"role": "user", "content":
                          f"Question: {row['question']}\n"
                          f"Expected answer: {row['expect_answer']}\n"
                          f"System's answer: {row['answer']}"}]})
        r.raise_for_status()
        return bool(json.loads(r.json()["message"]["content"]).get("correct"))
    except Exception:
        return False


def _route_kind(passages: list[dict[str, Any]]) -> str:
    if _retrieved(passages):
        return "retrieval"
    return "agent" if any(p.get("via") == "agent" for p in passages) else "tool"


async def _score(item: dict[str, Any], answers: bool) -> dict[str, Any]:
    q = resolve_names(item["question"])   # as /ask does
    t0 = time.perf_counter()
    passages = await route(q)
    ms = (time.perf_counter() - t0) * 1000
    gated = passes_threshold(passages)
    want = _squash(item["expect_answer"])
    row: dict[str, Any] = {
        "question": item["question"], "resolved": q, "stratum": item["stratum"],
        "split": item["split"], "gold": item["expect_source"],
        "expect_answer": item["expect_answer"], "route": _route_kind(passages),
        "gated": gated, "route_ms": round(ms, 1),
        "rank": _gold_rank(item, passages) if gated else None,
        "found": gated and any(want in _squash(p["content"]) for p in passages),
        "top3": [p["source"] for p in passages[:3]],
        "answered": None, "refused": None, "correct": None,
    }
    if answers:
        answer = (await answer_text(q, passages))[0] if gated else ""
        row["answer"] = answer.strip()
        # a refusal is an answer that opens with one. It never counts as answered, even
        # when it goes on to mention the phrase ("I don't know ... while Excadrill has
        # Mold Breaker"): three such refusals were scored correct in the first 31B run
        row["refused"] = not gated or answer.lstrip().lower().startswith("i don't know")
        row["answered"] = not row["refused"] and want in _squash(answer)
    return row


def _line(label: str, rs: list[dict[str, Any]], answers: bool, judged: bool) -> str:
    n = len(rs)
    hit = sum(r["rank"] is not None for r in rs)
    found = sum(r["found"] for r in rs)
    mrr = sum(1 / r["rank"] for r in rs if r["rank"]) / n if n else 0.0
    line = f"| {label} | {n} | {hit}/{n} | {found}/{n} | {mrr:.3f} |"
    if answers:
        line += f" {sum(bool(r['answered']) for r in rs)}/{n} | {sum(bool(r['refused']) for r in rs)}/{n} |"
    if judged:
        line += f" {sum(bool(r['correct']) for r in rs)}/{n} |"
    return line


async def main() -> None:
    ap = argparse.ArgumentParser(description="Score the blind question set.")
    ap.add_argument("--answers", action="store_true", help="also generate and check answers")
    ap.add_argument("--judge", action="store_true",
                    help=f"with --answers: {JUDGE_MODEL} grades answers the phrase test rejects")
    ap.add_argument("--save", type=Path, help="write per-question results as JSON")
    ap.add_argument("--show-holdout", action="store_true",
                    help="list holdout failures too (a final look, not for tuning)")
    args = ap.parse_args()

    items = yaml.safe_load((Path(__file__).parent / "blind.yaml").read_text())
    rows = [await _score(item, args.answers) for item in items]
    judged = args.answers and args.judge
    if judged:
        # after every answer is written, so the two models are each loaded once
        async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=300) as client:
            for r in rows:
                r["correct"] = bool(r["answered"]) or (
                    not r["refused"] and bool(r.get("answer")) and await _judge(client, r))

    def failed(r: dict[str, Any]) -> bool:
        if judged:
            return not r["correct"]
        return not r["found"] or (args.answers and not r["answered"])

    shown = [r for r in rows if r["split"] == "dev" or args.show_holdout]
    misses = [r for r in shown if failed(r)]
    if misses:
        print(f"Failures ({'all' if args.show_holdout else 'dev split'}):")
    for r in misses:
        why = ("refused by the gate" if not r["gated"]
               else "refused" if r["refused"]
               else "judged wrong" if judged
               else "answer phrase in no passage" if not r["found"]
               else "answer lacks the phrase")
        print(f"  [{r['stratum']}/{r['route']}] {r['question']}\n"
              f"      want {r['expect_answer']!r} from {r['gold']}: {why}\n"
              f"      top3: {r['top3']}")
        if args.answers and r.get("answer"):
            print(f"      said: {r['answer'][:200]!r}")

    extra = (" Phrase | Refused |" if args.answers else "") + (" Correct |" if judged else "")
    print(f"\n| Set | n | Source hit | Answer found | MRR |{extra}")
    print("|---|---|---|---|---|" + ("---|---|" if args.answers else "") + ("---|" if judged else ""))
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["stratum"]].append(r)
    for stratum, rs in by.items():
        print(_line(stratum, rs, args.answers, judged))
    for split in ("dev", "holdout"):
        print(_line(f"**{split}**", [r for r in rows if r["split"] == split], args.answers, judged))
    print(_line("**all**", rows, args.answers, judged))
    routes: dict[str, int] = defaultdict(int)
    for r in rows:
        routes[r["route"]] += 1
    print(f"\nRouted: {dict(routes)}; refused by the gate: {sum(not r['gated'] for r in rows)}")

    if args.save:
        args.save.write_text(json.dumps(rows, indent=1))
        print(f"saved {len(rows)} rows to {args.save}")


if __name__ == "__main__":
    asyncio.run(main())
