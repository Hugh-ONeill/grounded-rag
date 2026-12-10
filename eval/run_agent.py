"""Score an agent that answers by calling the poke-expert MCP tools (api/mcp_server.py).

The other half of the router-vs-agent comparison: eval/run_multistep.py sends each
question through /ask's single routing pass; this hands the same question to a model
with the typed tools and lets it call them until it answers. Same gold file, same
scoring (run_multistep._matches), so the two reports are directly comparable.

The loop is api/agent.py's (the one /ask uses for multi-step questions), here with the
model also writing the answer. The tools run in-process through the MCP server object (the same schemas and validation
a remote client gets, without the HTTP hop). The model is any Ollama model with tool
calling; the default is the one /ask narrates with.

--set gold runs the main gold set instead (eval/questions.yaml and its paraphrases) with
run_eval's own checks, so the rows line up with run_eval's report:
  - source hit : a tool the agent called returned the gold source. Two declared
                 equivalences (SOURCE_EQUIV): find_pokemon computes what tool#stat_query
                 and the stat_rankings docs hold, from the same PokeAPI data.
  - answer     : every expect_keyword is in the final answer
  - refusal    : no-answer questions end in "don't know"
  - follow-ups : the history goes in as chat turns (an agent needs no condensing step)
Caveat when reading it next to run_eval: the router, its regexes and the gold sources
were tuned against this set until it scored 100%, so the agent can only tie or lose here.
What it loses, and why, is the finding.

Run:  python -m eval.run_agent              (add -v to print every answer and call)
      python -m eval.run_agent --set gold --save FILE
      python -m eval.run_agent --model qwen3.6:27b
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
import agent  # noqa: E402
from config import settings  # noqa: E402
from eval import derived  # noqa: E402
from eval.run_eval import _missing_keywords, _squash, _src_hit  # noqa: E402
from eval.run_multistep import _matches  # noqa: E402

# gold source -> tool sources that compute the same thing from the same data
SOURCE_EQUIV = {"tool#stat_query": ["tool#find_pokemon"],
                "stat_rankings#": ["tool#find_pokemon"]}


def _source_hit(item: dict[str, Any], sources: list[str]) -> bool:
    if _src_hit(item, [{"source": x} for x in sources]):
        return True
    want = item.get("expect_source", "")
    for w in (want if isinstance(want, list) else [want]):
        for gold, same in SOURCE_EQUIV.items():
            if w.startswith(gold) and any(x.startswith(t) for x in sources for t in same):
                return True
    return False


async def _answer(client: httpx.AsyncClient, model: str, question: str,
                  history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    return await agent.run(client, model, question, history)


def _call_stats(rows: list[dict[str, Any]]) -> str:
    n_calls = [len(r["calls"]) for r in rows]
    errors = sum(c["error"] for r in rows for c in r["calls"])
    return (f"tool calls per question: median {statistics.median(n_calls)}, max {max(n_calls)}; "
            f"{errors} errored of {sum(n_calls)}; no tool call on {sum(n == 0 for n in n_calls)} "
            f"questions; median {statistics.median(r['seconds'] for r in rows):.1f} s per question")


def _show(row: dict[str, Any], why: str) -> None:
    print(f"MISS ({why}) {row['question']}")
    for c in row["calls"]:
        print(f"       {'!! ' if c['error'] else ''}{c['tool']}({json.dumps(c['args'])})")
    print(f"       answer: {' '.join(row['answer'].split())[:260]}")


async def _run_gold(client: httpx.AsyncClient, model: str, verbose: bool) -> list[dict[str, Any]]:
    here = Path(__file__).parent
    paras = {e["question"]: e["paraphrases"]
             for e in yaml.safe_load((here / "paraphrases.yaml").read_text())}
    rows: list[dict[str, Any]] = []
    for item in derived.load(here / "questions.yaml"):
        wants = item.get("expect_source", "")
        kind = ("no_answer" if item.get("no_answer") else "follow_up" if item.get("history")
                else "tool" if any(w.startswith("tool#") for w in
                                   (wants if isinstance(wants, list) else [wants]))
                else "retrieval")
        for i, q in enumerate([item["question"], *paras.get(item["question"], [])]):
            t = time.perf_counter()
            out = await _answer(client, model, q, item.get("history") if i == 0 else None)
            answer = out["answer"]
            refused = not answer or "don't know" in answer.lower()
            row = {"question": q, "of": item["question"], "paraphrase": i > 0, "kind": kind,
                   "answer": answer, "calls": out["calls"], "sources": out["sources"],
                   "seconds": round(time.perf_counter() - t, 1), "refused": refused,
                   "source_hit": None if item.get("no_answer") else _source_hit(item, out["sources"]),
                   "answer_ok": (None if not item.get("expect_keywords") else
                                 not _missing_keywords(answer, item["expect_keywords"], _squash))}
            rows.append(row)
            if item.get("no_answer"):
                if not refused or verbose:
                    _show(row, "answered a no-answer question") if not refused else None
            elif not row["source_hit"] or row["answer_ok"] is False or verbose:
                why = ", ".join(w for w, bad in (("source", not row["source_hit"]),
                                                 ("answer", row["answer_ok"] is False)) if bad)
                _show(row, why or "ok")
    return rows


def _report_gold(rows: list[dict[str, Any]]) -> None:
    def frac(xs: list[Any]) -> str:
        xs = [x for x in xs if x is not None]
        return f"{sum(xs)}/{len(xs)}" if xs else "-"

    canon = [r for r in rows if not r["paraphrase"]]
    para = [r for r in rows if r["paraphrase"]]
    ans = [r for r in rows if r["kind"] != "no_answer"]
    print("\n| Metric (as run_eval) | Agent |\n|---|---|")
    print(f"| Source hit, single-turn | {frac([r['source_hit'] for r in canon if r['kind'] in ('tool', 'retrieval')])} |")
    print(f"| Source hit, follow-ups | {frac([r['source_hit'] for r in canon if r['kind'] == 'follow_up'])} |")
    print(f"| Paraphrase hit (source; refusal for no-answer) | "
          f"{frac([r['refused'] if r['kind'] == 'no_answer' else r['source_hit'] for r in para])} |")
    print(f"| Answer keywords, canonical | {frac([r['answer_ok'] for r in canon])} |")
    print(f"| Refusal, no-answer canonical | {frac([r['refused'] for r in canon if r['kind'] == 'no_answer'])} |")
    print(f"| Wrongly refused an answerable question | {frac([r['refused'] for r in ans])} |")
    print("\n| Kind | Source hit canonical | Source hit paraphrases | Answer canonical | Answer paraphrases (agent only) |\n|---|---|---|---|---|")
    for kind in ("tool", "retrieval", "follow_up"):
        c = [r for r in canon if r["kind"] == kind]
        p = [r for r in para if r["kind"] == kind]
        print(f"| {kind} | {frac([r['source_hit'] for r in c])} | {frac([r['source_hit'] for r in p])} "
              f"| {frac([r['answer_ok'] for r in c])} | {frac([r['answer_ok'] for r in p])} |")


async def main() -> None:
    ap = argparse.ArgumentParser(description="Agent-with-tools score on the multi-step gold.")
    ap.add_argument("--model", default=settings.llm_model)
    ap.add_argument("--set", choices=["multistep", "gold"], default="multistep")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every answer and call")
    ap.add_argument("--save", type=Path, help="write per-question results as JSON")
    args = ap.parse_args()

    if args.set == "gold":
        async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=600) as client:
            rows = await _run_gold(client, args.model, args.verbose)
        print(f"\nmodel: {args.model}")
        _report_gold(rows)
        print("\n" + _call_stats(rows))
        if args.save:
            args.save.write_text(json.dumps(rows, indent=1))
            print(f"saved {len(rows)} rows to {args.save}")
        return
    items = [it for it in derived.load(Path(__file__).parent / "multistep.yaml")
             if not derived.stale(it)]   # a verdict written for another entity proves nothing
    rows: list[dict[str, Any]] = []
    score: dict[str, list[bool]] = defaultdict(list)
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=300) as client:
        for item in items:
            t = time.perf_counter()
            out = await _answer(client, args.model, item["question"])
            secs = time.perf_counter() - t
            answer = out["answer"]
            missing = (item["expect"] if not answer or "don't know" in answer.lower()
                       else _matches(answer, item["expect"]))
            ok = not missing
            score[item["category"]].append(ok)
            rows.append({"question": item["question"], "category": item["category"], "ok": ok,
                         "answer": answer, "calls": out["calls"], "seconds": round(secs, 1)})
            if args.verbose or not ok:
                print(f"{'ok  ' if ok else 'MISS'} [{item['category']}] {item['question']}")
                for c in out["calls"]:
                    print(f"       {'!! ' if c['error'] else ''}{c['tool']}({json.dumps(c['args'])})")
                if not ok:
                    print(f"       missing: {missing}")
                print(f"       answer: {' '.join(answer.split())[:300]}")

    print(f"\nmodel: {args.model}\n\n| Category | Score |\n|----------|-------|")
    for cat, oks in score.items():
        print(f"| {cat} | {sum(oks)}/{len(oks)} |")
    print(f"| all | {sum(r['ok'] for r in rows)}/{len(rows)} |")
    print("\n" + _call_stats(rows))
    if args.save:
        args.save.write_text(json.dumps(rows, indent=1))
        print(f"saved {len(rows)} rows to {args.save}")


if __name__ == "__main__":
    asyncio.run(main())
