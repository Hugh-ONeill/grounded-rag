"""Score an agent that answers by calling the poke-expert MCP tools (api/mcp_server.py).

The other half of the router-vs-agent comparison: eval/run_multistep.py sends each
question through /ask's single routing pass; this hands the same question to a model
with the typed tools and lets it call them until it answers. Same gold file, same
scoring (run_multistep._matches), so the two reports are directly comparable.

The tools run in-process through the MCP server object (the same schemas and validation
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
import mcp_server  # noqa: E402
from config import settings  # noqa: E402
from eval.run_eval import _squash, _src_hit  # noqa: E402
from eval.run_multistep import _matches  # noqa: E402

MAX_STEPS = 8  # model turns per question; a two-hop needs 3 (call, call, answer)
SYSTEM = (mcp_server.mcp.instructions or "") + (
    " Answer in one or two sentences, naming the Pokemon, moves and numbers the tool "
    "results gave you. If the tools cannot answer, say you don't know.")


# gold source -> tool sources that compute the same thing from the same data
SOURCE_EQUIV = {"tool#stat_query": ["tool#find_pokemon"],
                "stat_rankings#": ["tool#find_pokemon"]}


def _sources(text: str) -> list[str]:
    """Every source named in one tool result (source, sources, passages[].source)."""
    try:
        d = json.loads(text)
    except ValueError:
        return []
    if not isinstance(d, dict):
        return []
    out = [d["source"]] if isinstance(d.get("source"), str) else []
    out += [x for x in d.get("sources", []) if isinstance(x, str)]
    out += [p["source"] for p in d.get("passages", []) if isinstance(p, dict) and "source" in p]
    return out


def _source_hit(item: dict[str, Any], sources: list[str]) -> bool:
    if _src_hit(item, [{"source": x} for x in sources]):
        return True
    want = item.get("expect_source", "")
    for w in (want if isinstance(want, list) else [want]):
        for gold, same in SOURCE_EQUIV.items():
            if w.startswith(gold) and any(x.startswith(t) for x in sources for t in same):
                return True
    return False


async def _tool_specs() -> list[dict[str, Any]]:
    """The MCP tool list in Ollama's (OpenAI-style) function format."""
    return [{"type": "function",
             "function": {"name": t.name, "description": t.description,
                          "parameters": t.input_schema}}
            for t in await mcp_server.mcp.list_tools()]


async def _call(name: str, args: dict[str, Any]) -> tuple[str, bool]:
    """Run one tool; returns (text for the model, whether it errored). Errors go back
    to the model as text, as an MCP client would show them, so it can correct itself."""
    try:
        res = await mcp_server.mcp.call_tool(name, args)
    except Exception as e:  # unknown tool, bad argument types, ToolError
        return f"ERROR: {e}", True
    text = "\n".join(getattr(c, "text", "") for c in res.content)
    return text, bool(res.is_error)


async def _answer(client: httpx.AsyncClient, model: str, tools: list[dict[str, Any]],
                  question: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM},
                                      *(history or []),
                                      {"role": "user", "content": question}]
    calls: list[dict[str, Any]] = []
    sources: list[str] = []
    for _ in range(MAX_STEPS):
        r = await client.post("/api/chat", json={
            "model": model, "messages": messages, "tools": tools, "stream": False,
            "think": False, "options": {"temperature": 0, "seed": 0}})
        if r.status_code == 500:
            # Ollama could not parse the model's tool call (Gemma sometimes emits a
            # malformed one). A client sees the same failure; count it and let the
            # model try again, since the identical context would fail identically.
            calls.append({"tool": "(malformed call)", "args": None, "error": True})
            messages.append({"role": "user", "content":
                             "Your last tool call was malformed and was not run. Call one "
                             "of the listed tools by its exact name, or answer."})
            continue
        r.raise_for_status()
        msg = r.json()["message"]
        messages.append(msg)
        if not msg.get("tool_calls"):
            return {"answer": msg.get("content", ""), "calls": calls, "sources": sources}
        for tc in msg["tool_calls"]:
            fn = tc["function"]
            text, err = await _call(fn["name"], fn.get("arguments") or {})
            calls.append({"tool": fn["name"], "args": fn.get("arguments"), "error": err})
            sources += _sources(text)
            messages.append({"role": "tool", "tool_name": fn["name"], "content": text})
    return {"answer": "", "calls": calls, "sources": sources}  # ran out of steps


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


async def _run_gold(client: httpx.AsyncClient, model: str, tools: list[dict[str, Any]],
                    verbose: bool) -> list[dict[str, Any]]:
    here = Path(__file__).parent
    paras = {e["question"]: e["paraphrases"]
             for e in yaml.safe_load((here / "paraphrases.yaml").read_text())}
    rows: list[dict[str, Any]] = []
    for item in yaml.safe_load((here / "questions.yaml").read_text()):
        wants = item.get("expect_source", "")
        kind = ("no_answer" if item.get("no_answer") else "follow_up" if item.get("history")
                else "tool" if any(w.startswith("tool#") for w in
                                   (wants if isinstance(wants, list) else [wants]))
                else "retrieval")
        for i, q in enumerate([item["question"], *paras.get(item["question"], [])]):
            t = time.perf_counter()
            out = await _answer(client, model, tools, q, item.get("history") if i == 0 else None)
            answer = out["answer"]
            refused = not answer or "don't know" in answer.lower()
            row = {"question": q, "of": item["question"], "paraphrase": i > 0, "kind": kind,
                   "answer": answer, "calls": out["calls"], "sources": out["sources"],
                   "seconds": round(time.perf_counter() - t, 1), "refused": refused,
                   "source_hit": None if item.get("no_answer") else _source_hit(item, out["sources"]),
                   "answer_ok": (None if not item.get("expect_keywords") else
                                 all(_squash(k) in _squash(answer) for k in item["expect_keywords"]))}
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

    tools = await _tool_specs()
    if args.set == "gold":
        async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=600) as client:
            rows = await _run_gold(client, args.model, tools, args.verbose)
        print(f"\nmodel: {args.model}")
        _report_gold(rows)
        print("\n" + _call_stats(rows))
        if args.save:
            args.save.write_text(json.dumps(rows, indent=1))
            print(f"saved {len(rows)} rows to {args.save}")
        return
    items = yaml.safe_load((Path(__file__).parent / "multistep.yaml").read_text())
    rows: list[dict[str, Any]] = []
    score: dict[str, list[bool]] = defaultdict(list)
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=300) as client:
        for item in items:
            t = time.perf_counter()
            out = await _answer(client, args.model, tools, item["question"])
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
