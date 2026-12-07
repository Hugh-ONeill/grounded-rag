"""Score an agent that answers by calling the poke-expert MCP tools (api/mcp_server.py).

The other half of the router-vs-agent comparison: eval/run_multistep.py sends each
question through /ask's single routing pass; this hands the same question to a model
with the typed tools and lets it call them until it answers. Same gold file, same
scoring (run_multistep._matches), so the two reports are directly comparable.

The tools run in-process through the MCP server object (the same schemas and validation
a remote client gets, without the HTTP hop). The model is any Ollama model with tool
calling; the default is the one /ask narrates with.

Run:  python -m eval.run_agent              (add -v to print every answer and call)
      python -m eval.run_agent --model qwen3.6:27b --save FILE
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
from eval.run_multistep import _matches  # noqa: E402

MAX_STEPS = 8  # model turns per question; a two-hop needs 3 (call, call, answer)
SYSTEM = (mcp_server.mcp.instructions or "") + (
    " Answer in one or two sentences, naming the Pokemon, moves and numbers the tool "
    "results gave you. If the tools cannot answer, say you don't know.")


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
                  question: str) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM},
                                      {"role": "user", "content": question}]
    calls: list[dict[str, Any]] = []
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
            return {"answer": msg.get("content", ""), "calls": calls}
        for tc in msg["tool_calls"]:
            fn = tc["function"]
            text, err = await _call(fn["name"], fn.get("arguments") or {})
            calls.append({"tool": fn["name"], "args": fn.get("arguments"), "error": err})
            messages.append({"role": "tool", "tool_name": fn["name"], "content": text})
    return {"answer": "", "calls": calls}  # ran out of steps


async def main() -> None:
    ap = argparse.ArgumentParser(description="Agent-with-tools score on the multi-step gold.")
    ap.add_argument("--model", default=settings.llm_model)
    ap.add_argument("-v", "--verbose", action="store_true", help="print every answer and call")
    ap.add_argument("--save", type=Path, help="write per-question results as JSON")
    args = ap.parse_args()

    items = yaml.safe_load((Path(__file__).parent / "multistep.yaml").read_text())
    tools = await _tool_specs()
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

    n_calls = [len(r["calls"]) for r in rows]
    errors = sum(c["error"] for r in rows for c in r["calls"])
    print(f"\nmodel: {args.model}\n\n| Category | Score |\n|----------|-------|")
    for cat, oks in score.items():
        print(f"| {cat} | {sum(oks)}/{len(oks)} |")
    print(f"| all | {sum(r['ok'] for r in rows)}/{len(rows)} |")
    print(f"\ntool calls per question: median {statistics.median(n_calls)}, max {max(n_calls)}; "
          f"{errors} errored of {sum(n_calls)}; no tool call on {sum(n == 0 for n in n_calls)} "
          f"questions; median {statistics.median(r['seconds'] for r in rows):.1f} s per question")
    if args.save:
        args.save.write_text(json.dumps(rows, indent=1))
        print(f"saved {len(rows)} rows to {args.save}")


if __name__ == "__main__":
    asyncio.run(main())
