"""Multi-step gathering: a model calls the MCP tools until it has what a question needs.

/ask's router dispatches a question once, so it cannot chain lookups ("is the most used
Pokemon weak to Water?") or count across the dex. For those shapes (router.needs_agent)
this runs a short tool-calling loop over the same typed tools the MCP server exposes
(mcp_server.py) and returns the tool results as passages. The usual narrator then writes
the cited answer from them, so citations, refusals and streaming work as for any other
route. The model here only decides WHICH lookups to make; it never writes the answer.
"""
import json
import logging
from typing import Any

import httpx

import mcp_server
from config import settings

log = logging.getLogger("poke-expert")

MAX_STEPS = 8  # model turns; a two-hop needs 3 (call, call, done)
SYSTEM = (mcp_server.mcp.instructions or "") + (
    " When you have called the tools the question needs, reply with one short sentence. "
    "If the tools cannot answer, say you don't know.")

_specs: list[dict[str, Any]] | None = None


async def tool_specs() -> list[dict[str, Any]]:
    """The MCP tool list in Ollama's (OpenAI-style) function format."""
    global _specs
    if _specs is None:
        _specs = [{"type": "function",
                   "function": {"name": t.name, "description": t.description,
                                "parameters": t.input_schema}}
                  for t in await mcp_server.mcp.list_tools()]
    return _specs


async def call_tool(name: str, args: dict[str, Any]) -> tuple[str, bool]:
    """Run one tool; returns (text for the model, whether it errored). Errors go back
    to the model as text, as an MCP client would show them, so it can correct itself."""
    try:
        res = await mcp_server.mcp.call_tool(name, args)
    except Exception as e:  # unknown tool, bad argument types, ToolError
        return f"ERROR: {e}", True
    text = "\n".join(getattr(c, "text", "") for c in res.content)
    return text, bool(res.is_error)


def sources_of(text: str) -> list[str]:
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


async def run(client: httpx.AsyncClient, model: str, question: str,
              history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """The tool-calling loop. Returns the model's last message (answer), every call it
    made, the sources those calls named, and the successful results in call order."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM},
                                      *(history or []),
                                      {"role": "user", "content": question}]
    calls: list[dict[str, Any]] = []
    sources: list[str] = []
    results: list[dict[str, Any]] = []
    tools = await tool_specs()
    for _ in range(MAX_STEPS):
        r = await client.post("/api/chat", json={
            "model": model, "messages": messages, "tools": tools, "stream": False,
            "think": False, "options": {"temperature": 0, "seed": 0}})
        if r.status_code == 500:
            # Ollama could not parse the model's tool call (Gemma sometimes emits a
            # malformed one). Count it and let the model try again, since the identical
            # context would fail identically.
            calls.append({"tool": "(malformed call)", "args": None, "error": True})
            messages.append({"role": "user", "content":
                             "Your last tool call was malformed and was not run. Call one "
                             "of the listed tools by its exact name, or answer."})
            continue
        r.raise_for_status()
        msg = r.json()["message"]
        messages.append(msg)
        if not msg.get("tool_calls"):
            return {"answer": msg.get("content", ""), "calls": calls, "sources": sources,
                    "results": results}
        for tc in msg["tool_calls"]:
            fn = tc["function"]
            args = fn.get("arguments") or {}
            text, err = await call_tool(fn["name"], args)
            calls.append({"tool": fn["name"], "args": args, "error": err})
            sources += sources_of(text)
            if not err:
                results.append({"tool": fn["name"], "args": args, "text": text})
            messages.append({"role": "tool", "tool_name": fn["name"], "content": text})
    return {"answer": "", "calls": calls, "sources": sources, "results": results}  # out of steps


def _passage(res: dict[str, Any]) -> dict[str, Any] | None:
    """One tool result as a passage for the narrator. search_corpus results that failed
    the gate carry no evidence and are skipped."""
    try:
        d = json.loads(res["text"])
    except ValueError:
        d = {}
    if res["tool"] == "search_corpus" and not (isinstance(d, dict) and d.get("answerable")):
        return None
    srcs = sources_of(res["text"])
    args = ", ".join(f"{k}={json.dumps(v)}" for k, v in res["args"].items())
    body = d["result"] if isinstance(d, dict) and isinstance(d.get("result"), str) else res["text"]
    return {"source": srcs[0] if srcs else f"tool#{res['tool']}",
            "title": f"{res['tool']}({args})",
            "content": f"Result of {res['tool']}({args}):\n{body}",
            "similarity": 1.0, "kw_rank": 0.0, "rerank_score": 1.0}


async def gather(question: str) -> list[dict[str, Any]]:
    """Passages for a multi-step question: the results of the tool calls the model chose,
    in call order. Empty when it called nothing useful, so the caller can fall back."""
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=120) as client:
        out = await run(client, settings.llm_model, question)
    log.info("agent %s", json.dumps({"question": question,
                                     "calls": [(c["tool"], c["error"]) for c in out["calls"]]}))
    passages = [p for p in map(_passage, out["results"]) if p]
    return passages
