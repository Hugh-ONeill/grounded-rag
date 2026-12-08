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
import re
from typing import Any

from mcp.types import CallToolResult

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
        # a missing argument arrives as a page of validation output; say it in a line
        missing = re.findall(r"^(\w+)\n\s+Field required", str(e), re.M)
        if missing:
            return (f"ERROR: {name} needs the argument(s) {', '.join(missing)}. "
                    f"Call it again with them."), True
        return f"ERROR: {e}", True
    if not isinstance(res, CallToolResult):   # a tool asking the user for input: none do
        return f"ERROR: {name} asked for input the agent cannot give.", True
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


def _render(value: Any) -> str:
    """One field of a tool result as text the narrator reads easily: a list of
    {name, percent} rows becomes "Sucker Punch 98.8%, Swords Dance 92.9%", a stats
    mapping "HP 108, Attack 130". Raw JSON made it miss values that were there (it
    answered that Great Tusk's Speed was not listed while holding {"Speed": 87})."""
    if isinstance(value, dict):
        return ", ".join(f"{k} {_render(v)}" for k, v in value.items())
    if isinstance(value, list):
        if value and all(isinstance(x, dict) for x in value):
            rows = []
            for x in value:
                name = str(x.get("name", ""))
                rest = [f"{v}%" if k in ("percent", "usage_percent") else
                        (f"#{v}" if k == "rank" else f"{k} {_render(v)}")
                        for k, v in x.items() if k != "name"]
                rows.append(" ".join([name, *rest]).strip())
            return "; ".join(rows)
        return ", ".join(map(str, value))
    return str(value)


def _passage(res: dict[str, Any]) -> dict[str, Any] | None:
    """One tool result as a passage for the narrator. search_corpus results that failed
    the gate carry no evidence and are skipped."""
    try:
        d = json.loads(res["text"])
    except ValueError:
        d = {}
    if not isinstance(d, dict):
        d = {}
    if res["tool"] == "search_corpus":
        if not d.get("answerable"):
            return None
        body = "\n\n".join(f"{p['source']}: {p['text']}" for p in d.get("passages", []))
    elif isinstance(d.get("result"), str):
        body = d["result"]
    elif d:
        body = "\n".join(f"{k.replace('_', ' ')}: {_render(v)}" for k, v in d.items()
                         if k not in ("source", "sources"))
    else:
        body = res["text"]
    srcs = sources_of(res["text"])
    args = ", ".join(f"{k}={json.dumps(v)}" for k, v in res["args"].items())
    return {"source": srcs[0] if srcs else f"tool#{res['tool']}",
            "title": f"{res['tool']}({args})",
            "content": f"Result of {res['tool']}({args}):\n{body}",
            "similarity": 1.0, "kw_rank": 0.0, "rerank_score": 1.0, "via": "agent"}


_FILL = ("Call the tool {tool} once, with arguments taken from the user's question. Always "
         "give attacker, move and defender. The attacker is the Pokemon that USES the move; "
         "the defender is the one being hit, whichever is named first (\"Can X one-shot Y "
         "with M\": X attacks; \"Is Y OHKO'd by X's M\", \"can Y survive M from X\": X "
         "attacks). A setup move the question says was used first (\"after a Swords "
         "Dance\") is a stat boost, not the move, and belongs to the attacker unless the "
         "question says the defender used it: Swords Dance is attack 2, Dragon Dance attack "
         "1 and speed 1, Nasty Plot special_attack 2. An item, nature, EV spread, burn or "
         "Tera belongs to the Pokemon it is said about. \"Max HP\" means hp 252. Leave "
         "everything the question does not mention unset.")
# the question must say so itself before a standard-set flag is honored; the model sets
# it unprompted (3 of 3 failures sampled), which silently changes the numbers
_STANDARD = re.compile(r"\bstandard\b|\btypical\b|\bregular\b|\bsmogon\b", re.I)


def _ground(args: dict[str, Any], question: str) -> None:
    """Keep the model's optional modifiers honest, in place. Rules in the prompt were not
    followed reliably (it invented an Adamant nature for "Choice Band Garchomp" and set
    standard-set flags nobody asked for), so these are enforced here:
      - a standard-set flag or a nature survives only if the question says it;
      - a named nature also means 252 EVs in the stat it raises, the convention the
        router's own parse has always used ("bold max hp Milotic" is 252 HP / 252+ Def)."""
    import tools
    q = question.lower()
    if not _STANDARD.search(question):
        args.pop("attacker_standard_set", None)
        args.pop("defender_standard_set", None)
    for side in ("attacker", "defender"):
        nature = str(args.get(f"{side}_nature") or "").strip().capitalize()
        if not nature:
            continue
        if not re.search(rf"\b{re.escape(nature.lower())}\b", q):
            args.pop(f"{side}_nature")
            continue
        up = tools.NATURE_EFFECTS.get(nature, (None, None))[0]
        if up:
            evs = dict(args.get(f"{side}_evs") or {})
            key = up.lower().replace(" ", "_")
            if not any(k.lower().replace(" ", "_") == key for k in evs):
                evs[key] = 252
            args[f"{side}_evs"] = evs


async def fill(tool: str, question: str) -> list[dict[str, Any]]:
    """One calculator call whose arguments the model reads from the question. The router
    has already decided WHICH tool applies; this replaces its word-distance guesses about
    who attacks whom, which got 13 of 48 reworded damage questions backwards while the
    eval's source check passed them. Returns the result as passages, or [] to fall back
    to the regex parse. A call the tool rejects is shown to the model once to correct."""
    spec = [t for t in await tool_specs() if t["function"]["name"] == tool]
    messages: list[dict[str, Any]] = [{"role": "system", "content": _FILL.format(tool=tool)},
                                      {"role": "user", "content": question}]
    try:
        async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=60) as client:
            for _ in range(2):
                r = await client.post("/api/chat", json={
                    "model": settings.llm_model, "tools": spec, "stream": False,
                    "think": False, "options": {"temperature": 0, "seed": 0},
                    "messages": messages})
                r.raise_for_status()
                msg = r.json()["message"]
                calls = msg.get("tool_calls") or []
                if not calls or calls[0]["function"]["name"] != tool:
                    return []
                args = dict(calls[0]["function"].get("arguments") or {})
                _ground(args, question)
                text, err = await call_tool(tool, args)
                log.info("fill %s", json.dumps({"question": question, "tool": tool,
                                                "args": args, "error": err}))
                if not err:
                    p = _passage({"tool": tool, "args": args, "text": text})
                    return [p] if p else []
                messages += [msg, {"role": "tool", "tool_name": tool, "content": text}]
    except Exception:
        return []
    return []


async def gather(question: str) -> list[dict[str, Any]]:
    """Passages for a multi-step question: the results of the tool calls the model chose,
    in call order. Empty when it called nothing useful, so the caller can fall back."""
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=120) as client:
        out = await run(client, settings.llm_model, question)
    log.info("agent %s", json.dumps({"question": question,
                                     "calls": [(c["tool"], c["error"]) for c in out["calls"]]}))
    passages = [p for p in map(_passage, out["results"]) if p]
    return passages
