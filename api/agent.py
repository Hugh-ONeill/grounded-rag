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
from llm import options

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
            "think": False, "options": options()})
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


_FILL = ("Call the tool {tool} once, with arguments taken from the user's question. {rules}")
# the same rules, for the schema-constrained path (settings.fill_schema): the model
# writes the arguments as a JSON object instead of a tool call
_FILL_JSON = ("Give the arguments for the calculator {tool} as one JSON object, taken from "
              "the user's question. {rules}\n\nThe arguments:\n{arguments}")
_FILL_RULES = ("Always "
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


# stat stages that only matter on the side dealing the damage, and the ones that leave
# the damage a Pokemon takes unchanged
_OFFENSIVE_STAGES = {"attack", "special_attack"}
_NOT_DEFENSIVE = _OFFENSIVE_STAGES | {"speed"}
_USED = (r"(?:after|following|with|behind|having used|(?:that|which|who) (?:has |had )?used"
         r"|has used|had used|used|uses|using|sets? up(?: with)?)")


def _boost_is_the_defenders(question: str, defender: str) -> bool:
    """Whether the question's own words put a stat boost on the defender: "+2 Kingambit",
    "Kingambit at +2", "Kingambit's Swords Dance", "Swords Dance Kingambit", "a Swords
    Dance from Kingambit", "Kingambit after a Swords Dance". A setup phrase that hangs
    free of any name ("After a Swords Dance, does Kingambit get OHKO'd by ...") does not."""
    from router import _SETUP   # deferred, as the module's other router imports are
    if not defender:
        return False
    d = re.escape(defender.lower())
    setup = "(?:" + "|".join(re.escape(k) for k in _SETUP) + ")"
    stat = r"(?:attack |atk |special attack |spa )?"
    return bool(re.search(
        rf"\+[1-6] {stat}{d}\b"
        rf"|\b{d} (?:at|with|holding|having) \+[1-6]\b"
        rf"|\b{d}['\u2019]s (?:own )?{setup}\b"
        rf"|\b{setup}(?:d|ed)? (?:from |by )?{d}\b"
        rf"|\b{d} {_USED} (?:a |an |one |two |its |its own |[1-6] )?{setup}\b",
        " ".join(question.lower().split())))


def _stage(key: str) -> str:
    return key.lower().replace(" ", "_")


def _boost_to_attacker(args: dict[str, Any], question: str) -> None:
    """Give the defender's stat boosts to the attacker when, where the model put them,
    they change nothing (see _ground): only attacking stats and Speed are boosted, the
    attacker has no attacking boost of its own, and the question does not say the boost
    is the defender's. A boost that raises a defense stays (a Bulk Up or a Calm Mind on
    the defender is a reading that changes the result), and so does anything against
    Foul Play, the one move that reads the target's Attack."""
    theirs = {k: v for k, v in (args.get("defender_boosts") or {}).items() if v}
    stages = {_stage(k) for k in theirs}
    if not stages & _OFFENSIVE_STAGES or not stages <= _NOT_DEFENSIVE:
        return
    mine = dict(args.get("attacker_boosts") or {})
    if any(_stage(k) in _OFFENSIVE_STAGES and v for k, v in mine.items()):
        return
    if str(args.get("move") or "").strip().lower() == "foul play":
        return
    if _boost_is_the_defenders(question, str(args.get("defender") or "")):
        return
    args["attacker_boosts"] = {**mine, **theirs}
    args.pop("defender_boosts", None)


def _ground(args: dict[str, Any], question: str) -> None:
    """Keep the model's optional modifiers honest, in place. Rules in the prompt were not
    followed reliably (it invented an Adamant nature for "Choice Band Garchomp" and set
    standard-set flags nobody asked for), so these are enforced here:
      - a standard-set flag or a nature survives only if the question says it;
      - a named nature also means 252 EVs in the stat it raises, the convention the
        router's own parse has always used ("bold max hp Milotic" is 252 HP / 252+ Def);
      - an Attack or Special Attack boost the model put on the defender goes to the
        attacker (_boost_to_attacker), unless the question itself gives it to the
        defender. The defender's attacking stats do not enter the calculation, so the
        only reading in which "after a Swords Dance" matters is that the attacker used
        it, which is also what the router's own parse assumes. "After a Swords Dance,
        does Kingambit get OHKO'd by Dragonite's Earthquake?" was computed unboosted."""
    import tools
    q = question.lower()
    _boost_to_attacker(args, question)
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


_STAT_KEYS = ("hp", "attack", "defense", "special_attack", "special_defense", "speed")


def _strict(schema: dict[str, Any]) -> dict[str, Any]:
    """A tool's input schema tightened for constrained decoding. Stat maps (any key, an
    integer value) become objects with the six stat names and nothing else, so a key with
    a space or an unknown stat cannot be written; titles and defaults are dropped."""
    props: dict[str, Any] = {}
    for name, spec in schema["properties"].items():
        if spec.get("type") == "object" and "additionalProperties" in spec:
            props[name] = {"type": "object", "additionalProperties": False,
                           "properties": {k: {"type": "integer"} for k in _STAT_KEYS}}
        else:
            props[name] = {k: v for k, v in spec.items() if k in ("type", "enum")}
    return {"type": "object", "properties": props, "additionalProperties": False,
            "required": list(schema.get("required", []))}


def _argument_lines(schema: dict[str, Any]) -> str:
    """The tool's arguments as text for the prompt: `format` constrains what the model
    can write but does not show it the schema."""
    return "\n".join(f"- {name} ({spec.get('type', 'value')}): {spec.get('description', '')}"
                     for name, spec in schema["properties"].items())


def _unset_defaults(args: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Constrained output tends to spell out every optional argument ("attacker_item":
    "", "attacker_evs": {"hp": 0, ...}). Drop the ones left at their default, so the
    call reads, logs and cites like the tool call it replaces."""
    out: dict[str, Any] = {}
    for name, value in args.items():
        spec = schema["properties"].get(name, {})
        if isinstance(value, dict):
            value = {k: v for k, v in value.items() if v}
        if name in schema.get("required", []):
            out[name] = value
        elif "default" in spec:
            if value != spec["default"]:
                out[name] = value
        elif value not in ("", {}, None):
            out[name] = value
    return out


async def fill(tool: str, question: str) -> list[dict[str, Any]]:
    """One calculator call whose arguments the model reads from the question. The router
    has already decided WHICH tool applies; this replaces its word-distance guesses about
    who attacks whom, which got 13 of 48 reworded damage questions backwards while the
    eval's source check passed them. Returns the result as passages, or [] to fall back
    to the regex parse. A call the tool rejects is shown to the model once to correct.

    Two ways to get the arguments out of the model. A native tool call is tried first.
    When that yields nothing (Gemma emits a malformed call now and then, which Ollama
    answers with HTTP 500), the model is asked again for a JSON object decoded under the
    tool's own schema (Ollama's `format`), which cannot be malformed, miss a required
    argument or carry a stat key that does not exist. Measured 2026-12-09 on the 16 gold
    calculator questions and their 48 paraphrases: both compute the same thing (47 of 48
    paraphrases match their original either way), the tool call fills 63 of 64 at a
    median 0.6 s, the schema path 64 of 64 at 1.5 s, because constrained output spells
    out every optional argument. So the schema path is the fallback, not the default;
    settings.fill_schema makes it the only path."""
    spec = [t for t in await tool_specs() if t["function"]["name"] == tool]
    if not spec:
        return []
    for use_schema in ([True] if settings.fill_schema else [False, True]):
        passages = await _fill(tool, spec, question, use_schema)
        if passages:
            return passages
    return []


async def _fill(tool: str, spec: list[dict[str, Any]], question: str,
                use_schema: bool) -> list[dict[str, Any]]:
    """One attempt at fill() by one of its two paths; [] when it produced no result."""
    schema: dict[str, Any] = spec[0]["function"]["parameters"]
    system = (_FILL_JSON.format(tool=tool, rules=_FILL_RULES, arguments=_argument_lines(schema))
              if use_schema else _FILL.format(tool=tool, rules=_FILL_RULES))
    messages: list[dict[str, Any]] = [{"role": "system", "content": system},
                                      {"role": "user", "content": question}]
    how: dict[str, Any] = {"format": _strict(schema)} if use_schema else {"tools": spec}
    try:
        async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=60) as client:
            for _ in range(2):
                r = await client.post("/api/chat", json={
                    "model": settings.llm_model, **how, "stream": False,
                    "think": False, "options": options(),
                    "messages": messages})
                r.raise_for_status()
                msg = r.json()["message"]
                if use_schema:
                    try:
                        args = json.loads(msg.get("content") or "")
                    except ValueError:
                        return []
                    if not isinstance(args, dict):
                        return []
                    args = _unset_defaults(args, schema)
                else:
                    calls = msg.get("tool_calls") or []
                    if not calls or calls[0]["function"]["name"] != tool:
                        return []
                    args = dict(calls[0]["function"].get("arguments") or {})
                _ground(args, question)
                text, err = await call_tool(tool, args)
                log.info("fill %s", json.dumps({"question": question, "tool": tool, "args": args,
                                                "error": err, "path": "schema" if use_schema else "tool call"}))
                if not err:
                    p = _passage({"tool": tool, "args": args, "text": text})
                    if p:
                        # one tool the router chose, with arguments the model read: not
                        # the gathering loop, though it shares the passage shape
                        p["filled"] = True
                    return [p] if p else []
                if use_schema:
                    messages += [{"role": "assistant", "content": msg.get("content") or ""},
                                 {"role": "user", "content":
                                  f"The calculator rejected those arguments: {text} "
                                  f"Give the corrected JSON object."}]
                else:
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
