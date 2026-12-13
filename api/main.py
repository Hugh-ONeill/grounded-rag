"""FastAPI app: /health, /ask (streaming, cited). Wiring is done; tune the behavior."""
import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx
import psycopg
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from config import settings

import asklog
from retrieve import passes_threshold
from names import resolve_names
from router import COVERED_FORMATS, find_entity_names, out_of_scope, route
import mcp_server
import tools
import verify
from llm import condense_question
from pipeline import answer_events

REFUSAL = "I don't know based on the available sources."


def refusal(question: str, passages: list[dict], corpus: str | None) -> str:
    """What /ask says when it will not answer. When the router turned the question away
    for asking about a format the competitive data does not cover, it says which formats
    there are; it still opens as every refusal does, so anything that tells a refusal
    by its opening keeps working."""
    scope = out_of_scope(question) if settings.scope_check and corpus is None and not passages else None
    if not scope:
        return REFUSAL
    return f"{REFUSAL[:-1]}: the competitive data here covers {COVERED_FORMATS}, not {scope}."

async def _warm() -> None:
    """Load the reranker, the name tables and the embedder before the first question:
    cold, the first /ask after a restart took ~6 s instead of ~50 ms. Runs in the
    background so the server starts at once; a failure only costs the warm-up."""
    try:
        await route("What does Leftovers do?")
    except Exception as e:
        print(f"warm-up skipped: {e!r}")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    task = asyncio.create_task(_warm())
    # the MCP front door (typed tools, see mcp_server.py) needs its session manager running
    async with mcp_server.mcp.session_manager.run():
        yield
    task.cancel()


app = FastAPI(title="grounded-rag", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str
    corpus: str | None = None  # optional: scope retrieval to one corpus
    # Prior turns, oldest first. The server keeps no session state: memory is the
    # client's transcript riding along in the request, used only to condense a
    # follow-up into a standalone question before routing. This keeps /ask usable
    # as a pure knowledge tool by frontends that own their own conversation state.
    history: list[Turn] = []
    # Who is asking, when it is not a person at the page: "test", "airi", a script's
    # name. Only recorded in the question log, so that such calls can be told apart.
    tag: str | None = None


def _check_db() -> dict[str, Any]:
    """Postgres answers and holds chunks. An empty table is a failure: /ask would refuse
    everything while looking healthy."""
    with psycopg.connect(settings.database_url, connect_timeout=3) as conn:
        rows = conn.execute(
            "SELECT corpus, count(*) FROM chunks GROUP BY corpus ORDER BY corpus"
        ).fetchall()
    corpora = {name: n for name, n in rows}
    total = sum(corpora.values())
    return {"ok": total > 0, "chunks": total, "corpora": corpora}


async def _check_ollama() -> dict[str, Any]:
    """Ollama answers and has both configured models pulled."""
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=3) as client:
        r = await client.get("/api/tags")
        r.raise_for_status()
    have = {m["name"] for m in r.json().get("models", [])}
    # Ollama lists untagged pulls as "name:latest"
    want = [settings.embed_model, settings.llm_model]
    missing = [m for m in want if m not in have and f"{m}:latest" not in have]
    return {"ok": not missing, "missing_models": missing}


async def _run_check(fn: Any, *, sync: bool) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(fn) if sync else await fn()
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


@app.get("/health")
async def health() -> JSONResponse:
    """Readiness: 200 only when Postgres has chunks and Ollama has both models.

    It used to return ok unconditionally, which hid a Postgres outage while every
    /retrieve returned 500.
    """
    db, ollama = await asyncio.gather(
        _run_check(_check_db, sync=True), _run_check(_check_ollama, sync=False)
    )
    ok = db["ok"] and ollama["ok"]
    return JSONResponse(
        {"ok": ok, "postgres": db, "ollama": ollama}, status_code=200 if ok else 503
    )


@app.post("/retrieve")
async def retrieve(req: AskRequest):
    """Passages only, no generation — for clients that narrate themselves.

    An external character (an AIRI commentator, an agent) already owns a voice;
    piping /ask's Gemma narration through it would be a second LLM fighting the
    first. This returns the same routed passages and tool outputs as /ask, plus
    the gate verdict, and skips the slow part: tool questions come back in
    milliseconds. History condenses follow-ups exactly as /ask does.
    """
    clock = asklog.Stopwatch()
    question = req.question
    if req.history:
        question = await condense_question(req.question, [t.model_dump() for t in req.history])
    question = resolve_names(question)
    passages = await route(question, corpus=req.corpus)
    answerable = passes_threshold(passages)
    asklog.write(asklog.record(
        endpoint="retrieve", question=req.question, standalone=question, passages=passages,
        answerable=answerable, history_turns=len(req.history), corpus=req.corpus, tag=req.tag,
        route_ms=clock.ms(), total_ms=clock.ms()))
    return {
        "question": req.question,
        "standalone": question,
        "answerable": answerable,
        "passages": passages,
    }


@app.post("/ask")
async def ask(req: AskRequest):
    """Stream a cited answer as Server-Sent Events.

    First event (follow-ups only): the standalone rewrite of the question.
    Then: the retrieved sources (so the UI can render citation chips).
    Then: answer tokens. If retrieval is too weak, we refuse instead of hallucinating.
    Last, before `done`: `checks`, the cited sentences that the passages they cite do
    not support (see verify.check_answer). The text already sent is not changed.
    """
    clock = asklog.Stopwatch()
    question = req.question
    if req.history:
        question = await condense_question(req.question, [t.model_dump() for t in req.history])
    # the answer prompt sees the corrected name too ("Pult" -> Dragapult)
    question = resolve_names(question)
    passages = await route(question, corpus=req.corpus)
    answerable = passes_threshold(passages)
    # what the question log will say about this request; filled in as the stream goes
    # and written when it ends, also when the client goes away before the end
    logged: dict[str, Any] = {"passages": passages, "answer": "", "retried": False,
                            "checks": None, "route_ms": clock.ms()}

    def log_it() -> None:
        asklog.write(asklog.record(
            endpoint="ask", question=req.question, standalone=question,
            passages=logged["passages"], answerable=answerable, history_turns=len(req.history),
            corpus=req.corpus, tag=req.tag, answer=logged["answer"], retried=logged["retried"],
            checks=logged["checks"], route_ms=logged["route_ms"], total_ms=clock.ms()))

    async def gen():
        try:
            async for event in stream():
                yield event
        finally:
            log_it()

    async def stream():
        if question != req.question:
            yield ("event: question\n"
                   f"data: {json.dumps({'original': req.question, 'standalone': question})}\n\n")
        yield f"event: sources\ndata: {json.dumps(passages)}\n\n"
        if not answerable:
            logged["answer"] = refusal(question, passages, req.corpus)
            yield f"event: token\ndata: {json.dumps(logged['answer'])}\n\n"
            yield "event: done\ndata: {}\n\n"
            return
        parts = []
        cited = passages
        # answer from the standalone question and fresh passages only; history never
        # enters the answer prompt, so prior turns can't become uncited evidence. A
        # refusal gets one retry through the tool-calling agent (pipeline.py), which
        # replaces the sources before any answer text is shown.
        async for kind, val in answer_events(question, passages, req.corpus):
            if kind == "sources":
                cited = val
                logged["passages"], logged["retried"] = cited, True
                yield f"event: sources\ndata: {json.dumps(cited)}\n\n"
            else:
                parts.append(val)
                logged["answer"] += val
                yield f"event: token\ndata: {json.dumps(val)}\n\n"
        # answer-driven source expansion: entities the answer itself names get
        # their documents added to the cited sources (a second `sources` event;
        # the UI replaces its chips with the union)
        try:
            ents = find_entity_names("".join(parts))
            seen = {p["source"] for p in cited}
            extra = [doc for doc in tools.entity_docs(ents["pokemon"], ents["moves"])
                     if doc["source"] not in seen]
            if extra:
                yield f"event: sources\ndata: {json.dumps(cited + extra)}\n\n"
        except Exception:
            pass
        # post-answer check: every cited sentence against the passages it cites. It
        # runs after the answer is on screen and only reports; a check that fails to
        # run sends nothing.
        answer = "".join(parts)
        if settings.post_answer_check and not answer.lstrip().lower().startswith("i don't know"):
            try:
                rows = await verify.check_answer(answer, cited, question)
                logged["checks"] = {"checked": len(rows), "flagged": verify.flagged(rows)}
                yield f"event: checks\ndata: {json.dumps(logged['checks'])}\n\n"
            except Exception:
                pass
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


# MCP over Streamable HTTP at /mcp, in this process so the tools share the warmed
# reranker and connection pool. Mounted last, at the root, so every route above wins.
# Stateless JSON responses: each tool call is independent, so there are no sessions to
# keep or resume.
app.mount("/", mcp_server.mcp.streamable_http_app(
    streamable_http_path="/mcp", stateless_http=True, json_response=True))
