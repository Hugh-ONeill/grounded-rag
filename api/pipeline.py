"""The answer path after routing: narrate from the passages, and when the narrator
refuses, give the tool-calling agent one try at gathering better ones.

The retry exists for multi-step questions the shape detection misses: the single pass
retrieves something on-topic, the narrator correctly says it doesn't know, and the answer
was two tool calls away. It is safe to offer because the agent only gathers; the same
narrator, with the same grounding prompt, decides again whether the new passages answer
the question. Measured 2026-12-07: of 15 no-answer questions that reach a generator
refusal, none was answered after the retry.

/ask and every eval go through here, so they cannot drift apart.
"""
from collections.abc import AsyncIterator
from typing import Any

from config import settings
from llm import answer_stream

_REFUSAL_START = "i don't know"


def _is_agent(passages: list[dict]) -> bool:
    return any(p.get("via") == "agent" for p in passages)


async def answer_events(question: str, passages: list[dict],
                        corpus: str | None = None) -> AsyncIterator[tuple[str, Any]]:
    """Yield ("token", text) for the answer, preceded by ("sources", passages) if the
    passages were replaced by an agent retry. The first few tokens are held back until
    it is clear whether the answer opens with a refusal, so a refusal that gets retried
    is never shown."""
    held = ""
    decided = False
    async for tok in answer_stream(question, passages):
        if decided:
            yield "token", tok
            continue
        held += tok
        if len(held.lstrip()) < len(_REFUSAL_START):
            continue
        decided = True
        if held.lstrip().lower().startswith(_REFUSAL_START) and settings.multistep_agent \
                and corpus is None and not _is_agent(passages):
            import agent  # deferred: agent -> mcp_server -> router
            gathered = await agent.gather(question)
            if gathered:
                yield "sources", gathered
                async for t in answer_stream(question, gathered):
                    yield "token", t
                return
        yield "token", held
    if not decided and held:
        yield "token", held


async def answer_text(question: str, passages: list[dict],
                      corpus: str | None = None) -> tuple[str, list[dict]]:
    """The whole answer and the passages it was finally written from."""
    parts: list[str] = []
    async for kind, val in answer_events(question, passages, corpus):
        if kind == "sources":
            passages = val
        else:
            parts.append(val)
    return "".join(parts), passages
