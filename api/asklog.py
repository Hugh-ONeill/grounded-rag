"""A local log of the questions people actually ask.

Every eval question was written by us or by a model, so the evals say how well the
system answers what we thought to ask. This file records what really arrives at /ask and
/retrieve, one JSON object per line: the question, how it was routed (retrieval, a tool
or the tool-calling agent), what the refusal gate said, whether the answer was a
refusal, and what the post-answer check flagged. `python -m eval.ask_log` summarizes it.

The eval harnesses call the router and the narrator directly, not the HTTP endpoints, so
they never write here. A caller that is not a person asking (a smoke test, a script) can
say so with the request's `tag`, which is recorded and can be filtered on.

The log stays on this machine. Writing it must never cost an answer: any failure to
write is swallowed.
"""
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from config import settings


def route_kind(passages: list[dict[str, Any]]) -> str:
    """How the passages were produced: "retrieval" (corpus chunks, which carry an id),
    "agent" (gathered by the tool-calling loop) or "tool" (one routing rule's tool)."""
    if not passages:
        return "none"
    if any(p.get("filled") for p in passages):
        return "tool"   # a calculator the router picked, its arguments read by the model
    if any(p.get("via") == "agent" for p in passages):
        return "agent"
    return "retrieval" if all("id" in p for p in passages) else "tool"


def is_refusal(answer: str) -> bool:
    return answer.lstrip().lower().startswith("i don't know")


def record(*, endpoint: str, question: str, standalone: str, passages: list[dict[str, Any]],
           answerable: bool, history_turns: int = 0, corpus: str | None = None,
           tag: str | None = None, answer: str | None = None, retried: bool = False,
           checks: dict[str, Any] | None = None, route_ms: float | None = None,
           total_ms: float | None = None) -> dict[str, Any]:
    """One log line. `answer` is None for /retrieve, which writes no answer."""
    rec: dict[str, Any] = {
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
        "endpoint": endpoint,
        "tag": tag,
        "question": question,
        "standalone": standalone if standalone != question else None,
        "history_turns": history_turns,
        "corpus": corpus,
        "route": route_kind(passages),
        # for a tool or the agent, which one answered; for retrieval, the best passages
        "sources": [p.get("source") for p in passages[:3]],
        "answerable": answerable,
        "gate_score": round(max((p.get("rerank_score", 0.0) for p in passages[:3]), default=0.0), 3),
        "route_ms": None if route_ms is None else round(route_ms),
        "total_ms": None if total_ms is None else round(total_ms),
    }
    if answer is not None:
        rec["answer"] = answer.strip()
        rec["refused"] = (not answerable) or is_refusal(answer)
        rec["agent_retry"] = retried
        rec["checked"] = checks["checked"] if checks else None
        rec["flagged"] = [f["sentence"] for f in checks["flagged"]] if checks else None
    return rec


def write(rec: dict[str, Any]) -> None:
    """Append one record to settings.ask_log ("" turns the log off). Never raises."""
    if not settings.ask_log:
        return
    try:
        path = Path(settings.ask_log).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


class Stopwatch:
    """Milliseconds since it was started."""

    def __init__(self) -> None:
        self._t0 = time.perf_counter()

    def ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000
