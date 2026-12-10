"""The question log (api/asklog.py): what one line says, and that writing it cannot fail
a request. No database, GPU or Ollama.
Run:  .venv/bin/pytest tests/test_asklog.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

import asklog  # noqa: E402
from config import settings  # noqa: E402

CHUNK = {"id": 7, "source": "item#Leftovers", "content": "...", "rerank_score": 0.91}
TOOL = {"source": "tool#damage_calc", "content": "...", "rerank_score": 1.0}
AGENT = {"source": "gen9ou_chaos#usage_rankings", "content": "...", "rerank_score": 1.0, "via": "agent"}


def test_route_kind_tells_retrieval_a_tool_and_the_agent_apart() -> None:
    assert asklog.route_kind([CHUNK, {**CHUNK, "id": 8}]) == "retrieval"
    assert asklog.route_kind([TOOL]) == "tool"
    assert asklog.route_kind([TOOL, CHUNK]) == "tool"          # a tool that adds corpus passages
    assert asklog.route_kind([AGENT, TOOL]) == "agent"
    # a calculator with model-read arguments has the agent's passage shape but is one tool
    assert asklog.route_kind([{**TOOL, "via": "agent", "filled": True}]) == "tool"
    assert asklog.route_kind([]) == "none"


def test_an_answered_question() -> None:
    rec = asklog.record(endpoint="ask", question="What does Lefties do?",
                        standalone="What does Leftovers do?", passages=[CHUNK], answerable=True,
                        answer=" Leftovers restores 1/16 of maximum HP each turn [1]. ",
                        checks={"checked": 1, "flagged": []}, route_ms=61.4, total_ms=1203.9, tag="test")
    assert rec["route"] == "retrieval" and rec["sources"] == ["item#Leftovers"]
    assert rec["standalone"] == "What does Leftovers do?" and rec["gate_score"] == 0.91
    assert rec["refused"] is False and rec["checked"] == 1 and rec["flagged"] == []
    assert rec["answer"].startswith("Leftovers") and rec["route_ms"] == 61 and rec["tag"] == "test"
    json.dumps(rec)   # one JSON line


def test_refusals_by_the_gate_and_by_the_narrator_both_count() -> None:
    by_gate = asklog.record(endpoint="ask", question="q", standalone="q", passages=[{**CHUNK, "rerank_score": 0.01}],
                            answerable=False, answer="I don't know based on the available sources.")
    by_narrator = asklog.record(endpoint="ask", question="q", standalone="q", passages=[CHUNK],
                                answerable=True, answer="I don't know based on the available sources.")
    assert by_gate["refused"] and by_narrator["refused"]
    assert by_gate["standalone"] is None                       # only kept when it differs
    assert by_gate["checked"] is None and by_gate["flagged"] is None


def test_retrieve_writes_no_answer_fields() -> None:
    rec = asklog.record(endpoint="retrieve", question="q", standalone="q", passages=[TOOL], answerable=True)
    assert "answer" not in rec and "refused" not in rec and rec["route"] == "tool"


def test_write_appends_creates_the_folder_and_can_be_turned_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "state" / "ask.jsonl"
    monkeypatch.setattr(settings, "ask_log", str(log))
    asklog.write({"question": "one"})
    asklog.write({"question": "two é"})
    assert [json.loads(line)["question"] for line in log.read_text().splitlines()] == ["one", "two é"]
    monkeypatch.setattr(settings, "ask_log", "")
    asklog.write({"question": "three"})
    assert len(log.read_text().splitlines()) == 2


def test_a_log_that_cannot_be_written_costs_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocked = tmp_path / "a-file"
    blocked.write_text("not a folder")
    monkeypatch.setattr(settings, "ask_log", str(blocked / "ask.jsonl"))
    asklog.write({"question": "lost, quietly"})                # must not raise
