"""The report half of api/refresh_stats.py: no network, no files.
Run:  .venv/bin/pytest tests/test_refresh_stats.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

import refresh_stats as r  # noqa: E402


def test_ranking_orders_by_usage_as_percent() -> None:
    chaos = {"data": {"A": {"usage": 0.1}, "B": {"usage": 0.3}, "C": {}}}
    assert r.ranking(chaos) == [("B", 30.0), ("A", 10.0), ("C", 0.0)]


def test_diff_names_moves_arrivals_and_departures() -> None:
    old = [("Great Tusk", 32.9), ("Kingambit", 22.5), ("Kyurem", 14.0)]
    new = [("Great Tusk", 30.8), ("Roaring Moon", 19.3), ("Kingambit", 20.5)]
    lines = r.diff_lines(old, new, top=3)
    assert "same rank, 32.9%" in lines[0]
    assert "new to the format" in lines[1]
    assert "was #2, 22.5%" in lines[2]
    assert lines[3].strip() == "left the top 3: Kyurem"
