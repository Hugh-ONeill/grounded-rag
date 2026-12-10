"""Summarize the question log (api/asklog.py): what people asked and how it went.

Shows how the questions were routed, how many were refused and by which layer, what the
post-answer check flagged, and the questions themselves for the cases worth reading.
Calls tagged by their sender (smoke tests, scripts) are left out unless asked for.

Run:  python -m eval.ask_log [--days N] [--tag TAG | --all] [--list]
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from config import settings  # noqa: E402


def load(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue   # a line cut short by a crash
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize the question log.")
    ap.add_argument("--days", type=int, help="only the last N days")
    ap.add_argument("--tag", help="only calls with this tag")
    ap.add_argument("--all", action="store_true", help="include tagged calls (tests, scripts)")
    ap.add_argument("--list", action="store_true", help="print every question, not only the notable ones")
    args = ap.parse_args()

    path = Path(settings.ask_log).expanduser()
    if not settings.ask_log or not path.exists():
        sys.exit(f"no question log at {path or '(turned off)'}")
    rows = load(path)
    if args.days:
        since = (datetime.now().astimezone() - timedelta(days=args.days)).isoformat()
        rows = [r for r in rows if r.get("ts", "") >= since]
    tagged = sum(bool(r.get("tag")) for r in rows)
    if args.tag:
        rows = [r for r in rows if r.get("tag") == args.tag]
    elif not args.all:
        rows = [r for r in rows if not r.get("tag")]
    asks = [r for r in rows if r.get("endpoint") == "ask"]
    print(f"{len(rows)} questions ({len(asks)} to /ask, {len(rows) - len(asks)} to /retrieve)"
          + ("" if args.all or args.tag else f"; {tagged} tagged calls left out"))
    if not rows:
        return

    routes = Counter(r.get("route") for r in rows)
    print("\n| Route | Questions | Share |\n|---|---|---|")
    for route, n in routes.most_common():
        print(f"| {route} | {n} | {n / len(rows):.0%} |")

    if asks:
        gate = [r for r in asks if not r.get("answerable")]
        narrator = [r for r in asks if r.get("answerable") and r.get("refused")]
        flagged = [r for r in asks if r.get("flagged")]
        retried = sum(bool(r.get("agent_retry")) for r in asks)
        total = sorted(r["total_ms"] for r in asks if r.get("total_ms") is not None)
        print(f"\n/ask: refused by the gate {len(gate)}, by the narrator {len(narrator)}; "
              f"agent retries {retried}; answers with a flagged sentence {len(flagged)}"
              + (f"; median {total[len(total) // 2] / 1000:.1f} s" if total else ""))
        for title, group in (("Refused by the gate", gate), ("Refused by the narrator", narrator),
                             ("Answers with a sentence the check could not confirm", flagged)):
            if group:
                print(f"\n{title}:")
                for r in group:
                    print(f"  {r['ts'][:16]}  [{r.get('route')}] {r['question']}")
                    for s in r.get("flagged") or []:
                        print(f"      not confirmed: {s[:160]}")
    if args.list:
        print("\nEvery question:")
        for r in rows:
            print(f"  {r['ts'][:16]}  [{r.get('endpoint')}/{r.get('route')}] {r['question']}")


if __name__ == "__main__":
    main()
