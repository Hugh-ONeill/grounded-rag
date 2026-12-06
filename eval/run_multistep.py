"""Score the multi-step gold questions (eval/multistep.yaml): two-hop and count/filter.

Runs each question through the same path as /ask (route, refusal gate, grounded
answer) and checks the answer against its expect groups. Reported per category.
Deliberately NOT part of run_eval or the pre-push gate: the single-pass router is
expected to fail most of these until something can chain lookups and count.

Run:  python -m eval.run_multistep            (add -v to print every answer)
"""
import argparse
import asyncio
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from llm import answer_stream  # noqa: E402
from main import REFUSAL  # noqa: E402
from retrieve import passes_threshold  # noqa: E402
from router import route  # noqa: E402


def _matches(answer: str, expect: list[list[str]]) -> list[list[str]]:
    """The expect groups the answer fails. Whole-word, case-insensitive: a bare "no"
    must not be satisfied by "know" or "not". Citation markers ("[4]") and numbered-list
    prefixes ("4. Vikavolt") are stripped first, or a count question is satisfied by
    the passage it cites or the length of a wrong list."""
    answer = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", answer)
    answer = re.sub(r"(?:^|\s)\d+\.\s", " ", answer)

    def hit(s: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(s)}(?!\w)", answer, re.I) is not None
    return [g for g in expect if not any(hit(s) for s in g)]


async def _answer(question: str) -> tuple[str, list[dict[str, Any]]]:
    passages = await route(question)
    if not passes_threshold(passages):
        return REFUSAL, passages
    return "".join([t async for t in answer_stream(question, passages)]), passages


async def main() -> None:
    ap = argparse.ArgumentParser(description="Score the multi-step gold questions.")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every answer")
    args = ap.parse_args()

    items = yaml.safe_load((Path(__file__).parent / "multistep.yaml").read_text())
    score: dict[str, list[bool]] = defaultdict(list)
    for item in items:
        answer, passages = await _answer(item["question"])
        refused = answer.strip() == REFUSAL or "don't know" in answer.lower()
        missing = item["expect"] if refused else _matches(answer, item["expect"])
        ok = not missing
        score[item["category"]].append(ok)
        if args.verbose or not ok:
            srcs = ", ".join(p["source"] for p in passages[:3])
            print(f"{'ok  ' if ok else 'MISS'} [{item['category']}] {item['question']}")
            print(f"       sources: {srcs}")
            if not ok:
                print(f"       missing: {missing}")
            print(f"       answer: {' '.join(answer.split())[:300]}")

    print("\n| Category | Score |\n|----------|-------|")
    for cat, oks in score.items():
        print(f"| {cat} | {sum(oks)}/{len(oks)} |")


if __name__ == "__main__":
    asyncio.run(main())
