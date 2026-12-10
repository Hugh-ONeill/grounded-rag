"""Score the multi-step gold questions (eval/multistep.yaml): two-hop and count/filter.

Runs each question through the same path as /ask (route, refusal gate, grounded
answer) and checks the answer against its expect groups. Reported per category, for
the originals and for their frozen paraphrases (multistep_paraphrases.yaml, generated
unread before the multi-step shape rules were written, so they test those rules out of
sample). Deliberately NOT part of run_eval or the pre-push gate.
Set MULTISTEP_AGENT=false to see the single-pass router alone (0/23 on the originals).

Run:  python -m eval.run_multistep            (add -v to print every answer)
"""
import argparse
import asyncio
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from pipeline import answer_text  # noqa: E402
from main import REFUSAL  # noqa: E402
from retrieve import passes_threshold  # noqa: E402
from router import route  # noqa: E402
from eval import derived  # noqa: E402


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
    return await answer_text(question, passages)


async def main() -> None:
    ap = argparse.ArgumentParser(description="Score the multi-step gold questions.")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every answer")
    args = ap.parse_args()

    here = Path(__file__).parent
    items = derived.load(here / "multistep.yaml")   # the entities are computed from the data
    pfile = here / "multistep_paraphrases.yaml"
    # per original: [(paraphrase, its expect groups)]; see the header of that file for
    # which paraphrases carry their own expectation
    paras: dict[str, list[tuple[str, Any]]] = {}
    for e in (derived.load(pfile) if pfile.exists() else []):
        paras[e["question"]] = [
            (p["question"], p["expect"]) if isinstance(p, dict) else (p, e.get("expect"))
            for p in e["paraphrases"]]
    score: dict[str, list[bool]] = defaultdict(list)
    para_score: dict[str, list[bool]] = defaultdict(list)
    stale = 0
    for item in items:
        # the data moved the entity this question is about, so its hand-written verdict
        # words may no longer be the right answer: say so, and score nothing
        why = derived.stale(item)
        if why:
            stale += 1
            print(f"STALE [{item['category']}] {item['question']}\n       {why}; re-read the "
                  f"verdict in multistep.yaml (and its paraphrases) and update verdict_for")
            continue
        cases = [(item["question"], None), *paras.get(item["question"], [])]
        for i, (q, own) in enumerate(cases):
            expect = own or item["expect"]
            answer, passages = await _answer(q)
            refused = answer.strip() == REFUSAL or "don't know" in answer.lower()
            missing = expect if refused else _matches(answer, expect)
            # reject: phrases a correct answer cannot contain. Keywords alone pass an answer
            # that says "resists" inside "does not state whether it resists".
            said = [r for r in item.get("reject", []) if not _matches(answer, [[r]])]
            if said and not refused:
                missing = [*missing, [f"must not say: {r}" for r in said]]
            ok = not missing
            (para_score if i else score)[item["category"]].append(ok)
            if args.verbose or not ok:
                srcs = ", ".join(p["source"] for p in passages[:3])
                print(f"{'ok  ' if ok else 'MISS'} [{item['category']}{' para' if i else ''}] {q}")
                print(f"       sources: {srcs}")
                if not ok:
                    print(f"       missing: {missing}")
                print(f"       answer: {' '.join(answer.split())[:300]}")

    print("\n| Category | Originals | Paraphrases |\n|----------|-----------|-------------|")
    for cat, oks in score.items():
        po = para_score.get(cat, [])
        print(f"| {cat} | {sum(oks)}/{len(oks)} | {sum(po)}/{len(po)} |")
    allp = [x for v in para_score.values() for x in v]
    allo = [x for v in score.values() for x in v]
    print(f"| all | {sum(allo)}/{len(allo)} | {sum(allp)}/{len(allp)} |")
    if stale:
        print(f"\n{stale} question(s) not scored: the usage data no longer gives the entity "
              f"their verdict was written for (listed above as STALE).")


if __name__ == "__main__":
    asyncio.run(main())
