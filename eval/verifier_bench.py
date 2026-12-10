"""Compare ways of checking that a cited sentence is supported by the passages it cites.

api/verify.py (the anchor check) confirms that the numbers and names in a sentence occur
in its cited passages. It cannot see a relation stated the wrong way round between
things that are all present. This bench puts that hole next to the cases the anchor
check already handles, so a candidate checker has something to catch and something to
lose.

The benchmark is built from the gold set's own answers:
  real     : every cited sentence of every gold answer, with the text it cites. These
             answers pass the eval's faithfulness and anchor rows, so a checker should
             support them
  number   : a copy with one number changed to a value in no cited passage
  entity   : a copy with one known name swapped for a known name in no cited passage
  relation : a copy that says something else with the same names and numbers: two
             Pokemon swapped in a directional statement ("X is faster than Y" -> "Y is
             faster than X"), two numbers swapped between the things they belong to
             ("Leftovers (45%), Black Glasses (23%)" -> "(23%) ... (45%)"), or a
             comparative flipped ("faster" -> "slower", "resists" -> "is weak to")
  misspelled : a copy with one known name miscopied by a letter or two ("Kingabit",
             "Garhcomp"). The result is no known name, so the anchor check has nothing
             to look up and passes it

Reported per checker: real sentences supported (higher is better), corrupted copies
passed (lower is better), and milliseconds per sentence.

Checkers:
  anchor            api/verify.py's anchor check, deterministic
  spelling          api/verify.py's miscopied-name check, deterministic (reads Postgres)
  judge             api/verify.py's judge as shipped: the narrator's model asked for
                    {"supported": true|false} per sentence
  ollama:<model>    the same prompt put to another Ollama chat model
  minicheck         Bespoke-MiniCheck through Ollama (`ollama pull bespoke-minicheck`),
                    which takes "Document: ... Claim: ..." and answers Yes or No
  lettuce           LettuceDetect (`pip install lettucedetect`), a span tagger; a
                    sentence is supported when it tags nothing in it

Run:  python -m eval.verifier_bench --build              # answer the gold set, write the bench
      python -m eval.verifier_bench --recorrupt          # keep its real sentences, redo the copies
      python -m eval.verifier_bench anchor judge minicheck ollama:qwen3.8:27b
"""
import argparse
import asyncio
import json
import random
import re
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
import verify  # noqa: E402
from config import settings  # noqa: E402

BENCH = Path("~/.cache/grounded-rag/verify/bench.json").expanduser()
NUM_CTX = 8192   # a sentence can cite several 900-character passages

Checker = Callable[[dict[str, Any]], Awaitable[bool]]
KINDS = ("real", "number", "entity", "relation", "misspelled")

# ============================================================
# BUILDING THE BENCHMARK
# ============================================================

# a statement with a direction: swapping its two sides, or flipping the word, changes
# what it claims without adding or removing a name or a number
_DIRECTIONAL = re.compile(
    r"faster|slower|outspeed|higher|lower|more|less|stronger|weaker|than|resist|weak to"
    r"|immune|effective against|damage to|OHKO|KO|counter|check|beat|switch", re.I)
_FLIPS = [("is faster than", "is slower than"), ("is slower than", "is faster than"),
          ("outspeeds", "is slower than"), ("faster", "slower"), ("slower", "faster"),
          ("higher", "lower"), ("lower", "higher"), ("resists", "is weak to"),
          ("is weak to", "resists"), ("super effective", "not very effective"),
          ("not very effective", "super effective"), ("is immune to", "is weak to")]


def _number(sentence: str, cited: str, rng: random.Random) -> str | None:
    """One number in the sentence changed to a value no cited passage is close to."""
    have = verify._numbers(cited)
    spots = list(re.finditer(r"\d+(?:\.\d+)?", sentence))
    rng.shuffle(spots)
    for m in spots:
        v = float(m.group())
        for new in (v + 7, v * 2 + 3, v + 13, v + 31):
            if all(abs(new - p) > 1 for p in have):
                text = f"{new:g}" if "." in m.group() else str(int(new))
                return sentence[:m.start()] + text + sentence[m.end():]
    return None


def _entity(sentence: str, cited: str, rng: random.Random) -> str | None:
    """One known name swapped for a known name of the same word count that is in no
    cited passage."""
    names = verify._names_in(sentence)
    if not names:
        return None
    old = rng.choice(names)
    have = verify._squash(cited) + verify._squash(sentence)
    pool = [n for n in verify._entity_names()
            if len(n.split()) == len(old.split()) and verify._squash(n) not in have]
    return sentence.replace(old, rng.choice(pool)) if pool else None


def _misspell(sentence: str, cited: str, rng: random.Random) -> str | None:
    """One known name of 6+ letters with an interior letter dropped or two swapped, so
    that what is left is not a name and is not in the cited text."""
    known = {verify._squash(n) for n in verify._entity_names()}
    for name in rng.sample(verify._names_in(sentence), k=len(verify._names_in(sentence))):
        word = max(name.split(), key=len)
        if len(word) < 6 or not word.isalpha():
            continue
        i = rng.randrange(1, len(word) - 2)
        for bad in (word[:i] + word[i + 1:], word[:i] + word[i + 1] + word[i] + word[i + 2:]):
            if bad != word and verify._squash(bad) not in known \
                    and verify._squash(bad) not in verify._squash(cited):
                return sentence.replace(word, bad, 1)
    return None


def _swap(text: str, i: int, a: str, j: int, b: str) -> str:
    """text with a (at i) and b (at j, after a) exchanged."""
    return text[:i] + b + text[i + len(a):j] + a + text[j + len(b):]


def _relation(sentence: str) -> str | None:
    """The sentence saying something else with every anchor kept. Tried in order: two
    Pokemon swapped when the sentence is directional, two numbers swapped between the
    things they are attached to, a comparative flipped."""
    import tools
    mons = tools.known_pokemon()
    names = [n for n in sorted(set(verify._names_in(sentence)), key=sentence.find)
             if n.lower() in mons]
    if len(names) >= 2 and _DIRECTIONAL.search(sentence):
        a, b = names[0], names[1]
        i, j = sentence.find(a), sentence.find(b)
        if i + len(a) <= j:
            return _swap(sentence, i, a, j, b)
    # two different numbers with a word between them: not a range ("374-561", "31 to
    # 46%"), whose two ends say the same thing in either order
    # (a number that is part of a format name, "Gen 9" or "gen9ou", is not a value)
    nums = [m for m in re.finditer(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?(?![A-Za-z])", sentence)
            if not sentence[:m.start()].endswith(("Gen ", "Generation "))]
    for x, y in zip(nums, nums[1:]):
        between = sentence[x.end():y.start()]
        if x.group() != y.group() and re.search(r"[A-Za-z]{3,}", between) \
                and not re.fullmatch(r"\W*(?:and|to|or)\W*", between):
            return _swap(sentence, x.start(), x.group(), y.start(), y.group())
    for old, new in _FLIPS:
        if re.search(rf"\b{old}\b", sentence):
            return re.sub(rf"\b{old}\b", new, sentence, count=1)
    return None


def _corrupt(real: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The real rows followed by their corrupted copies (seeded, so a rebuild matches)."""
    rng = random.Random(0)
    rows: list[dict[str, Any]] = []
    for r in real:
        base = {"question": r["question"], "cited": r["cited"]}
        rows.append({**base, "kind": "real", "sentence": r["sentence"]})
        for kind, text in (("number", _number(r["sentence"], r["cited"], rng)),
                           ("entity", _entity(r["sentence"], r["cited"], rng)),
                           ("relation", _relation(r["sentence"])),
                           ("misspelled", _misspell(r["sentence"], r["cited"], rng))):
            if text and text != r["sentence"]:
                rows.append({**base, "kind": kind, "sentence": text, "from": r["sentence"]})
    return rows


def _write(rows: list[dict[str, Any]]) -> None:
    BENCH.parent.mkdir(parents=True, exist_ok=True)
    BENCH.write_text(json.dumps(rows, indent=1))
    counts = {k: sum(r["kind"] == k for r in rows) for k in KINDS}
    print(f"wrote {len(rows)} rows to {BENCH}: {counts}")


async def build() -> None:
    """Answer every gold question that has keywords and write the benchmark rows."""
    from names import resolve_names
    from pipeline import answer_text
    from retrieve import passes_threshold
    from router import route

    gold = yaml.safe_load((Path(__file__).parent / "questions.yaml").read_text())
    real: list[dict[str, Any]] = []
    for item in gold:
        if item.get("no_answer") or item.get("history") or not item.get("expect_keywords"):
            continue
        q = resolve_names(item["question"])
        passages = await route(q, corpus=item.get("corpus"))
        if not passes_threshold(passages):
            continue
        answer, passages = await answer_text(q, passages)
        for sentence, cites in verify.sentences(answer):
            cited = "\n\n".join(passages[n - 1]["content"] for n in cites
                                if 1 <= n <= len(passages))
            if cited:
                real.append({"question": q, "cited": cited, "sentence": sentence})
    _write(_corrupt(real))


# ============================================================
# CHECKERS
# ============================================================


async def _anchor(row: dict[str, Any]) -> bool:
    return not verify.missing_anchors(row["sentence"], row["cited"] + " " + row["question"])


async def _spelling(row: dict[str, Any]) -> bool:
    return not await asyncio.to_thread(verify.misspelled, row["sentence"], row["cited"], row["question"])


def _ollama_judge(client: httpx.AsyncClient, model: str | None = None) -> Checker:
    """api/verify.py's judge: as shipped (model None), or with another Ollama model."""
    async def check(row: dict[str, Any]) -> bool:
        return await verify.judge(client, row["sentence"], row["cited"], row["question"],
                                  model=model, num_ctx=NUM_CTX if model else None)
    return check


def _minicheck(client: httpx.AsyncClient, model: str = "bespoke-minicheck") -> Checker:
    async def check(row: dict[str, Any]) -> bool:
        r = await client.post("/api/chat", json={
            "model": model, "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": NUM_CTX, "num_predict": 3},
            "messages": [{"role": "user", "content": f"Document: {row['cited']}\n"
                                                     f"Claim: {row['sentence']}"}]})
        r.raise_for_status()
        return r.json()["message"]["content"].strip().lower().startswith("yes")
    return check


def _lettuce(model: str = "KRLabsOrg/lettucedect-base-modernbert-en-v1") -> Checker:
    from lettucedetect.models.inference import HallucinationDetector  # pyright: ignore[reportMissingImports]  (optional install)
    detector = HallucinationDetector(method="transformer", model_path=model)

    async def check(row: dict[str, Any]) -> bool:
        spans = await asyncio.to_thread(
            detector.predict, context=[row["cited"]], question=row["question"],
            answer=row["sentence"], output_format="spans")
        return not spans
    return check


# ============================================================
# REPORT
# ============================================================


async def run(names: list[str], limit: int | None, save: Path | None) -> None:
    rows: list[dict[str, Any]] = json.loads(BENCH.read_text())
    if limit:
        rows = rows[:limit]
    kinds = KINDS
    counts = {k: sum(r["kind"] == k for r in rows) for k in kinds}
    print(f"{len(rows)} rows: {counts}\n")
    print("| Checker | Real supported | Number passed | Entity passed | Relation passed | Misspelled passed | ms per sentence |")
    print("|---|---|---|---|---|---|---|")
    verdicts: dict[str, list[bool]] = {}
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=300) as client:
        for name in names:
            checker = (_anchor if name == "anchor"
                       else _spelling if name == "spelling"
                       else _ollama_judge(client) if name == "judge"
                       else _minicheck(client) if name == "minicheck"
                       else _lettuce() if name == "lettuce"
                       else _ollama_judge(client, name.removeprefix("ollama:")))
            t0 = time.perf_counter()
            out = [await checker(r) for r in rows]
            ms = (time.perf_counter() - t0) * 1000 / len(rows)
            verdicts[name] = out
            cells = [f"{sum(v for v, r in zip(out, rows) if r['kind'] == k)}/{counts[k]}"
                     for k in kinds]
            print(f"| {name} | {' | '.join(cells)} | {ms:.0f} |", flush=True)
    if save:
        save.write_text(json.dumps([{**r, "verdicts": {n: verdicts[n][i] for n in names}}
                                    for i, r in enumerate(rows)], indent=1))
        print(f"\nsaved verdicts to {save}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare cited-sentence support checkers.")
    ap.add_argument("checkers", nargs="*", help="anchor, spelling, judge, minicheck, lettuce, ollama:<model>")
    ap.add_argument("--build", action="store_true", help="answer the gold set and write the bench")
    ap.add_argument("--recorrupt", action="store_true",
                    help="keep the bench's real sentences and regenerate the corrupted copies")
    ap.add_argument("--limit", type=int, help="score only the first N rows")
    ap.add_argument("--save", type=Path, help="write every verdict as JSON")
    args = ap.parse_args()
    if args.build:
        asyncio.run(build())
    elif args.recorrupt:
        _write(_corrupt([r for r in json.loads(BENCH.read_text()) if r["kind"] == "real"]))
    if args.checkers:
        asyncio.run(run(args.checkers, args.limit, args.save))


if __name__ == "__main__":
    main()
