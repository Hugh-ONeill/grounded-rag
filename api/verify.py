"""Does a cited passage contain what the sentence citing it claims?

The grounded generator is the system's real refusal layer (see min_rerank_score in
config.py), and the citation check only confirms that "[2]" points at a passage that
exists. This checks the next thing: every number and every known Pokemon, move, item or
ability name in a sentence must occur in a passage that sentence cites.

Deterministic on purpose. Entailment models were measured first (2026-12-07, 323 cited
sentences from real answers plus corrupted copies): nli-deberta-v3-small and -base
supported only 75-80% of the real sentences (they cannot read "Commonly held items:
airballoon (44%)" as "its most common item is Air Balloon") and still passed 22-24% of
sentences whose entity had been swapped. This check supported 321 of 323 real sentences,
passed 0% of entity swaps and 6% of number swaps (a changed number that happens to occur
in the passage). Its two flags were one formatting difference, since fixed, and one real
slip: an answer opening "In Gen 9 OU" on a move fact whose passages name no format.

What it cannot see: a relation stated wrongly between things that are all present ("X is
faster than Y" when the passage says the reverse). That is what the judge below is for.

The judge is the narrator's own model asked one constrained question per cited sentence.
Measured 2026-12-09 on eval/verifier_bench.py (237 real cited sentences and their
corrupted copies): it supports 235 of the real ones and rejects 44 of 46 copies whose
relation was reversed with every name and number kept, all of which the anchor check
passes. Bespoke-MiniCheck 7B turned away 20 real sentences and LettuceDetect passed a
third of the plain corruptions, so the purpose-built checkers lost to it. The two checks
are run together: the anchor check catches every swapped name and number, at no cost, and
the judge catches what is left.
"""
import json
import re
from collections.abc import Awaitable, Callable
from functools import lru_cache
from typing import Any

import httpx

import names
from config import settings
from llm import options

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_FRACTIONS = str.maketrans({"¼": "1/4", "½": "1/2", "¾": "3/4", "⅛": "1/8", "⅓": "1/3",
                            "⅔": "2/3", "⅙": "1/6", "⅕": "1/5", "×": "x"})


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@lru_cache(maxsize=1)
def _entity_names() -> list[str]:
    """Display names of every known Pokemon, move, item and ability, longest first.
    Names of 3 letters or fewer are skipped: too many are also ordinary tokens."""
    v = names._vocab()
    return sorted({n for bucket in v.values() for n in bucket.values() if len(n) > 3},
                  key=len, reverse=True)


def sentences(answer: str) -> list[tuple[str, list[int]]]:
    """(sentence without its citation markers, the passage numbers it cites), in order."""
    out = []
    # split on sentence ends and line breaks; "1/16" and "44.6%" stay whole
    for raw in re.split(r"(?<=[.!?])\s+(?=[A-Z*\-\[])|\n+", answer.strip()):
        cites = [int(n) for g in _CITE.findall(raw) for n in g.split(",")]
        text = re.sub(r"\s+", " ", _CITE.sub("", raw)).replace("**", "").strip(" *-•:")
        text = re.sub(r"\s+([.,;:])", r"\1", text)
        if len(text) >= 8:
            out.append((text, cites))
    return out


def _numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text.translate(_FRACTIONS).replace(",", ""))]


def _names_in(text: str) -> list[str]:
    """Known names in the text, case-sensitively (the move is "Rest", not "the rest"),
    longest first so "Great Tusk" is not also read as a shorter name inside it."""
    found = []
    for n in _entity_names():
        pat = rf"(?<!\w){re.escape(n)}(?!\w)"
        if re.search(pat, text):
            found.append(n)
            text = re.sub(pat, " ", text)
    return found


def missing_anchors(sentence: str, cited_text: str) -> list[str]:
    """The numbers and names in the sentence that occur in none of its cited text. A
    whole number matches a passage value it rounds from (45 for 44.6)."""
    have = _squash(cited_text.translate(_FRACTIONS))
    have_nums = _numbers(cited_text)
    out = [n for n in _names_in(sentence) if _squash(n) not in have]
    for v in _numbers(sentence):
        tol = 0.5 if v == int(v) else 0.05
        if not any(abs(v - p) <= tol for p in have_nums):
            out.append(f"{v:g}")
    return out


def check(answer: str, passages: list[dict], question: str = "") -> list[dict[str, Any]]:
    """Per cited sentence: its text, the passages it cites and the anchors (numbers,
    names) found in none of them. Anchors the question itself supplies are not flagged
    ("after a Swords Dance" reaches the calc tool as +2, so no passage names the move).
    Sentences with no citation are not checked here; the citation check covers an answer
    that cites nothing."""
    rows = []
    for text, cites in sentences(answer):
        cited = " ".join(passages[n - 1]["content"] for n in cites if 1 <= n <= len(passages))
        if cited:
            rows.append({"sentence": text, "cites": cites,
                         "missing": missing_anchors(text, cited + " " + question)})
    return rows


# ============================================================
# MISSPELLED NAMES
# ============================================================

# A name the narrator copies wrongly is in no table of known names, so the anchor check
# has nothing to look up: "Ursuna-B" for the passage's "Ursaluna-B" passed every check
# (2026-12-09). The passage itself is the reference here: a capitalized word in the
# sentence that is not in the cited text, is not a word the corpus uses anywhere, and is
# one or two edits from exactly one capitalized word that IS in the cited text.
_WORD = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’-]*[A-Za-zÀ-ÿ]")


def _capitalized(text: str) -> dict[str, str]:
    """Folded -> as written, for the capitalized words of 5+ letters in the text."""
    out: dict[str, str] = {}
    for w in _WORD.findall(text):
        w = re.sub(r"['’]s$", "", w)
        if len(w) >= 5 and w[0].isupper():
            out.setdefault(names._fold(w), w)
    return out


def misspelled(sentence: str, cited_text: str, question: str = "") -> list[tuple[str, str]]:
    """(as written, as the cited passage has it) for each name in the sentence that
    looks like a miscopy of one in the passages it cites. Reads Postgres for the
    corpus-presence test, as name repair does."""
    theirs = _capitalized(cited_text + " " + question)
    have = {names._fold(w) for w in re.findall(r"[A-Za-zÀ-ÿ'’-]+", cited_text + " " + question)}
    cands = {f: w for f, w in _capitalized(sentence).items()
             if f not in have and f not in theirs}
    if not cands or not theirs:
        return []
    # a word the corpus uses is a word, not a miscopy; a hyphenated one counts as used
    # only if every part is ("ursuna-b": "ursuna" is nowhere)
    parts = {f: [p for p in f.replace("’", "'").split("-") if len(p) >= 4] or [f] for f in cands}
    absent = names._absent(sorted({p for ps in parts.values() for p in ps}))
    out: list[tuple[str, str]] = []
    for f, written in cands.items():
        if not any(p in absent for p in parts[f]):
            continue
        near = [w for g, w in theirs.items()
                if g != f + "s" and f != g + "s"          # a plural is not a miscopy
                and names._osa(f, g, 2) <= min(2, max(1, len(g) // 4))]
        if len(near) == 1:
            out.append((written, near[0]))
    return out


# ============================================================
# THE JUDGE
# ============================================================

JUDGE_SYSTEM = """You check one sentence from an answer against the source passages it cites. Decide whether the passages support what the sentence states: every name, every number and the relation between them (who is faster, what resists what, which value belongs to which thing). The sentence may reword the passages.

The answer was written for the question given. A way of referring to something that the sentence takes from the question ("its top counter", "the most used Pokemon") needs no support of its own; judge what the sentence says about it.

It is not supported if it states something the passages do not say, or say differently, or if it contradicts itself.

Reply as JSON: {"supported": true} or {"supported": false}."""
JUDGE_SCHEMA: dict[str, Any] = {"type": "object", "required": ["supported"],
                                "properties": {"supported": {"type": "boolean"}}}

Judge = Callable[[httpx.AsyncClient, str, str, str], Awaitable[bool]]


async def judge(client: httpx.AsyncClient, sentence: str, cited: str, question: str = "",
                model: str | None = None, num_ctx: int | None = None) -> bool:
    """Whether the cited text supports the sentence, by the narrator's model (or `model`).
    Decoded under JUDGE_SCHEMA, so the reply is always one boolean. The options are the
    narrator's own, context window included, so asking does not reload the model."""
    r = await client.post("/api/chat", json={
        "model": model or settings.llm_model, "stream": False, "think": False,
        "format": JUDGE_SCHEMA,
        "options": options(**({"num_ctx": num_ctx} if num_ctx else {})),
        "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                     {"role": "user", "content": f"Question: {question}\n\nPassages:\n{cited}\n\n"
                                                 f"Sentence: {sentence}"}]})
    r.raise_for_status()
    return bool(json.loads(r.json()["message"]["content"]).get("supported"))


async def check_answer(answer: str, passages: list[dict], question: str = "",
                       judge_fn: Judge | None = None) -> list[dict[str, Any]]:
    """check(), plus for each cited sentence the names it miscopied ("misspelled":
    (written, meant) pairs) and the judge's verdict ("supported": True, False, or None
    when the judge could not be asked). A judge or a database that is down must never
    cost an answer, so their failure is "unknown" and "none found", not "unsupported"."""
    rows = check(answer, passages, question)
    if not rows:
        return rows
    ask = judge_fn or judge
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=60) as client:
        for row in rows:
            cited = "\n\n".join(passages[n - 1]["content"] for n in row["cites"]
                                if 1 <= n <= len(passages))
            try:
                row["misspelled"] = misspelled(row["sentence"], cited, question)
            except Exception:
                row["misspelled"] = []
            try:
                row["supported"] = await ask(client, row["sentence"], cited, question)
            except Exception:
                row["supported"] = None
    return rows


def flagged(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The sentences a reader should be told about: an anchor is missing from the cited
    passages, a name is miscopied, or the judge found the sentence unsupported."""
    return [r for r in rows
            if r["missing"] or r.get("misspelled") or r.get("supported") is False]
