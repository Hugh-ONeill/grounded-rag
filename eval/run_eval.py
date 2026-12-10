"""Evaluation harness — the section recruiters remember.

Measures, over a set of gold questions:
  - retrieval hit-rate@k : did the right source make it into the top-k?
  - faithfulness proxy   : does the answer contain the expected keywords?
  - refusal precision    : on no-answer questions, did we correctly say "I don't know"?
  - follow-up hit-rate   : items with `history` are condensed to a standalone question
                           first (the conversational-memory path), then scored on
                           retrieval separately so single-turn numbers stay comparable
  - ungrounded entities  : known Pokemon/move names the answer mentions that appear in
                           NO retrieved passage — knowledge leakage the keyword proxy
                           can't see (the model decorating answers from world knowledge)
  - citation validity    : every [n] marker in a generated answer points at a passage that
                           was actually supplied, and every non-refusal answer carries at
                           least one. Checks the markers exist and resolve, not that the
                           cited passage supports the claim
  - paraphrase hit-rate  : frozen rewordings of each gold question (eval/paraphrases.yaml,
                           see gen_paraphrases.py) must land on the same expect_source, or
                           still be refused for no-answer originals — phrasing robustness,
                           scored separately so the canonical-phrasing rows stay comparable
  - gold rank            : where the gold source sits in the final passage list, as MRR and
                           as how often it is first, for questions answered by retrieval.
                           Hit-rate@k is all-or-nothing and sits at 100%, so it cannot show
                           a ranking change that stays inside the top k; this row can.
                           Report only, not gating
  - miscopied names      : names in a cited sentence that are a letter or two off a name
                           in the passages it cites and occur nowhere in the corpus
                           ("Ursuna-B" for "Ursaluna-B"). The anchor check only looks up
                           known names, so a miscopy passes it. Gating at zero. A slip
                           the narrator is known to make on one question can be accepted
                           there by name (`accept_miscopied`), and is reported apart
  - judge support        : the same cited sentences put to verify.judge, the narrator's
                           own model asked whether the cited passages support the
                           sentence. It sees what the anchor check cannot: a relation
                           stated the wrong way round with every name and number present.
                           Report only: a judge is a model, and one disagreement should
                           be read, not fail a push
  - gate on answerable   : how many answerable questions and paraphrases /ask's refusal
                           gate would turn away. The rows above score the passages and
                           then call the narrator directly, which /ask only does once
                           retrieve.passes_threshold agrees; a paraphrase can therefore
                           count as a hit here and be refused in production. Report only

Run:  python -m eval.run_eval
Then paste the printed table into the README's Evaluation section.
Exits nonzero on any miss in the strict signals: retrieval, follow-up, and paraphrase
(deterministic routing) plus refusal and ungrounded-entity leaks (generation-touched, but
each miss is a hard grounding failure worth stopping for), and faithfulness and citation
validity. Generation decodes at temperature 0 with a fixed seed (see api/llm.py), so the
generation-side rows no longer wobble with sampling and every row gates at a flat 100%.
"""
import asyncio
import re
import sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from retrieve import passes_threshold
from router import route, find_entity_names   # noqa: E402
from llm import condense_question    # noqa: E402
from pipeline import answer_text    # noqa: E402
from names import resolve_names    # noqa: E402
import verify    # noqa: E402
from eval import derived    # noqa: E402


# A match must end on a segment boundary. The substring rule exists so
# "bulbapedia#Kingambit" matches "bulbapedia#Kingambit (Pokémon) § Biology", but a bare
# prefix also swallows form and regional variants: "pokedex#Snorlax" silently matched
# "pokedex#Snorlax-Gmax", and 3 of the 4 Sleeping-Pokemon queries were scoring a hit on
# the Gigantamax page while the base species page never entered the top-k. The answers
# were still right (both docs carry the genus), which is exactly why it went unnoticed.
# Requiring the next character to start a new segment keeps the intended prefix matches
# (audited: 309 clean hits and 13 clean-and-suffixed hits are unaffected) and forces a
# gold entry to say out loud when a variant form is an acceptable source.
_SEGMENT_CONTINUES = re.compile(r"[-\w]")


def _src_hit(item, passages) -> bool:
    """expect_source may be one substring or an any-of list: "how do I deal with
    Kingambit?" is answered equally well by the chaos checks data or the Smogon
    analysis prose, and pinning one of them makes paraphrase misses meaningless.
    The substring must land on a segment boundary (see _SEGMENT_CONTINUES) so a
    prefix cannot be satisfied by a different entity that merely extends the name."""
    want = item.get("expect_source", "∅")
    wants = want if isinstance(want, list) else [want]
    for p in passages:
        src = p["source"] or ""
        for w in wants:
            if w.endswith("$"):     # exact: this section only, not the ones nested under it
                if src == w[:-1]:
                    return True
                continue
            start = 0
            while (i := src.find(w, start)) >= 0:
                rest = src[i + len(w):]
                if not _SEGMENT_CONTINUES.match(rest):
                    return True
                start = i + 1
    return False


def _gold_rank(item, passages) -> int | None:
    """1-based position of the first passage matching the gold source, else None."""
    for i, p in enumerate(passages, 1):
        if _src_hit(item, [p]):
            return i
    return None


def _retrieved(passages) -> bool:
    """True when the passages are corpus chunks from hybrid retrieval. Tool and agent
    results are built in code and carry no chunk id; a tool answer is one passage, so
    its gold rank is 1 by construction and would only flatter the row."""
    return bool(passages) and all("id" in p for p in passages)


def _rank_summary(ranks: list[int | None]) -> str:
    """MRR (a miss counts 0) and how often the gold source is the first passage."""
    if not ranks:
        return "n/a"
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    return f"MRR {mrr:.3f}, first {sum(r == 1 for r in ranks)}/{len(ranks)}"


def _missing_keywords(answer: str, kws: list, norm=str.lower) -> list:
    """The expect_keywords entries the answer lacks. An entry is a string, or a list of
    alternatives of which any one will do ("trap" or "hazard": two correct names for the
    same thing). norm normalizes both sides (str.lower here, _squash in the looser evals)."""
    a = norm(answer)
    return [k for k in kws
            if not any(norm(alt) in a for alt in (k if isinstance(k, list) else [k]))]


def _squash(s: str) -> str:
    """Lowercase alphanumerics only: 'Shadow Ball' matches the raw 'shadowball' in
    chaos docs. Loses word boundaries, so short common-word move names ('rest')
    almost always match something — acceptable for a leak check, not a hit check."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


# "[1]", "[2, 3]" and "[1][4]" are all citation markers the prompt can produce
_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def _citation_problem(answer: str, n_passages: int) -> str | None:
    """Why this answer's citations are invalid, or None when they are fine."""
    cited = [int(n) for group in _CITE.findall(answer) for n in group.split(",")]
    if not cited:
        return "no citation"
    bad = sorted({n for n in cited if not 1 <= n <= n_passages})
    if bad:
        return f"cites {bad} but only {n_passages} passage(s) were supplied"
    return None


_CALC_TOOLS = ("tool#damage_calc", "tool#ohko_search", "tool#survive_search")


def _calc_statement(passages) -> str:
    """The opening of a calculator result (who hits whom, with what, for how much), from
    either the router's tool passage or the agent's "Result of tool(args):" passage."""
    c = passages[0]["content"] if passages else ""
    if c.startswith("Result of "):
        c = c.split("\n", 1)[-1]
    return re.sub(r"\s+", " ", c)[:110]


async def _full_answer(q, passages):
    """(answer, the passages it was written from): /ask's path, agent retry included."""
    return await answer_text(q, passages)


async def main():
    qfile = Path(__file__).parent / "questions.yaml"
    if not qfile.exists():
        qfile = Path(__file__).parent / "questions.example.yaml"
    questions = derived.load(qfile)   # "=..." keywords are computed from the usage data

    pfile = Path(__file__).parent / "paraphrases.yaml"
    paraphrases = {}
    if pfile.exists():
        paraphrases = {e["question"]: e["paraphrases"] for e in yaml.safe_load(pfile.read_text())}

    hits = faith = faith_total = refuse_ok = refuse_total = refuse_gate = 0
    answerable = fu_hits = fu_total = leaks = para_hits = para_total = 0
    cite_ok = cite_total = 0
    anchor_ok = anchor_total = 0
    judge_ok = judge_total = 0
    miscopied = miscopied_known = 0
    calc_ok = calc_total = 0
    rank_canon: list[int | None] = []
    rank_para: list[int | None] = []
    gate_no = gate_total = gate_no_para = gate_total_para = 0

    for item in questions:
        q = item["question"]
        if item.get("history"):
            q = await condense_question(q, item["history"])
        q = resolve_names(q)  # as /ask does, so the answer prompt sees the same question
        passages = await route(q, corpus=item.get("corpus"))

        # phrasing robustness: reworded variants must land on the same source, or,
        # for no-answer originals, still be refused by one of the two layers
        for p in paraphrases.get(item["question"], []):
            pp = await route(p, corpus=item.get("corpus"))
            para_total += 1
            if item.get("no_answer"):
                ok = (not passes_threshold(pp)
                      or "don't know" in (await _full_answer(p, pp))[0].lower())
            else:
                ok = _src_hit(item, pp)
                if _retrieved(pp):
                    rank_para.append(_gold_rank(item, pp))
                gate_total_para += 1
                if not passes_threshold(pp):
                    gate_no_para += 1
                    print(f"  the gate refuses an answerable paraphrase: {p!r}")
                # A calculator paraphrase must also compute what its original computes.
                # The source check alone passed "Heatran's Earthquake does 82-123 to
                # Garchomp" for "Can Garchomp one-shot Heatran with Earthquake?".
                if any(w in _CALC_TOOLS for w in ([item["expect_source"]]
                       if isinstance(item["expect_source"], str) else item["expect_source"])):
                    calc_total += 1
                    if _calc_statement(pp) == _calc_statement(passages):
                        calc_ok += 1
                    else:
                        print(f"  calculation differs: {p!r}\n      original: "
                              f"{_calc_statement(passages)!r}\n      this:     {_calc_statement(pp)!r}")
            para_hits += ok
            if not ok:
                print(f"  paraphrase miss: {p!r} (of: {item['question']!r})")

        if item.get("no_answer"):
            # refusal is layered: the retrieval gate fires on off-topic questions, but a
            # question that names a real corpus entity ("what about Kingambit's stock
            # price?") scores that entity's own page at the answerable floor, and only
            # the grounded generator can refuse it. Count either layer, report which fired.
            refuse_total += 1
            if not passes_threshold(passages):
                refuse_ok += 1
                refuse_gate += 1
            elif "don't know" in (await _full_answer(q, passages))[0].lower():
                refuse_ok += 1
            else:
                print(f"  refusal miss: {item['question']!r} -> asked as: {q!r}")
            continue

        hit = _src_hit(item, passages)
        gate_total += 1
        if not passes_threshold(passages):
            gate_no += 1
            print(f"  the gate refuses an answerable question: {item['question']!r}")
        if item.get("history"):
            fu_total += 1
            fu_hits += hit
            if not hit:
                print(f"  follow-up miss: {item['question']!r} -> condensed: {q!r}")
        else:
            answerable += 1
            hits += hit
            if _retrieved(passages):
                rank_canon.append(_gold_rank(item, passages))
        # faithfulness proxy (only if keywords given)
        kws = item.get("expect_keywords") or []
        if kws:
            faith_total += 1
            raw_ans, passages = await _full_answer(q, passages)
            # a refusal has nothing to cite; everything else must cite real passages
            if "don't know" not in raw_ans.lower():
                cite_total += 1
                problem = _citation_problem(raw_ans, len(passages))
                if problem is None:
                    cite_ok += 1
                else:
                    print(f"  citation miss: {item['question']!r}: {problem}")
            # anchor support: every number and known name in a cited sentence must be
            # in a passage that sentence cites (verify.py).
            for row in await verify.check_answer(raw_ans, passages, q):
                anchor_total += 1
                if row["missing"]:
                    print(f"  unsupported anchor {row['missing']} in answer to "
                          f"{item['question']!r}: {row['sentence'][:110]!r}")
                else:
                    anchor_ok += 1
                for written, meant in row.get("misspelled") or []:
                    known = written in (item.get("accept_miscopied") or [])
                    miscopied_known += known
                    miscopied += not known
                    print(f"  miscopied name{' (known, accepted)' if known else ''} in the answer to "
                          f"{item['question']!r}: {written!r} where the passage has {meant!r}")
                if row["supported"] is not None:
                    judge_total += 1
                    if row["supported"]:
                        judge_ok += 1
                    else:
                        print(f"  the judge does not find support for a sentence in the answer to "
                              f"{item['question']!r}: {row['sentence'][:160]!r}")
            missing = _missing_keywords(raw_ans, kws)
            if not missing:
                faith += 1
            else:
                print(f"  faithfulness miss: {item['question']!r} missing {missing!r}")
            # knowledge-leakage check: entities the answer names must exist in some
            # retrieved passage OR in the question itself (echoing the question's own
            # terms is not decoration: "after a Swords Dance" gets stripped to +2
            # before the calc tool runs, so the passages never name the move).
            # Lowercase occurrences are skipped: a move named "rest" or "protect"
            # matching ordinary prose is not an entity mention.
            ctx = _squash(" ".join(p["content"] for p in passages) + " " + q)
            ents = find_entity_names(raw_ans)
            for name in ents["pokemon"] + ents["moves"]:
                if _squash(name) in ctx:
                    continue
                m = re.search(rf"\b{re.escape(name)}(?:['’]s|s)?\b", raw_ans, re.I)
                if m and not m.group(0)[0].isupper():
                    continue
                leaks += 1
                print(f"  ungrounded entity: {name!r} in answer to {item['question']!r}")

    def pct(a, b):
        return f"{100*a/b:.0f}%" if b else "n/a"

    print("\n| Metric | Score |")
    print("|--------|-------|")
    print(f"| Retrieval hit-rate@k | {pct(hits, answerable)} ({hits}/{answerable}) |")
    print(f"| Follow-up hit-rate (condense → retrieve) | {pct(fu_hits, fu_total)} ({fu_hits}/{fu_total}) |")
    print(f"| Paraphrase hit-rate | {pct(para_hits, para_total)} ({para_hits}/{para_total}) |")
    print(f"| Answer faithfulness | {pct(faith, faith_total)} ({faith}/{faith_total}) |")
    print(f"| Citation validity | {pct(cite_ok, cite_total)} ({cite_ok}/{cite_total}) |")
    print(f"| Refusal precision (no-answer) | {pct(refuse_ok, refuse_total)} ({refuse_ok}/{refuse_total}: "
          f"{refuse_gate} gate, {refuse_ok - refuse_gate} generator) |")
    print(f"| Ungrounded entity mentions | {leaks} (over {faith_total} generated answers) |")
    print(f"| Anchor support (cited sentences) | {pct(anchor_ok, anchor_total)} ({anchor_ok}/{anchor_total}) |")
    print(f"| Miscopied names in cited sentences | {miscopied}"
          + (f" ({miscopied_known} known and accepted)" if miscopied_known else "") + " |")
    print(f"| Judge support (cited sentences, report only) | {pct(judge_ok, judge_total)} ({judge_ok}/{judge_total}) |")
    print(f"| Gold rank in the final passages, retrieval-routed (report only) | "
          f"questions: {_rank_summary(rank_canon)}; paraphrases: {_rank_summary(rank_para)} |")
    print(f"| Answerable questions the gate refuses (report only) | "
          f"questions: {gate_no}/{gate_total}; paraphrases: {gate_no_para}/{gate_total_para} |")
    print(f"| Calculator paraphrases computing their original's calculation (report only) | {pct(calc_ok, calc_total)} ({calc_ok}/{calc_total}) |")

    if (hits < answerable or fu_hits < fu_total or refuse_ok < refuse_total
            or leaks or para_hits < para_total or faith < faith_total
            or cite_ok < cite_total or anchor_ok < anchor_total or miscopied):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
