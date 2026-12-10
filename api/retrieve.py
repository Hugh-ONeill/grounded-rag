"""Retrieval: hybrid vector + keyword search, RRF fusion, cross-encoder rerank.

The vector leg finds semantically similar chunks; the keyword leg catches exact
entity names ("Sitrus Berry", "Ho-Oh") that embedding similarity dilutes in
chatty questions. Fused candidates are then rescored by a cross-encoder that
reads (question, passage) together, which both improves top-k precision and
gives the refusal gate a signal that stays comparable as the corpus grows.
"""
import asyncio
import math
import re
from pathlib import Path
from typing import Any, LiteralString, cast
from collections.abc import Callable
from db import pooled
from embeddings import embed_query
from config import settings

POOL = 60  # candidates per leg before fusion; entity families (a species'
           # pokedex/learnset/usage/item docs) crowd ranks, so cast wide
RRF_K = 60

# the stored weighted tsvector (see db.init_schema): titles weigh 'A' (heaviest), so a
# named entity matches a doc's title over its body
_TSV = "tsv"

# Postgres ts_rank has no IDF: a title hit on rare "garganacl" scores the same as
# a title hit on generic "move", and OR-querying every question word floods the
# leg with common-word matches. So we select the question's rarest lexemes
# ourselves, from a document-frequency table computed at first use.
# keyed by allow_monotype: OU queries use a df table computed WITHOUT the monotype
# chunks, so a niche format's docs never shift the ceiling or term rarity for the
# default (see _NOT_MONO). Both entries are built lazily on first use.
# Each entry also stores the table fingerprint it was computed at (see _table_version),
# so a running API rebuilds it after a re-ingest instead of keeping stale rarities.
_df_cache: dict[bool, tuple[tuple[int, int], dict[str, int], int]] = {}
KW_TERMS = 4       # search at most the N rarest question terms
KW_MAX_DF = 0.05   # ignore terms in >5% of DOCUMENTS: "move" matches 900 titles.
                   # (Of documents, not of the max lexeme frequency: popular entity
                   # names appear in every teammate list and must stay searchable.)


def _table_version(conn) -> tuple[int, int]:
    """(row count, max id): any ingest changes it. An ingest swaps a corpus by deleting
    and reinserting, so new rows always get new ids; the count catches a pure delete.
    About 1 ms."""
    with conn.cursor() as cur:
        cur.execute("SELECT count(*), coalesce(max(id), 0) FROM chunks")
        return cur.fetchone()


def _lexeme_df(conn, allow_monotype: bool = True) -> tuple[dict[str, int], int]:
    version = _table_version(conn)
    cached = _df_cache.get(allow_monotype)
    if cached is None or cached[0] != version:
        filt = "" if allow_monotype else "WHERE strpos(source, 'gen9monotype') = 0"
        with conn.cursor() as cur:
            cur.execute(f"SELECT word, ndoc FROM ts_stat($$SELECT {_TSV} FROM chunks {filt}$$)")
            df = {w: n for w, n in cur.fetchall()}
            cur.execute(f"SELECT count(*) FROM chunks {filt}")
            doc_count = cur.fetchone()[0]
        cached = _df_cache[allow_monotype] = (version, df, doc_count)
    return cached[1], cached[2]


def _rare_terms(conn, question: str, allow_monotype: bool = True) -> list[str]:
    """Stem the question, keep lexemes that exist in the corpus, return the rarest."""
    with conn.cursor() as cur:
        cur.execute("SELECT unnest(tsvector_to_array(to_tsvector('english', %s)))", (question,))
        lexemes = [row[0] for row in cur.fetchall()]
    df, doc_count = _lexeme_df(conn, allow_monotype)
    ceiling = max(2, int(KW_MAX_DF * doc_count))
    rare = sorted({l for l in lexemes if l in df and df[l] <= ceiling}, key=lambda l: df[l])
    return rare[:KW_TERMS]


def _question_rare_terms(question: str, allow_monotype: bool = True) -> list[str]:
    with pooled() as conn:
        return _rare_terms(conn, question, allow_monotype)


# Accent variants for phrase search: corpus text spells "Pokémon" accented while
# questions type "pokemon", and the tsvector is not unaccented, so the two are
# different lexemes. Unaccent-at-ingest is the durable fix if this map grows.
_ACCENT_VARIANTS = {"pokemon": "pokémon", "poke": "poké"}


# (table version, allow_monotype, phrase) -> number of chunks containing the phrase
_phrase_df_cache: dict[tuple[tuple[int, int], bool, str], int] = {}


def _phrase_df(conn, tsq: str, allow_monotype: bool) -> int:
    key = (_table_version(conn), allow_monotype, tsq)
    if key not in _phrase_df_cache:
        filt = "" if allow_monotype else f"AND {_NOT_MONO}"
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM chunks WHERE {_TSV} @@ %s::tsquery {filt}", (tsq,))
            _phrase_df_cache[key] = cur.fetchone()[0]
    return _phrase_df_cache[key]


def _phrase_queries(conn, question: str, allow_monotype: bool = True) -> list[str]:
    """Adjacent-bigram phrase queries: IDF for runs of common words. No unigram in
    "the Sleeping Pokemon" survives the df ceiling (sleep 2376, pokemon 2179 vs ceiling
    1130), but the PHRASE 'sleep <-> pokemon' is highly selective. A phrase is kept when
    both its lexemes are too common to search alone and the phrase itself passes the
    same df ceiling a unigram must. Returns tsquery strings (already-stemmed lexemes).

    These used to be a fallback for questions with no rare unigram at all. But a
    question can have a rare word that is not about the entity: "which Pokemon gets the
    nickname 'the Sleeping Pokemon'" searched for nicknam / tell / get and never tried
    the phrase, so the answer hung on the vector leg alone (rank 56 of 60, then 70 after
    a re-ingest). Now the keyword leg searches rare words AND rare phrases."""
    # quotes around a quoted name are not part of the word ("'the", "pokemon'")
    words = [w.strip("'’") for w in re.findall(r"[a-z0-9'’é-]+", question.lower())]
    df, doc_count = _lexeme_df(conn, allow_monotype)
    ceiling = max(2, int(KW_MAX_DF * doc_count))
    out: list[str] = []
    for a, b in zip(words, words[1:]):
        for va, vb in {(a, b), (_ACCENT_VARIANTS.get(a, a), _ACCENT_VARIANTS.get(b, b))}:
            with conn.cursor() as cur:
                cur.execute("SELECT phraseto_tsquery('english', %s)::text", (f"{va} {vb}",))
                tsq = cur.fetchone()[0]
            # true two-lexeme phrases of words too common to search on their own
            lexs = re.findall(r"'([^']+)'", tsq)
            if ("<->" in tsq and len(lexs) == 2 and tsq not in out
                    and all(df.get(l, 0) > ceiling for l in lexs)
                    and 0 < _phrase_df(conn, tsq, allow_monotype) <= ceiling):
                out.append(tsq)
    return out


_NOT_MONO = "source NOT LIKE '%%gen9monotype%%'"


async def retrieve(question: str, k: int | None = None, corpus: str | None = None,
                   allow_monotype: bool = True) -> list[dict]:
    """Vector leg: top-k chunks by cosine similarity."""
    k = k or settings.top_k
    qvec = await embed_query(question)
    conds: list[str] = []
    params: list[Any] = [qvec]
    if corpus:
        conds.append("corpus = %s")
        params.append(corpus)
    if not allow_monotype:
        conds.append(_NOT_MONO)
    where = ("WHERE " + " AND ".join(conds)) if conds else ""
    params += [qvec, k]
    return await asyncio.to_thread(_vector_query, where, params, k)


def _vector_query(where: str, params: list, k: int) -> list[dict]:
    with pooled() as conn, conn.cursor() as cur:
        # pgvector's hnsw.ef_search defaults to 40 and caps the candidate list, so a
        # LIMIT above it silently returns fewer rows (the POOL=60 leg once only ever got
        # 40). It also sets how approximate the search is: at ef=60, WHICH gold sources
        # the leg missed depended on the order the graph was built in.
        #
        # The index has to be forced. The planner costs a scan of the 32 MB main table
        # only (the vectors live out of line, in TOAST), so it usually chose an exact
        # full scan (~42 ms). And this query runs as a prepared statement (psycopg
        # prepares after 5 runs), whose cached generic plan sometimes went the other
        # way: the live leg flipped between exact search and HNSW at ef=200 depending on
        # which plan got cached. ef=200 is not safe: "Does Sitrus Berry outperform Oran
        # Berry?" got 0/8 of exact search's top 8 (the walk stalls in another region).
        # Measured 2026-12-07 over 374 eval questions, forced HNSW vs exact top 8:
        # ef 200 worst 0/8, 400 worst 7/8, 600 one question 7/8, 1000 all identical,
        # 374/374 same top-1, 9.5 ms median vs 42 ms exact.
        # iterative_scan keeps scanning when the monotype filter drops rows, so the
        # leg still gets k; strict_order keeps the results in exact distance order.
        # (set_config with is_local, not SET: SET takes no bind parameters, and the
        # settings must not outlive this transaction.)
        ef = max(settings.hnsw_ef_search, k)
        cur.execute("SELECT set_config('hnsw.ef_search', %s, true), "
                    "set_config('hnsw.iterative_scan', 'strict_order', true), "
                    "set_config('enable_seqscan', 'off', true)", (str(ef),))
        # cosine distance -> similarity = 1 - distance
        cur.execute(
            cast(LiteralString, f"""
            SELECT id, corpus, source, title, content, 1 - (embedding <=> %s::vector) AS similarity
            FROM chunks
            {where}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """),
            params,
        )
        cols = [c.name for c in cur.description or []]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def _keyword_leg(question: str, k: int, corpus: str | None, allow_monotype: bool = True,
                 terms: list[str] | None = None) -> list[dict]:
    """Keyword leg: top-k chunks by full-text rank over the question's rarest terms
    (OR-semantics: comparisons name several entities, and no doc contains them all).
    Only rare terms are searched (df ceiling), plus rare phrases of common words.

    Order is IDF-weighted: each term's ts_rank times ln(N / df), summed. Plain ts_rank
    scores a hit on any searched term alike, so in "which Pokemon gets the nickname 'the
    Sleeping Pokemon'" the 729 chunks containing "get" buried the 26 containing the
    phrase "Sleeping Pokémon" (gold at rank 235). kw_rank stays the unweighted ts_rank
    of the whole query: the gate's keyword signal and its threshold are fitted to it."""
    with pooled() as conn:
        if terms is None:
            terms = _rare_terms(conn, question, allow_monotype)
        df, doc_count = _lexeme_df(conn, allow_monotype)
        # (tsquery text, document frequency) per searched unit
        units = [(t, df.get(t, 1)) for t in terms]
        units += [(f"({p})", _phrase_df(conn, p, allow_monotype))
                  for p in _phrase_queries(conn, question, allow_monotype)]
        if not units:
            return []
        tsq = " | ".join(u for u, _ in units)
        tsq_expr = "to_tsquery('english', %s)"
        idf_rank = " + ".join(f"%s * ts_rank({_TSV}, {tsq_expr})" for _ in units)
        idf_params = [x for u, n in units for x in (math.log(doc_count / max(n, 1)), u)]
        where = "AND corpus = %s" if corpus else ""
        if not allow_monotype:
            where += f" AND {_NOT_MONO}"
        params = [tsq, *idf_params, tsq] + ([corpus] if corpus else []) + [k]
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id, corpus, source, title, content,
                       ts_rank({_TSV}, {tsq_expr}) AS kw_rank,
                       {idf_rank} AS idf_rank
                FROM chunks
                WHERE {_TSV} @@ {tsq_expr} {where}
                ORDER BY idf_rank DESC, id  -- id breaks ties at the LIMIT cutoff deterministically
                LIMIT %s
                """,
                params,
            )
            cols = [c.name for c in cur.description or []]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


async def retrieve_hybrid(question: str, k: int | None = None, corpus: str | None = None,
                          allow_monotype: bool = True) -> list[dict]:
    """Both legs, fused with reciprocal rank fusion; top-k passages win.

    allow_monotype=False drops gen9monotype passages from the pool: monotype is a
    niche format, and its per-type set/analysis docs otherwise outrank the OU data
    on format-unspecified questions (a monotype set named "Choice Scarf" hijacking
    "what does a Choice Scarf do"). OU is the default; the router opens the gate only
    when the question names monotype or a single-type team."""
    k = k or settings.top_k
    # the question's rare terms feed both the keyword leg and title anchoring below
    rare = await asyncio.to_thread(_question_rare_terms, question, allow_monotype)
    # the legs are independent: embed + vector search runs while the keyword search does
    vec, kw = await asyncio.gather(
        retrieve(question, k=POOL, corpus=corpus, allow_monotype=allow_monotype),
        asyncio.to_thread(_keyword_leg, question, POOL, corpus, allow_monotype, rare),
    )

    fused: dict[int, dict] = {}
    for rank, p in enumerate(vec):
        f = fused.setdefault(p["id"], {**p, "kw_rank": 0.0, "rrf": 0.0})
        f["rrf"] += 1 / (RRF_K + rank + 1)
    for rank, p in enumerate(kw):
        f = fused.setdefault(p["id"], {**p, "similarity": 0.0, "rrf": 0.0})
        f["kw_rank"] = float(p["kw_rank"])
        f["rrf"] += 1 / (RRF_K + rank + 1)

    candidates = sorted(fused.values(), key=lambda f: f["rrf"], reverse=True)
    if not settings.use_reranker:
        return candidates[:k]
    # rerank the fused pool (not just top-k): the cross-encoder can rescue a
    # passage that both cheap legs underrank
    reranked = await asyncio.to_thread(rerank, question, candidates)
    # entity anchoring: the cross-encoder overvalues definitional prose ("Priority
    # § Mechanics" outranks Kingambit's own stats for "what priority move does
    # kingambit carry"), so passages whose title carries one of the question's
    # rare terms get a bonus it cannot see
    titled: set[int] = set()
    if rare:
        titled = await asyncio.to_thread(_title_anchored, [p["id"] for p in reranked], rare)

    def stock_rule(p: dict) -> float:
        # ordering prior only: the bonus must NOT touch rerank_score, which the
        # refusal gate reads ("Point Card" must not open the gate for a question
        # about boiling points)
        return p["rerank_logit"] + (settings.title_anchor_logits if p["id"] in titled else 0.0)

    by_stock_rule = sorted(reranked, key=stock_rule, reverse=True)
    if settings.rerank_order_model:
        # A second cross-encoder leads (rerank() has sorted by its logit) and the stock
        # one with its title bonus fills the reserved slots: the bonus was a patch for
        # the stock model, and a model tuned on this corpus ranks better without it
        # (see config.rerank_order_model for the measurements).
        return _pick(reranked, by_stock_rule, k, settings.rerank_reserved_slots)
    return _pick(by_stock_rule, reranked, k, settings.rerank_reserved_slots)


def _title_anchored(ids: list[int], rare: list[str]) -> set[int]:
    """The ids among `ids` whose TITLE contains one of the question's rare lexemes.

    Asked of the stored tsvector, where title lexemes carry weight A, so the title is
    stemmed the same way the question was. The test used to be "is the lexeme a
    substring of the lowercased title", which the stemmer defeats in both directions:
    Berry is "berri", Priority "prioriti", Fairy "fairi", Raging "rage", so those titles
    never matched, while "run" matched Pecharunt, "garchomp" Garchompite and "lu" Luxio.
    The two tests disagreed on some candidate for 55 of 225 eval questions (2026-12-09)."""
    if not ids or not rare:
        return set()
    tsq = " | ".join("'" + t.replace("'", "''") + "':A" for t in rare)
    with pooled() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT id FROM chunks WHERE id = ANY(%s) AND {_TSV} @@ %s::tsquery",
                    (ids, tsq))
        return {row[0] for row in cur.fetchall()}


def _capped(order: list[dict], k: int) -> list[dict]:
    """The first k passages of `order`, at most two per page, backfilled if short.

    Diversity: entities own many documents (pokedex, learnset, usage stats, several
    Bulbapedia sections), and a top-k stuffed with one page's chunks starves the answer
    of its other sources."""
    picked: list[dict] = []
    overflow: list[dict] = []
    per_page: dict[str, int] = {}
    for p in order:
        page = (p.get("source") or "").split(" §")[0].split(" — ")[0]
        if per_page.get(page, 0) < 2:
            per_page[page] = per_page.get(page, 0) + 1
            picked.append(p)
        else:
            overflow.append(p)
        if len(picked) == k:
            break
    return (picked + overflow)[:k]


def _pick(anchored: list[dict], plain: list[dict], k: int, reserved: int) -> list[dict]:
    """The final k passages: k - reserved by the leading order (`anchored`), then
    `reserved` slots for the best passages of a second order (`plain`) that the first
    left out. With the stock cross-encoder alone, the leading order is its score plus
    the title bonus and the second is its score without it:

    The title bonus is right when the question asks about the entity it names and wrong
    when it describes something else by naming others: "Which Pokemon commands an army
    of Pawniard and Bisharp?" filled all eight slots with Pawniard and Bisharp pages
    while the cross-encoder alone ranked Kingambit's Biology section 4th. The reserved
    slots keep the cross-encoder's top picks in the list either way. They go last, so
    the gate (which reads the first three) sees the same passages as before.

    Chosen on the gold, paraphrase, unnamed and blind-dev questions and checked on the
    blind holdout (2026-12-09, 528 retrieval-routed questions): against the old rule
    (+0.35 in probability space, substring test, no reserved slots) this one (+4 logits,
    lexeme test, 2 reserved) finds the gold document for 149 of 150 blind-dev questions
    instead of 146 and for the Pawniard question, loses no gold or paraphrase hit, and
    moves final-list MRR from 0.911 / 0.861 / 0.775 / 0.892 to 0.914 / 0.863 / 0.788 /
    0.910; holdout 151 of 153 either way, MRR 0.887 to 0.893."""
    main = _capped(anchored, k - reserved)
    if reserved <= 0:
        return main
    have = {p["id"] for p in main}
    extra = [p for p in _capped(plain, k) if p["id"] not in have][:reserved]
    if len(extra) < reserved:   # the anchored order already holds the reranker's best
        have |= {p["id"] for p in extra}
        extra += [p for p in anchored if p["id"] not in have][:reserved - len(extra)]
    return main + extra


_rerankers: dict[tuple[str, str], Any] = {}

# Qwen3-Reranker's training prompt, from its model card (instruction left at the default)
_QWEN3_Q = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the '
            'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
            '<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve '
            'relevant passages that answer the query\n<Query>: {}\n')
_QWEN3_D = '<Document>: {}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
_RERANK_TEMPLATES: dict[str, tuple[Callable[[str], str], Callable[[str], str]]] = {
    "plain": (lambda q: q, lambda d: d),
    "qwen3": (_QWEN3_Q.format, _QWEN3_D.format),
}


def _get_reranker(model: str, dtype: str) -> Any:
    if (model, dtype) not in _rerankers:
        from sentence_transformers import CrossEncoder  # heavy import, deferred
        import torch
        torch_dtype = {"float32": torch.float32, "float16": torch.float16,
                       "bfloat16": torch.bfloat16}[dtype]
        # a local model (the tuned one, see reranker/) is given as a path; "~" is allowed
        name = str(Path(model).expanduser()) if model.startswith(("~", "/", ".")) else model
        _rerankers[(model, dtype)] = CrossEncoder(name, model_kwargs={"torch_dtype": torch_dtype})
    return _rerankers[(model, dtype)]


def _score(model: str, template: str, dtype: str, question: str,
           passages: list[dict]) -> list[float]:
    """Raw relevance logit of each passage to the question under one cross-encoder."""
    import torch
    fmt_q, fmt_d = _RERANK_TEMPLATES[template]
    logits = _get_reranker(model, dtype).predict(
        [(fmt_q(question), fmt_d(p["content"])) for p in passages],
        # raw logits; rerank() takes the sigmoid for a stable 0-1 scale. Explicit Identity, not
        # None: None means "the model's own default", which is Identity for MiniLM
        # but Sigmoid for Qwen3-Reranker, and a second sigmoid squashed its scores
        # into 0.5-0.73.
        activation_fn=torch.nn.Identity(),
        show_progress_bar=False,  # otherwise on whenever a library sets logging to INFO
    )
    return [float(s) for s in logits]


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def rerank(question: str, passages: list[dict]) -> list[dict]:
    """Rescore (question, passage) pairs with the cross-encoder and reorder.
    Attaches rerank_score (0-1, the refusal gate's signal) and rerank_logit (the same
    score before the sigmoid, which orders the passages) to each one. With
    rerank_order_model set, a second cross-encoder's logit (order_logit, with
    order_score as its 0-1 form) decides the order instead, while rerank_score still
    comes from rerank_model."""
    if not passages:
        return passages
    gate = _score(settings.rerank_model, settings.rerank_template, settings.rerank_dtype,
                  question, passages)
    for p, s in zip(passages, gate):
        p["rerank_logit"] = s
        p["rerank_score"] = _sigmoid(s)
    if settings.rerank_order_model:
        order = _score(settings.rerank_order_model, settings.rerank_order_template,
                       settings.rerank_order_dtype, question, passages)
        for p, s in zip(passages, order):
            p["order_logit"] = s
            p["order_score"] = _sigmoid(s)
    return sorted(passages, key=_order_key, reverse=True)


def _order_key(p: dict) -> float:
    """The logit, not the probability: above about 0.99 the sigmoid flattens, so a bonus
    added there outranks everything, and one added to the logit is the same margin at
    any confidence."""
    return p.get("order_logit", p.get("rerank_logit", -math.inf))


def passes_threshold(passages: list[dict]) -> bool:
    """Anti-hallucination gate. With the reranker on, gate on its relevance score:
    it measures answers-the-question, so its margin doesn't erode as the corpus
    grows. Fallback (reranker off): strong semantic similarity OR a strong
    keyword (entity-name) match among the top passages."""
    top = passages[:3]
    if any("rerank_score" in p for p in top):
        return any(p.get("rerank_score", 0.0) >= settings.min_rerank_score for p in top)
    if any(p.get("similarity", 0.0) >= settings.min_similarity for p in top):
        return True
    return any(p.get("kw_rank", 0.0) >= settings.min_keyword_rank for p in top)
