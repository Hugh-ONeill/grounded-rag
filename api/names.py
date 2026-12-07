"""Entity-name repair before routing: misspelled names and community nicknames.

A misspelled name ("Kingambitt", "Citrus Berry") or a nickname ("Pult", "Lando-T")
matches no document title and no keyword, so retrieval must lean on the embedder alone,
and the tools can't find the entity at all. resolve_names() rewrites those spans to the
canonical name before anything else reads the question.

Typo repair is deliberately narrow. A span is rewritten only when ALL hold:
  - it is not already a known name and doesn't overlap one;
  - at least one of its words occurs nowhere in the corpus (a word the corpus uses is
    a real word, not a typo: "chomp" stays "chomp");
  - exactly one known name sits within the edit budget (1 edit for spans up to 7
    characters, 2 beyond; a transposition counts as 1), so a tie means no rewrite.
These thresholds were fixed before scoring eval/unnamed.yaml and are not tuned to it.

Nicknames come from ALIASES, a hand-written table of common Smogon shorthand. Known
names are masked first, so "Gambit" inside the move Final Gambit is left alone.
"""
import re
import unicodedata
from functools import lru_cache

import tools
from db import pooled

# ============================================================
# NICKNAMES
# ============================================================

# Common competitive shorthand (Smogon forums and analyses). Words a Pokemon question
# would plausibly use in their English sense stay out ("Moon", "Boots", "Scarf", "Tusk",
# "Valiant", "Ogre"); "Chomp" and "Gambit" are kept as the dominant usage. Keys are
# matched case-insensitively on whole tokens.
ALIASES: dict[str, str] = {
    # Pokemon
    "lando-t": "Landorus-Therian", "lando": "Landorus-Therian", "lando-i": "Landorus",
    "torn-t": "Tornadus-Therian", "thundy-t": "Thundurus-Therian",
    "pult": "Dragapult", "gambit": "Kingambit", "gking": "Slowking-Galar",
    "ttar": "Tyranitar", "t-tar": "Tyranitar", "chomp": "Garchomp",
    "zama": "Zamazenta", "zacian-c": "Zacian-Crowned", "ghold": "Gholdengo",
    "kyu": "Kyurem",
    "corv": "Corviknight", "ferro": "Ferrothorn", "pex": "Toxapex",
    "clef": "Clefable", "volc": "Volcarona", "weav": "Weavile",
    "tran": "Heatran", "glisc": "Gliscor",
    "ogre-w": "Ogerpon-Wellspring-Mask", "ogre-h": "Ogerpon-Hearthflame-Mask",
    "ogre-c": "Ogerpon-Cornerstone-Mask", "dnite": "Dragonite", "excad": "Excadrill",
    # moves
    "eq": "Earthquake", "sd": "Swords Dance", "dd": "Dragon Dance",
    "np": "Nasty Plot", "qd": "Quiver Dance", "sr": "Stealth Rock",
    "cc": "Close Combat", "tbolt": "Thunderbolt",
    # items
    "lefties": "Leftovers", "hdb": "Heavy-Duty Boots", "av": "Assault Vest",
    "cb": "Choice Band",
}

# ============================================================
# VOCABULARY
# ============================================================


def _fold(s: str) -> str:
    """Lowercase, accents stripped ("Poké Ball" -> "poke ball")."""
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower())
                   if not unicodedata.combining(c))


_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@lru_cache(maxsize=1)
def _vocab() -> dict[int, dict[str, str]]:
    """Folded name -> display name, bucketed by token count (1-3)."""
    d = tools._data()
    names = ([m["name"] for m in d["mons"].values()]
             + [v[0] for v in d["moves"].values()]
             + list(d["items_by_id"].values()) + list(d["abilities_by_id"].values()))
    out: dict[int, dict[str, str]] = {1: {}, 2: {}, 3: {}}
    for name in names:
        folded = _fold(name)
        n = len(_TOKEN.findall(folded))
        if n in out:
            out[n].setdefault(folded, name)
    return out


def _absent(words: list[str]) -> set[str]:
    """The words that occur as a whole word in no chunk. The stemmed tsv index narrows
    the rows, then a delimited match checks the surface form: the English stemmer folds
    "dragapult" to "dragapul", so a stem hit alone would make the typo look like a corpus
    word. The match needs a delimiter on BOTH sides because chunking cuts words at chunk
    edges ("...U-turn allows Dragapul" ends one chunk). Stopwords count as present."""
    if not words:
        return set()
    word = "'(?<=[^[:alnum:]])' || w || '(?=[^[:alnum:]])'"
    with pooled() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT w FROM unnest(%s::text[]) AS w, plainto_tsquery('english', w) AS q "
            "WHERE numnode(q) > 0 AND NOT EXISTS (SELECT 1 FROM chunks WHERE tsv @@ q "
            f"AND (content ~* ({word}) OR (' ' || title || ' ') ~* ({word})))",
            (words,))
        return {r[0] for r in cur.fetchall()}


# ============================================================
# EDIT DISTANCE
# ============================================================


def _osa(a: str, b: str, cap: int) -> int:
    """Optimal string alignment distance (Levenshtein plus adjacent transposition),
    returning cap + 1 as soon as it must exceed cap."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > cap:
            return cap + 1
        prev2, prev = prev, cur
    return prev[-1]


def _budget(span: str) -> int:
    return 1 if len(span) <= 7 else 2


def _distance(span: list[str], name: list[str], cap: int) -> int:
    """Word-by-word distance between equal-length word lists, so an edit can't slide a
    letter across a word boundary ("megas or" is not "mega sol"). Words under 4 letters
    must match exactly: too short to carry a recognizable typo."""
    total = 0
    for a, b in zip(span, name):
        if a == b:
            continue
        if len(a) < 4 or len(b) < 4:
            return cap + 1
        total += _osa(a, b, cap - total)
        if total > cap:
            return cap + 1
    return total


def _closest(span: list[str], bucket: dict[str, str]) -> str | None:
    """The one name within the edit budget, or None when none or several tie."""
    joined = " ".join(span)
    cap = _budget(joined)
    best, hits = cap + 1, []
    for folded, name in bucket.items():
        if folded[0] != joined[0] and folded[-1] != joined[-1]:
            continue  # cheap prefilter: a 1-2 edit typo keeps one end
        d = _distance(span, _TOKEN.findall(folded), cap)
        if d < best:
            best, hits = d, [name]
        elif d == best and d <= cap and name not in hits:
            hits.append(name)
    return hits[0] if best <= cap and len(hits) == 1 else None


# ============================================================
# RESOLVE
# ============================================================


def resolve_names(question: str) -> str:
    """The question with misspelled entity names and nicknames rewritten to the
    canonical name. Returns it unchanged when nothing qualifies."""
    folded = _fold(question)
    if len(folded) != len(question):
        return question  # folding changed offsets (rare ligatures); don't risk a bad splice
    vocab = _vocab()
    known = {**vocab[1], **vocab[2], **vocab[3]}

    toks = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(folded)]
    taken = [False] * len(toks)
    edits: list[tuple[int, int, str]] = []

    # mask spans that already are known names (longest first)
    for n in (3, 2, 1):
        for i in range(len(toks) - n + 1):
            if any(taken[i:i + n]):
                continue
            span = folded[toks[i][0]:toks[i + n - 1][1]]
            if span in known:
                for k in range(i, i + n):
                    taken[k] = True

    # nicknames
    for i, (s, e, t) in enumerate(toks):
        if not taken[i] and t in ALIASES:
            edits.append((s, e, ALIASES[t]))
            taken[i] = True

    # typos: a span qualifies only when one of its words occurs in no chunk. A lone word
    # needs 5+ letters ("Wich" is one edit from the move Wish); in a multi-word span the
    # exact words ("Great", "Berry") anchor the match, so 4 letters is enough there.
    cands: list[tuple[int, int, str]] = []  # (first token, token count, name)
    for n in (3, 2, 1):
        for i in range(len(toks) - n + 1):
            if any(taken[i:i + n]) or not any(len(t) >= 4 for _, _, t in toks[i:i + n]):
                continue
            name = _closest([t for _, _, t in toks[i:i + n]], vocab[n])
            if name:
                cands.append((i, n, name))
    absent = _absent(sorted({t for i, n, _ in cands for _, _, t in toks[i:i + n]
                             if len(t) >= 4 and not t.isdigit()}))
    for i, n, name in cands:
        if not any(taken[i:i + n]) and any(t in absent and (n > 1 or len(t) >= 5)
                                           for _, _, t in toks[i:i + n]):
            edits.append((toks[i][0], toks[i + n - 1][1], name))
            for k in range(i, i + n):
                taken[k] = True
    return _apply(question, edits)


def _apply(question: str, edits: list[tuple[int, int, str]]) -> str:
    out = question
    for s, e, name in sorted(edits, reverse=True):
        out = out[:s] + name + out[e:]
    return out
