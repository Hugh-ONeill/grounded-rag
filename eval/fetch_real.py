"""Sample questions real people asked about Pokemon, from two places that allow it.

Every eval question in this repo was written by us or by a model. This collects a few
hundred that were not, so the mix of what people ask, and how the system does on it,
can be measured (eval/run_real.py).

Sources, each read the way its owner permits:

  pokebase  PokemonDB's question board (pokemondb.net/pokebase). Its robots.txt allows
            the listing pages with a crawl delay of 2 seconds; this waits 2.5. Only the
            listing is read, so titles and never the question pages: the ten newest
            pages and nineteen more spread through the rest of the listing, so the
            sample is not all about this month's game.
  arqade    Stack Exchange's gaming site through its public API: the most-voted
            questions under the main-series Pokemon tags. Mostly about playing the
            games, not about battling. The titles are CC BY-SA 4.0.

Reddit's r/stunfisk and the Smogon forums are where competitive players ask, and both
turn scripts away (a login wall, a browser check), so neither is here.

Kept per question: the source, its id and address there, the title, and the counts the
listing shows (answers, views, votes). No user names. The sample is other people's
writing and stays out of the repo: it goes to ~/.cache/grounded-rag/real/ by default,
with the fetched pages beside it under raw/ so a second run asks for nothing twice.

Standard library only.

Run:  python -m eval.fetch_real [--out DIR] [--refresh]
"""
import argparse
import gzip
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

AGENT = "question-sampler/0.1 (personal research script)"
OUT = Path.home() / ".cache" / "grounded-rag" / "real"

POKEBASE = "https://pokemondb.net/pokebase/questions"
POKEBASE_DELAY = 2.5   # robots.txt: Crawl-delay: 2
# listing offsets, 20 questions a page: the ten newest pages, then one every thousand
POKEBASE_STARTS: tuple[int, ...] = (*range(0, 200, 20), *range(1000, 20000, 1000))

ARQADE = "https://api.stackexchange.com/2.3/questions"
ARQADE_DELAY = 1.0
# tag -> how many of its most-voted questions to take
ARQADE_TAGS: dict[str, int] = {
    "pokemon-series": 100,
    "pokemon-sword-shield": 50,
    "pokemon-sun-moon": 50,
    "pokemon-sixth-generation": 50,
    "pokemon-scarlet-violet": 30,
}

# ============================================================
# FETCHING
# ============================================================


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 (the two fixed hosts above)
        body = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
    return body


def _cached(raw: Path, name: str, url: str, delay: float, refresh: bool) -> bytes:
    """The page from raw/ if it was fetched before, else fetched, saved and waited after."""
    path = raw / name
    if path.exists() and not refresh:
        return path.read_bytes()
    body = _get(url)
    path.write_bytes(body)
    time.sleep(delay)
    return body


# ============================================================
# PARSING
# ============================================================

_ITEM = re.compile(r'<div class="qa-q-list-item([^"]*)" id="q(\d+)">(.*?)(?=<div class="qa-q-list-item|\Z)',
                   re.S)
_TITLE = re.compile(r'qa-q-item-title">\s*<a href="[^"]*">(.*?)</a>', re.S)


def _int(text: str | None) -> int | None:
    digits = re.sub(r"[^\d-]", "", (text or "").replace("–", "-"))
    return int(digits) if re.fullmatch(r"-?\d+", digits) else None


def _count(block: str, cls: str) -> int | None:
    m = re.search(rf'{cls}">([^<]*)<', block)
    return _int(m.group(1)) if m else None


def pokebase_items(page: str) -> list[dict[str, Any]]:
    """The questions on one PokeBase listing page."""
    out: list[dict[str, Any]] = []
    for classes, qid, block in _ITEM.findall(page):
        m = _TITLE.search(block)
        if not m:
            continue
        title = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()
        out.append({"source": "pokebase", "id": qid,
                    "url": f"https://pokemondb.net/pokebase/{qid}", "question": title,
                    "closed": "qa-q-closed" in classes,
                    "answers": _count(block, "qa-a-count-data"),
                    "views": _count(block, "qa-view-count-data"),
                    "votes": _count(block, "qa-netvote-count-data")})
    return out


def arqade_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """The questions in one Stack Exchange API response."""
    return [{"source": "arqade", "id": str(q["question_id"]), "url": q.get("link"),
             "question": html.unescape(q["title"]).strip(),
             "closed": "closed_date" in q, "answers": q.get("answer_count"),
             "views": q.get("view_count"), "votes": q.get("score"), "tags": q.get("tags", [])}
            for q in payload.get("items", [])]


# ============================================================
# MAIN
# ============================================================


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample questions real people asked about Pokemon.")
    ap.add_argument("--out", type=Path, default=OUT, help=f"where the sample goes (default {OUT})")
    ap.add_argument("--refresh", action="store_true", help="fetch again what raw/ already holds")
    args = ap.parse_args()
    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for start in POKEBASE_STARTS:
        url = POKEBASE + (f"?start={start}" if start else "")
        page = _cached(raw, f"pokebase-{start:05d}.html", url, POKEBASE_DELAY, args.refresh)
        for item in pokebase_items(page.decode("utf-8", errors="replace")):
            rows.setdefault((item["source"], item["id"]), item)
    for tag, n in ARQADE_TAGS.items():
        query = urllib.parse.urlencode({"site": "gaming", "tagged": tag, "sort": "votes",
                                        "order": "desc", "pagesize": n})
        body = _cached(raw, f"arqade-{tag}.json", f"{ARQADE}?{query}", ARQADE_DELAY, args.refresh)
        for item in arqade_items(json.loads(body)):
            rows.setdefault((item["source"], item["id"]), item)

    path = args.out / "questions.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for item in rows.values():
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    by: dict[str, int] = {}
    for item in rows.values():
        by[item["source"]] = by.get(item["source"], 0) + 1
    print(f"{len(rows)} questions to {path}: " + ", ".join(f"{n} from {s}" for s, n in by.items()))


if __name__ == "__main__":
    main()
