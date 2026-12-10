"""Ingestion pipeline: corpus -> chunks -> embeddings -> pgvector.

Run from the repo root, naming the corpora to (re)build:
  python api/ingest.py crystal_battle pokeapi
With no arguments it ingests the CORPUS from .env. Each named corpus is replaced
in one transaction once all its embeddings are ready; other corpora are untouched.
Chunks whose text and embedding model are unchanged reuse their stored vectors, so a
re-ingest only embeds what changed.

Chunking is intentionally simple (char window + overlap, cut between words). Improving it
(semantic / structural chunking) is a documented enhancement — note your choice in the README.
"""
import asyncio
import sys
from config import settings
from db import init_schema, replace_corpus, stored_embeddings
from embeddings import embed_documents, embed_key
from corpora import load_corpus
from corpora.base import SECTION_BREAK


def _window_end(section: str, start: int, size: int) -> int:
    """Where the window that opens at `start` closes: `size` characters on, pulled back
    to the last whitespace when that would split a word. Unbroken runs (no whitespace in
    the window's second half) are cut where they fall, as before."""
    end = start + size
    if end >= len(section):
        return len(section)
    if section[end].isspace() or section[end - 1].isspace():
        return end   # already between words
    for i in range(end - 1, start + size // 2, -1):
        if section[i].isspace():
            return i
    return end


def _next_start(section: str, end: int, overlap: int) -> int:
    """Where the next window opens: `overlap` characters before the last one closed,
    pushed forward to the start of a word so the repeated text does not begin mid-word."""
    start = end - overlap
    if section[start - 1].isspace() or section[start].isspace():
        return start
    for i in range(start, end):
        if section[i].isspace():
            return i + 1
    return start


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Character window + overlap, applied independently to each SECTION_BREAK section,
    with both edges of a window moved to a word boundary.

    The edges used to fall wherever the count landed: about 5,400 of 8,400 window
    boundaries split a word (2026-12-09), which put fragments like "th Nuzzle" and "ames"
    in passages and in the keyword index, and cut "Dragapult" to "Dragapul" at a chunk
    edge so that the typo looked like a corpus word (see names._absent). A window is at
    most `size` characters; the overlap is `overlap` or a few characters less."""
    out: list[str] = []
    for section in text.split(SECTION_BREAK):
        section = section.strip()
        if not section:
            continue
        if len(section) <= size:
            out.append(section)
            continue
        start = 0
        while start < len(section):
            end = _window_end(section, start, size)
            out.append(section[start:end].strip())
            # This window reached the end of the section, so stop. Stepping on would
            # start the next window inside this one and emit its last `overlap`
            # characters or fewer again as a chunk of their own: 508 of 25,322 chunks
            # were such tails ("... (continued): ames."), in the candidate pool for 124
            # of 225 retrieval questions and in the final top 8 for 8 (2026-12-09).
            if end >= len(section):
                break
            start = max(_next_start(section, end, overlap), start + 1)
    return out


async def ingest_corpus(name: str) -> int:
    """Rebuild one corpus. Unchanged chunks keep their stored vectors (see embed_key);
    only new or edited text is embedded. The swap into the table is one transaction."""
    print(f"[ingest] corpus={name}")
    docs = list(load_corpus(name))   # each: {source, title, content, metadata}
    print(f"[ingest] {len(docs)} documents")

    chunks: list[tuple[dict, str, str]] = []   # (doc, piece, embed_key)
    for d in docs:
        for n, piece in enumerate(chunk_text(d["content"], settings.chunk_size,
                                             settings.chunk_overlap)):
            if n:  # continuation chunks keep their provenance: a mid-analysis
                   # window otherwise carries no hint of what document it is
                piece = f"{d['title']} (continued): {piece}"
            chunks.append((d, piece, embed_key(piece)))

    vectors = stored_embeddings(name)
    todo = list({k: piece for _, piece, k in chunks if k not in vectors}.items())
    print(f"[ingest] {len(chunks)} chunks: {len(chunks) - len(todo)} reuse a stored "
          f"vector, {len(todo)} to embed")
    BATCH = 256
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        vecs = await embed_documents([piece for _, piece in batch])
        vectors.update(zip((k for k, _ in batch), vecs))
        print(f"[ingest]   embedded {min(i + BATCH, len(todo))}/{len(todo)}", flush=True)

    replace_corpus(name, [(d["source"], d["title"], piece, d.get("metadata", {}), vectors[k], k)
                          for d, piece, k in chunks])
    print(f"[ingest] done: {len(chunks)} chunks indexed for {name}")
    return len(chunks)


async def main(names: list[str]):
    init_schema()
    grand = 0
    for name in names:
        grand += await ingest_corpus(name)
    print(f"[ingest] all done: {grand} chunks across {len(names)} corpora")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or [settings.corpus]))
