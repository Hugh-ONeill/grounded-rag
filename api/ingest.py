"""Ingestion pipeline: corpus -> chunks -> embeddings -> pgvector.

Run from the repo root, naming the corpora to (re)build:
  python api/ingest.py crystal_battle pokeapi
With no arguments it ingests the CORPUS from .env. Each named corpus is replaced
in one transaction once all its embeddings are ready; other corpora are untouched.
Chunks whose text and embedding model are unchanged reuse their stored vectors, so a
re-ingest only embeds what changed.

Chunking is intentionally simple (char window + overlap). Improving it (semantic / structural
chunking) is a documented enhancement — note your choice in the README.
"""
import asyncio
import sys
from config import settings
from db import init_schema, replace_corpus, stored_embeddings
from embeddings import embed_documents, embed_key
from corpora import load_corpus
from corpora.base import SECTION_BREAK


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Character window + overlap, applied independently to each SECTION_BREAK section.
    A document with no breaks chunks exactly as before."""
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
            out.append(section[start:start + size])
            # This window reached the end of the section, so stop. Stepping on would
            # start the next window inside this one and emit its last `overlap`
            # characters or fewer again as a chunk of their own: 508 of 25,322 chunks
            # were such tails ("... (continued): ames."), in the candidate pool for 124
            # of 225 retrieval questions and in the final top 8 for 8 (2026-12-09).
            if start + size >= len(section):
                break
            start += size - overlap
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
