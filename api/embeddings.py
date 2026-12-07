"""Embedding client — talks to local Ollama, batched via /api/embed.

Documents and queries go through separate entry points because retrieval-trained
embedders expect different task prefixes on each side (nomic-embed-text:
"search_document: " / "search_query: "). Ollama passes text through as given and
adds no prefix itself.
"""
import hashlib
import math

import httpx
from config import settings

BATCH = 64  # texts per request; Ollama handles the rest


async def _embed_raw(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=300) as client:
        for i in range(0, len(texts), BATCH):
            r = await client.post(
                "/api/embed",
                json={"model": settings.embed_model, "input": texts[i:i + BATCH]},
            )
            r.raise_for_status()
            # some models' JSON carries an exact zero as an int ("0"), and pgvector
            # refuses a list that mixes int and float
            out.extend([float(x) for x in v] for v in r.json()["embeddings"])
    if settings.embed_truncate:
        out = [_truncate(v, settings.embed_dim) for v in out]
    return out


def _truncate(v: list[float], dim: int) -> list[float]:
    """First `dim` dims of an MRL vector, scaled back to unit length."""
    head = v[:dim]
    norm = math.sqrt(sum(x * x for x in head)) or 1.0
    return [x / norm for x in head]


async def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed corpus chunks (ingest side)."""
    return await _embed_raw([settings.embed_doc_prefix + t for t in texts])


async def embed_query(text: str) -> list[float]:
    """Embed one search question (retrieval side)."""
    return (await _embed_raw([settings.embed_query_prefix + text]))[0]


def embed_key(text: str) -> str:
    """Identity of a stored vector: the model plus the exact input embed_documents()
    sends, prefix included, so changing either re-embeds instead of reusing a vector
    made from the old input."""
    raw = settings.embed_doc_prefix + text
    return hashlib.sha256(f"{settings.embed_model}\0{raw}".encode()).hexdigest()
