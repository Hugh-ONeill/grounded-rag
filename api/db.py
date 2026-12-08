"""Postgres + pgvector storage. This boilerplate is done; the schema is the interesting bit."""
import atexit
from contextlib import AbstractContextManager
from typing import Any, LiteralString, cast

import psycopg
from psycopg_pool import ConnectionPool
from psycopg.types.json import Json
from pgvector.psycopg import register_vector
from config import settings


def connect():
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


_pool: ConnectionPool | None = None


def pooled() -> AbstractContextManager[psycopg.Connection]:
    """A connection from the shared pool, for the per-question hot path (retrieval,
    tool lookups). Commits on exit and goes back to the pool. Ingest and one-off
    scripts keep using connect()."""
    global _pool
    if _pool is None:
        _pool = ConnectionPool(settings.database_url, min_size=1, max_size=8,
                               configure=register_vector, open=True)
        atexit.register(_pool.close)
    return _pool.connection()


def init_schema():
    """Create the extension + chunks table. Idempotent."""
    # the extension first, on a plain connection: connect() registers the vector type,
    # which fails on a fresh database where the extension does not exist yet
    with psycopg.connect(settings.database_url) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    with connect() as conn, conn.cursor() as cur:
        cur.execute(cast(LiteralString, f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id          BIGSERIAL PRIMARY KEY,
                corpus      TEXT NOT NULL DEFAULT 'default',  -- which adapter produced it
                source      TEXT NOT NULL,      -- citation label, e.g. "gen9ou_chaos#Heatran"
                title       TEXT,
                content     TEXT NOT NULL,
                metadata    JSONB DEFAULT '{{}}',
                embedding   vector({settings.embed_dim})
            )
        """))
        # Migrations. ALTER TABLE takes an exclusive lock even when IF NOT EXISTS makes
        # it a no-op, and while it waits every API read queues behind it, so only run
        # the ones whose column is actually missing.
        cur.execute("SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'chunks'")
        have = {r[0] for r in cur.fetchall()}
        migrations = {
            # pre-multi-corpus tables
            "corpus": "TEXT NOT NULL DEFAULT 'default'",
            # hash of (embedding model, embedded text): a re-ingest reuses the stored
            # vector of any chunk whose key is unchanged instead of embedding it again
            "embed_key": "TEXT",
            # the keyword leg's weighted tsvector, stored: ts_rank otherwise recomputed
            # to_tsvector on every matching row (~70 ms per question)
            "tsv": "tsvector GENERATED ALWAYS AS ("
                   "setweight(to_tsvector('english', coalesce(title,'')), 'A') || "
                   "setweight(to_tsvector('english', content), 'B')) STORED",
        }
        for col, decl in migrations.items():
            if col not in have:
                cur.execute(cast(LiteralString, f"ALTER TABLE chunks ADD COLUMN {col} {decl}"))
        # ANN index for fast cosine search. ivfflat needs data first; create after first ingest
        # or use hnsw (better recall, no training):
        # pgvector's HNSW indexes at most 2,000 dims; a wider embedder (qwen3-embedding:8b
        # is 4,096) runs on exact search instead, which is fine for evaluating it
        if settings.embed_dim <= 2000:
            # m/ef_construction above pgvector's defaults (16/64): this corpus is full of
            # near-duplicate chunks (a species' pokedex, learnset and usage docs), and the
            # default graph matched only ~91% of exact search's top 60 at ef_search 200.
            # This one matches 99.7% at ef 200. The leg now runs ef 1000 (identical top 8 on
            # all 374 eval questions, 9.5 ms/query; see retrieve._vector_query). Build time
            # ~18 s at 25k chunks.
            cur.execute("""
                CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
                ON chunks USING hnsw (embedding vector_cosine_ops)
                WITH (m = 32, ef_construction = 256)
            """)
        cur.execute("CREATE INDEX IF NOT EXISTS chunks_corpus ON chunks (corpus)")
        # weighted full-text index for the hybrid keyword leg (titles weigh most:
        # named entities like "Sitrus Berry" should match a doc's title, not its body)
        cur.execute("CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv)")
        # superseded by chunks_tsv (the same expression, indexed via the stored column)
        cur.execute("DROP INDEX IF EXISTS chunks_fts")
        conn.commit()


def stored_embeddings(corpus: str) -> dict[str, Any]:
    """embed_key -> stored vector for one corpus. Rows from before embed_key existed
    have none and are simply re-embedded."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT embed_key, embedding FROM chunks WHERE corpus = %s AND embed_key IS NOT NULL",
            (corpus,),
        ).fetchall()
    return dict(rows)


def replace_corpus(corpus: str, rows: list[tuple[str, str, str, dict, Any, str]]) -> None:
    """Swap one corpus's chunks in a single transaction.

    rows: (source, title, content, metadata, embedding, embed_key). Everything is
    embedded before this runs, so a crash or Ollama failure mid-ingest leaves the old
    corpus intact, and readers see either the old chunks or the new ones, never a
    half-built set.
    """
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE corpus = %s", (corpus,))
        cur.executemany(
            "INSERT INTO chunks (corpus, source, title, content, metadata, embedding, embed_key) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s)",
            [(corpus, s, t, c, Json(m), e, k) for s, t, c, m, e, k in rows],
        )
        conn.commit()


def clear(corpus=None):
    """Drop one corpus's chunks (re-ingest) or everything (corpus=None)."""
    with connect() as conn, conn.cursor() as cur:
        if corpus:
            cur.execute("DELETE FROM chunks WHERE corpus = %s", (corpus,))
        else:
            cur.execute("TRUNCATE chunks RESTART IDENTITY")
        conn.commit()
