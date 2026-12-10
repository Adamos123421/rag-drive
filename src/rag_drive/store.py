"""Postgres + pgvector storage: documents, chunks, and hybrid (vector + keyword) search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .chunking import Chunk
from .sources import RemoteFile

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id             BIGSERIAL PRIMARY KEY,
    source_id      TEXT UNIQUE NOT NULL,      -- Drive file ID (or local:<name>)
    name           TEXT NOT NULL,
    checksum       TEXT NOT NULL,             -- Drive md5Checksum: re-ingest when it changes
    modified_time  TEXT,
    link           TEXT,
    status         TEXT NOT NULL,             -- ready | empty | failed
    error          TEXT,
    n_pages        INT NOT NULL DEFAULT 0,
    n_chunks       INT NOT NULL DEFAULT 0,
    ingested_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    page_start   INT NOT NULL,
    page_end     INT NOT NULL,
    n_tokens     INT NOT NULL,
    content      TEXT NOT NULL,
    embedding    vector({dim}) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector({lang}::regconfig, content)) STORED,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);

-- Private spaces: NULL = shared document from the Drive folder,
-- otherwise the visitor's space that uploaded it (only that space can see it).
ALTER TABLE documents ADD COLUMN IF NOT EXISTS workspace TEXT;
CREATE INDEX IF NOT EXISTS documents_workspace_idx ON documents (workspace);
"""

DOCUMENT_COLUMNS = (
    "id, name, link, status, error, n_pages, n_chunks, ingested_at, workspace IS NOT NULL AS mine"
)

# Reciprocal Rank Fusion of a vector search and a keyword search.
# Vector search finds paraphrases; keyword search finds exact names, codes and numbers.
SEARCH = """
WITH vec AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> %(qvec)s) AS rank
    FROM chunks
    WHERE %(doc_ids)s::bigint[] IS NULL OR document_id = ANY(%(doc_ids)s::bigint[])
    ORDER BY embedding <=> %(qvec)s
    LIMIT %(candidates)s
),
kw AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, query) DESC) AS rank
    FROM chunks, websearch_to_tsquery(%(lang)s::regconfig, %(qtext)s) AS query
    WHERE tsv @@ query
      AND (%(doc_ids)s::bigint[] IS NULL OR document_id = ANY(%(doc_ids)s::bigint[]))
    ORDER BY ts_rank_cd(tsv, query) DESC
    LIMIT %(candidates)s
),
fused AS (
    SELECT id,
           COALESCE(1.0 / (60 + vec.rank), 0) + COALESCE(1.0 / (60 + kw.rank), 0) AS score
    FROM vec FULL OUTER JOIN kw USING (id)
)
SELECT c.id, c.document_id, d.name AS document_name, d.link, c.chunk_index,
       c.page_start, c.page_end, c.content, f.score
FROM fused f
JOIN chunks c ON c.id = f.id
JOIN documents d ON d.id = c.document_id
ORDER BY f.score DESC
LIMIT %(k)s
"""


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    document_id: int
    document_name: str
    link: str | None
    chunk_index: int
    page_start: int
    page_end: int
    content: str
    score: float

    @property
    def pages(self) -> str:
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"p. {self.page_start}-{self.page_end}"


class Store:
    def __init__(self, database_url: str, dim: int, fts_language: str = "french"):
        self.fts_language = fts_language
        with psycopg.connect(database_url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            version = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()[0]
        major_minor = tuple(int(x) for x in version.split(".")[:2])
        # pgvector >= 0.8 keeps scanning the HNSW index until enough rows pass a filter,
        # so "ask about this one PDF" still returns k results.
        self._iterative_scan = major_minor >= (0, 8)
        self.pool = ConnectionPool(
            database_url, min_size=1, max_size=5, configure=register_vector, open=True
        )
        self._init_schema(dim)

    def close(self) -> None:
        self.pool.close()

    def _init_schema(self, dim: int) -> None:
        ddl = sql.SQL(SCHEMA).format(dim=sql.Literal(dim), lang=sql.Literal(self.fts_language))
        with self.pool.connection() as conn:
            conn.execute(ddl)
            row = conn.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
            ).fetchone()
        if row and row[0] != dim:
            raise RuntimeError(
                f"The chunks table stores {row[0]}-dimension vectors but the embedding model "
                f"produces {dim}. You changed EMBEDDING_MODEL: drop the tables (or the database "
                "volume) and let the sync re-ingest everything."
            )

    # --- documents --------------------------------------------------------

    @staticmethod
    def _visibility(workspace: str | None, include_shared: bool) -> str | None:
        """WHERE clause for what one space may see: its own uploads and the shared documents."""
        conditions = []
        if include_shared:
            conditions.append("workspace IS NULL")
        if workspace:
            conditions.append("workspace = %(workspace)s")
        return "(" + " OR ".join(conditions) + ")" if conditions else None

    def list_documents(self, workspace: str | None = None, include_shared: bool = True) -> list[dict]:
        where = self._visibility(workspace, include_shared)
        if where is None:
            return []
        with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"SELECT {DOCUMENT_COLUMNS} FROM documents WHERE {where} ORDER BY mine DESC, name",
                {"workspace": workspace},
            )
            return cur.fetchall()

    def visible_document_ids(self, workspace: str | None, include_shared: bool = True) -> set[int]:
        where = self._visibility(workspace, include_shared)
        if where is None:
            return set()
        with self.pool.connection() as conn:
            rows = conn.execute(
                f"SELECT id FROM documents WHERE status = 'ready' AND {where}",
                {"workspace": workspace},
            ).fetchall()
        return {row[0] for row in rows}

    def count_documents(self) -> tuple[int, int]:
        """(all documents, ready documents), across every space."""
        with self.pool.connection() as conn:
            return conn.execute(
                "SELECT count(*), count(*) FILTER (WHERE status = 'ready') FROM documents"
            ).fetchone()

    def count_workspace_documents(self, workspace: str) -> int:
        with self.pool.connection() as conn:
            return conn.execute(
                "SELECT count(*) FROM documents WHERE workspace = %s", (workspace,)
            ).fetchone()[0]

    def delete_workspace_document(self, document_id: int, workspace: str) -> bool:
        """Delete an upload, only if it belongs to this space."""
        with self.pool.connection() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE id = %s AND workspace = %s", (document_id, workspace)
            )
            return cur.rowcount > 0

    def delete_expired_uploads(self, max_age_hours: int) -> int:
        with self.pool.connection() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE workspace IS NOT NULL "
                "AND ingested_at < now() - make_interval(hours => %s)",
                (max_age_hours,),
            )
            return cur.rowcount

    def document_checksums(self) -> dict[str, str]:
        """Checksums of the Drive documents only: the sync never touches uploads."""
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT source_id, checksum FROM documents WHERE workspace IS NULL"
            ).fetchall()
        return {source_id: checksum for source_id, checksum in rows}

    def delete_documents(self, source_ids: Sequence[str]) -> None:
        if not source_ids:
            return
        with self.pool.connection() as conn:
            conn.execute(
                "DELETE FROM documents WHERE source_id = ANY(%s) AND workspace IS NULL",
                (list(source_ids),),
            )

    def replace_document(
        self,
        file: RemoteFile,
        *,
        status: str,
        error: str | None = None,
        n_pages: int = 0,
        chunks: Sequence[Chunk] = (),
        embeddings: np.ndarray | None = None,
        workspace: str | None = None,
    ) -> int:
        """Insert or fully replace a document and its chunks, in one transaction."""
        if chunks and (embeddings is None or len(embeddings) != len(chunks)):
            raise ValueError("One embedding per chunk is required")
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("DELETE FROM documents WHERE source_id = %s", (file.file_id,))
            document_id = conn.execute(
                "INSERT INTO documents (source_id, name, checksum, modified_time, link, "
                "status, error, n_pages, n_chunks, workspace) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (
                    file.file_id, file.name, file.checksum, file.modified_time, file.link,
                    status, error, n_pages, len(chunks), workspace,
                ),
            ).fetchone()[0]
            if chunks:
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO chunks "
                        "(document_id, chunk_index, page_start, page_end, n_tokens, content, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                        [
                            (document_id, c.index, c.page_start, c.page_end, c.n_tokens, c.text, emb)
                            for c, emb in zip(chunks, embeddings)
                        ],
                    )
        return document_id

    # --- retrieval ----------------------------------------------------------

    def search(
        self,
        query_embedding: np.ndarray,
        query_text: str,
        k: int,
        document_ids: Sequence[int] | None = None,
    ) -> list[Hit]:
        params = {
            "qvec": query_embedding,
            "qtext": _or_query(query_text),
            "lang": self.fts_language,
            "doc_ids": list(document_ids) if document_ids else None,
            "candidates": max(4 * k, 40),
            "k": k,
        }
        with self.pool.connection() as conn, conn.transaction():
            if self._iterative_scan:
                conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(SEARCH, params)
                rows = cur.fetchall()
        return [
            Hit(
                chunk_id=r["id"],
                document_id=r["document_id"],
                document_name=r["document_name"],
                link=r["link"],
                chunk_index=r["chunk_index"],
                page_start=r["page_start"],
                page_end=r["page_end"],
                content=r["content"],
                score=float(r["score"]),
            )
            for r in rows
        ]


def _or_query(text: str) -> str:
    """Turn a question into an OR keyword query: a chunk only needs some of the words.

    websearch_to_tsquery never raises on user input, and the text-search config drops
    stop words ("le", "de", "the"...) and stems the rest.
    """
    words = [w.strip("\"'-") for w in text.split()]
    words = [w for w in words if any(ch.isalnum() for ch in w) and w.lower() != "or"]
    return " or ".join(words)
