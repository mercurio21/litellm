"""Durable vector cache for SemanticTextIndex, kept in Postgres with the pgvector extension.

The table is created on first use (CREATE EXTENSION / CREATE TABLE IF NOT EXISTS), not by a Prisma migration, so a
deployment whose Postgres has no pgvector simply runs without persistence instead of failing its migrations.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from itertools import islice
from types import MappingProxyType
from typing import Final

from litellm._logging import verbose_proxy_logger

Vector = tuple[float, ...]

TABLE: Final = '"LiteLLM_TextEmbedding"'
_LOAD_BATCH: Final = 200
_SAVE_BATCH: Final = 50

_CREATE_EXTENSION: Final = "CREATE EXTENSION IF NOT EXISTS vector"
# `vector` without a dimension: any embedding model fits, and no ANN index is needed for a few thousand rows.
_CREATE_TABLE: Final = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    model TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    embedding vector NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (model, text_hash)
)
"""
_LOAD: Final = f"""
SELECT text_hash, embedding::text AS embedding FROM {TABLE}
WHERE model = $1 AND text_hash = ANY(string_to_array($2, ','))
"""
_SAVE: Final = f"""
INSERT INTO {TABLE} (model, text_hash, embedding)
SELECT $1, u.h, u.e::vector FROM unnest(string_to_array($2, '|'), string_to_array($3, '|')) AS u(h, e)
ON CONFLICT (model, text_hash) DO UPDATE SET embedding = EXCLUDED.embedding, updated_at = now()
"""


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _parse_vector(raw: str) -> Vector:
    return tuple(float(part) for part in raw.strip("[]").split(",") if part)


def _batches(items: Sequence[str], size: int) -> Sequence[Sequence[str]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


class PgVectorStore:
    """Loads and saves (embedding model, text) -> vector rows through the proxy's Prisma client."""

    def __init__(self) -> None:
        self._ready: bool | None = None

    async def _db(self):
        from litellm.proxy import proxy_server

        client = proxy_server.prisma_client
        if client is None:
            return None
        if self._ready is None:
            try:
                await client.db.execute_raw(_CREATE_EXTENSION)
                await client.db.execute_raw(_CREATE_TABLE)
                self._ready = True
            except Exception as exc:  # noqa: BLE001 - no pgvector means no persistence, never a failed search
                verbose_proxy_logger.warning("vector cache disabled, pgvector is not available: %s", exc)
                self._ready = False
        return client.db if self._ready else None

    async def load(self, embedding_model: str, texts: Sequence[str]) -> Mapping[str, Vector]:
        db = await self._db()
        if db is None or not texts:
            return MappingProxyType({})
        by_hash: Final = {text_hash(text): text for text in texts}
        found: dict[str, Vector] = {}  # mutable-ok: local accumulator
        for batch in _batches(tuple(by_hash), _LOAD_BATCH):
            rows = await db.query_raw(_LOAD, embedding_model, ",".join(batch))
            found.update({by_hash[row["text_hash"]]: _parse_vector(row["embedding"]) for row in rows})
        return MappingProxyType(found)

    async def save(self, embedding_model: str, vectors: Mapping[str, Vector]) -> None:
        db = await self._db()
        if db is None or not vectors:
            return
        items: Final = tuple(vectors.items())
        for start in range(0, len(items), _SAVE_BATCH):
            chunk = tuple(islice(items, start, start + _SAVE_BATCH))
            await db.execute_raw(
                _SAVE,
                embedding_model,
                "|".join(text_hash(text) for text, _ in chunk),
                "|".join("[" + ",".join(repr(x) for x in vector) + "]" for _, vector in chunk),
            )
