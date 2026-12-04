from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Final

import litellm
from litellm.proxy.common_utils.pgvector_store import _parse_vector, text_hash
from litellm.proxy.common_utils.semantic_text_index import SemanticTextIndex, Vector

MODEL: Final = "embeddings"


class MemoryStore:
    def __init__(self, rows: Mapping[str, Vector] | None = None) -> None:
        self.rows: dict[str, Vector] = dict(rows or {})  # mutable-ok: test double for the table
        self.loads = 0
        self.saves: list[int] = []  # mutable-ok: test spy recording save sizes

    async def load(self, embedding_model: str, texts: Sequence[str]) -> Mapping[str, Vector]:
        self.loads += 1
        return {text: self.rows[text] for text in texts if text in self.rows}

    async def save(self, embedding_model: str, vectors: Mapping[str, Vector]) -> None:
        self.saves.append(len(vectors))
        self.rows.update(vectors)


class CountingEmbedder:
    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls: list[int] = []  # mutable-ok: test spy recording input counts
        self.fail_on_call = fail_on_call

    async def __call__(self, texts: Sequence[str]) -> Sequence[Vector]:
        self.calls.append(len(texts))
        if self.fail_on_call == len(self.calls):
            raise litellm.RateLimitError(message="rate limited", model=MODEL, llm_provider="gemini")
        return tuple((float(len(t)), 1.0) for t in texts)


def test_vector_text_round_trip_and_stable_hash() -> None:
    assert _parse_vector("[0.1,2,1e-05]") == (0.1, 2.0, 1e-05)
    assert text_hash("a") == text_hash("a") != text_hash("b")


def test_new_index_reads_vectors_from_the_store_instead_of_embedding_them() -> None:
    texts = tuple(f"tool {i}" for i in range(5))
    store = MemoryStore({t: (float(len(t)), 1.0) for t in texts})
    embedder = CountingEmbedder()
    scores = asyncio.run(SemanticTextIndex(store=store).scores("q", texts, embedder, MODEL))
    assert isinstance(scores, tuple) and len(scores) == 5
    assert embedder.calls == [1]  # only the query


def test_fresh_vectors_are_saved_so_a_restart_does_not_re_embed() -> None:
    texts = tuple(f"tool {i}" for i in range(5))
    store = MemoryStore()
    asyncio.run(SemanticTextIndex(store=store).scores("q", texts, CountingEmbedder(), MODEL))
    assert set(store.rows) == set(texts)
    again = CountingEmbedder()
    asyncio.run(SemanticTextIndex(store=store).scores("q", texts, again, MODEL))
    assert again.calls == [1]


def test_rate_limit_mid_corpus_keeps_the_chunks_that_succeeded() -> None:
    texts = tuple(f"tool {i}" for i in range(250))
    store = MemoryStore()
    embedder = CountingEmbedder(fail_on_call=3)
    index = SemanticTextIndex(store=store)
    result = asyncio.run(index.scores("q", texts, embedder, MODEL))
    assert not isinstance(result, tuple)
    assert len(store.rows) == 200  # two chunks of 100 survived
    retry = CountingEmbedder()
    done = asyncio.run(index.scores("q", texts, retry, MODEL))
    assert isinstance(done, tuple) and sum(retry.calls) == 51  # 50 missing texts + the query


def test_a_broken_store_never_breaks_search() -> None:
    class BrokenStore:
        async def load(self, embedding_model: str, texts: Sequence[str]) -> Mapping[str, Vector]:
            raise RuntimeError("db down")

        async def save(self, embedding_model: str, vectors: Mapping[str, Vector]) -> None:
            raise RuntimeError("db down")

    scores = asyncio.run(SemanticTextIndex(store=BrokenStore()).scores("q", ("a", "b"), CountingEmbedder(), MODEL))
    assert isinstance(scores, tuple) and len(scores) == 2
