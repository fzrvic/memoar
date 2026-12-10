"""Unit tests for QueryService retrieval strategies, transforms, filtering, and ask()."""

from __future__ import annotations

import numpy as np
import pytest

from memoar.core.chunking import Chunk
from memoar.core.generation import LLMConfig
from memoar.core.retrieval import QueryService


class _FakeEmbedder:
    model_name = "fake-embed"

    def embed_query(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.array(
            [
                float("nginx" in lower),
                float("postgres" in lower),
                float("raft" in lower),
            ],
            dtype=np.float32,
        )
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else np.array([1e-6, 0.0, 0.0], dtype=np.float32)


class _FakeReranker:
    def __init__(self, model_name: str = "fake-rerank") -> None:
        self.model_name = model_name
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(self, query: str, candidates: list[Chunk], *, top_k: int = 3) -> list[tuple[Chunk, float]]:
        self.calls.append((query, [c.chunk_id for c in candidates], top_k))
        # Prefer postgres chunk if present, else reverse order.
        scored = [
            (c, 0.99 if "postgres" in c.text.lower() else 0.5 - idx * 0.05)
            for idx, c in enumerate(candidates)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def _sample_service(*, with_embedder: bool = True, with_reranker: bool = True) -> tuple[QueryService, _FakeReranker]:
    chunks = [
        Chunk("nginx.md::0", "nginx.md", "nginx graceful worker reload", 0, 28, metadata={"team": "infra"}),
        Chunk("pg.md::0", "pg.md", "postgres pg_basebackup slot recovery", 0, 36, metadata={"team": "data"}),
        Chunk("raft.md::0", "raft.md", "raft leader election timeout", 0, 28, metadata={"team": "core"}),
    ]
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    reranker = _FakeReranker()
    qs = QueryService(
        chunks=chunks,
        embeddings=embeddings,
        embedder=_FakeEmbedder() if with_embedder else None,  # type: ignore[arg-type]
        reranker_model="fake-rerank",
        reranker=reranker if with_reranker else None,  # type: ignore[arg-type]
    )
    return qs, reranker


def test_query_service_validation_and_empty_guards() -> None:
    qs, _ = _sample_service(with_embedder=False)

    with pytest.raises(ValueError, match="Unknown retrieval strategy"):
        qs._retrieve_indices("nginx", strategy="invalid")

    with pytest.raises(RuntimeError, match="LocalEmbedder is required"):
        qs._retrieve_indices("nginx", strategy="naive")

    # BM25 works without an embedder
    bm25_hits = qs._retrieve_indices("pg_basebackup", strategy="bm25", top_k=2)
    assert bm25_hits[0][0] == 1

    # Empty allowed_indices returns []
    assert qs._retrieve_indices("pg_basebackup", strategy="bm25", allowed_indices=set()) == []

    empty_qs = QueryService(chunks=[], embeddings=np.empty((0, 3), dtype=np.float32))
    assert empty_qs._retrieve_indices("anything", strategy="bm25") == []


def test_query_service_strategies_and_reranker_dispatch() -> None:
    qs, reranker = _sample_service()

    naive_hits = qs.retrieve("nginx", strategy="naive", top_k=1)
    assert naive_hits[0][0].source == "nginx.md"

    hybrid_hits = qs.retrieve("postgres", strategy="hybrid", top_k=1)
    assert hybrid_hits[0][0].source == "pg.md"

    rerank_hits = qs.retrieve("postgres", strategy="hybrid-rerank", top_k=2, candidate_k=3)
    assert rerank_hits[0][0].source == "pg.md"
    assert len(reranker.calls) == 1

    # Allowed indices restricts results even for hybrid-rerank
    restricted = qs.retrieve("postgres", strategy="hybrid-rerank", top_k=2, allowed_indices={0, 2})
    assert all(chunk.source != "pg.md" for chunk, _score in restricted)


def test_query_service_round_robin_merge_and_multi_query_rerank(monkeypatch) -> None:
    merged = QueryService._round_robin_merge(
        [[(0, 1.0), (1, 0.8)], [(1, 0.9), (2, 0.7), (0, 0.6)]],
        top_k=3,
    )
    assert [idx for idx, _s in merged] == [0, 1, 2]

    qs, reranker = _sample_service()
    monkeypatch.setattr(
        "memoar.core.query_transform.call_ollama",
        lambda *a, **kw: ("postgres backup\npg_basebackup recovery", None),
    )
    hits, tr = qs.retrieve_transformed(
        "database backup",
        transform="multi-query",
        strategy="hybrid-rerank",
        top_k=2,
        candidate_k=3,
    )
    assert tr.mode_applied == "multi-query"
    assert hits[0][0].source == "pg.md"
    assert len(reranker.calls) == 1


def test_query_service_resolve_filter_combines_explicit_and_self_query(monkeypatch) -> None:
    qs, _ = _sample_service()
    monkeypatch.setattr(
        "memoar.core.retrieval.extract_self_query",
        lambda *a, **kw: type(
            "Plan",
            (),
            {
                "semantic_query": "worker reload",
                "filter": qs.resolve_filter_and_query("", metadata_filter="team=infra")[1],
            },
        )(),
    )
    semantic_q, filt, allowed = qs.resolve_filter_and_query(
        "infra worker reload",
        self_query=True,
        metadata_filter="team=infra",
    )
    assert semantic_q == "worker reload"
    assert filt is not None and filt.logic == "and"
    assert allowed == {0}


def test_query_service_ask_llm_modes_error_handling_and_history_flag(monkeypatch) -> None:
    qs, _ = _sample_service()

    # llm="none" skips Ollama
    res_none = qs.ask("nginx", strategy="bm25", llm="none")
    assert res_none.llm_answer is None
    assert res_none.ollama_error is None

    # Zero-match metadata filter short-circuits without calling Ollama
    res_empty_filter = qs.ask("nginx", strategy="bm25", llm="ollama", metadata_filter="team=missing")
    assert res_empty_filter.llm_answer == "No indexed documents match the requested metadata filters."
    assert res_empty_filter.matched_chunk_count == 0

    # llm="auto" suppresses connection error, but llm="ollama" surfaces it
    monkeypatch.setattr(
        "memoar.core.retrieval.call_ollama",
        lambda *a, **kw: (None, "[!] Could not reach Ollama at http://localhost:11434/api/generate"),
    )
    res_auto = qs.ask("nginx", strategy="bm25", llm="auto")
    assert res_auto.ollama_error is None

    res_ollama = qs.ask("nginx", strategy="bm25", llm="ollama")
    assert res_ollama.ollama_error is not None and "Could not reach Ollama" in res_ollama.ollama_error

    # HTTP error is surfaced even under llm="auto"
    monkeypatch.setattr(
        "memoar.core.retrieval.call_ollama",
        lambda *a, **kw: (None, "[!] Ollama returned HTTP 500 (http://localhost:11434/api/generate): boom"),
    )
    res_http = qs.ask("nginx", strategy="bm25", llm="auto")
    assert res_http.ollama_error is not None and "HTTP 500" in res_http.ollama_error

    # include_history_in_prompt=False rewrites query but omits Recent Conversation from prompt
    monkeypatch.setattr(
        "memoar.core.retrieval.rewrite_standalone_query",
        lambda *a, **kw: "nginx graceful worker reload",
    )
    monkeypatch.setattr(
        "memoar.core.retrieval.call_ollama",
        lambda *a, **kw: ("Use nginx -s reload [nginx.md].", None),
    )
    res_no_hist = qs.ask(
        "How do I reload it?",
        strategy="bm25",
        llm="ollama",
        history="User: What is nginx?\nTutor: A web server.",
        include_history_in_prompt=False,
    )
    assert res_no_hist.rewritten_query == "nginx graceful worker reload"
    assert "Recent Conversation:" not in res_no_hist.prompt


def test_query_service_ask_openai_compatible_and_errors(monkeypatch) -> None:
    chunks = [Chunk("nginx.md::0", "nginx.md", "Reload nginx with nginx -s reload.", 0, 34)]
    qs = QueryService(chunks=chunks, embeddings=np.ones((1, 3), dtype=np.float32), embedder=_FakeEmbedder())
    ext_cfg = LLMConfig(
        provider="openai",
        model="gpt-4o-mini",
        url="https://api.openai.com/v1",
        api_key="sk-test-key",
    )

    monkeypatch.setattr(
        "memoar.core.retrieval.call_llm",
        lambda prompt, cfg, **kw: (f"Answered by {cfg.model} [nginx.md].", None),
    )
    res_ok = qs.ask("How do I reload nginx?", strategy="bm25", llm="auto", llm_config=ext_cfg)
    assert res_ok.llm_answer == "Answered by gpt-4o-mini [nginx.md]."
    assert res_ok.llm_provider == "openai"
    assert res_ok.llm_model == "gpt-4o-mini"
    assert res_ok.llm_error is None

    # External provider errors surface even under llm="auto"
    monkeypatch.setattr(
        "memoar.core.retrieval.call_llm",
        lambda prompt, cfg, **kw: (None, "[!] Missing API key for OpenAI-compatible endpoint"),
    )
    res_err = qs.ask("How do I reload nginx?", strategy="bm25", llm="auto", llm_config=ext_cfg)
    assert res_err.llm_answer is None
    assert res_err.llm_error is not None and "Missing API key" in res_err.llm_error
    assert res_err.ollama_error == res_err.llm_error

    with pytest.raises(ValueError, match="Requested '--llm openai'"):
        qs.ask("How do I reload nginx?", strategy="bm25", llm="openai")
