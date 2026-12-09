"""Unit and integration tests for pre-retrieval query transformations (Multi-Query, HyDE, Decompose)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from memoar.config import MemoarConfig
from memoar.core.chunking import Chunk
from memoar.core.query_transform import (
    classify_query_transform,
    decompose_question,
    generate_hypothetical_document,
    generate_multi_queries,
    transform_query,
)
from memoar.core.retrieval import QueryService
from memoar.core.service import MemoarService
from memoar.core.store import save_index


class _KeywordVectorEmbedder:
    """Deterministic lightweight embedder mapping domain terms to orthogonal axes."""

    model_name = "fake-embedder"

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        lower = text.lower()
        v = np.array(
            [
                float("hyde" in lower or "hypothetical" in lower),
                float("rewrite" in lower or "query" in lower),
                float("reflection" in lower or "self-rag" in lower or "critique" in lower),
                float("non-parametric" in lower or "dense passage" in lower or "lewis" in lower),
            ],
            dtype=np.float32,
        )
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else np.array([0.0, 0.0, 0.0, 1e-6], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts])


def test_generate_multi_queries_parses_and_deduplicates(monkeypatch) -> None:
    def _fake_ollama(prompt: str, model: str, url: str, **kwargs):
        return (
            "Here are 3 variations:\n"
            "1. query rewriting before document retrieval\n"
            "2. \"how to fix bad search queries before looking up documents\"\n"
            "- reformulate vague prompts for RAG search\n"
            "3. Search Query: improving under-specified retrieval prompts\n",
            None,
        )

    monkeypatch.setattr("memoar.core.query_transform.call_ollama", _fake_ollama)
    queries = generate_multi_queries(
        "how to fix bad search queries before looking up documents",
        num_variations=3,
    )
    assert queries[0] == "how to fix bad search queries before looking up documents"
    assert len(queries) == 4
    assert "query rewriting before document retrieval" in queries
    assert "reformulate vague prompts for RAG search" in queries
    assert "improving under-specified retrieval prompts" in queries


def test_generate_multi_queries_falls_back_on_ollama_error(monkeypatch) -> None:
    monkeypatch.setattr(
        "memoar.core.query_transform.call_ollama",
        lambda *args, **kwargs: (None, "[!] Ollama offline"),
    )
    assert generate_multi_queries("vague prompt") == ["vague prompt"]


def test_generate_hypothetical_document_and_fallback(monkeypatch) -> None:
    monkeypatch.setattr(
        "memoar.core.query_transform.call_ollama",
        lambda *args, **kwargs: ('"HyDE generates a hypothetical document and embeds it."', None),
    )
    doc = generate_hypothetical_document("fake answer embedding")
    assert doc == "HyDE generates a hypothetical document and embeds it."

    monkeypatch.setattr(
        "memoar.core.query_transform.call_ollama",
        lambda *args, **kwargs: (None, "[!] connection refused"),
    )
    assert generate_hypothetical_document("fake answer embedding") is None


def test_decompose_question_parses_subquestions(monkeypatch) -> None:
    monkeypatch.setattr(
        "memoar.core.query_transform.call_ollama",
        lambda *args, **kwargs: (
            "1. How does RAG parameterize non-parametric memory?\n"
            "2. How does Self-RAG use reflection tokens to critique passages?\n",
            None,
        ),
    )
    subs = decompose_question("Compare RAG memory and Self-RAG reflection tokens")
    assert subs == [
        "How does RAG parameterize non-parametric memory?",
        "How does Self-RAG use reflection tokens to critique passages?",
    ]


def test_classify_query_transform_handles_exact_tokens_and_llm(monkeypatch) -> None:
    called = False

    def _should_not_run(*args, **kwargs):
        nonlocal called
        called = True
        return ("hyde", None)

    monkeypatch.setattr("memoar.core.query_transform.call_ollama", _should_not_run)
    assert classify_query_transform("What causes ERR_WEBHOOK_5042?") == "none"
    assert classify_query_transform("What does --rollback-on-5xx do?") == "none"
    assert called is False

    monkeypatch.setattr(
        "memoar.core.query_transform.call_ollama",
        lambda *args, **kwargs: ("decompose", None),
    )
    assert classify_query_transform("Compare RAG and Self-RAG") == "decompose"


def test_transform_query_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unknown query transform"):
        transform_query("test", mode="invalid-mode")


def test_retrieve_transformed_hyde_uses_hypothetical_embedding(monkeypatch) -> None:
    chunks = [
        Chunk("rag.pdf::chunk_0", "rag.pdf", "Lewis et al. non-parametric dense passage memory", 0, 50),
        Chunk("hyde.pdf::chunk_0", "hyde.pdf", "HyDE zero-shot hypothetical document embedding", 0, 48),
    ]
    embedder = _KeywordVectorEmbedder()
    embeddings = embedder.embed_texts([c.text for c in chunks])
    qs = QueryService(chunks=chunks, embeddings=embeddings, embedder=embedder)

    monkeypatch.setattr(
        "memoar.core.query_transform.call_ollama",
        lambda *args, **kwargs: (
            "HyDE constructs a hypothetical document passage for dense embedding search.",
            None,
        ),
    )

    # Raw prompt has zero keyword/axis overlap with either chunk, while HyDE bridges it.
    hits, tr = qs.retrieve_transformed(
        "fake passage search",
        transform="hyde",
        strategy="naive",
        top_k=1,
    )
    assert tr.mode_applied == "hyde"
    assert tr.hypothetical_doc is not None
    assert hits[0][0].source == "hyde.pdf"


def test_retrieve_transformed_decompose_balances_subquestions(monkeypatch) -> None:
    chunks = [
        Chunk("rag.pdf::chunk_0", "rag.pdf", "Lewis et al. non-parametric memory in RAG", 0, 42),
        Chunk("rag.pdf::chunk_1", "rag.pdf", "Dense passage index for Lewis RAG", 43, 78),
        Chunk("self_rag.pdf::chunk_0", "self_rag.pdf", "Self-RAG reflection tokens critique passages", 0, 44),
    ]
    embedder = _KeywordVectorEmbedder()
    embeddings = embedder.embed_texts([c.text for c in chunks])
    qs = QueryService(chunks=chunks, embeddings=embeddings, embedder=embedder)

    monkeypatch.setattr(
        "memoar.core.query_transform.call_ollama",
        lambda *args, **kwargs: (
            "1. How does Lewis RAG use non-parametric memory?\n"
            "2. How does Self-RAG use reflection tokens?\n",
            None,
        ),
    )

    hits, tr = qs.retrieve_transformed(
        "Compare RAG memory and Self-RAG reflection tokens",
        transform="decompose",
        strategy="hybrid",
        top_k=2,
    )
    assert tr.mode_applied == "decompose"
    assert len(tr.queries) == 2
    sources = {chunk.source for chunk, _score in hits}
    assert sources == {"rag.pdf", "self_rag.pdf"}


def test_service_ask_composes_conversation_rewrite_and_multi_query(monkeypatch, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    index_dir = tmp_path / "index"
    data_dir.mkdir()

    chunks = [
        Chunk("rewrite.pdf::chunk_0", "rewrite.pdf", "Rewrite-Retrieve-Read query rewriting with RL", 0, 44),
        Chunk("hyde.pdf::chunk_0", "hyde.pdf", "HyDE hypothetical document embeddings", 0, 37),
    ]
    embedder = _KeywordVectorEmbedder()
    save_index(
        index_dir,
        model=embedder.model_name,
        chunk_size=400,
        overlap=80,
        chunks=chunks,
        embeddings=embedder.embed_texts([c.text for c in chunks]),
    )

    cfg = MemoarConfig.resolve(data_dir=data_dir, index_dir=index_dir, eval_dir=tmp_path / "eval")
    service = MemoarService(cfg)
    service._embedder = embedder

    def _fake_ollama(prompt: str, model: str, url: str, **kwargs) -> tuple[str | None, str | None]:
        if "Follow-up Question:" in prompt:
            return ("How does Rewrite-Retrieve-Read optimize query rewriting?", None)
        if "Query Variations:" in prompt:
            return ("query rewriting optimization in Rewrite-Retrieve-Read\nrewrite retrieve read RL", None)
        return ("Rewrite-Retrieve-Read trains the rewriter with RL [rewrite.pdf].", None)

    monkeypatch.setattr("memoar.core.conversation.call_ollama", _fake_ollama)
    monkeypatch.setattr("memoar.core.query_transform.call_ollama", _fake_ollama)
    monkeypatch.setattr("memoar.core.retrieval.call_ollama", _fake_ollama)

    turn1 = service.ask(
        "What is Rewrite-Retrieve-Read?",
        strategy="hybrid",
        session_id="paper-chat",
        transform="none",
    )
    assert turn1["turn_count"] == 1

    turn2 = service.ask(
        "How does it train its rewriter?",
        strategy="hybrid",
        session_id="paper-chat",
        transform="multi-query",
        num_variations=2,
    )
    assert turn2["rewritten_query"] == "How does Rewrite-Retrieve-Read optimize query rewriting?"
    assert turn2["transform"] == "multi-query"
    assert len(turn2["transformed_queries"]) == 3
    assert turn2["retrieved"][0]["source"] == "rewrite.pdf"
    assert turn2["citations"] == ["rewrite.pdf"]
