"""Unit tests for LocalEmbedder, cosine_similarity, and CrossEncoderReranker."""

from __future__ import annotations

import sys
from types import ModuleType

import numpy as np
import pytest

from memoar.core.chunking import Chunk
from memoar.core.embeddings import LocalEmbedder, cosine_similarity
from memoar.core.rerank import CrossEncoderReranker


def _install_fake_sentence_transformers(monkeypatch, *, dim: int = 4) -> dict[str, list]:
    calls: dict[str, list] = {"encode": [], "predict": []}

    class _FakeSentenceTransformer:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def get_sentence_embedding_dimension(self) -> int:
            return dim

        def encode(self, payload, convert_to_numpy: bool = True, show_progress_bar: bool = False):
            calls["encode"].append(payload)
            if isinstance(payload, list):
                return np.ones((len(payload), dim), dtype=np.float64)
            return np.arange(dim, dtype=np.float64)

    class _FakeCrossEncoder:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def predict(self, pairs, show_progress_bar: bool = False):
            calls["predict"].append(pairs)
            # Assign deterministic scores: higher if "target" is in candidate text.
            return [0.95 if "target" in text else 0.1 * (i + 1) for i, (_q, text) in enumerate(pairs)]

    fake_mod = ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = _FakeSentenceTransformer  # type: ignore[attr-defined]
    fake_mod.CrossEncoder = _FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)
    return calls


def test_local_embedder_handles_empty_and_normal_inputs(monkeypatch) -> None:
    calls = _install_fake_sentence_transformers(monkeypatch, dim=4)
    embedder = LocalEmbedder(model_name="fake-mini")
    assert embedder.model_name == "fake-mini"

    empty = embedder.embed_texts([])
    assert empty.shape == (0, 4)
    assert empty.dtype == np.float32
    assert calls["encode"] == []

    mat = embedder.embed_texts(["alpha", "beta"])
    assert mat.shape == (2, 4)
    assert mat.dtype == np.float32

    vec = embedder.embed_query("alpha")
    assert vec.shape == (4,)
    assert vec.dtype == np.float32
    assert len(calls["encode"]) == 2


def test_cosine_similarity_handles_empty_zero_norms_and_angles() -> None:
    q = np.array([1.0, 0.0], dtype=np.float32)
    empty_matrix = np.empty((0, 2), dtype=np.float32)
    empty_scores = cosine_similarity(q, empty_matrix)
    assert empty_scores.shape == (0,)
    assert empty_scores.dtype == np.float32

    matrix = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )
    scores = cosine_similarity(q, matrix)
    assert np.all(np.isfinite(scores))
    assert scores[0] == pytest.approx(1.0, abs=1e-5)
    assert scores[1] == pytest.approx(0.0, abs=1e-5)
    assert scores[2] == pytest.approx(-1.0, abs=1e-5)
    assert scores[3] == pytest.approx(0.0, abs=1e-5)

    zero_q = np.array([0.0, 0.0], dtype=np.float32)
    zero_scores = cosine_similarity(zero_q, matrix)
    assert np.all(np.isfinite(zero_scores))
    assert np.allclose(zero_scores, 0.0)


def test_cross_encoder_reranker_sorts_uses_index_text_and_handles_empty(monkeypatch) -> None:
    calls = _install_fake_sentence_transformers(monkeypatch)
    reranker = CrossEncoderReranker(model_name="fake-reranker")
    assert reranker.model_name == "fake-reranker"

    assert reranker.rerank("query", [], top_k=3) == []
    assert calls["predict"] == []

    c1 = Chunk("a.md::0", "a.md", "plain text", 0, 10)
    c2 = Chunk("b.md::0", "b.md", "body", 0, 4, context_prefix="Section: target")
    c3 = Chunk("c.md::0", "c.md", "other text", 0, 10)

    ranked = reranker.rerank("find target", [c1, c2, c3], top_k=10)
    assert len(ranked) == 3
    assert ranked[0][0].chunk_id == "b.md::0"
    assert ranked[0][1] == pytest.approx(0.95)
    assert ranked[1][1] >= ranked[2][1]
    assert calls["predict"][0][1] == ("find target", "Section: target\n\nbody")

    top1 = reranker.rerank("find target", [c1, c2, c3], top_k=1)
    assert len(top1) == 1
    assert top1[0][0].chunk_id == "b.md::0"
