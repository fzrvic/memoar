"""Reciprocal Rank Fusion (RRF) and local Cross-Encoder reranking."""

from __future__ import annotations

from collections import defaultdict

from memoar.chunking import Chunk

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]], *, k: int = 60
) -> list[tuple[int, float]]:
    """Fuse multiple 0-based doc-index rankings using Reciprocal Rank Fusion."""
    rrf_scores: dict[int, float] = defaultdict(float)
    first_seen: dict[int, int] = {}
    order = 0

    for ranking in ranked_lists:
        for rank, doc_idx in enumerate(ranking, start=1):
            rrf_scores[doc_idx] += 1.0 / (k + rank)
            if doc_idx not in first_seen:
                first_seen[doc_idx] = order
                order += 1

    return sorted(
        rrf_scores.items(),
        key=lambda item: (-item[1], first_seen[item[0]], item[0]),
    )


class CrossEncoderReranker:
    """Wrapper around a local sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        # Lazy import keeps CLI startup fast when reranking is not invoked.
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self, query: str, candidates: list[Chunk], *, top_k: int = 3
    ) -> list[tuple[Chunk, float]]:
        """Score (query, candidate) pairs jointly and return top-k descending."""
        if not candidates:
            return []

        pairs = [(query, chunk.text) for chunk in candidates]
        raw_scores = self.model.predict(pairs, show_progress_bar=False)
        scored = [
            (chunk, float(score)) for chunk, score in zip(candidates, raw_scores)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, min(top_k, len(scored)))]
