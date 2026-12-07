"""Dense, sparse BM25, RRF hybrid, and cross-encoder reranking retrieval."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from memoar.config import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_RERANKER_MODEL,
    MemoarConfig,
)
from memoar.core.bm25 import BM25Index
from memoar.core.chunking import Chunk
from memoar.core.embeddings import LocalEmbedder, cosine_similarity
from memoar.core.generation import QueryResult, build_grounded_prompt, call_ollama
from memoar.core.rerank import CrossEncoderReranker, reciprocal_rank_fusion
from memoar.core.store import load_index

RETRIEVAL_STRATEGIES = ("naive", "bm25", "hybrid", "hybrid-rerank")


def retrieve_top_k(
    question: str,
    embedder: LocalEmbedder,
    chunks: list[Chunk],
    matrix: np.ndarray,
    top_k: int,
) -> list[tuple[Chunk, float]]:
    """Return top-k (Chunk, cosine_score) pairs sorted by descending similarity."""
    query_vec = embedder.embed_query(question)
    scores = cosine_similarity(query_vec, matrix)
    k = max(1, min(top_k, len(chunks)))
    top_indices = np.argsort(scores)[::-1][:k]
    return [(chunks[int(idx)], float(scores[int(idx)])) for idx in top_indices]


class QueryService:
    """Stateful query runner over an in-memory index, BM25 scorer, and local models."""

    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedder: LocalEmbedder | None = None,
        *,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
        bm25: BM25Index | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder
        self.bm25 = bm25 if bm25 is not None else BM25Index.from_chunks(chunks)
        self.reranker_model = reranker_model
        self._reranker: CrossEncoderReranker | None = reranker

    def _get_reranker(self) -> CrossEncoderReranker:
        if self._reranker is None or self._reranker.model_name != self.reranker_model:
            self._reranker = CrossEncoderReranker(model_name=self.reranker_model)
        return self._reranker

    @classmethod
    def from_index_dir(
        cls,
        index_dir: Path | None = None,
        *,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ) -> QueryService:
        """Load the index and initialize the matching local embedder and BM25 index."""
        resolved_index_dir = (
            index_dir if index_dir is not None else MemoarConfig.resolve().index_dir
        )
        index = load_index(resolved_index_dir)
        embedder = LocalEmbedder(model_name=index.model)
        return cls(
            chunks=index.chunks,
            embeddings=index.embeddings,
            embedder=embedder,
            reranker_model=reranker_model,
        )

    def retrieve(
        self,
        question: str,
        *,
        top_k: int = 3,
        strategy: str = "hybrid-rerank",
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> list[tuple[Chunk, float]]:
        """Retrieve top-k chunks using naive, bm25, hybrid (RRF), or hybrid-rerank."""
        if strategy not in RETRIEVAL_STRATEGIES:
            raise ValueError(
                f"Unknown retrieval strategy '{strategy}'. Choose from {RETRIEVAL_STRATEGIES}."
            )
        if not self.chunks:
            return []

        k = max(1, min(top_k, len(self.chunks)))
        if strategy == "bm25":
            bm25_scores = self.bm25.score_all(question)
            top_indices = np.argsort(bm25_scores)[::-1][:k]
            return [(self.chunks[int(idx)], float(bm25_scores[int(idx)])) for idx in top_indices]

        if self.embedder is None:
            raise RuntimeError("LocalEmbedder is required for dense and hybrid retrieval.")

        if strategy == "naive":
            return retrieve_top_k(question, self.embedder, self.chunks, self.embeddings, k)

        pool = min(max(candidate_k, k), len(self.chunks))
        query_vec = self.embedder.embed_query(question)
        dense_scores = cosine_similarity(query_vec, self.embeddings)
        dense_ranked = [int(i) for i in np.argsort(dense_scores)[::-1][:pool]]

        bm25_scores = self.bm25.score_all(question)
        bm25_ranked = [
            int(i) for i in np.argsort(bm25_scores)[::-1][:pool] if bm25_scores[int(i)] > 0
        ]

        fused = reciprocal_rank_fusion([dense_ranked, bm25_ranked], k=rrf_k)
        if strategy == "hybrid":
            return [(self.chunks[idx], score) for idx, score in fused[:k]]

        candidates = [self.chunks[idx] for idx, _score in fused[:pool]]
        return self._get_reranker().rerank(question, candidates, top_k=k)

    def ask(
        self,
        question: str,
        *,
        top_k: int = 3,
        strategy: str = "hybrid-rerank",
        candidate_k: int = 20,
        llm: str = "auto",
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
    ) -> QueryResult:
        """Retrieve top-k chunks and optionally generate a grounded answer via Ollama."""
        retrieved = self.retrieve(
            question, top_k=top_k, strategy=strategy, candidate_k=candidate_k
        )
        prompt = build_grounded_prompt(question, retrieved)

        llm_answer: str | None = None
        ollama_error: str | None = None
        if llm in ("auto", "ollama"):
            llm_answer, err = call_ollama(prompt, ollama_model, ollama_url)
            if llm_answer is None and err is not None:
                if llm == "ollama" or err.startswith("[!] Ollama returned HTTP"):
                    ollama_error = err

        return QueryResult(
            question=question,
            retrieved=retrieved,
            prompt=prompt,
            llm_answer=llm_answer,
            ollama_error=ollama_error,
            strategy=strategy,
        )
