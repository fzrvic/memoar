"""Compare TF-IDF keyword search vs. dense embedding cosine search and inspect chunk boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from memoar.config import MemoarConfig
from memoar.core.chunking import Chunk
from memoar.core.embeddings import LocalEmbedder, cosine_similarity
from memoar.core.retrieval import RETRIEVAL_STRATEGIES, QueryService
from memoar.core.store import load_index

CURATED_QUERIES = [
    "How do I bounce nginx without dropping traffic?",
    "What should I do if the database runs out of client slots?",
    "How fast do we need to write up an outage report?",
    "What is the exact pg_basebackup command?",
]

HYBRID_CURATED_QUERIES = [
    "What causes ERR_WEBHOOK_5042 and how do I replay failed events?",
    "What does deployctl --rollback-on-5xx do?",
    "How do we gradually shift a small percentage of live users to a new build?",
    "How do we prevent duplicate charges when retrying after a 5024 gateway failure?",
]


@dataclass
class RankedChunk:
    """A retrieved chunk paired with its similarity score."""

    chunk: Chunk
    score: float


@dataclass
class ComparisonItem:
    """Side-by-side TF-IDF and dense retrieval results for a single query."""

    query: str
    tfidf_top: list[RankedChunk]
    dense_top: list[RankedChunk]


@dataclass
class ComparisonReport:
    """Full TF-IDF vs. dense comparison and chunk boundary diagnostic report."""

    comparisons: list[ComparisonItem]
    boundary_issues: list[tuple[Chunk, list[str]]]
    total_chunks: int


def snippet(text: str, limit: int = 90) -> str:
    """Return a single-line truncated preview of a chunk."""
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 3] + "..."


def check_chunk_boundaries(chunks: list[Chunk]) -> list[tuple[Chunk, list[str]]]:
    """Identify chunks that appear split mid-sentence, inside a code fence, or inside a table."""
    issues: list[tuple[Chunk, list[str]]] = []
    for chunk in chunks:
        text = chunk.text
        reasons: list[str] = []

        stripped = text.strip()
        if chunk.start_char > 0 and stripped and stripped[0].islower():
            reasons.append("starts mid-sentence/lowercase")

        if stripped and stripped[-1] not in ".!?`":
            reasons.append("ends without terminal punctuation")

        if text.count("```") % 2 == 1:
            reasons.append("splits a fenced code block (odd ``` count)")

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines and (lines[0].startswith("|") or lines[-1].startswith("|")):
            reasons.append("touches a Markdown table boundary")

        if reasons:
            issues.append((chunk, reasons))
    return issues


def run_comparison(
    *,
    index_dir: Path | None = None,
    queries: list[str] = CURATED_QUERIES,
    top_k: int = 2,
) -> ComparisonReport:
    """Run TF-IDF vs. dense cosine search on curated queries and check chunk boundaries."""
    resolved_index_dir = (
        index_dir if index_dir is not None else MemoarConfig.resolve().index_dir
    )
    index = load_index(resolved_index_dir)
    embedder = LocalEmbedder(model_name=index.model)

    vectorizer = TfidfVectorizer()
    tfidf_matrix = (
        vectorizer.fit_transform([chunk.text for chunk in index.chunks]).toarray().astype(np.float32)
    )

    comparisons: list[ComparisonItem] = []
    k = max(1, min(top_k, len(index.chunks)))

    for query in queries:
        dense_scores = cosine_similarity(embedder.embed_query(query), index.embeddings)
        tfidf_query = vectorizer.transform([query]).toarray().astype(np.float32)[0]
        tfidf_scores = cosine_similarity(tfidf_query, tfidf_matrix)

        dense_indices = np.argsort(dense_scores)[::-1][:k]
        tfidf_indices = np.argsort(tfidf_scores)[::-1][:k]

        comparisons.append(
            ComparisonItem(
                query=query,
                tfidf_top=[
                    RankedChunk(index.chunks[int(idx)], float(tfidf_scores[int(idx)]))
                    for idx in tfidf_indices
                ],
                dense_top=[
                    RankedChunk(index.chunks[int(idx)], float(dense_scores[int(idx)]))
                    for idx in dense_indices
                ],
            )
        )

    return ComparisonReport(
        comparisons=comparisons,
        boundary_issues=check_chunk_boundaries(index.chunks),
        total_chunks=len(index.chunks),
    )


def format_comparison_report(report: ComparisonReport) -> str:
    """Format a ComparisonReport for terminal output."""
    lines: list[str] = [
        "TF-IDF (Sparse Keyword) vs. Dense Embedding Cosine Similarity",
        "=" * 78,
    ]

    for item in report.comparisons:
        lines.append(f"\nQuery: {item.query}")
        lines.append("  [TF-IDF Top-2]")
        for rank, match in enumerate(item.tfidf_top, start=1):
            lines.append(
                f"    {rank}. score={match.score:.4f} | {match.chunk.chunk_id} | {snippet(match.chunk.text)}"
            )

        lines.append("  [Dense Embedding Top-2]")
        for rank, match in enumerate(item.dense_top, start=1):
            lines.append(
                f"    {rank}. score={match.score:.4f} | {match.chunk.chunk_id} | {snippet(match.chunk.text)}"
            )

    lines.extend(
        [
            "\n" + "=" * 78,
            "Chunk Boundary Check (Why fixed character chunking breaks structure)",
            "=" * 78,
            f"Flagged {len(report.boundary_issues)} / {report.total_chunks} chunks with boundary artifacts:",
        ]
    )
    for chunk, reasons in report.boundary_issues:
        lines.append(
            f"  - {chunk.chunk_id} (chars {chunk.start_char}-{chunk.end_char}): {', '.join(reasons)}"
        )

    return "\n".join(lines)


@dataclass
class HybridComparisonItem:
    """Retrieval results across naive, bm25, hybrid, and hybrid-rerank for one query."""

    query: str
    by_strategy: dict[str, list[RankedChunk]]


@dataclass
class HybridComparisonReport:
    """Side-by-side comparison across all 4 retrieval strategies."""

    comparisons: list[HybridComparisonItem]
    candidate_k: int


def run_hybrid_comparison(
    *,
    index_dir: Path | None = None,
    queries: list[str] = HYBRID_CURATED_QUERIES,
    top_k: int = 2,
    candidate_k: int = 20,
) -> HybridComparisonReport:
    """Compare naive, bm25, hybrid (RRF), and hybrid-rerank across curated API/CLI queries."""
    service = QueryService.from_index_dir(index_dir)
    comparisons: list[HybridComparisonItem] = []

    for query in queries:
        by_strategy: dict[str, list[RankedChunk]] = {}
        for strategy in RETRIEVAL_STRATEGIES:
            hits = service.retrieve(
                query, top_k=top_k, strategy=strategy, candidate_k=candidate_k
            )
            by_strategy[strategy] = [RankedChunk(chunk, score) for chunk, score in hits]
        comparisons.append(HybridComparisonItem(query=query, by_strategy=by_strategy))

    return HybridComparisonReport(comparisons=comparisons, candidate_k=candidate_k)


def format_hybrid_comparison_report(report: HybridComparisonReport) -> str:
    """Format a HybridComparisonReport for terminal output."""
    lines: list[str] = [
        f"Retrieval Strategy Comparison (candidate_k={report.candidate_k})",
        "=" * 78,
    ]
    for item in report.comparisons:
        lines.append(f"\nQuery: {item.query}")
        for strategy in RETRIEVAL_STRATEGIES:
            lines.append(f"  [{strategy}]")
            for rank, match in enumerate(item.by_strategy.get(strategy, []), start=1):
                lines.append(
                    f"    {rank}. score={match.score:.4f} | {match.chunk.chunk_id} | {snippet(match.chunk.text)}"
                )
    return "\n".join(lines)
