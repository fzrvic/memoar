"""Compare TF-IDF keyword search vs. dense embedding cosine search and inspect chunk boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from memoar.config import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    AgentConfig,
    CorrectiveConfig,
    MemoarConfig,
)
from memoar.core.agent import AgentTrace
from memoar.core.chunking import Chunk
from memoar.core.conversation import ConversationMemory, rewrite_standalone_query
from memoar.core.corrective import CorrectiveTrace
from memoar.core.embeddings import LocalEmbedder, cosine_similarity
from memoar.core.generation import LLMConfig, extract_citations, resolve_llm_config
from memoar.core.query_transform import TransformResult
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

CONVERSATIONAL_CURATED_DIALOGUE: list[tuple[str, str]] = [
    ("What are the three server states in Raft consensus?", "distributed-systems-lecture.md"),
    ("How does it handle timeouts?", "distributed-systems-lecture.md"),
    ("What happens if two candidates split the vote?", "distributed-systems-lecture.md"),
    ("How does it decide when a log entry is committed?", "distributed-systems-lecture.md"),
]

TRANSFORM_CURATED_QUERIES: list[tuple[str, list[str], str]] = [
    (
        "how to fix bad search queries before looking up documents",
        ["2305.14283_rewrite_retrieve_read.pdf"],
        "vague",
    ),
    (
        "zero-shot dense retrieval by writing a fake answer passage to embed instead of the user prompt",
        ["2212.10496_hyde.pdf"],
        "hyde",
    ),
    (
        "Compare how Lewis et al. parameterize memory in RAG versus how Self-RAG uses reflection tokens to critique retrieved passages",
        ["2005.11401_rag.pdf", "2310.11511_self_rag.pdf"],
        "multi-part",
    ),
    (
        "How does Rewrite-Retrieve-Read train its query rewriter with reinforcement learning and how does HyDE avoid task-specific training?",
        ["2305.14283_rewrite_retrieve_read.pdf", "2212.10496_hyde.pdf"],
        "multi-part",
    ),
]
TRANSFORM_MODES = ("none", "multi-query", "hyde", "decompose")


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
class ConversationalTurnComparison:
    """Side-by-side stateless vs. conversational retrieval for one dialogue turn."""

    turn_number: int
    question: str
    expected_source: str
    rewritten_query: str | None
    stateless_top: list[RankedChunk]
    conversational_top: list[RankedChunk]
    stateless_rr: float
    conversational_rr: float


@dataclass
class ConversationalComparisonReport:
    """Empirical comparison of stateless vs. conversational query-rewritten retrieval."""

    turns: list[ConversationalTurnComparison]
    strategy: str
    top_k: int
    ollama_model: str
    stateless_recall: float
    conversational_recall: float
    stateless_mrr: float
    conversational_mrr: float
    followup_stateless_recall: float
    followup_conversational_recall: float
    followup_stateless_mrr: float
    followup_conversational_mrr: float


def _reciprocal_rank(hits: list[RankedChunk], expected_source: str) -> float:
    for rank, match in enumerate(hits, start=1):
        if match.chunk.source == expected_source:
            return 1.0 / rank
    return 0.0


def run_conversational_comparison(
    *,
    index_dir: Path | None = None,
    dialogue: list[tuple[str, str]] = CONVERSATIONAL_CURATED_DIALOGUE,
    strategy: str = "hybrid-rerank",
    top_k: int = 3,
    candidate_k: int = 20,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> ConversationalComparisonReport:
    """Compare stateless raw queries vs. conversational standalone-rewritten queries."""
    active_llm_config = resolve_llm_config(
        llm_config,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
    )
    service = QueryService.from_index_dir(index_dir)
    memory = ConversationMemory()
    turn_results: list[ConversationalTurnComparison] = []

    for turn_number, (question, expected_source) in enumerate(dialogue, start=1):
        stateless_hits = [
            RankedChunk(chunk, score)
            for chunk, score in service.retrieve(
                question, top_k=top_k, strategy=strategy, candidate_k=candidate_k
            )
        ]

        history_turns = memory.turns
        conv_result = service.ask(
            question,
            top_k=top_k,
            strategy=strategy,
            candidate_k=candidate_k,
            llm="auto",
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            llm_config=active_llm_config,
            history=history_turns if history_turns else None,
            rewrite_query=bool(history_turns),
        )
        conversational_hits = [
            RankedChunk(chunk, score) for chunk, score in conv_result.retrieved
        ]
        if conv_result.llm_answer is not None:
            memory.append(
                question,
                conv_result.llm_answer,
                rewritten_query=conv_result.rewritten_query,
                citations=extract_citations(conv_result.llm_answer),
            )
        elif history_turns or turn_number == 1:
            # Keep turn context populated even in offline retrieval-only runs.
            top_snippet = snippet(conversational_hits[0].chunk.text, limit=160) if conversational_hits else ""
            memory.append(
                question,
                f"{top_snippet} [{expected_source}]",
                rewritten_query=conv_result.rewritten_query,
                citations=[expected_source],
            )

        turn_results.append(
            ConversationalTurnComparison(
                turn_number=turn_number,
                question=question,
                expected_source=expected_source,
                rewritten_query=conv_result.rewritten_query,
                stateless_top=stateless_hits,
                conversational_top=conversational_hits,
                stateless_rr=_reciprocal_rank(stateless_hits, expected_source),
                conversational_rr=_reciprocal_rank(conversational_hits, expected_source),
            )
        )

    n = len(turn_results) or 1
    followups = [t for t in turn_results if t.turn_number > 1]
    nf = len(followups) or 1

    return ConversationalComparisonReport(
        turns=turn_results,
        strategy=strategy,
        top_k=top_k,
        ollama_model=active_llm_config.model,
        stateless_recall=sum(1 for t in turn_results if t.stateless_rr > 0) / n,
        conversational_recall=sum(1 for t in turn_results if t.conversational_rr > 0) / n,
        stateless_mrr=sum(t.stateless_rr for t in turn_results) / n,
        conversational_mrr=sum(t.conversational_rr for t in turn_results) / n,
        followup_stateless_recall=sum(1 for t in followups if t.stateless_rr > 0) / nf,
        followup_conversational_recall=sum(1 for t in followups if t.conversational_rr > 0) / nf,
        followup_stateless_mrr=sum(t.stateless_rr for t in followups) / nf,
        followup_conversational_mrr=sum(t.conversational_rr for t in followups) / nf,
    )


def format_conversational_comparison_report(report: ConversationalComparisonReport) -> str:
    """Format a ConversationalComparisonReport for terminal output."""
    lines: list[str] = [
        f"Conversational RAG Comparison [strategy={report.strategy}, top_k={report.top_k}, model={report.ollama_model}]",
        "=" * 78,
    ]
    for item in report.turns:
        lines.append(f"\nTurn {item.turn_number}: {item.question} (expected: {item.expected_source})")
        if item.rewritten_query:
            lines.append(f"  Rewritten Query: {item.rewritten_query}")
        else:
            lines.append("  Rewritten Query: (none — Turn 1 or unchanged)")

        lines.append(f"  [Stateless Top-{report.top_k}] (RR={item.stateless_rr:.4f})")
        for rank, match in enumerate(item.stateless_top, start=1):
            lines.append(
                f"    {rank}. score={match.score:.4f} | {match.chunk.chunk_id} | {snippet(match.chunk.text)}"
            )

        lines.append(f"  [Conversational Top-{report.top_k}] (RR={item.conversational_rr:.4f})")
        for rank, match in enumerate(item.conversational_top, start=1):
            lines.append(
                f"    {rank}. score={match.score:.4f} | {match.chunk.chunk_id} | {snippet(match.chunk.text)}"
            )

    k = report.top_k
    lines.extend(
        [
            "\n" + "=" * 78,
            f"Summary Metrics (All {len(report.turns)} Turns):",
            f"  Stateless      -> Doc Recall@{k}: {report.stateless_recall:.4f} | MRR@{k}: {report.stateless_mrr:.4f}",
            f"  Conversational -> Doc Recall@{k}: {report.conversational_recall:.4f} | MRR@{k}: {report.conversational_mrr:.4f}",
            f"Follow-Up Turns Only (Turns 2-{len(report.turns)}):",
            f"  Stateless      -> Doc Recall@{k}: {report.followup_stateless_recall:.4f} | MRR@{k}: {report.followup_stateless_mrr:.4f}",
            f"  Conversational -> Doc Recall@{k}: {report.followup_conversational_recall:.4f} | MRR@{k}: {report.followup_conversational_mrr:.4f}",
        ]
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


@dataclass
class ConversationalTurnComparison:
    """Side-by-side stateless vs. conversational retrieval for one dialogue turn."""

    turn_number: int
    question: str
    expected_source: str
    rewritten_query: str | None
    stateless_top: list[RankedChunk]
    conversational_top: list[RankedChunk]
    stateless_rr: float
    conversational_rr: float


@dataclass
class ConversationalComparisonReport:
    """Empirical comparison of stateless vs. conversational query-rewritten retrieval."""

    turns: list[ConversationalTurnComparison]
    strategy: str
    top_k: int
    ollama_model: str
    stateless_recall: float
    conversational_recall: float
    stateless_mrr: float
    conversational_mrr: float
    followup_stateless_recall: float
    followup_conversational_recall: float
    followup_stateless_mrr: float
    followup_conversational_mrr: float


def _reciprocal_rank(hits: list[RankedChunk], expected_source: str) -> float:
    for rank, match in enumerate(hits, start=1):
        if match.chunk.source == expected_source:
            return 1.0 / rank
    return 0.0


def run_conversational_comparison(
    *,
    index_dir: Path | None = None,
    dialogue: list[tuple[str, str]] = CONVERSATIONAL_CURATED_DIALOGUE,
    strategy: str = "hybrid-rerank",
    top_k: int = 3,
    candidate_k: int = 20,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> ConversationalComparisonReport:
    """Compare stateless raw queries vs. conversational standalone-rewritten queries."""
    active_llm_config = resolve_llm_config(
        llm_config,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
    )
    service = QueryService.from_index_dir(index_dir)
    memory = ConversationMemory()
    turn_results: list[ConversationalTurnComparison] = []

    for turn_number, (question, expected_source) in enumerate(dialogue, start=1):
        stateless_hits = [
            RankedChunk(chunk, score)
            for chunk, score in service.retrieve(
                question, top_k=top_k, strategy=strategy, candidate_k=candidate_k
            )
        ]

        history_turns = memory.turns
        conv_result = service.ask(
            question,
            top_k=top_k,
            strategy=strategy,
            candidate_k=candidate_k,
            llm="auto",
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            llm_config=active_llm_config,
            history=history_turns if history_turns else None,
            rewrite_query=bool(history_turns),
        )
        conversational_hits = [
            RankedChunk(chunk, score) for chunk, score in conv_result.retrieved
        ]
        if conv_result.llm_answer is not None:
            memory.append(
                question,
                conv_result.llm_answer,
                rewritten_query=conv_result.rewritten_query,
                citations=extract_citations(conv_result.llm_answer),
            )
        elif history_turns or turn_number == 1:
            # Keep turn context populated even in offline retrieval-only runs.
            top_snippet = snippet(conversational_hits[0].chunk.text, limit=160) if conversational_hits else ""
            memory.append(
                question,
                f"{top_snippet} [{expected_source}]",
                rewritten_query=conv_result.rewritten_query,
                citations=[expected_source],
            )

        turn_results.append(
            ConversationalTurnComparison(
                turn_number=turn_number,
                question=question,
                expected_source=expected_source,
                rewritten_query=conv_result.rewritten_query,
                stateless_top=stateless_hits,
                conversational_top=conversational_hits,
                stateless_rr=_reciprocal_rank(stateless_hits, expected_source),
                conversational_rr=_reciprocal_rank(conversational_hits, expected_source),
            )
        )

    n = len(turn_results) or 1
    followups = [t for t in turn_results if t.turn_number > 1]
    nf = len(followups) or 1

    return ConversationalComparisonReport(
        turns=turn_results,
        strategy=strategy,
        top_k=top_k,
        ollama_model=active_llm_config.model,
        stateless_recall=sum(1 for t in turn_results if t.stateless_rr > 0) / n,
        conversational_recall=sum(1 for t in turn_results if t.conversational_rr > 0) / n,
        stateless_mrr=sum(t.stateless_rr for t in turn_results) / n,
        conversational_mrr=sum(t.conversational_rr for t in turn_results) / n,
        followup_stateless_recall=sum(1 for t in followups if t.stateless_rr > 0) / nf,
        followup_conversational_recall=sum(1 for t in followups if t.conversational_rr > 0) / nf,
        followup_stateless_mrr=sum(t.stateless_rr for t in followups) / nf,
        followup_conversational_mrr=sum(t.conversational_rr for t in followups) / nf,
    )


def format_conversational_comparison_report(report: ConversationalComparisonReport) -> str:
    """Format a ConversationalComparisonReport for terminal output."""
    lines: list[str] = [
        f"Conversational RAG Comparison [strategy={report.strategy}, top_k={report.top_k}, model={report.ollama_model}]",
        "=" * 78,
    ]
    for item in report.turns:
        lines.append(f"\nTurn {item.turn_number}: {item.question} (expected: {item.expected_source})")
        if item.rewritten_query:
            lines.append(f"  Rewritten Query: {item.rewritten_query}")
        else:
            lines.append("  Rewritten Query: (none — Turn 1 or unchanged)")

        lines.append(f"  [Stateless Top-{report.top_k}] (RR={item.stateless_rr:.4f})")
        for rank, match in enumerate(item.stateless_top, start=1):
            lines.append(
                f"    {rank}. score={match.score:.4f} | {match.chunk.chunk_id} | {snippet(match.chunk.text)}"
            )

        lines.append(f"  [Conversational Top-{report.top_k}] (RR={item.conversational_rr:.4f})")
        for rank, match in enumerate(item.conversational_top, start=1):
            lines.append(
                f"    {rank}. score={match.score:.4f} | {match.chunk.chunk_id} | {snippet(match.chunk.text)}"
            )

    k = report.top_k
    lines.extend(
        [
            "\n" + "=" * 78,
            f"Summary Metrics (All {len(report.turns)} Turns):",
            f"  Stateless      -> Doc Recall@{k}: {report.stateless_recall:.4f} | MRR@{k}: {report.stateless_mrr:.4f}",
            f"  Conversational -> Doc Recall@{k}: {report.conversational_recall:.4f} | MRR@{k}: {report.conversational_mrr:.4f}",
            f"Follow-Up Turns Only (Turns 2-{len(report.turns)}):",
            f"  Stateless      -> Doc Recall@{k}: {report.followup_stateless_recall:.4f} | MRR@{k}: {report.followup_stateless_mrr:.4f}",
            f"  Conversational -> Doc Recall@{k}: {report.followup_conversational_recall:.4f} | MRR@{k}: {report.followup_conversational_mrr:.4f}",
        ]
    )
    return "\n".join(lines)



@dataclass
class TransformModeResult:
    """Retrieval results and metrics for a single transform mode on one query."""

    mode: str
    hits: list[RankedChunk]
    doc_recall: float
    mrr: float
    transform_result: TransformResult | None = None


@dataclass
class TransformQueryComparison:
    """Side-by-side comparison across none, multi-query, hyde, and decompose for one query."""

    question: str
    expected_sources: list[str]
    category: str
    by_mode: dict[str, TransformModeResult]


@dataclass
class TransformComparisonReport:
    """Empirical comparison of pre-retrieval query transformations on Research Paper Explorer."""

    items: list[TransformQueryComparison]
    strategy: str
    top_k: int
    ollama_model: str
    avg_doc_recall: dict[str, float]
    avg_mrr: dict[str, float]


def _multi_doc_recall(hits: list[RankedChunk], expected_sources: list[str]) -> float:
    if not expected_sources:
        return 0.0
    expected = set(expected_sources)
    retrieved = {match.chunk.source for match in hits}
    return len(expected & retrieved) / len(expected)


def _multi_doc_mrr(hits: list[RankedChunk], expected_sources: list[str]) -> float:
    expected = set(expected_sources)
    for rank, match in enumerate(hits, start=1):
        if match.chunk.source in expected:
            return 1.0 / rank
    return 0.0


def run_transform_comparison(
    *,
    index_dir: Path | None = None,
    queries: list[tuple[str, list[str], str]] = TRANSFORM_CURATED_QUERIES,
    strategy: str = "hybrid-rerank",
    top_k: int = 4,
    candidate_k: int = 20,
    num_variations: int = 3,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> TransformComparisonReport:
    """Compare none vs. multi-query vs. hyde vs. decompose on curated research paper queries."""
    active_llm_config = resolve_llm_config(
        llm_config,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
    )
    service = QueryService.from_index_dir(index_dir)
    items: list[TransformQueryComparison] = []

    for question, expected_sources, category in queries:
        by_mode: dict[str, TransformModeResult] = {}
        for mode in TRANSFORM_MODES:
            if mode == "none":
                raw_hits = service.retrieve(
                    question,
                    top_k=top_k,
                    strategy=strategy,
                    candidate_k=candidate_k,
                )
                tr = None
            else:
                raw_hits, tr = service.retrieve_transformed(
                    question,
                    transform=mode,
                    top_k=top_k,
                    strategy=strategy,
                    candidate_k=candidate_k,
                    num_variations=num_variations,
                    ollama_model=ollama_model,
                    ollama_url=ollama_url,
                    llm_config=active_llm_config,
                )
            ranked = [RankedChunk(chunk, score) for chunk, score in raw_hits]
            by_mode[mode] = TransformModeResult(
                mode=mode,
                hits=ranked,
                doc_recall=_multi_doc_recall(ranked, expected_sources),
                mrr=_multi_doc_mrr(ranked, expected_sources),
                transform_result=tr,
            )

        items.append(
            TransformQueryComparison(
                question=question,
                expected_sources=list(expected_sources),
                category=category,
                by_mode=by_mode,
            )
        )

    n = len(items) or 1
    avg_doc_recall = {
        mode: sum(item.by_mode[mode].doc_recall for item in items) / n
        for mode in TRANSFORM_MODES
    }
    avg_mrr = {
        mode: sum(item.by_mode[mode].mrr for item in items) / n
        for mode in TRANSFORM_MODES
    }
    return TransformComparisonReport(
        items=items,
        strategy=strategy,
        top_k=top_k,
        ollama_model=active_llm_config.model,
        avg_doc_recall=avg_doc_recall,
        avg_mrr=avg_mrr,
    )


def format_transform_comparison_report(report: TransformComparisonReport) -> str:
    """Format a TransformComparisonReport for terminal output."""
    lines: list[str] = [
        f"Query-Transformation RAG Comparison [strategy={report.strategy}, top_k={report.top_k}, model={report.ollama_model}]",
        "=" * 78,
    ]
    for idx, item in enumerate(report.items, start=1):
        lines.append(
            f"\n[{idx}] ({item.category}) {item.question}\n"
            f"    Expected: {', '.join(item.expected_sources)}"
        )
        for mode in TRANSFORM_MODES:
            res = item.by_mode[mode]
            lines.append(
                f"  [{mode}] DocRecall@{report.top_k}={res.doc_recall:.2f} | MRR@{report.top_k}={res.mrr:.4f}"
            )
            tr = res.transform_result
            if tr is not None:
                if tr.hypothetical_doc:
                    lines.append(f"    HyDE: {snippet(tr.hypothetical_doc, limit=110)}")
                elif tr.queries:
                    lines.append(f"    Queries ({len(tr.queries)}): {' | '.join(tr.queries)}")
            for rank, match in enumerate(res.hits, start=1):
                lines.append(
                    f"    {rank}. score={match.score:.4f} | {match.chunk.chunk_id} | {snippet(match.chunk.text)}"
                )

    k = report.top_k
    lines.extend(["\n" + "=" * 78, f"Summary Metrics ({len(report.items)} Queries):"])
    for mode in TRANSFORM_MODES:
        lines.append(
            f"  {mode:<12} -> Doc Recall@{k}: {report.avg_doc_recall[mode]:.4f} | MRR@{k}: {report.avg_mrr[mode]:.4f}"
        )
    return "\n".join(lines)


SELF_QUERY_RECIPE_QUERIES: list[tuple[str, list[str], str]] = [
    (
        "Show vegan pasta recipes under 30 minutes",
        ["garlic-broccoli-vegan-pasta.md", "lemon-herb-chickpea-pasta.md"],
        "dietary~vegan & category=pasta & prep_minutes<30",
    ),
    (
        "Quick gluten-free desserts under 350 calories",
        ["chia-coconut-berry-pudding.md"],
        "dietary~gluten-free & category=dessert & calories<350",
    ),
    (
        "Mediterranean dishes by Nadia Karim under 30 minutes",
        ["lemon-herb-chickpea-pasta.md", "chia-coconut-berry-pudding.md"],
        "cuisine=mediterranean & author=Nadia Karim & prep_minutes<30",
    ),
]

SELF_QUERY_EXPENSE_QUERIES: list[tuple[str, list[str], str]] = [
    (
        "Travel receipts over $50 from last month",
        ["2026-11-14-skyline-rail.md", "2026-11-06-aerojet-flight.md"],
        "category=travel & amount>50 & date in 2026-11",
    ),
    (
        "Non-reimbursable software expenses over $100",
        ["2026-11-01-cloudbench-saas.md"],
        "reimbursable=false & category=software & amount>100",
    ),
    (
        "Reimbursable meals or lodging from November 2026",
        ["2026-11-15-harbor-bistro.md", "2026-11-14-grandview-hotel.md"],
        "reimbursable=true & category in [meals, lodging] & date in 2026-11",
    ),
]


@dataclass
class SelfQueryModeResult:
    """Retrieval results and constraint/ranking metrics for one mode (unfiltered vs self-query)."""

    mode: str
    hits: list[RankedChunk]
    filter_precision: float
    doc_recall: float
    mrr: float
    semantic_query: str | None = None
    applied_filter: dict[str, Any] | None = None
    matched_chunks: int | None = None


@dataclass
class SelfQueryItemComparison:
    """Side-by-side comparison of unfiltered vs self-query retrieval on one query."""

    question: str
    expected_sources: list[str]
    constraint_label: str
    unfiltered: SelfQueryModeResult
    self_query: SelfQueryModeResult


@dataclass
class SelfQueryComparisonReport:
    """Full self-query comparison report across curated multi-constraint queries."""

    items: list[SelfQueryItemComparison]
    strategy: str
    top_k: int
    ollama_model: str
    reference_date: str
    avg_filter_precision: dict[str, float]
    avg_doc_recall: dict[str, float]
    avg_mrr: dict[str, float]


def _filter_precision(hits: list[RankedChunk], expected_sources: list[str]) -> float:
    if not hits:
        return 0.0
    expected = set(expected_sources)
    valid = sum(1 for match in hits if match.chunk.source in expected)
    return valid / len(hits)


def run_self_query_comparison(
    *,
    index_dir: Path | None = None,
    queries: list[tuple[str, list[str], str]] | None = None,
    strategy: str = "hybrid-rerank",
    top_k: int = 3,
    candidate_k: int = 20,
    reference_date: date | None = None,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> SelfQueryComparisonReport:
    """Compare unfiltered hybrid-rerank vs. self-query pre-filtered retrieval."""
    active_llm_config = resolve_llm_config(
        llm_config,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
    )
    service = QueryService.from_index_dir(index_dir)
    ref_date = reference_date or date(2026, 12, 9)
    if queries is None:
        if "amount" in service.metadata_schema:
            active_queries = SELF_QUERY_EXPENSE_QUERIES
        else:
            active_queries = SELF_QUERY_RECIPE_QUERIES
    else:
        active_queries = queries

    items: list[SelfQueryItemComparison] = []
    for question, expected_sources, label in active_queries:
        raw_unfiltered = service.retrieve(
            question,
            top_k=top_k,
            strategy=strategy,
            candidate_k=candidate_k,
        )
        unfiltered_hits = [RankedChunk(chunk, score) for chunk, score in raw_unfiltered]
        unfiltered_res = SelfQueryModeResult(
            mode="unfiltered",
            hits=unfiltered_hits,
            filter_precision=_filter_precision(unfiltered_hits, expected_sources),
            doc_recall=_multi_doc_recall(unfiltered_hits, expected_sources),
            mrr=_multi_doc_mrr(unfiltered_hits, expected_sources),
        )

        semantic_q, active_filter, allowed = service.resolve_filter_and_query(
            question,
            self_query=True,
            reference_date=ref_date,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            llm_config=active_llm_config,
        )
        raw_sq = service.retrieve(
            semantic_q,
            top_k=top_k,
            strategy=strategy,
            candidate_k=candidate_k,
            allowed_indices=allowed,
        )
        sq_hits = [RankedChunk(chunk, score) for chunk, score in raw_sq]
        sq_res = SelfQueryModeResult(
            mode="self-query",
            hits=sq_hits,
            filter_precision=_filter_precision(sq_hits, expected_sources),
            doc_recall=_multi_doc_recall(sq_hits, expected_sources),
            mrr=_multi_doc_mrr(sq_hits, expected_sources),
            semantic_query=semantic_q,
            applied_filter=active_filter.to_dict() if active_filter is not None else None,
            matched_chunks=len(allowed) if allowed is not None else None,
        )

        items.append(
            SelfQueryItemComparison(
                question=question,
                expected_sources=list(expected_sources),
                constraint_label=label,
                unfiltered=unfiltered_res,
                self_query=sq_res,
            )
        )

    n = len(items) or 1
    avg_fp = {
        "unfiltered": sum(item.unfiltered.filter_precision for item in items) / n,
        "self-query": sum(item.self_query.filter_precision for item in items) / n,
    }
    avg_dr = {
        "unfiltered": sum(item.unfiltered.doc_recall for item in items) / n,
        "self-query": sum(item.self_query.doc_recall for item in items) / n,
    }
    avg_mrr = {
        "unfiltered": sum(item.unfiltered.mrr for item in items) / n,
        "self-query": sum(item.self_query.mrr for item in items) / n,
    }
    return SelfQueryComparisonReport(
        items=items,
        strategy=strategy,
        top_k=top_k,
        ollama_model=active_llm_config.model,
        reference_date=ref_date.isoformat(),
        avg_filter_precision=avg_fp,
        avg_doc_recall=avg_dr,
        avg_mrr=avg_mrr,
    )


def format_self_query_comparison_report(report: SelfQueryComparisonReport) -> str:
    """Format a SelfQueryComparisonReport for terminal output."""
    lines: list[str] = [
        f"Metadata-Filtered / Self-Query RAG Comparison [strategy={report.strategy}, top_k={report.top_k}, model={report.ollama_model}, ref_date={report.reference_date}]",
        "=" * 78,
    ]
    for idx, item in enumerate(report.items, start=1):
        lines.append(
            f"\n[{idx}] {item.question}\n"
            f"    Constraints: {item.constraint_label}\n"
            f"    Expected   : {', '.join(item.expected_sources)}"
        )
        for res in (item.unfiltered, item.self_query):
            lines.append(
                f"  [{res.mode}] FilterPrec@{report.top_k}={res.filter_precision:.2f} | "
                f"DocRecall@{report.top_k}={res.doc_recall:.2f} | MRR@{report.top_k}={res.mrr:.4f}"
            )
            if res.semantic_query:
                lines.append(f"    SemanticQuery: {res.semantic_query}")
            if res.applied_filter is not None:
                lines.append(f"    Filter       : {res.applied_filter}")
            if res.matched_chunks is not None:
                lines.append(f"    MatchedChunks: {res.matched_chunks}")
            for rank, match in enumerate(res.hits, start=1):
                lines.append(
                    f"    {rank}. score={match.score:.4f} | {match.chunk.chunk_id} | {snippet(match.chunk.text)}"
                )

    k = report.top_k
    lines.extend(["\n" + "=" * 78, f"Summary Metrics ({len(report.items)} Queries):"])
    for mode in ("unfiltered", "self-query"):
        lines.append(
            f"  {mode:<12} -> FilterPrec@{k}: {report.avg_filter_precision[mode]:.4f} | "
            f"Doc Recall@{k}: {report.avg_doc_recall[mode]:.4f} | MRR@{k}: {report.avg_mrr[mode]:.4f}"
        )
    return "\n".join(lines)


DEFAULT_HANDBOOK_CASES: list[tuple[str, list[str], list[str]]] = [
    (
        "What is the home-office equipment stipend limit and who is excluded?",
        ["engineering-employee-handbook.md"],
        ["1,500", "contractors", "interns"],
    ),
    (
        "How many days in advance must parental leave requests be submitted in Workday?",
        ["engineering-employee-handbook.md"],
        ["10 business days", "parental leave"],
    ),
    (
        "What approval is required for travel meal or lodging receipts over $75?",
        ["engineering-employee-handbook.md"],
        ["vp approval", "14 days"],
    ),
    (
        "What is the SLA for notifying customers after a confirmed security breach?",
        ["security-compliance-manual.md"],
        ["72 hours", "ciso"],
    ),
    (
        "Summarize the rules for traveling internationally with company laptops.",
        ["security-compliance-manual.md"],
        ["filevault", "loaner"],
    ),
]


@dataclass
class HierarchicalModeResult:
    """Retrieval metrics for one mode (child-only vs. parent-expanded) on one query."""

    mode: str
    hits: list[RankedChunk]
    clause_recall: float
    doc_recall: float
    avg_chars: float


@dataclass
class HierarchicalItemComparison:
    """Side-by-side comparison of child-only vs. parent-expanded retrieval."""

    question: str
    expected_sources: list[str]
    expected_clauses: list[str]
    child_only: HierarchicalModeResult
    parent_expanded: HierarchicalModeResult


@dataclass
class HierarchicalComparisonReport:
    """Aggregate report comparing child-only vs. small-to-big parent expansion."""

    items: list[HierarchicalItemComparison]
    strategy: str
    top_k: int
    avg_clause_recall: dict[str, float]
    avg_doc_recall: dict[str, float]
    avg_context_chars: dict[str, float]


def _clause_recall(hits: list[RankedChunk], expected_clauses: list[str]) -> float:
    if not expected_clauses:
        return 1.0
    combined = "\n".join(hit.chunk.text.lower() for hit in hits)
    matched = sum(1 for clause in expected_clauses if clause.lower() in combined)
    return matched / len(expected_clauses)


def run_hierarchical_comparison(
    *,
    index_dir: Path | None = None,
    strategy: str = "hybrid-rerank",
    top_k: int = 3,
    candidate_k: int = 20,
    cases: list[tuple[str, list[str], list[str]]] | None = None,
) -> HierarchicalComparisonReport:
    """Compare raw child retrieval vs. small-to-big parent expansion on a hierarchical index."""
    service = QueryService.from_index_dir(index_dir)
    if not service.parents:
        raise ValueError(
            "The selected index has no parent sections. Ingest with `--hierarchical` first."
        )

    active_cases = cases or DEFAULT_HANDBOOK_CASES
    items: list[HierarchicalItemComparison] = []

    for question, expected_sources, expected_clauses in active_cases:
        raw_child = service.retrieve(
            question,
            top_k=top_k,
            strategy=strategy,
            candidate_k=candidate_k,
            expand_parents=False,
        )
        child_hits = [RankedChunk(chunk, score) for chunk, score in raw_child]
        child_res = HierarchicalModeResult(
            mode="child-only",
            hits=child_hits,
            clause_recall=_clause_recall(child_hits, expected_clauses),
            doc_recall=_multi_doc_recall(child_hits, expected_sources),
            avg_chars=float(sum(len(h.chunk.text) for h in child_hits)),
        )

        raw_parent = service.retrieve(
            question,
            top_k=top_k,
            strategy=strategy,
            candidate_k=candidate_k,
            expand_parents=True,
        )
        parent_hits = [RankedChunk(chunk, score) for chunk, score in raw_parent]
        parent_res = HierarchicalModeResult(
            mode="small-to-big",
            hits=parent_hits,
            clause_recall=_clause_recall(parent_hits, expected_clauses),
            doc_recall=_multi_doc_recall(parent_hits, expected_sources),
            avg_chars=float(sum(len(h.chunk.text) for h in parent_hits)),
        )

        items.append(
            HierarchicalItemComparison(
                question=question,
                expected_sources=list(expected_sources),
                expected_clauses=list(expected_clauses),
                child_only=child_res,
                parent_expanded=parent_res,
            )
        )

    n = len(items) or 1
    return HierarchicalComparisonReport(
        items=items,
        strategy=strategy,
        top_k=top_k,
        avg_clause_recall={
            "child-only": sum(i.child_only.clause_recall for i in items) / n,
            "small-to-big": sum(i.parent_expanded.clause_recall for i in items) / n,
        },
        avg_doc_recall={
            "child-only": sum(i.child_only.doc_recall for i in items) / n,
            "small-to-big": sum(i.parent_expanded.doc_recall for i in items) / n,
        },
        avg_context_chars={
            "child-only": sum(i.child_only.avg_chars for i in items) / n,
            "small-to-big": sum(i.parent_expanded.avg_chars for i in items) / n,
        },
    )


def format_hierarchical_comparison_report(report: HierarchicalComparisonReport) -> str:
    """Format a HierarchicalComparisonReport for terminal output."""
    lines: list[str] = [
        f"Hierarchical / Contextual RAG Comparison [strategy={report.strategy}, top_k={report.top_k}]",
        "=" * 78,
    ]
    for idx, item in enumerate(report.items, start=1):
        lines.append(
            f"\n[{idx}] {item.question}\n"
            f"    Expected Clauses: {', '.join(item.expected_clauses)}"
        )
        for res in (item.child_only, item.parent_expanded):
            lines.append(
                f"  [{res.mode}] ClauseRecall={res.clause_recall:.2f} | "
                f"DocRecall@{report.top_k}={res.doc_recall:.2f} | ContextChars={int(res.avg_chars)}"
            )
            for rank, match in enumerate(res.hits, start=1):
                section = f" ({match.chunk.section_title})" if match.chunk.section_title else ""
                lines.append(
                    f"    {rank}. score={match.score:.4f} | {match.chunk.chunk_id}{section} | {snippet(match.chunk.text)}"
                )

    k = report.top_k
    lines.extend(["\n" + "=" * 78, f"Summary Metrics ({len(report.items)} Queries):"])
    for mode in ("child-only", "small-to-big"):
        lines.append(
            f"  {mode:<13} -> Clause Recall: {report.avg_clause_recall[mode]:.4f} | "
            f"Doc Recall@{k}: {report.avg_doc_recall[mode]:.4f} | "
            f"Avg Context Chars: {report.avg_context_chars[mode]:.0f}"
        )
    return "\n".join(lines)


DEFAULT_TECH_ASSISTANT_CASES: list[tuple[str, str, list[str]]] = [
    (
        "What does ERR_GATEWAY_4012 mean and how do we fix it?",
        "correct",
        ["internal-gateway-auth.md"],
    ),
    (
        "Why do database migrations hang when using prepared statements?",
        "local_rewrite",
        ["pgbouncer-session-pooling.md"],
    ),
    (
        "What is the latest 2025/2026 recommended Python package manager and pyproject workflow?",
        "web_fallback",
        [],
    ),
    (
        "How does HTTP/3 QUIC 0-RTT connection resumption work?",
        "web_fallback",
        [],
    ),
]


@dataclass
class CorrectiveItemComparison:
    """Comparison of standard vs. CRAG + Self-RAG on one Self-Checking Tech Assistant query."""

    question: str
    expected_route: str
    expected_sources: list[str]
    baseline_sources: list[str]
    baseline_doc_recall: float
    crag_action: str
    crag_sources: list[str]
    crag_doc_recall: float
    web_result_count: int
    self_rag_verdict: str | None
    revised: bool
    trace: CorrectiveTrace | None = None


@dataclass
class CorrectiveComparisonReport:
    """Empirical comparison of standard retrieval vs. CRAG + Self-RAG."""

    items: list[CorrectiveItemComparison]
    strategy: str
    top_k: int
    ollama_model: str
    baseline_avg_doc_recall: float
    crag_route_accuracy: float
    crag_local_doc_recall: float
    web_fallback_rate: float
    self_rag_supported_rate: float


def run_corrective_comparison(
    *,
    index_dir: Path | None = None,
    strategy: str = "hybrid-rerank",
    top_k: int = 3,
    candidate_k: int = 20,
    web_search: bool = True,
    corrective_config: CorrectiveConfig | None = None,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
    cases: list[tuple[str, str, list[str]]] | None = None,
    web_search_fn: Any = None,
) -> CorrectiveComparisonReport:
    """Compare standard hybrid-rerank vs. CRAG + Self-RAG on Self-Checking Tech Assistant queries."""
    active_llm_config = resolve_llm_config(
        llm_config,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
    )
    service = QueryService.from_index_dir(index_dir)
    active_cases = cases or DEFAULT_TECH_ASSISTANT_CASES
    items: list[CorrectiveItemComparison] = []

    for question, expected_route, expected_sources in active_cases:
        base_res = service.ask(
            question,
            top_k=top_k,
            strategy=strategy,
            candidate_k=candidate_k,
            llm="none",
        )
        base_hits = [RankedChunk(c, s) for c, s in base_res.retrieved]
        base_sources = [c.source for c, _ in base_res.retrieved]
        base_recall = (
            _multi_doc_recall(base_hits, expected_sources) if expected_sources else 1.0
        )

        crag_res = service.ask(
            question,
            top_k=top_k,
            strategy=strategy,
            candidate_k=candidate_k,
            llm=active_llm_config.provider,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            llm_config=active_llm_config,
            crag=True,
            web_search=web_search,
            self_rag=True,
            corrective_config=corrective_config,
            web_search_fn=web_search_fn,
        )
        crag_hits = [RankedChunk(c, s) for c, s in crag_res.retrieved]
        crag_sources = [c.source for c, _ in crag_res.retrieved]
        crag_recall = (
            _multi_doc_recall(crag_hits, expected_sources) if expected_sources else 1.0
        )
        trace = crag_res.corrective_trace
        crag_action = trace.final_action if trace is not None else "unknown"
        web_count = len(trace.web_results) if trace is not None else 0
        last_check = trace.self_rag_checks[-1] if (trace and trace.self_rag_checks) else None
        verdict = last_check.support_verdict if last_check is not None else None
        revised = any(c.revised for c in trace.self_rag_checks) if trace is not None else False

        items.append(
            CorrectiveItemComparison(
                question=question,
                expected_route=expected_route,
                expected_sources=list(expected_sources),
                baseline_sources=base_sources,
                baseline_doc_recall=base_recall,
                crag_action=crag_action,
                crag_sources=crag_sources,
                crag_doc_recall=crag_recall,
                web_result_count=web_count,
                self_rag_verdict=verdict,
                revised=revised,
                trace=trace,
            )
        )

    n = len(items) or 1
    local_items = [i for i in items if i.expected_sources]
    nl = len(local_items) or 1
    checked_items = [i for i in items if i.self_rag_verdict is not None]
    nc = len(checked_items) or 1

    def _route_match(item: CorrectiveItemComparison) -> bool:
        if item.expected_route == "local_rewrite":
            return item.crag_action in {"local_rewrite", "correct"}
        return item.crag_action == item.expected_route

    return CorrectiveComparisonReport(
        items=items,
        strategy=strategy,
        top_k=top_k,
        ollama_model=active_llm_config.model,
        baseline_avg_doc_recall=sum(i.baseline_doc_recall for i in local_items) / nl,
        crag_route_accuracy=sum(1 for i in items if _route_match(i)) / n,
        crag_local_doc_recall=sum(i.crag_doc_recall for i in local_items) / nl,
        web_fallback_rate=sum(1 for i in items if i.crag_action == "web_fallback") / n,
        self_rag_supported_rate=(
            sum(1 for i in checked_items if i.self_rag_verdict == "fully_supported") / nc
            if checked_items
            else 0.0
        ),
    )


def format_corrective_comparison_report(report: CorrectiveComparisonReport) -> str:
    """Format a CorrectiveComparisonReport for terminal output."""
    lines: list[str] = [
        f"Corrective RAG (CRAG) & Self-RAG Comparison [strategy={report.strategy}, top_k={report.top_k}, model={report.ollama_model}]",
        "=" * 78,
    ]
    for idx, item in enumerate(report.items, start=1):
        lines.append(f"\n[{idx}] {item.question} (expected route: {item.expected_route})")
        lines.append(
            f"  Baseline Sources: {', '.join(item.baseline_sources) or '(none)'} "
            f"(DocRecall={item.baseline_doc_recall:.2f})"
        )
        lines.append(
            f"  CRAG Action: {item.crag_action} | Local Sources: {', '.join(item.crag_sources) or '(none)'} "
            f"| Web Results: {item.web_result_count} | Self-RAG: {item.self_rag_verdict or 'n/a'}"
            + (" [revised]" if item.revised else "")
        )

    lines.extend(
        [
            "\n" + "=" * 78,
            f"Summary Metrics ({len(report.items)} Queries):",
            f"  Baseline Local Doc Recall@{report.top_k} : {report.baseline_avg_doc_recall:.4f}",
            f"  CRAG Local Doc Recall@{report.top_k}     : {report.crag_local_doc_recall:.4f}",
            f"  CRAG Route Accuracy        : {report.crag_route_accuracy:.4f}",
            f"  Web Fallback Rate          : {report.web_fallback_rate:.4f}",
            f"  Self-RAG Supported Rate    : {report.self_rag_supported_rate:.4f}",
        ]
    )
    return "\n".join(lines)


DEFAULT_PROJECT_ASSISTANT_CASES: list[tuple[str, list[str], list[str]]] = [
    (
        "What are the automatic canary rollback triggers during deployment?",
        ["vector_search"],
        ["1.5%", "350ms"],
    ),
    (
        "Which tier-1 services missed their 99.95% SLA uptime target in week 2026-12-07?",
        ["sql_query"],
        ["ledger-worker", "auth-gateway"],
    ),
    (
        "List all open P0 or P1 issues and their current blockers.",
        ["issue_lookup"],
        ["INC-107", "INC-108"],
    ),
    (
        "Which service had the highest error rate in week 2026-12-07, what open issues exist for it, and what does the troubleshooting guide recommend to mitigate ERR_LEDGER_429?",
        ["sql_query", "issue_lookup", "vector_search"],
        ["ledger-worker", "INC-108", "pause-batch"],
    ),
]


@dataclass
class AgenticItemComparison:
    """Single-source baseline vs. Multi-Source Agentic RAG comparison for one query."""

    question: str
    expected_tools: list[str]
    expected_facts: list[str]
    baseline_fact_recall: float
    agent_tools_used: list[str]
    agent_steps: int
    agent_tool_recall: float
    agent_fact_recall: float
    agent_stopped_reason: str
    trace: AgentTrace | None


@dataclass
class AgenticComparisonReport:
    """Aggregate report comparing single-source hybrid-rerank vs. Agentic RAG."""

    items: list[AgenticItemComparison]
    strategy: str
    top_k: int
    model: str
    baseline_avg_fact_recall: float
    agent_avg_fact_recall: float
    agent_tool_routing_recall: float
    agent_avg_steps: float


def _fact_recall(text: str | None, expected_facts: list[str]) -> float:
    if not expected_facts:
        return 1.0
    if not text:
        return 0.0
    lowered = text.lower()
    hits = sum(1 for fact in expected_facts if fact.lower() in lowered)
    return hits / len(expected_facts)


def run_agentic_comparison(
    *,
    index_dir: Path | None = None,
    sqlite_path: Path | None = None,
    issues_path: Path | None = None,
    strategy: str = "hybrid-rerank",
    top_k: int = 3,
    candidate_k: int = 20,
    max_steps: int = 5,
    web_search: bool = True,
    agent_config: AgentConfig | None = None,
    corrective_config: CorrectiveConfig | None = None,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
    cases: list[tuple[str, list[str], list[str]]] | None = None,
    web_search_fn: Any = None,
    agent_llm_fn: Any = None,
    agent_openai_client: Any = None,
) -> AgenticComparisonReport:
    """Compare single-source hybrid-rerank vs. Multi-Source Agentic RAG."""
    active_llm_config = resolve_llm_config(
        llm_config,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
    )
    service = QueryService.from_index_dir(index_dir)
    active_cases = cases or DEFAULT_PROJECT_ASSISTANT_CASES
    items: list[AgenticItemComparison] = []

    for question, expected_tools, expected_facts in active_cases:
        base_res = service.ask(
            question,
            top_k=top_k,
            strategy=strategy,
            candidate_k=candidate_k,
            llm=active_llm_config.provider,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            llm_config=active_llm_config,
        )
        base_fact_rec = _fact_recall(base_res.llm_answer, expected_facts)

        agent_res = service.ask(
            question,
            top_k=top_k,
            strategy=strategy,
            candidate_k=candidate_k,
            llm=active_llm_config.provider,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            llm_config=active_llm_config,
            agent=True,
            max_steps=max_steps,
            web_search=web_search,
            agent_config=agent_config,
            corrective_config=corrective_config,
            sqlite_path=sqlite_path,
            issues_path=issues_path,
            web_search_fn=web_search_fn,
            agent_llm_fn=agent_llm_fn,
            agent_openai_client=agent_openai_client,
        )
        trace = agent_res.agent_trace
        used_tools = list(trace.tools_used) if trace is not None else []
        tool_rec = (
            sum(1 for t in expected_tools if t in used_tools) / len(expected_tools)
            if expected_tools
            else 1.0
        )
        agent_fact_rec = _fact_recall(agent_res.llm_answer, expected_facts)
        steps_count = trace.total_steps if trace is not None else 0
        stopped = trace.stopped_reason if trace is not None else "unknown"

        items.append(
            AgenticItemComparison(
                question=question,
                expected_tools=list(expected_tools),
                expected_facts=list(expected_facts),
                baseline_fact_recall=base_fact_rec,
                agent_tools_used=used_tools,
                agent_steps=steps_count,
                agent_tool_recall=tool_rec,
                agent_fact_recall=agent_fact_rec,
                agent_stopped_reason=stopped,
                trace=trace,
            )
        )

    n = len(items) or 1
    return AgenticComparisonReport(
        items=items,
        strategy=strategy,
        top_k=top_k,
        model=active_llm_config.model,
        baseline_avg_fact_recall=sum(i.baseline_fact_recall for i in items) / n,
        agent_avg_fact_recall=sum(i.agent_fact_recall for i in items) / n,
        agent_tool_routing_recall=sum(i.agent_tool_recall for i in items) / n,
        agent_avg_steps=sum(i.agent_steps for i in items) / n,
    )


def format_agentic_comparison_report(report: AgenticComparisonReport) -> str:
    """Format an AgenticComparisonReport for terminal output."""
    lines: list[str] = [
        f"Agentic RAG (Multi-Source Project Assistant) Comparison [strategy={report.strategy}, top_k={report.top_k}, model={report.model}]",
        "=" * 78,
    ]
    for idx, item in enumerate(report.items, start=1):
        lines.append(f"\n[{idx}] {item.question}")
        lines.append(f"  Expected Tools : {', '.join(item.expected_tools)}")
        lines.append(
            f"  Baseline       : FactRecall={item.baseline_fact_recall:.2f} (vector-only)"
        )
        lines.append(
            f"  Agentic RAG    : Tools=[{', '.join(item.agent_tools_used) or '(none)'}] | "
            f"Steps={item.agent_steps} | ToolRecall={item.agent_tool_recall:.2f} | "
            f"FactRecall={item.agent_fact_recall:.2f} | stopped={item.agent_stopped_reason}"
        )

    lines.extend(
        [
            "\n" + "=" * 78,
            f"Summary Metrics ({len(report.items)} Queries):",
            f"  Baseline Vector-Only Fact Recall : {report.baseline_avg_fact_recall:.4f}",
            f"  Agentic Multi-Source Fact Recall : {report.agent_avg_fact_recall:.4f}",
            f"  Agentic Tool Routing Recall      : {report.agent_tool_routing_recall:.4f}",
            f"  Agentic Avg Steps                : {report.agent_avg_steps:.2f}",
        ]
    )
    return "\n".join(lines)
