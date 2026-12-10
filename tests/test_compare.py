"""Unit tests for compare.py boundary diagnostics and report formatters."""

from __future__ import annotations

from memoar.core.chunking import Chunk
from memoar.core.compare import (
    ComparisonItem,
    ComparisonReport,
    HybridComparisonItem,
    HybridComparisonReport,
    RankedChunk,
    check_chunk_boundaries,
    format_comparison_report,
    format_hybrid_comparison_report,
    snippet,
)


def test_snippet_and_check_chunk_boundaries() -> None:
    assert snippet("hello   world") == "hello world"
    assert snippet("A" * 20, limit=10) == "AAAAAAA..."

    chunks = [
        Chunk("ok.md::0", "ok.md", "Complete sentence.", 0, 18),
        Chunk("bad.md::0", "bad.md", "starts lower without punct", 10, 36),
        Chunk("fence.md::0", "fence.md", "```python\nx = 1", 0, 15),
        Chunk("table.md::0", "table.md", "| col1 | col2 |", 0, 15),
    ]
    issues = check_chunk_boundaries(chunks)
    by_id = {chunk.chunk_id: reasons for chunk, reasons in issues}
    assert "ok.md::0" not in by_id
    assert "starts mid-sentence/lowercase" in by_id["bad.md::0"]
    assert "ends without terminal punctuation" in by_id["bad.md::0"]
    assert "splits a fenced code block (odd ``` count)" in by_id["fence.md::0"]
    assert "touches a Markdown table boundary" in by_id["table.md::0"]


def test_format_comparison_and_hybrid_reports() -> None:
    chunk = Chunk("a.md::0", "a.md", "nginx reload", 0, 12)
    ranked = RankedChunk(chunk=chunk, score=0.9)

    comp_report = ComparisonReport(
        comparisons=[ComparisonItem(query="reload?", tfidf_top=[ranked], dense_top=[ranked])],
        boundary_issues=[],
        total_chunks=1,
    )
    comp_text = format_comparison_report(comp_report)
    assert "Query: reload?" in comp_text
    assert "Flagged 0 / 1 chunks" in comp_text

    hybrid_report = HybridComparisonReport(
        comparisons=[
            HybridComparisonItem(
                query="ERR_WEBHOOK_5042?",
                by_strategy={"bm25": [ranked], "hybrid": [ranked]},
            )
        ],
        candidate_k=20,
    )
    hybrid_text = format_hybrid_comparison_report(hybrid_report)
    assert "Query: ERR_WEBHOOK_5042?" in hybrid_text
    assert "[bm25]" in hybrid_text and "[hybrid]" in hybrid_text
