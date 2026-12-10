"""Tests for CLI parser backward compatibility and core stdout hygiene."""

from __future__ import annotations

from pathlib import Path

from memoar.cli import build_parser


def test_cli_parser_supports_all_existing_and_mcp_subcommands() -> None:
    parser = build_parser()

    args_ingest = parser.parse_args(["ingest", "--chunk-size", "300", "--overlap", "60"])
    assert args_ingest.command == "ingest"
    assert args_ingest.chunk_size == 300

    args_query = parser.parse_args(
        [
            "query",
            "How do I reload nginx?",
            "--strategy",
            "hybrid-rerank",
            "--llm",
            "none",
            "--max-turns",
            "4",
            "--no-rewrite",
            "--no-history",
            "--transform",
            "hyde",
            "--num-variations",
            "4",
        ]
    )
    assert args_query.command == "query"
    assert args_query.strategy == "hybrid-rerank"
    assert args_query.llm == "none"
    assert args_query.max_turns == 4
    assert args_query.no_rewrite is True
    assert args_query.no_history is True
    assert args_query.transform == "hyde"
    assert args_query.num_variations == 4

    args_cmp = parser.parse_args(["compare-tfidf"])
    assert args_cmp.command == "compare-tfidf"

    args_hybrid = parser.parse_args(["compare_hybrid", "--candidate-k", "15"])
    assert args_hybrid.command == "compare_hybrid"
    assert args_hybrid.candidate_k == 15

    args_conv = parser.parse_args(["compare-conversational", "--top-k", "3"])
    assert args_conv.command == "compare-conversational"
    assert args_conv.top_k == 3

    args_tf = parser.parse_args(["compare-transforms", "--top-k", "4", "--num-variations", "3"])
    assert args_tf.command == "compare-transforms"
    assert args_tf.top_k == 4
    assert args_tf.num_variations == 3

    args_eval = parser.parse_args(
        ["eval", "--retrieval-only", "--num-questions", "5", "--transform", "multi-query"]
    )
    assert args_eval.command == "eval"
    assert args_eval.retrieval_only is True
    assert args_eval.num_questions == 5
    assert args_eval.transform == "multi-query"

    args_mcp = parser.parse_args(["mcp", "--strategy", "bm25", "--transform", "auto"])
    assert args_mcp.command == "mcp"
    assert args_mcp.strategy == "bm25"
    assert args_mcp.transform == "auto"

    args_sq = parser.parse_args(
        ["query", "vegan pasta", "--self-query", "--filter", "prep_minutes<30", "--reference-date", "2026-12-09"]
    )
    assert args_sq.command == "query"
    assert args_sq.self_query is True
    assert args_sq.metadata_filter == "prep_minutes<30"
    assert args_sq.reference_date == "2026-12-09"

    args_cmp_sq = parser.parse_args(["compare-self-query", "--top-k", "3", "--reference-date", "2026-12-09"])
    assert args_cmp_sq.command == "compare-self-query"
    assert args_cmp_sq.top_k == 3
    assert args_cmp_sq.reference_date == "2026-12-09"

    args_hier_ingest = parser.parse_args(
        ["ingest", "--hierarchical", "--parent-size", "1200", "--child-size", "240", "--contextualize", "none"]
    )
    assert args_hier_ingest.hierarchical is True
    assert args_hier_ingest.parent_size == 1200
    assert args_hier_ingest.child_size == 240
    assert args_hier_ingest.contextualize == "none"

    args_no_expand = parser.parse_args(["query", "stipend", "--no-expand-parents"])
    assert args_no_expand.expand_parents is False

    args_cmp_hier = parser.parse_args(["compare-hierarchical", "--top-k", "3"])
    assert args_cmp_hier.command == "compare-hierarchical"
    assert args_cmp_hier.top_k == 3


def test_core_modules_have_no_stdout_prints_or_sys_exit() -> None:
    core_dir = Path(__file__).resolve().parents[1] / "src" / "memoar" / "core"
    py_files = sorted(core_dir.glob("*.py"))
    assert py_files

    for path in py_files:
        content = path.read_text(encoding="utf-8")
        assert "print(" not in content, f"Found print() in {path.name}"
        assert "sys.exit(" not in content, f"Found sys.exit() in {path.name}"
        assert "SystemExit" not in content, f"Found SystemExit in {path.name}"
