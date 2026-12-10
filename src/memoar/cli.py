"""Thin consolidated CLI dispatching to Memoar core modules and MCP server."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from memoar.config import MemoarConfig
from memoar.core.compare import (
    format_comparison_report,
    format_conversational_comparison_report,
    format_hierarchical_comparison_report,
    format_hybrid_comparison_report,
    format_self_query_comparison_report,
    format_transform_comparison_report,
    run_comparison,
    run_conversational_comparison,
    run_hierarchical_comparison,
    run_hybrid_comparison,
    run_self_query_comparison,
    run_transform_comparison,
)
from memoar.core.conversation import DEFAULT_MAX_TURNS, ConversationMemory
from memoar.core.eval import (
    DEFAULT_NUM_QUESTIONS,
    DEFAULT_SPLIT,
    DEFAULT_SUBSET,
    format_eval_report,
    run_eval,
)
from memoar.core.generation import extract_citations, format_query_result
from memoar.core.hierarchical import CONTEXTUALIZE_MODES
from memoar.core.ingest import format_ingest_result, run_ingest
from memoar.core.query_transform import QUERY_TRANSFORMS
from memoar.core.retrieval import RETRIEVAL_STRATEGIES, QueryService


def _cmd_ingest(args: argparse.Namespace) -> None:
    result = run_ingest(
        data_dir=args.data_dir,
        index_dir=args.index_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        model=args.model,
        hierarchical=args.hierarchical,
        parent_size=args.parent_size,
        parent_overlap=args.parent_overlap,
        child_size=args.child_size,
        child_overlap=args.child_overlap,
        contextualize=args.contextualize,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )
    print(format_ingest_result(result))


def _print_query_turn(
    service: QueryService,
    question: str,
    args: argparse.Namespace,
    *,
    memory: ConversationMemory | None = None,
) -> None:
    history = memory.turns if memory is not None else None
    result = service.ask(
        question,
        top_k=args.top_k,
        strategy=args.strategy,
        candidate_k=args.candidate_k,
        llm=args.llm,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
        history=history,
        rewrite_query=not args.no_rewrite,
        include_history_in_prompt=not args.no_history,
        transform=args.transform,
        num_variations=args.num_variations,
        self_query=args.self_query,
        metadata_filter=args.metadata_filter,
        reference_date=date.fromisoformat(args.reference_date) if args.reference_date else None,
        expand_parents=args.expand_parents,
    )
    print(
        format_query_result(
            result,
            llm=args.llm,
            ollama_model=args.ollama_model,
            show_prompt=args.show_prompt,
        )
    )
    if result.ollama_error:
        print(f"\n{result.ollama_error}", file=sys.stderr)
    if memory is not None and result.llm_answer is not None:
        memory.append(
            question,
            result.llm_answer,
            rewritten_query=result.rewritten_query,
            citations=extract_citations(result.llm_answer),
        )


def _handle_interactive_command(
    command: str,
    memory: ConversationMemory,
    service: QueryService | None = None,
) -> bool:
    cmd = command.lower()
    if cmd == "/help":
        print(
            "Interactive commands:\n"
            "  /history  Show retained conversation turns in the sliding window\n"
            "  /schema   Show indexed metadata fields and value ranges\n"
            "  /clear    Clear conversation history for this session\n"
            "  /help     Show this help message\n"
            "  exit/quit Exit interactive mode"
        )
        return True
    if cmd == "/schema":
        if service is None or not service.metadata_schema:
            print("No metadata schema found in the current index.")
        else:
            print("Indexed Metadata Schema:")
            print(json.dumps(service.metadata_schema, indent=2))
        return True
    if cmd == "/clear":
        memory.clear()
        print("Conversation history cleared.")
        return True
    if cmd == "/history":
        if not memory.turns:
            print("Conversation history is empty.")
        else:
            print(f"Retained turns ({len(memory)} / max {memory.max_turns}):")
            for idx, turn in enumerate(memory.turns, start=1):
                print(f"\n[Turn {idx}] User: {turn.question}")
                if turn.rewritten_query:
                    print(f"         Rewritten: {turn.rewritten_query}")
                print(f"         Tutor: {turn.answer}")
        return True
    return False


def _cmd_query(args: argparse.Namespace) -> None:
    service = QueryService.from_index_dir(args.index_dir)
    if args.question:
        _print_query_turn(service, args.question, args)
        return

    memory = ConversationMemory(max_turns=args.max_turns)
    print("Interactive Memoar RAG Q&A (type '/help' for commands, 'exit' or 'quit' to stop).")
    while True:
        try:
            question = input("\nAsk> ").strip()
        except EOFError:
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question.startswith("/") and _handle_interactive_command(question, memory, service):
            continue
        _print_query_turn(service, question, args, memory=memory)


def _cmd_compare(args: argparse.Namespace) -> None:
    report = run_comparison(index_dir=args.index_dir)
    print(format_comparison_report(report))


def _cmd_compare_hybrid(args: argparse.Namespace) -> None:
    report = run_hybrid_comparison(index_dir=args.index_dir, candidate_k=args.candidate_k)
    print(format_hybrid_comparison_report(report))


def _cmd_compare_conversational(args: argparse.Namespace) -> None:
    report = run_conversational_comparison(
        index_dir=args.index_dir,
        strategy=args.strategy,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )
    print(format_conversational_comparison_report(report))


def _cmd_compare_transforms(args: argparse.Namespace) -> None:
    report = run_transform_comparison(
        index_dir=args.index_dir,
        strategy=args.strategy,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        num_variations=args.num_variations,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )
    print(format_transform_comparison_report(report))


def _cmd_compare_self_query(args: argparse.Namespace) -> None:
    ref_date = date.fromisoformat(args.reference_date) if args.reference_date else None
    report = run_self_query_comparison(
        index_dir=args.index_dir,
        strategy=args.strategy,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        reference_date=ref_date,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )
    print(format_self_query_comparison_report(report))


def _cmd_compare_hierarchical(args: argparse.Namespace) -> None:
    report = run_hierarchical_comparison(
        index_dir=args.index_dir,
        strategy=args.strategy,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
    )
    print(format_hierarchical_comparison_report(report))


def _cmd_eval(args: argparse.Namespace) -> None:
    def _progress(idx: int, total: int, qid: str) -> None:
        print(f"[{idx}/{total}] Evaluating {qid}...", flush=True)

    summary = run_eval(
        eval_dir=args.eval_dir,
        subset=args.subset,
        split=args.split,
        num_questions=args.num_questions,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        top_k=args.top_k,
        strategy=args.strategy,
        candidate_k=args.candidate_k,
        transform=args.transform,
        embedding_model=args.model,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
        retrieval_only=args.retrieval_only,
        refresh=args.refresh,
        on_progress=_progress,
    )
    print(format_eval_report(summary))


def _cmd_mcp(args: argparse.Namespace) -> None:
    from memoar.mcp_server import main as run_mcp_main

    cfg = MemoarConfig.resolve(
        data_dir=args.data_dir,
        index_dir=args.index_dir,
        strategy=args.strategy,
        transform=args.transform,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )
    run_mcp_main(config=cfg)


def build_parser(config: MemoarConfig | None = None) -> argparse.ArgumentParser:
    """Build the top-level memoar CLI argument parser."""
    cfg = config or MemoarConfig.resolve()

    parser = argparse.ArgumentParser(
        prog="memoar",
        description="Local RAG CLI and MCP server for ingesting, querying, and comparing retrieval.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Load Markdown files, chunk them, and build the local vector index.",
    )
    ingest_parser.add_argument(
        "--data-dir",
        type=Path,
        default=cfg.data_dir,
        help="Directory containing source *.md files.",
    )
    ingest_parser.add_argument(
        "--index-dir",
        type=Path,
        default=cfg.index_dir,
        help="Output directory for chunks.json and embeddings.npy.",
    )
    ingest_parser.add_argument(
        "--chunk-size",
        type=int,
        default=400,
        help="Maximum characters per chunk (default: 400).",
    )
    ingest_parser.add_argument(
        "--overlap",
        type=int,
        default=80,
        help="Character overlap between consecutive chunks (default: 80).",
    )
    ingest_parser.add_argument(
        "--model",
        type=str,
        default=cfg.embedding_model,
        help=f"SentenceTransformer model name (default: {cfg.embedding_model}).",
    )
    ingest_parser.add_argument(
        "--hierarchical",
        action="store_true",
        help="Enable heading-aware parent-child chunking with contextualized child chunks.",
    )
    ingest_parser.add_argument(
        "--parent-size",
        type=int,
        default=1600,
        help="Maximum characters per parent section in hierarchical mode (default: 1600).",
    )
    ingest_parser.add_argument(
        "--parent-overlap",
        type=int,
        default=160,
        help="Character overlap when splitting oversized parent sections (default: 160).",
    )
    ingest_parser.add_argument(
        "--child-size",
        type=int,
        default=280,
        help="Maximum characters per child chunk in hierarchical mode (default: 280).",
    )
    ingest_parser.add_argument(
        "--child-overlap",
        type=int,
        default=50,
        help="Character overlap between child chunks in hierarchical mode (default: 50).",
    )
    ingest_parser.add_argument(
        "--contextualize",
        choices=CONTEXTUALIZE_MODES,
        default="structural",
        help="Context prefix mode for hierarchical child chunks (default: structural).",
    )
    ingest_parser.add_argument(
        "--ollama-model",
        type=str,
        default=cfg.ollama_model,
        help=f"Local Ollama model name for --contextualize llm (default: {cfg.ollama_model}).",
    )
    ingest_parser.add_argument(
        "--ollama-url",
        type=str,
        default=cfg.ollama_url,
        help="Ollama generate endpoint URL.",
    )
    ingest_parser.set_defaults(handler=_cmd_ingest)

    query_parser = subparsers.add_parser(
        "query",
        help="Retrieve top-k chunks and optionally generate a grounded answer via Ollama.",
    )
    query_parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Question to ask. Omit to start an interactive prompt.",
    )
    query_parser.add_argument(
        "--index-dir",
        type=Path,
        default=cfg.index_dir,
        help="Directory containing chunks.json and embeddings.npy.",
    )
    query_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top chunks to retrieve (default: 3).",
    )
    query_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=cfg.strategy,
        help=f"Retrieval strategy (default: {cfg.strategy}).",
    )
    query_parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidate pool size for RRF fusion and reranking (default: 20).",
    )
    query_parser.add_argument(
        "--llm",
        choices=["auto", "ollama", "none"],
        default="auto",
        help="Generation mode: auto (use Ollama if running), ollama, or none (default: auto).",
    )
    query_parser.add_argument(
        "--ollama-model",
        type=str,
        default=cfg.ollama_model,
        help=f"Local Ollama model name (default: {cfg.ollama_model}).",
    )
    query_parser.add_argument(
        "--ollama-url",
        type=str,
        default=cfg.ollama_url,
        help="Ollama generate endpoint URL.",
    )
    query_parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Print the constructed grounded prompt.",
    )
    query_parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help=f"Sliding-window turn limit in interactive mode (default: {DEFAULT_MAX_TURNS}).",
    )
    query_parser.add_argument(
        "--no-rewrite",
        action="store_true",
        help="Disable standalone query rewriting for follow-up questions.",
    )
    query_parser.add_argument(
        "--no-history",
        action="store_true",
        help="Disable passing conversation history into the generation prompt.",
    )
    query_parser.add_argument(
        "--transform",
        choices=QUERY_TRANSFORMS,
        default=cfg.transform,
        help=f"Pre-retrieval query transformation mode (default: {cfg.transform}).",
    )
    query_parser.add_argument(
        "--num-variations",
        type=int,
        default=3,
        help="Number of query variations to generate for --transform multi-query (default: 3).",
    )
    query_parser.add_argument(
        "--self-query",
        action="store_true",
        help="Extract structured metadata filters from natural language via local Ollama.",
    )
    query_parser.add_argument(
        "--filter",
        dest="metadata_filter",
        type=str,
        default=None,
        help="Explicit metadata filter expression or JSON (e.g. 'dietary~vegan AND prep_minutes<30').",
    )
    query_parser.add_argument(
        "--reference-date",
        type=str,
        default=None,
        help="Reference ISO date (YYYY-MM-DD) for relative date filters in --self-query.",
    )
    query_parser.add_argument(
        "--expand-parents",
        dest="expand_parents",
        action="store_true",
        default=None,
        help="Expand retrieved child chunks to parent sections (auto-enabled on hierarchical indexes).",
    )
    query_parser.add_argument(
        "--no-expand-parents",
        dest="expand_parents",
        action="store_false",
        help="Return raw child chunks instead of expanding to parent sections.",
    )
    query_parser.set_defaults(handler=_cmd_query)

    compare_parser = subparsers.add_parser(
        "compare_tfidf",
        aliases=["compare-tfidf"],
        help="Compare TF-IDF vs. dense embeddings on curated queries and check boundaries.",
    )
    compare_parser.add_argument(
        "--index-dir",
        type=Path,
        default=cfg.index_dir,
        help="Directory containing chunks.json and embeddings.npy.",
    )
    compare_parser.set_defaults(handler=_cmd_compare)

    compare_hybrid_parser = subparsers.add_parser(
        "compare_hybrid",
        aliases=["compare-hybrid"],
        help="Compare naive, bm25, hybrid (RRF), and hybrid-rerank on API & CLI queries.",
    )
    compare_hybrid_parser.add_argument(
        "--index-dir",
        type=Path,
        default=cfg.index_dir,
        help="Directory containing chunks.json and embeddings.npy.",
    )
    compare_hybrid_parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidate pool size for RRF fusion and reranking (default: 20).",
    )
    compare_hybrid_parser.set_defaults(handler=_cmd_compare_hybrid)

    compare_conv_parser = subparsers.add_parser(
        "compare_conversational",
        aliases=["compare-conversational"],
        help="Compare stateless vs. conversational query-rewritten retrieval on a 4-turn study dialogue.",
    )
    compare_conv_parser.add_argument(
        "--index-dir",
        type=Path,
        default=cfg.index_dir,
        help="Directory containing chunks.json and embeddings.npy.",
    )
    compare_conv_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=cfg.strategy,
        help=f"Retrieval strategy (default: {cfg.strategy}).",
    )
    compare_conv_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top chunks to retrieve per turn (default: 3).",
    )
    compare_conv_parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidate pool size for RRF fusion and reranking (default: 20).",
    )
    compare_conv_parser.add_argument(
        "--ollama-model",
        type=str,
        default=cfg.ollama_model,
        help=f"Local Ollama model name (default: {cfg.ollama_model}).",
    )
    compare_conv_parser.add_argument(
        "--ollama-url",
        type=str,
        default=cfg.ollama_url,
        help="Ollama generate endpoint URL.",
    )
    compare_conv_parser.set_defaults(handler=_cmd_compare_conversational)

    compare_tf_parser = subparsers.add_parser(
        "compare_transforms",
        aliases=["compare-transforms"],
        help="Compare none vs. multi-query vs. hyde vs. decompose across Research Paper Explorer queries.",
    )
    compare_tf_parser.add_argument(
        "--index-dir",
        type=Path,
        default=cfg.index_dir,
        help="Directory containing chunks.json and embeddings.npy.",
    )
    compare_tf_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=cfg.strategy,
        help=f"Retrieval strategy (default: {cfg.strategy}).",
    )
    compare_tf_parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of top chunks to retrieve per query (default: 4).",
    )
    compare_tf_parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidate pool size for RRF fusion and reranking (default: 20).",
    )
    compare_tf_parser.add_argument(
        "--num-variations",
        type=int,
        default=3,
        help="Number of query variations for multi-query mode (default: 3).",
    )
    compare_tf_parser.add_argument(
        "--ollama-model",
        type=str,
        default=cfg.ollama_model,
        help=f"Local Ollama model name (default: {cfg.ollama_model}).",
    )
    compare_tf_parser.add_argument(
        "--ollama-url",
        type=str,
        default=cfg.ollama_url,
        help="Ollama generate endpoint URL.",
    )
    compare_tf_parser.set_defaults(handler=_cmd_compare_transforms)

    compare_sq_parser = subparsers.add_parser(
        "compare_self_query",
        aliases=["compare-self-query"],
        help="Compare unfiltered vs. self-query metadata-filtered retrieval on recipes or expenses.",
    )
    compare_sq_parser.add_argument(
        "--index-dir",
        type=Path,
        default=cfg.index_dir,
        help="Directory containing chunks.json and embeddings.npy.",
    )
    compare_sq_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=cfg.strategy,
        help=f"Retrieval strategy (default: {cfg.strategy}).",
    )
    compare_sq_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top chunks to retrieve per query (default: 3).",
    )
    compare_sq_parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidate pool size for RRF fusion and reranking (default: 20).",
    )
    compare_sq_parser.add_argument(
        "--reference-date",
        type=str,
        default=None,
        help="Reference ISO date (YYYY-MM-DD) for relative date queries (default: 2026-12-09).",
    )
    compare_sq_parser.add_argument(
        "--ollama-model",
        type=str,
        default=cfg.ollama_model,
        help=f"Local Ollama model name (default: {cfg.ollama_model}).",
    )
    compare_sq_parser.add_argument(
        "--ollama-url",
        type=str,
        default=cfg.ollama_url,
        help="Ollama generate endpoint URL.",
    )
    compare_sq_parser.set_defaults(handler=_cmd_compare_self_query)

    compare_hier_parser = subparsers.add_parser(
        "compare_hierarchical",
        aliases=["compare-hierarchical"],
        help="Compare child-only vs. small-to-big parent-expanded retrieval on a hierarchical index.",
    )
    compare_hier_parser.add_argument(
        "--index-dir",
        type=Path,
        default=cfg.index_dir,
        help="Directory containing hierarchical chunks.json and embeddings.npy.",
    )
    compare_hier_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=cfg.strategy,
        help=f"Retrieval strategy (default: {cfg.strategy}).",
    )
    compare_hier_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top chunks/sections to retrieve per query (default: 3).",
    )
    compare_hier_parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidate pool size for RRF fusion and reranking (default: 20).",
    )
    compare_hier_parser.set_defaults(handler=_cmd_compare_hierarchical)

    eval_parser = subparsers.add_parser(
        "eval",
        help="Evaluate Memoar RAG on a standardized HuggingFace RAGBench slice.",
    )
    eval_parser.add_argument(
        "--eval-dir",
        type=Path,
        default=cfg.eval_dir,
        help="Directory for cached benchmark corpus, index, and results.",
    )
    eval_parser.add_argument(
        "--subset",
        type=str,
        default=DEFAULT_SUBSET,
        help=f"RAGBench subset config name (default: {DEFAULT_SUBSET}).",
    )
    eval_parser.add_argument(
        "--split",
        type=str,
        default=DEFAULT_SPLIT,
        help=f"Dataset split (default: {DEFAULT_SPLIT}).",
    )
    eval_parser.add_argument(
        "--num-questions",
        type=int,
        default=DEFAULT_NUM_QUESTIONS,
        help=f"Number of questions to pull and evaluate (default: {DEFAULT_NUM_QUESTIONS}).",
    )
    eval_parser.add_argument(
        "--chunk-size",
        type=int,
        default=400,
        help="Maximum characters per chunk (default: 400).",
    )
    eval_parser.add_argument(
        "--overlap",
        type=int,
        default=80,
        help="Character overlap between consecutive chunks (default: 80).",
    )
    eval_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top chunks to retrieve (default: 3).",
    )
    eval_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=cfg.strategy,
        help=f"Retrieval strategy to evaluate (default: {cfg.strategy}).",
    )
    eval_parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidate pool size for RRF fusion and reranking (default: 20).",
    )
    eval_parser.add_argument(
        "--transform",
        choices=QUERY_TRANSFORMS,
        default=cfg.transform,
        help=f"Pre-retrieval query transformation mode (default: {cfg.transform}).",
    )
    eval_parser.add_argument(
        "--model",
        type=str,
        default=cfg.embedding_model,
        help=f"SentenceTransformer model name (default: {cfg.embedding_model}).",
    )
    eval_parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Score retrieval metrics only (skip Ollama generation & LLM-as-a-judge).",
    )
    eval_parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download the dataset slice and rebuild the eval index.",
    )
    eval_parser.add_argument(
        "--ollama-model",
        type=str,
        default=cfg.ollama_model,
        help=f"Local Ollama model name (default: {cfg.ollama_model}).",
    )
    eval_parser.add_argument(
        "--ollama-url",
        type=str,
        default=cfg.ollama_url,
        help="Ollama generate endpoint URL.",
    )
    eval_parser.set_defaults(handler=_cmd_eval)

    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Start the local Memoar MCP server over stdio transport.",
    )
    mcp_parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override Markdown knowledge base directory (defaults to MEMOAR_DATA_DIR / repo / XDG).",
    )
    mcp_parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Override vector index directory (defaults to MEMOAR_INDEX_DIR / repo / XDG).",
    )
    mcp_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=None,
        help="Override default retrieval strategy.",
    )
    mcp_parser.add_argument(
        "--transform",
        choices=QUERY_TRANSFORMS,
        default=None,
        help="Override default pre-retrieval query transformation.",
    )
    mcp_parser.add_argument(
        "--ollama-model",
        type=str,
        default=None,
        help="Override local Ollama model name.",
    )
    mcp_parser.add_argument(
        "--ollama-url",
        type=str,
        default=None,
        help="Override Ollama generate endpoint URL.",
    )
    mcp_parser.set_defaults(handler=_cmd_mcp)

    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for memoar."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
