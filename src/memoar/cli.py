"""Thin consolidated CLI dispatching to Memoar core modules and MCP server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from memoar.config import MemoarConfig
from memoar.core.compare import (
    format_comparison_report,
    format_hybrid_comparison_report,
    run_comparison,
    run_hybrid_comparison,
)
from memoar.core.eval import (
    DEFAULT_NUM_QUESTIONS,
    DEFAULT_SPLIT,
    DEFAULT_SUBSET,
    format_eval_report,
    run_eval,
)
from memoar.core.generation import format_query_result
from memoar.core.ingest import format_ingest_result, run_ingest
from memoar.core.retrieval import RETRIEVAL_STRATEGIES, QueryService


def _cmd_ingest(args: argparse.Namespace) -> None:
    result = run_ingest(
        data_dir=args.data_dir,
        index_dir=args.index_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        model=args.model,
    )
    print(format_ingest_result(result))


def _print_query_turn(service: QueryService, question: str, args: argparse.Namespace) -> None:
    result = service.ask(
        question,
        top_k=args.top_k,
        strategy=args.strategy,
        candidate_k=args.candidate_k,
        llm=args.llm,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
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


def _cmd_query(args: argparse.Namespace) -> None:
    service = QueryService.from_index_dir(args.index_dir)
    if args.question:
        _print_query_turn(service, args.question, args)
        return

    print("Interactive Memoar RAG Q&A (type 'exit' or 'quit' to stop).")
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
        _print_query_turn(service, question, args)


def _cmd_compare(args: argparse.Namespace) -> None:
    report = run_comparison(index_dir=args.index_dir)
    print(format_comparison_report(report))


def _cmd_compare_hybrid(args: argparse.Namespace) -> None:
    report = run_hybrid_comparison(index_dir=args.index_dir, candidate_k=args.candidate_k)
    print(format_hybrid_comparison_report(report))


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
