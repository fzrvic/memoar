"""Thin consolidated CLI dispatching to Memoar core modules and MCP server."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from memoar.config import MemoarConfig, default_config_dict, list_profiles, set_active_profile
from memoar.core.compare import (
    format_agentic_comparison_report,
    format_comparison_report,
    format_conversational_comparison_report,
    format_corrective_comparison_report,
    format_hierarchical_comparison_report,
    format_hybrid_comparison_report,
    format_self_query_comparison_report,
    format_transform_comparison_report,
    run_agentic_comparison,
    run_comparison,
    run_conversational_comparison,
    run_corrective_comparison,
    run_hierarchical_comparison,
    run_hybrid_comparison,
    run_self_query_comparison,
    run_transform_comparison,
)
from memoar.core.conversation import ConversationMemory
from memoar.core.eval import format_eval_report, run_eval
from memoar.core.generation import extract_citations, format_query_result
from memoar.core.ingest import format_ingest_result, run_ingest
from memoar.core.query_transform import QUERY_TRANSFORMS
from memoar.core.retrieval import RETRIEVAL_STRATEGIES, QueryService


def _cmd_config_show(_args: argparse.Namespace, cfg: MemoarConfig) -> None:
    print(json.dumps(cfg.to_dict(), indent=2))


def _cmd_config_init(args: argparse.Namespace, _cfg: MemoarConfig | None) -> None:
    output: Path = args.output
    if output.exists() and not args.force:
        raise FileExistsError(
            f"Config file already exists: {output} (pass --force to overwrite)."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(default_config_dict(), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote default Memoar config to {output}")


def _cmd_config_profiles(args: argparse.Namespace, _cfg: MemoarConfig | None) -> None:
    summary = list_profiles(config_path=args.config, profile=args.profile)
    if args.json:
        print(json.dumps(summary, indent=2))
        return

    cfg_label = summary["config_path"] or "(built-in defaults)"
    print(f"Config: {cfg_label}")
    print(f"Active profile: {summary['active_profile'] or '(none)'}")
    profiles = summary["profiles"]
    if not profiles:
        print("No profiles defined.")
        return

    for entry in profiles:
        marker = "*" if entry["active"] else " "
        flags = [k for k, enabled in entry["features"].items() if enabled]
        if entry["transform"] != "none":
            flags.append(f"transform={entry['transform']}")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        desc = f" — {entry['description']}" if entry["description"] else ""
        print(f" {marker} {entry['name']}{flag_str}{desc}")
        print(f"     data_dir={entry['data_dir']} | index_dir={entry['index_dir']}")


def _cmd_config_use(args: argparse.Namespace, _cfg: MemoarConfig | None) -> None:
    if args.clear:
        target = None
    elif args.profile_name:
        target = args.profile_name
    else:
        raise ValueError("Specify a profile name or pass --clear.")

    updated_path = set_active_profile(target, config_path=args.config)
    if target is None:
        print(f"Cleared active_profile in {updated_path}")
    else:
        print(f"Activated profile '{target}' in {updated_path}")


def _cmd_ingest(_args: argparse.Namespace, cfg: MemoarConfig) -> None:
    ing = cfg.ingest
    result = run_ingest(
        data_dir=cfg.data_dir,
        index_dir=cfg.index_dir,
        chunk_size=ing.chunk_size,
        overlap=ing.overlap,
        model=cfg.embedding_model,
        hierarchical=ing.hierarchical,
        parent_size=ing.parent_size,
        parent_overlap=ing.parent_overlap,
        child_size=ing.child_size,
        child_overlap=ing.child_overlap,
        contextualize=ing.contextualize,
        ollama_model=cfg.ollama_model,
        ollama_url=cfg.ollama_url,
        llm_config=cfg.to_llm_config(),
    )
    print(format_ingest_result(result))


def _print_query_turn(
    service: QueryService,
    question: str,
    args: argparse.Namespace,
    cfg: MemoarConfig,
    *,
    memory: ConversationMemory | None = None,
) -> None:
    history = memory.turns if memory is not None else None
    strategy = args.strategy or cfg.strategy
    transform = args.transform or cfg.transform
    top_k = args.top_k if args.top_k is not None else cfg.retrieval.top_k
    self_query = args.self_query if args.self_query is not None else cfg.retrieval.self_query
    expand_parents = (
        args.expand_parents
        if args.expand_parents is not None
        else cfg.retrieval.expand_parents
    )
    crag = args.crag if args.crag is not None else cfg.corrective.enabled
    agent = args.agent if args.agent is not None else cfg.agent.enabled
    llm_config = cfg.to_llm_config(
        provider=(args.llm if args.llm in ("ollama", "openai") else None)
    )
    result = service.ask(
        question,
        top_k=top_k,
        strategy=strategy,
        candidate_k=cfg.retrieval.candidate_k,
        llm=args.llm,
        ollama_model=cfg.ollama_model,
        ollama_url=cfg.ollama_url,
        llm_config=llm_config,
        history=history,
        rewrite_query=cfg.conversation.rewrite_query,
        include_history_in_prompt=cfg.conversation.include_history_in_prompt,
        transform=transform,
        num_variations=cfg.retrieval.num_variations,
        self_query=self_query,
        metadata_filter=args.metadata_filter,
        reference_date=date.fromisoformat(args.reference_date) if args.reference_date else None,
        expand_parents=expand_parents,
        crag=crag,
        web_search=args.web_search,
        self_rag=args.self_rag,
        corrective_config=cfg.corrective,
        agent=agent,
        max_steps=args.max_steps,
        agent_config=cfg.agent,
    )
    print(
        format_query_result(
            result,
            llm=args.llm,
            ollama_model=cfg.ollama_model,
            show_prompt=args.show_prompt,
            llm_provider=result.llm_provider,
            llm_model=result.llm_model,
        )
    )
    err_msg = result.llm_error or result.ollama_error
    if err_msg:
        print(f"\n{err_msg}", file=sys.stderr)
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


def _cmd_query(args: argparse.Namespace, cfg: MemoarConfig) -> None:
    service = QueryService.from_index_dir(
        cfg.index_dir,
        reranker_model=cfg.reranker_model,
    )
    if args.question:
        _print_query_turn(service, args.question, args, cfg)
        return

    memory = ConversationMemory(
        max_turns=cfg.conversation.max_turns,
        max_chars=cfg.conversation.max_chars,
    )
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
        _print_query_turn(service, question, args, cfg, memory=memory)


def _cmd_compare(_args: argparse.Namespace, cfg: MemoarConfig) -> None:
    report = run_comparison(index_dir=cfg.index_dir)
    print(format_comparison_report(report))


def _cmd_compare_hybrid(_args: argparse.Namespace, cfg: MemoarConfig) -> None:
    report = run_hybrid_comparison(
        index_dir=cfg.index_dir,
        candidate_k=cfg.retrieval.candidate_k,
    )
    print(format_hybrid_comparison_report(report))


def _cmd_compare_conversational(args: argparse.Namespace, cfg: MemoarConfig) -> None:
    report = run_conversational_comparison(
        index_dir=cfg.index_dir,
        strategy=args.strategy or cfg.strategy,
        top_k=args.top_k if args.top_k is not None else cfg.retrieval.top_k,
        candidate_k=cfg.retrieval.candidate_k,
        ollama_model=cfg.ollama_model,
        ollama_url=cfg.ollama_url,
        llm_config=cfg.to_llm_config(),
    )
    print(format_conversational_comparison_report(report))


def _cmd_compare_transforms(args: argparse.Namespace, cfg: MemoarConfig) -> None:
    report = run_transform_comparison(
        index_dir=cfg.index_dir,
        strategy=args.strategy or cfg.strategy,
        top_k=args.top_k if args.top_k is not None else cfg.retrieval.top_k,
        candidate_k=cfg.retrieval.candidate_k,
        num_variations=cfg.retrieval.num_variations,
        ollama_model=cfg.ollama_model,
        ollama_url=cfg.ollama_url,
        llm_config=cfg.to_llm_config(),
    )
    print(format_transform_comparison_report(report))


def _cmd_compare_self_query(args: argparse.Namespace, cfg: MemoarConfig) -> None:
    ref_date = date.fromisoformat(args.reference_date) if args.reference_date else None
    report = run_self_query_comparison(
        index_dir=cfg.index_dir,
        strategy=args.strategy or cfg.strategy,
        top_k=args.top_k if args.top_k is not None else cfg.retrieval.top_k,
        candidate_k=cfg.retrieval.candidate_k,
        reference_date=ref_date,
        ollama_model=cfg.ollama_model,
        ollama_url=cfg.ollama_url,
        llm_config=cfg.to_llm_config(),
    )
    print(format_self_query_comparison_report(report))


def _cmd_compare_hierarchical(args: argparse.Namespace, cfg: MemoarConfig) -> None:
    report = run_hierarchical_comparison(
        index_dir=cfg.index_dir,
        strategy=args.strategy or cfg.strategy,
        top_k=args.top_k if args.top_k is not None else cfg.retrieval.top_k,
        candidate_k=cfg.retrieval.candidate_k,
    )
    print(format_hierarchical_comparison_report(report))


def _cmd_compare_corrective(args: argparse.Namespace, cfg: MemoarConfig) -> None:
    web_search = (
        args.web_search
        if args.web_search is not None
        else cfg.corrective.web_search_enabled
    )
    report = run_corrective_comparison(
        index_dir=cfg.index_dir,
        strategy=args.strategy or cfg.strategy,
        top_k=args.top_k if args.top_k is not None else cfg.retrieval.top_k,
        candidate_k=cfg.retrieval.candidate_k,
        web_search=web_search,
        corrective_config=cfg.corrective,
        ollama_model=cfg.ollama_model,
        ollama_url=cfg.ollama_url,
        llm_config=cfg.to_llm_config(),
    )
    print(format_corrective_comparison_report(report))


def _cmd_compare_agentic(args: argparse.Namespace, cfg: MemoarConfig) -> None:
    web_search = (
        args.web_search
        if args.web_search is not None
        else cfg.agent.web_search_enabled
    )
    report = run_agentic_comparison(
        index_dir=cfg.index_dir,
        sqlite_path=cfg.agent.sqlite_path,
        issues_path=cfg.agent.issues_path,
        strategy=args.strategy or cfg.strategy,
        top_k=args.top_k if args.top_k is not None else cfg.retrieval.top_k,
        candidate_k=cfg.retrieval.candidate_k,
        max_steps=args.max_steps if args.max_steps is not None else cfg.agent.max_steps,
        web_search=web_search,
        agent_config=cfg.agent,
        corrective_config=cfg.corrective,
        ollama_model=cfg.ollama_model,
        ollama_url=cfg.ollama_url,
        llm_config=cfg.to_llm_config(),
    )
    print(format_agentic_comparison_report(report))


def _cmd_eval(args: argparse.Namespace, cfg: MemoarConfig) -> None:
    def _progress(idx: int, total: int, qid: str) -> None:
        print(f"[{idx}/{total}] Evaluating {qid}...", flush=True)

    summary = run_eval(
        eval_dir=cfg.eval_dir,
        dataset=cfg.eval.dataset,
        subset=cfg.eval.subset,
        split=cfg.eval.split,
        num_questions=cfg.eval.num_questions,
        chunk_size=cfg.ingest.chunk_size,
        overlap=cfg.ingest.overlap,
        top_k=args.top_k if args.top_k is not None else cfg.retrieval.top_k,
        strategy=args.strategy or cfg.strategy,
        candidate_k=cfg.retrieval.candidate_k,
        transform=args.transform or cfg.transform,
        embedding_model=cfg.embedding_model,
        ollama_model=cfg.ollama_model,
        ollama_url=cfg.ollama_url,
        llm_config=cfg.to_llm_config(),
        retrieval_only=args.retrieval_only,
        refresh=args.refresh,
        crag=args.crag if args.crag is not None else cfg.corrective.enabled,
        web_search=args.web_search if args.web_search is not None else False,
        self_rag=args.self_rag if args.self_rag is not None else cfg.corrective.self_rag_enabled,
        on_progress=_progress,
    )
    print(format_eval_report(summary))


def _cmd_mcp(_args: argparse.Namespace, cfg: MemoarConfig) -> None:
    from memoar.mcp_server import main as run_mcp_main

    run_mcp_main(config=cfg)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level memoar CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="memoar",
        description="Local RAG CLI and MCP server for ingesting, querying, and comparing retrieval.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a Memoar JSON config file (defaults to MEMOAR_CONFIG / memoar.json / ~/.config/memoar/config.json).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Named profile from memoar.json to activate (overrides MEMOAR_PROFILE and active_profile).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    config_parser = subparsers.add_parser(
        "config",
        help="Inspect, initialize, or switch profiles in the Memoar JSON configuration file.",
    )
    config_sub = config_parser.add_subparsers(dest="config_command", required=True)
    config_show = config_sub.add_parser("show", help="Print the resolved configuration as JSON.")
    config_show.set_defaults(handler=_cmd_config_show, needs_config=True)

    config_init = config_sub.add_parser("init", help="Write a starter memoar.json file.")
    config_init.add_argument(
        "--output",
        type=Path,
        default=Path("memoar.json"),
        help="Destination path for the generated JSON config (default: memoar.json).",
    )
    config_init.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the destination file if it already exists.",
    )
    config_init.set_defaults(handler=_cmd_config_init, needs_config=False)

    config_profiles = config_sub.add_parser(
        "profiles",
        help="List named profiles defined in the Memoar JSON config.",
    )
    config_profiles.add_argument(
        "--json",
        action="store_true",
        help="Output profile list as JSON.",
    )
    config_profiles.set_defaults(handler=_cmd_config_profiles, needs_config=False)

    config_use = config_sub.add_parser(
        "use",
        help="Set the persistent active_profile in memoar.json.",
    )
    config_use.add_argument(
        "profile_name",
        nargs="?",
        default=None,
        help="Profile name to activate.",
    )
    config_use.add_argument(
        "--clear",
        action="store_true",
        help="Clear active_profile (set to null) and revert to top-level base config.",
    )
    config_use.set_defaults(handler=_cmd_config_use, needs_config=False)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Load documents from configured data_dir, chunk them, and build the local vector index.",
    )
    ingest_parser.set_defaults(handler=_cmd_ingest, needs_config=True)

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
        "--top-k",
        type=int,
        default=None,
        help="Number of top chunks to retrieve (defaults to config retrieval.top_k).",
    )
    query_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=None,
        help="Retrieval strategy override (defaults to config retrieval.strategy).",
    )
    query_parser.add_argument(
        "--transform",
        choices=QUERY_TRANSFORMS,
        default=None,
        help="Pre-retrieval query transformation override (defaults to config retrieval.transform).",
    )
    query_parser.add_argument(
        "--llm",
        choices=["auto", "ollama", "openai", "none"],
        default="auto",
        help="Generation mode: auto (use configured llm_provider), ollama, openai, or none (default: auto).",
    )
    query_parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Print the constructed grounded prompt.",
    )
    query_parser.add_argument(
        "--self-query",
        action="store_true",
        default=None,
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
    query_parser.add_argument(
        "--crag",
        dest="crag",
        action="store_true",
        default=None,
        help="Enable Corrective RAG grading, rewrite/web fallback, and Self-RAG verification.",
    )
    query_parser.add_argument(
        "--no-crag",
        dest="crag",
        action="store_false",
        help="Disable Corrective RAG even if enabled in config.",
    )
    query_parser.add_argument(
        "--web-search",
        dest="web_search",
        action="store_true",
        default=None,
        help="Allow web search fallback during CRAG (defaults to config corrective.web_search_enabled).",
    )
    query_parser.add_argument(
        "--no-web-search",
        dest="web_search",
        action="store_false",
        help="Disable web search fallback during CRAG (local rewrite/refusal only).",
    )
    query_parser.add_argument(
        "--self-rag",
        dest="self_rag",
        action="store_true",
        default=None,
        help="Enable Self-RAG grounding verification during CRAG.",
    )
    query_parser.add_argument(
        "--no-self-rag",
        dest="self_rag",
        action="store_false",
        help="Skip Self-RAG post-generation grounding check during CRAG.",
    )
    query_parser.add_argument(
        "--agent",
        dest="agent",
        action="store_true",
        default=None,
        help="Enable Agentic RAG multi-source tool-calling loop (vector, SQLite, JSON issues, web).",
    )
    query_parser.add_argument(
        "--no-agent",
        dest="agent",
        action="store_false",
        help="Disable Agentic RAG even if enabled in config.",
    )
    query_parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum reasoning/tool-call steps for Agentic RAG (defaults to config agent.max_steps).",
    )
    query_parser.set_defaults(handler=_cmd_query, needs_config=True)

    compare_parser = subparsers.add_parser(
        "compare_tfidf",
        aliases=["compare-tfidf"],
        help="Compare TF-IDF vs. dense embeddings on curated queries and check boundaries.",
    )
    compare_parser.set_defaults(handler=_cmd_compare, needs_config=True)

    compare_hybrid_parser = subparsers.add_parser(
        "compare_hybrid",
        aliases=["compare-hybrid"],
        help="Compare naive, bm25, hybrid (RRF), and hybrid-rerank on API & CLI queries.",
    )
    compare_hybrid_parser.set_defaults(handler=_cmd_compare_hybrid, needs_config=True)

    compare_conv_parser = subparsers.add_parser(
        "compare_conversational",
        aliases=["compare-conversational"],
        help="Compare stateless vs. conversational query-rewritten retrieval on a 4-turn study dialogue.",
    )
    compare_conv_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=None,
        help="Retrieval strategy override (defaults to config retrieval.strategy).",
    )
    compare_conv_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of top chunks to retrieve per turn (defaults to config retrieval.top_k).",
    )
    compare_conv_parser.set_defaults(handler=_cmd_compare_conversational, needs_config=True)

    compare_tf_parser = subparsers.add_parser(
        "compare_transforms",
        aliases=["compare-transforms"],
        help="Compare none vs. multi-query vs. hyde vs. decompose across Research Paper Explorer queries.",
    )
    compare_tf_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=None,
        help="Retrieval strategy override (defaults to config retrieval.strategy).",
    )
    compare_tf_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of top chunks to retrieve per query (defaults to config retrieval.top_k).",
    )
    compare_tf_parser.set_defaults(handler=_cmd_compare_transforms, needs_config=True)

    compare_sq_parser = subparsers.add_parser(
        "compare_self_query",
        aliases=["compare-self-query"],
        help="Compare unfiltered vs. self-query metadata-filtered retrieval on recipes or expenses.",
    )
    compare_sq_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=None,
        help="Retrieval strategy override (defaults to config retrieval.strategy).",
    )
    compare_sq_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of top chunks to retrieve per query (defaults to config retrieval.top_k).",
    )
    compare_sq_parser.add_argument(
        "--reference-date",
        type=str,
        default=None,
        help="Reference ISO date (YYYY-MM-DD) for relative date queries (default: 2026-12-09).",
    )
    compare_sq_parser.set_defaults(handler=_cmd_compare_self_query, needs_config=True)

    compare_hier_parser = subparsers.add_parser(
        "compare_hierarchical",
        aliases=["compare-hierarchical"],
        help="Compare child-only vs. small-to-big parent-expanded retrieval on a hierarchical index.",
    )
    compare_hier_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=None,
        help="Retrieval strategy override (defaults to config retrieval.strategy).",
    )
    compare_hier_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of top chunks/sections to retrieve per query (defaults to config retrieval.top_k).",
    )
    compare_hier_parser.set_defaults(handler=_cmd_compare_hierarchical, needs_config=True)

    compare_crag_parser = subparsers.add_parser(
        "compare_corrective",
        aliases=["compare-corrective"],
        help="Compare standard hybrid-rerank vs. CRAG + Self-RAG on Self-Checking Tech Assistant queries.",
    )
    compare_crag_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=None,
        help="Retrieval strategy override (defaults to config retrieval.strategy).",
    )
    compare_crag_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of top chunks to retrieve per query (defaults to config retrieval.top_k).",
    )
    compare_crag_parser.add_argument(
        "--no-web-search",
        dest="web_search",
        action="store_false",
        default=None,
        help="Disable web search fallback during comparison.",
    )
    compare_crag_parser.set_defaults(handler=_cmd_compare_corrective, needs_config=True)

    compare_agent_parser = subparsers.add_parser(
        "compare_agentic",
        aliases=["compare-agentic"],
        help="Compare single-source hybrid-rerank vs. Multi-Source Agentic RAG.",
    )
    compare_agent_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=None,
        help="Retrieval strategy override (defaults to config retrieval.strategy).",
    )
    compare_agent_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of top chunks to retrieve per vector_search call.",
    )
    compare_agent_parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum reasoning/tool-call steps for Agentic RAG.",
    )
    compare_agent_parser.add_argument(
        "--no-web-search",
        dest="web_search",
        action="store_false",
        default=None,
        help="Disable web search tool during comparison.",
    )
    compare_agent_parser.set_defaults(handler=_cmd_compare_agentic, needs_config=True)

    eval_parser = subparsers.add_parser(
        "eval",
        help="Evaluate Memoar RAG on a standardized HuggingFace RAGBench slice.",
    )
    eval_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of top chunks to retrieve (defaults to config retrieval.top_k).",
    )
    eval_parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default=None,
        help="Retrieval strategy override (defaults to config retrieval.strategy).",
    )
    eval_parser.add_argument(
        "--transform",
        choices=QUERY_TRANSFORMS,
        default=None,
        help="Pre-retrieval query transformation override (defaults to config retrieval.transform).",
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
        "--crag",
        dest="crag",
        action="store_true",
        default=None,
        help="Enable Corrective RAG grading and Self-RAG verification during evaluation.",
    )
    eval_parser.add_argument(
        "--web-search",
        dest="web_search",
        action="store_true",
        default=None,
        help="Allow web search fallback during eval (disabled by default for closed-book benchmarks).",
    )
    eval_parser.add_argument(
        "--no-web-search",
        dest="web_search",
        action="store_false",
        help="Disable web search fallback during eval.",
    )
    eval_parser.add_argument(
        "--no-self-rag",
        dest="self_rag",
        action="store_false",
        default=None,
        help="Disable Self-RAG grounding verification during eval.",
    )
    eval_parser.set_defaults(handler=_cmd_eval, needs_config=True)

    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Start the local Memoar MCP server over stdio transport.",
    )
    mcp_parser.set_defaults(handler=_cmd_mcp, needs_config=True)

    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for memoar."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = (
            MemoarConfig.resolve(config_path=args.config, profile=args.profile)
            if getattr(args, "needs_config", True)
            else None
        )
        args.handler(args, cfg)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
