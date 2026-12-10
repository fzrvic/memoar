"""Local Model Context Protocol (MCP) stdio server for Memoar."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
from collections.abc import Callable
from typing import Any, TypeVar

from mcp.server.mcpserver import MCPServer

from memoar.config import MemoarConfig
from memoar.core.service import MemoarService

_T = TypeVar("_T")


def _configure_stdio_hygiene() -> None:
    """Ensure third-party libraries and logging never pollute stdout (reserved for JSON-RPC)."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )


def _run_stdout_safe(fn: Callable[[], _T]) -> _T:
    """Execute fn while redirecting any stray stdout prints to stderr."""
    with contextlib.redirect_stdout(sys.stderr):
        return fn()


def create_mcp_server(config: MemoarConfig | None = None) -> MCPServer:
    """Create and configure the Memoar MCPServer instance."""
    _configure_stdio_hygiene()
    service = MemoarService(config=config or MemoarConfig.resolve())
    server = MCPServer(
        "memoar",
        instructions=(
            "Local RAG knowledge base over Markdown runbooks and notes. "
            "Use memoar_search for fast chunk retrieval, memoar_ask for grounded Q&A via Ollama, "
            "memoar_list_sources / memoar_read_document to inspect full source files, and "
            "memoar_ingest to rebuild the local index."
        ),
    )

    @server.tool(
        name="memoar_search",
        description=(
            "Search the local Memoar Markdown/PDF knowledge base and return top-k ranked chunks. "
            "Optionally pass transform ('none', 'multi-query', 'hyde', 'decompose', 'auto'), "
            "self_query=True for LLM metadata filter extraction, or metadata_filter."
        ),
    )
    def memoar_search(
        query: str,
        strategy: str = "hybrid-rerank",
        top_k: int = 5,
        candidate_k: int = 12,
        transform: str = "none",
        num_variations: int = 3,
        self_query: bool = False,
        metadata_filter: dict[str, Any] | str | None = None,
        reference_date: str | None = None,
        expand_parents: bool | None = None,
    ) -> dict[str, Any]:
        return _run_stdout_safe(
            lambda: service.search(
                query,
                strategy=strategy,
                top_k=top_k,
                candidate_k=candidate_k,
                transform=transform,
                num_variations=num_variations,
                self_query=self_query,
                metadata_filter=metadata_filter,
                reference_date=reference_date,
                expand_parents=expand_parents,
            )
        )

    @server.tool(
        name="memoar_ask",
        description=(
            "Retrieve relevant context from the local knowledge base and generate a grounded "
            "answer with inline citations via local Ollama. Optionally pass session_id for "
            "multi-turn conversational memory, transform for pre-retrieval query transformation, "
            "and self_query / metadata_filter for structured metadata filtering."
        ),
    )
    def memoar_ask(
        question: str,
        strategy: str = "hybrid-rerank",
        top_k: int = 5,
        model: str | None = None,
        session_id: str | None = None,
        rewrite_query: bool = True,
        transform: str = "none",
        num_variations: int = 3,
        self_query: bool = False,
        metadata_filter: dict[str, Any] | str | None = None,
        reference_date: str | None = None,
        expand_parents: bool | None = None,
    ) -> dict[str, Any]:
        return _run_stdout_safe(
            lambda: service.ask(
                question,
                strategy=strategy,
                top_k=top_k,
                model=model,
                llm="ollama",
                session_id=session_id,
                rewrite_query=rewrite_query,
                transform=transform,
                num_variations=num_variations,
                self_query=self_query,
                metadata_filter=metadata_filter,
                reference_date=reference_date,
                expand_parents=expand_parents,
            )
        )

    @server.tool(
        name="memoar_session",
        description=(
            "Manage in-memory multi-turn conversation sessions: action='list' lists active "
            "sessions, action='history' returns turns for session_id, and action='clear' "
            "clears session_id (or all sessions if omitted)."
        ),
    )
    def memoar_session(
        action: str,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        def _dispatch() -> dict[str, Any]:
            normalized = action.strip().lower()
            if normalized == "list":
                return service.list_sessions()
            if normalized == "history":
                if not session_id or not session_id.strip():
                    raise ValueError("session_id is required when action='history'.")
                return service.get_session_history(session_id)
            if normalized == "clear":
                return service.clear_session(session_id)
            raise ValueError(
                f"Unknown session action '{action}'. Choose from 'list', 'history', or 'clear'."
            )

        return _run_stdout_safe(_dispatch)

    @server.tool(
        name="memoar_ingest",
        description=(
            "Re-index Markdown (*.md) and PDF (*.pdf) files from data_dir into index_dir and "
            "refresh in-memory retrieval caches."
        ),
    )
    def memoar_ingest(
        chunk_size: int = 400,
        overlap: int = 80,
        data_dir: str | None = None,
        hierarchical: bool = False,
        contextualize: str = "structural",
    ) -> dict[str, Any]:
        return _run_stdout_safe(
            lambda: service.ingest(
                chunk_size=chunk_size,
                overlap=overlap,
                data_dir=data_dir,
                hierarchical=hierarchical,
                contextualize=contextualize,
            )
        )

    @server.tool(
        name="memoar_list_sources",
        description="List all indexed Markdown and PDF source documents and their chunk counts.",
    )
    def memoar_list_sources() -> dict[str, Any]:
        return _run_stdout_safe(service.list_sources)

    @server.tool(
        name="memoar_read_document",
        description="Read the extracted text contents of a Markdown or PDF document inside the configured data directory.",
    )
    def memoar_read_document(source: str) -> dict[str, Any]:
        return _run_stdout_safe(lambda: service.read_document(source))

    @server.resource(
        "memoar://index/status",
        name="index_status",
        description="Current Memoar index readiness, configuration paths, and chunk counts.",
        mime_type="application/json",
    )
    def index_status_resource() -> str:
        status = _run_stdout_safe(service.index_status)
        return json.dumps(status, indent=2)

    @server.resource(
        "memoar://docs/{source}",
        name="source_document",
        description="Raw Markdown content of a specific document inside the Memoar data directory.",
        mime_type="text/markdown",
    )
    def source_document_resource(source: str) -> str:
        doc = _run_stdout_safe(lambda: service.read_document(source))
        return str(doc["content"])

    return server


def main(config: MemoarConfig | None = None) -> None:
    """Run the Memoar MCP server over stdio transport."""
    server = create_mcp_server(config=config)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
