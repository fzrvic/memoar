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
from memoar.core.service import MemoarProfilePool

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
    pool = MemoarProfilePool(base_config=config or MemoarConfig.resolve())
    server = MCPServer(
        "memoar",
        instructions=(
            "Local RAG knowledge base over Markdown runbooks and notes. "
            "Use memoar_search for fast chunk retrieval, memoar_ask for grounded Q&A via the configured LLM (Ollama or OpenAI-compatible), "
            "memoar_list_sources / memoar_read_document to inspect full source files, "
            "memoar_profiles to list or switch configured knowledge-base profiles, and "
            "memoar_ingest to rebuild the local index."
        ),
    )

    @server.tool(
        name="memoar_search",
        description=(
            "Search the local Memoar Markdown/PDF knowledge base and return top-k ranked chunks. "
            "Optionally override strategy ('naive', 'bm25', 'hybrid', 'hybrid-rerank'), "
            "transform ('none', 'multi-query', 'hyde', 'decompose', 'auto'), or profile for experimentation, "
            "or pass self_query=True / metadata_filter for structured filtering."
        ),
    )
    def memoar_search(
        query: str,
        strategy: str | None = None,
        transform: str | None = None,
        top_k: int | None = None,
        self_query: bool | None = None,
        metadata_filter: dict[str, Any] | str | None = None,
        reference_date: str | None = None,
        profile: str | None = None,
    ) -> dict[str, Any]:
        return _run_stdout_safe(
            lambda: pool.get_service(profile).search(
                query,
                strategy=strategy,
                transform=transform,
                top_k=top_k,
                self_query=self_query,
                metadata_filter=metadata_filter,
                reference_date=reference_date,
            )
        )

    @server.tool(
        name="memoar_ask",
        description=(
            "Retrieve relevant context from the local knowledge base and generate a grounded "
            "answer with inline citations via the configured LLM (Ollama or OpenAI-compatible). "
            "Optionally pass session_id for multi-turn conversational memory, strategy/transform/profile "
            "overrides, self_query / metadata_filter for structured metadata filtering, "
            "and crag=True / web_search / self_rag for Corrective RAG & Self-RAG self-checking, "
            "or agent=True / max_steps for Multi-Source Agentic RAG."
        ),
    )
    def memoar_ask(
        question: str,
        session_id: str | None = None,
        strategy: str | None = None,
        transform: str | None = None,
        top_k: int | None = None,
        self_query: bool | None = None,
        metadata_filter: dict[str, Any] | str | None = None,
        reference_date: str | None = None,
        crag: bool | None = None,
        web_search: bool | None = None,
        self_rag: bool | None = None,
        agent: bool | None = None,
        max_steps: int | None = None,
        profile: str | None = None,
    ) -> dict[str, Any]:
        return _run_stdout_safe(
            lambda: pool.get_service(profile).ask(
                question,
                strategy=strategy,
                transform=transform,
                top_k=top_k,
                llm="auto",
                session_id=session_id,
                self_query=self_query,
                metadata_filter=metadata_filter,
                reference_date=reference_date,
                crag=crag,
                web_search=web_search,
                self_rag=self_rag,
                agent=agent,
                max_steps=max_steps,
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
        profile: str | None = None,
    ) -> dict[str, Any]:
        def _dispatch() -> dict[str, Any]:
            svc = pool.get_service(profile)
            normalized = action.strip().lower()
            if normalized == "list":
                return svc.list_sessions()
            if normalized == "history":
                if not session_id or not session_id.strip():
                    raise ValueError("session_id is required when action='history'.")
                return svc.get_session_history(session_id)
            if normalized == "clear":
                return svc.clear_session(session_id)
            raise ValueError(
                f"Unknown session action '{action}'. Choose from 'list', 'history', or 'clear'."
            )

        return _run_stdout_safe(_dispatch)

    @server.tool(
        name="memoar_ingest",
        description=(
            "Re-index Markdown (*.md) and PDF (*.pdf) files from the configured data_dir into "
            "index_dir using the active JSON configuration and refresh in-memory caches."
        ),
    )
    def memoar_ingest(profile: str | None = None) -> dict[str, Any]:
        return _run_stdout_safe(lambda: pool.get_service(profile).ingest())

    @server.tool(
        name="memoar_list_sources",
        description="List all indexed Markdown and PDF source documents and their chunk counts.",
    )
    def memoar_list_sources(profile: str | None = None) -> dict[str, Any]:
        return _run_stdout_safe(lambda: pool.get_service(profile).list_sources())

    @server.tool(
        name="memoar_read_document",
        description="Read the extracted text contents of a Markdown or PDF document inside the configured data directory.",
    )
    def memoar_read_document(source: str, profile: str | None = None) -> dict[str, Any]:
        return _run_stdout_safe(lambda: pool.get_service(profile).read_document(source))

    @server.tool(
        name="memoar_profiles",
        description=(
            "List configured Memoar profiles (action='list') or switch the active in-memory "
            "profile for subsequent tool calls (action='use', profile='<name>')."
        ),
    )
    def memoar_profiles(
        action: str = "list",
        profile: str | None = None,
    ) -> dict[str, Any]:
        def _dispatch() -> dict[str, Any]:
            normalized = action.strip().lower()
            if normalized == "list":
                return pool.list_profiles()
            if normalized == "use":
                if not profile or not profile.strip():
                    raise ValueError("profile is required when action='use'.")
                pool.use_profile(profile)
                return pool.list_profiles()
            raise ValueError(
                f"Unknown profiles action '{action}'. Choose from 'list' or 'use'."
            )

        return _run_stdout_safe(_dispatch)

    @server.resource(
        "memoar://index/status",
        name="index_status",
        description="Current Memoar index readiness, configuration paths, and chunk counts.",
        mime_type="application/json",
    )
    def index_status_resource() -> str:
        status = _run_stdout_safe(lambda: pool.active_service.index_status())
        return json.dumps(status, indent=2)

    @server.resource(
        "memoar://config",
        name="memoar_config",
        description="Resolved Memoar JSON configuration currently active for this server.",
        mime_type="application/json",
    )
    def config_resource() -> str:
        return json.dumps(pool.active_service.config.to_dict(), indent=2)

    @server.resource(
        "memoar://profiles",
        name="memoar_profiles",
        description="Configured Memoar agent/assistant profiles and active profile status.",
        mime_type="application/json",
    )
    def profiles_resource() -> str:
        return json.dumps(_run_stdout_safe(pool.list_profiles), indent=2)

    @server.resource(
        "memoar://docs/{source}",
        name="source_document",
        description="Raw Markdown content of a specific document inside the Memoar data directory.",
        mime_type="text/markdown",
    )
    def source_document_resource(source: str) -> str:
        doc = _run_stdout_safe(lambda: pool.active_service.read_document(source))
        return str(doc["content"])

    return server


def main(config: MemoarConfig | None = None) -> None:
    """Run the Memoar MCP server over stdio transport."""
    server = create_mcp_server(config=config)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
