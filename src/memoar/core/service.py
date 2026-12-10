"""High-level MemoarService facade with model caching and mtime-based index reload."""

from __future__ import annotations

import logging
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from memoar.config import MemoarConfig, list_profiles
from memoar.core.agent import extract_db_citations, extract_issue_citations
from memoar.core.bm25 import BM25Index
from memoar.core.chunking import SUPPORTED_DOC_EXTENSIONS, extract_pdf_text
from memoar.core.conversation import SessionStore
from memoar.core.embeddings import LocalEmbedder
from memoar.core.generation import extract_citations, extract_web_citations
from memoar.core.ingest import run_ingest
from memoar.core.rerank import CrossEncoderReranker
from memoar.core.retrieval import QueryService
from memoar.core.store import IndexData, get_index_mtime, load_index

logger = logging.getLogger(__name__)


class MemoarService:
    """Long-lived service facade shared by CLI and MCP server adapters."""

    def __init__(self, config: MemoarConfig | None = None) -> None:
        self.config = config or MemoarConfig.resolve()
        self._index: IndexData | None = None
        self._index_mtime: float | None = None
        self._bm25: BM25Index | None = None
        self._embedder: LocalEmbedder | None = None
        self._reranker: CrossEncoderReranker | None = None
        self._sessions = SessionStore(
            max_sessions=self.config.conversation.max_sessions,
            max_turns=self.config.conversation.max_turns,
            max_chars=self.config.conversation.max_chars,
        )

    def _get_embedder(self, model_name: str | None = None) -> LocalEmbedder:
        target_model = model_name or self.config.embedding_model
        if self._embedder is None or self._embedder.model_name != target_model:
            logger.info("Loading embedding model: %s", target_model)
            self._embedder = LocalEmbedder(model_name=target_model)
        return self._embedder

    def _get_reranker(self) -> CrossEncoderReranker:
        if self._reranker is None or self._reranker.model_name != self.config.reranker_model:
            logger.info("Loading reranker model: %s", self.config.reranker_model)
            self._reranker = CrossEncoderReranker(model_name=self.config.reranker_model)
        return self._reranker

    def _ensure_index_loaded(self) -> IndexData:
        current_mtime = get_index_mtime(self.config.index_dir)
        if self._index is None or self._index_mtime != current_mtime:
            logger.info("Loading index from %s", self.config.index_dir)
            index = load_index(self.config.index_dir)
            self._index = index
            self._index_mtime = get_index_mtime(self.config.index_dir)
            self._bm25 = BM25Index.from_chunks(index.chunks)
        return self._index

    def _build_query_service(self, *, need_embedder: bool = True) -> QueryService:
        index = self._ensure_index_loaded()
        embedder = self._get_embedder(index.model) if need_embedder else None
        return QueryService(
            chunks=index.chunks,
            embeddings=index.embeddings,
            embedder=embedder,
            reranker_model=self.config.reranker_model,
            bm25=self._bm25,
            reranker=self._reranker,
            metadata_schema=index.metadata_schema,
            parents=index.parents,
        )

    def _resolve_doc_path(self, source: str) -> Path:
        raw = source.strip()
        if not raw:
            raise ValueError("Source filename must not be empty.")
        if Path(raw).is_absolute():
            raise ValueError(f"Absolute paths are not allowed: {source}")

        data_root = self.config.data_dir.resolve()
        candidate = (data_root / raw).resolve()
        if not candidate.is_relative_to(data_root) or candidate == data_root:
            raise ValueError(f"Access denied outside data directory: {source}")
        if not candidate.is_file():
            raise FileNotFoundError(f"Document not found in data directory: {source}")
        return candidate

    def search(
        self,
        query: str,
        *,
        strategy: str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        transform: str | None = None,
        num_variations: int | None = None,
        self_query: bool | None = None,
        metadata_filter: dict[str, Any] | str | None = None,
        reference_date: str | None = None,
        expand_parents: bool | None = None,
        crag: bool | None = None,
        web_search: bool | None = None,
        self_rag: bool | None = None,
        agent: bool | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Retrieve ranked chunks from the local knowledge base without calling an LLM."""
        if not query.strip():
            raise ValueError("Query must not be empty.")
        active_top_k = top_k if top_k is not None else self.config.retrieval.top_k
        if active_top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {active_top_k}")

        t0 = time.perf_counter()
        active_strategy = strategy or self.config.strategy
        active_transform = transform or self.config.transform
        active_candidate_k = (
            candidate_k if candidate_k is not None else self.config.retrieval.candidate_k
        )
        active_num_variations = (
            num_variations
            if num_variations is not None
            else self.config.retrieval.num_variations
        )
        active_self_query = (
            self_query if self_query is not None else self.config.retrieval.self_query
        )
        active_expand_parents = (
            expand_parents
            if expand_parents is not None
            else self.config.retrieval.expand_parents
        )
        active_crag = crag if crag is not None else self.config.corrective.enabled
        active_agent = agent if agent is not None else self.config.agent.enabled
        ref_date = date.fromisoformat(reference_date) if reference_date else None
        qs = self._build_query_service(need_embedder=(active_strategy != "bm25"))
        active_llm_config = self.config.to_llm_config()
        semantic_query, active_filter, allowed_indices = qs.resolve_filter_and_query(
            query,
            self_query=active_self_query,
            metadata_filter=metadata_filter,
            reference_date=ref_date,
            ollama_model=self.config.ollama_model,
            ollama_url=self.config.ollama_url,
            llm_config=active_llm_config,
        )
        parent_expanded = qs._should_expand_parents(active_expand_parents)
        if allowed_indices is not None and not allowed_indices:
            hits = []
            transform_mode = "none"
            transformed_queries: list[str] = []
            hypothetical_doc: str | None = None
        elif active_transform != "none":
            hits, tr = qs.retrieve_transformed(
                semantic_query,
                transform=active_transform,
                top_k=active_top_k,
                strategy=active_strategy,
                candidate_k=active_candidate_k,
                rrf_k=self.config.retrieval.rrf_k,
                num_variations=active_num_variations,
                max_subquestions=self.config.retrieval.max_subquestions,
                ollama_model=self.config.ollama_model,
                ollama_url=self.config.ollama_url,
                llm_config=active_llm_config,
                allowed_indices=allowed_indices,
                expand_parents=active_expand_parents,
            )
            transform_mode = tr.mode_applied
            transformed_queries = list(tr.queries)
            hypothetical_doc = tr.hypothetical_doc
        else:
            hits = qs.retrieve(
                semantic_query,
                top_k=active_top_k,
                strategy=active_strategy,
                candidate_k=active_candidate_k,
                rrf_k=self.config.retrieval.rrf_k,
                allowed_indices=allowed_indices,
                expand_parents=active_expand_parents,
            )
            transform_mode = "none"
            transformed_queries = []
            hypothetical_doc = None
        # Keep cached reranker reference if lazy-loaded during retrieve
        if qs._reranker is not None:
            self._reranker = qs._reranker

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "query": query,
            "semantic_query": semantic_query if (active_self_query or active_filter is not None) else None,
            "applied_filter": active_filter.to_dict() if active_filter is not None else None,
            "matched_chunk_count": len(allowed_indices) if allowed_indices is not None else None,
            "strategy": active_strategy,
            "transform": transform_mode,
            "transformed_queries": transformed_queries,
            "hypothetical_doc": hypothetical_doc,
            "parent_expanded": parent_expanded,
            "top_k": len(hits),
            "latency_ms": latency_ms,
            "results": [
                {
                    "rank": rank,
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "section_title": chunk.section_title,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "score": round(float(score), 6),
                    "metadata": chunk.metadata,
                    "text": chunk.text,
                }
                for rank, (chunk, score) in enumerate(hits, start=1)
            ],
        }

    def ask(
        self,
        question: str,
        *,
        strategy: str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        model: str | None = None,
        llm: str = "auto",
        session_id: str | None = None,
        rewrite_query: bool | None = None,
        transform: str | None = None,
        num_variations: int | None = None,
        self_query: bool | None = None,
        metadata_filter: dict[str, Any] | str | None = None,
        reference_date: str | None = None,
        expand_parents: bool | None = None,
        crag: bool | None = None,
        web_search: bool | None = None,
        self_rag: bool | None = None,
        agent: bool | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Retrieve context chunks and generate a grounded answer via local Ollama."""
        if not question.strip():
            raise ValueError("Question must not be empty.")
        active_top_k = top_k if top_k is not None else self.config.retrieval.top_k
        if active_top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {active_top_k}")

        t0 = time.perf_counter()
        active_strategy = strategy or self.config.strategy
        active_transform = transform or self.config.transform
        active_llm_config = self.config.to_llm_config(
            provider=(llm if llm in ("ollama", "openai") else None),
            model=model,
        )
        active_model = active_llm_config.model
        active_candidate_k = (
            candidate_k if candidate_k is not None else self.config.retrieval.candidate_k
        )
        active_rewrite_query = (
            rewrite_query
            if rewrite_query is not None
            else self.config.conversation.rewrite_query
        )
        active_num_variations = (
            num_variations
            if num_variations is not None
            else self.config.retrieval.num_variations
        )
        active_self_query = (
            self_query if self_query is not None else self.config.retrieval.self_query
        )
        active_expand_parents = (
            expand_parents
            if expand_parents is not None
            else self.config.retrieval.expand_parents
        )
        active_crag = crag if crag is not None else self.config.corrective.enabled
        active_agent = agent if agent is not None else self.config.agent.enabled
        ref_date = date.fromisoformat(reference_date) if reference_date else None
        memory = self._sessions.get_or_create(session_id) if session_id is not None else None
        history = memory.turns if memory is not None else None

        qs = self._build_query_service(need_embedder=(active_strategy != "bm25"))
        result = qs.ask(
            question,
            top_k=active_top_k,
            strategy=active_strategy,
            candidate_k=active_candidate_k,
            llm=llm,
            ollama_model=self.config.ollama_model,
            ollama_url=self.config.ollama_url,
            llm_config=active_llm_config,
            history=history,
            rewrite_query=active_rewrite_query,
            include_history_in_prompt=self.config.conversation.include_history_in_prompt,
            transform=active_transform,
            num_variations=active_num_variations,
            self_query=active_self_query,
            metadata_filter=metadata_filter,
            reference_date=ref_date,
            expand_parents=active_expand_parents,
            crag=active_crag,
            web_search=web_search,
            self_rag=self_rag,
            corrective_config=self.config.corrective,
            agent=active_agent,
            max_steps=max_steps,
            agent_config=self.config.agent,
        )
        if qs._reranker is not None:
            self._reranker = qs._reranker

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        citations = extract_citations(result.llm_answer) if result.llm_answer else []
        web_citations = extract_web_citations(result.llm_answer) if result.llm_answer else []
        issue_citations = extract_issue_citations(result.llm_answer) if result.llm_answer else []
        db_citations = extract_db_citations(result.llm_answer) if result.llm_answer else []
        if memory is not None and result.llm_answer is not None:
            memory.append(
                question,
                result.llm_answer,
                rewritten_query=result.rewritten_query,
                citations=citations,
            )

        return {
            "question": question,
            "rewritten_query": result.rewritten_query,
            "semantic_query": result.semantic_query,
            "applied_filter": result.applied_filter,
            "matched_chunk_count": result.matched_chunk_count,
            "parent_expanded": result.parent_expanded,
            "transform": result.transform_mode,
            "transformed_queries": list(result.transformed_queries),
            "hypothetical_doc": result.hypothetical_doc,
            "session_id": session_id.strip() if session_id is not None else None,
            "turn_count": len(memory) if memory is not None else 0,
            "strategy": active_strategy,
            "llm_provider": result.llm_provider,
            "model": active_model,
            "answer": result.llm_answer,
            "llm_error": result.llm_error,
            "ollama_error": result.ollama_error,
            "citations": citations,
            "web_citations": web_citations,
            "issue_citations": issue_citations,
            "db_citations": db_citations,
            "crag": result.corrective_trace.to_dict() if result.corrective_trace is not None else None,
            "agent": result.agent_trace.to_dict() if result.agent_trace is not None else None,
            "latency_ms": latency_ms,
            "retrieved": [
                {
                    "rank": rank,
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "section_title": chunk.section_title,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "score": round(float(score), 6),
                    "metadata": chunk.metadata,
                    "text": chunk.text,
                }
                for rank, (chunk, score) in enumerate(result.retrieved, start=1)
            ],
        }

    def list_sessions(self) -> dict[str, Any]:
        """List active in-memory conversation sessions and their retained turn counts."""
        sessions = self._sessions.list_sessions()
        return {
            "total_sessions": len(sessions),
            "sessions": sessions,
        }

    def get_session_history(self, session_id: str) -> dict[str, Any]:
        """Return recorded conversation turns for session_id."""
        turns = self._sessions.get_history(session_id)
        return {
            "session_id": session_id.strip(),
            "turn_count": len(turns),
            "turns": [turn.to_dict() for turn in turns],
        }

    def clear_session(self, session_id: str | None = None) -> dict[str, Any]:
        """Clear a single session by ID, or all sessions when session_id is omitted."""
        cleared = self._sessions.clear(session_id)
        return {
            "session_id": session_id.strip() if session_id is not None else None,
            "cleared_count": cleared,
        }

    def ingest(
        self,
        *,
        chunk_size: int | None = None,
        overlap: int | None = None,
        data_dir: str | Path | None = None,
        hierarchical: bool | None = None,
        parent_size: int | None = None,
        parent_overlap: int | None = None,
        child_size: int | None = None,
        child_overlap: int | None = None,
        contextualize: str | None = None,
    ) -> dict[str, Any]:
        """Re-index Markdown and PDF files into index_dir and refresh in-memory caches."""
        t0 = time.perf_counter()
        target_data_dir = (
            Path(data_dir).expanduser().resolve()
            if data_dir is not None
            else self.config.data_dir
        )
        ing = self.config.ingest
        embedder = self._get_embedder(self.config.embedding_model)
        result = run_ingest(
            data_dir=target_data_dir,
            index_dir=self.config.index_dir,
            chunk_size=chunk_size if chunk_size is not None else ing.chunk_size,
            overlap=overlap if overlap is not None else ing.overlap,
            model=self.config.embedding_model,
            embedder=embedder,
            hierarchical=hierarchical if hierarchical is not None else ing.hierarchical,
            parent_size=parent_size if parent_size is not None else ing.parent_size,
            parent_overlap=parent_overlap if parent_overlap is not None else ing.parent_overlap,
            child_size=child_size if child_size is not None else ing.child_size,
            child_overlap=child_overlap if child_overlap is not None else ing.child_overlap,
            contextualize=contextualize if contextualize is not None else ing.contextualize,
            ollama_model=self.config.ollama_model,
            ollama_url=self.config.ollama_url,
            llm_config=self.config.to_llm_config(),
        )
        # Force reload of index + BM25 on next access (or immediately)
        self._index = None
        self._index_mtime = None
        self._ensure_index_loaded()

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "num_files": result.num_files,
            "num_chunks": result.num_chunks,
            "index_mode": result.index_mode,
            "num_parents": result.num_parents,
            "model": result.model,
            "chunk_size": result.chunk_size,
            "overlap": result.overlap,
            "data_dir": str(target_data_dir),
            "index_dir": str(self.config.index_dir),
            "chunks_path": str(result.chunks_path),
            "embeddings_path": str(result.embeddings_path),
            "duration_ms": duration_ms,
        }

    def list_sources(self) -> dict[str, Any]:
        """List all indexed Markdown sources and chunk counts."""
        mtime = get_index_mtime(self.config.index_dir)
        if mtime is None:
            doc_files = (
                sorted(
                    p.name
                    for p in self.config.data_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in SUPPORTED_DOC_EXTENSIONS
                )
                if self.config.data_dir.is_dir()
                else []
            )
            return {
                "indexed": False,
                "data_dir": str(self.config.data_dir),
                "index_dir": str(self.config.index_dir),
                "total_files": len(doc_files),
                "total_chunks": 0,
                "sources": [{"source": name, "chunk_count": 0} for name in doc_files],
            }

        index = self._ensure_index_loaded()
        counts = Counter(chunk.source for chunk in index.chunks)
        sources = [
            {"source": source, "chunk_count": counts[source]}
            for source in sorted(counts)
        ]
        return {
            "indexed": True,
            "data_dir": str(self.config.data_dir),
            "index_dir": str(self.config.index_dir),
            "total_files": len(sources),
            "total_chunks": len(index.chunks),
            "sources": sources,
        }

    def read_document(self, source: str) -> dict[str, Any]:
        """Read full text content of a Markdown or PDF document inside data_dir."""
        doc_path = self._resolve_doc_path(source)
        if doc_path.suffix.lower() == ".pdf":
            content = extract_pdf_text(doc_path)
        else:
            content = doc_path.read_text(encoding="utf-8")
        return {
            "source": doc_path.name,
            "path": str(doc_path),
            "size_bytes": doc_path.stat().st_size,
            "content": content,
        }

    def index_status(self) -> dict[str, Any]:
        """Return active configuration and current index readiness metadata."""
        mtime = get_index_mtime(self.config.index_dir)
        last_modified = (
            datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
            if mtime is not None
            else None
        )
        num_files = 0
        num_chunks = 0
        num_parents = 0
        index_mode = "flat"
        active_model = self.config.embedding_model
        metadata_schema: dict[str, Any] = {}
        if mtime is not None:
            index = self._ensure_index_loaded()
            num_files = len({chunk.source for chunk in index.chunks})
            num_chunks = len(index.chunks)
            num_parents = len(index.parents)
            index_mode = index.index_mode
            active_model = index.model
            metadata_schema = index.metadata_schema

        return {
            "config_path": str(self.config.config_path) if self.config.config_path is not None else None,
            "active_profile": self.config.active_profile,
            "available_profiles": list(self.config.available_profiles),
            "profile_description": self.config.profile_description,
            "indexed": mtime is not None,
            "index_mode": index_mode,
            "num_parents": num_parents,
            "data_dir": str(self.config.data_dir),
            "index_dir": str(self.config.index_dir),
            "eval_dir": str(self.config.eval_dir),
            "strategy": self.config.strategy,
            "transform": self.config.transform,
            "embedding_model": active_model,
            "reranker_model": self.config.reranker_model,
            "llm_provider": self.config.llm_provider,
            "llm_model": self.config.active_llm_model,
            "ollama_model": self.config.ollama_model,
            "ollama_url": self.config.ollama_url,
            "openai_model": self.config.openai_model,
            "openai_base_url": self.config.openai_base_url,
            "api_key_configured": bool(self.config.api_key),
            "num_files": num_files,
            "num_chunks": num_chunks,
            "metadata_schema": metadata_schema,
            "agent_sources": {
                "enabled": self.config.agent.enabled,
                "sqlite_path": str(self.config.agent.sqlite_path) if self.config.agent.sqlite_path else None,
                "sqlite_ready": bool(self.config.agent.sqlite_path and self.config.agent.sqlite_path.is_file()),
                "issues_path": str(self.config.agent.issues_path) if self.config.agent.issues_path else None,
                "issues_ready": bool(self.config.agent.issues_path and self.config.agent.issues_path.is_file()),
            },
            "last_modified": last_modified,
        }


class MemoarProfilePool:
    """Manages per-profile MemoarService instances while sharing heavy model caches."""

    def __init__(self, base_config: MemoarConfig | None = None) -> None:
        self.base_config = base_config or MemoarConfig.resolve()
        self._active_profile: str | None = self.base_config.active_profile
        self._services: dict[str | None, MemoarService] = {
            self._active_profile: MemoarService(self.base_config)
        }

    @property
    def active_profile(self) -> str | None:
        """Return the currently active profile name for this pool."""
        return self._active_profile

    @property
    def active_service(self) -> MemoarService:
        """Return the MemoarService for the currently active profile."""
        return self._services[self._active_profile]

    def _share_models(self, service: MemoarService) -> None:
        for existing in self._services.values():
            if (
                service._embedder is None
                and existing._embedder is not None
                and existing._embedder.model_name == service.config.embedding_model
            ):
                service._embedder = existing._embedder
            if (
                service._reranker is None
                and existing._reranker is not None
                and existing._reranker.model_name == service.config.reranker_model
            ):
                service._reranker = existing._reranker

    def get_service(self, profile: str | None = None) -> MemoarService:
        """Return a cached MemoarService for profile (or active_service when None)."""
        if profile is None:
            return self.active_service

        cfg = MemoarConfig.resolve(
            config_path=self.base_config.config_path,
            profile=profile,
        )
        key = cfg.active_profile
        if key not in self._services:
            svc = MemoarService(cfg)
            self._share_models(svc)
            self._services[key] = svc
        return self._services[key]

    def use_profile(self, profile: str | None) -> MemoarService:
        """Switch the active profile in memory and return its MemoarService."""
        if profile is None:
            if None not in self._services:
                cfg = MemoarConfig.resolve(config_path=self.base_config.config_path)
                svc = MemoarService(cfg)
                self._share_models(svc)
                self._services[None] = svc
            self._active_profile = None
            return self._services[None]

        svc = self.get_service(profile)
        self._active_profile = svc.config.active_profile
        return svc

    def list_profiles(self) -> dict[str, Any]:
        """Return all available profiles and which one is currently active."""
        return list_profiles(
            config_path=self.base_config.config_path,
            profile=self._active_profile,
        )
