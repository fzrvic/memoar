"""High-level MemoarService facade with model caching and mtime-based index reload."""

from __future__ import annotations

import logging
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from memoar.config import MemoarConfig
from memoar.core.bm25 import BM25Index
from memoar.core.conversation import SessionStore
from memoar.core.embeddings import LocalEmbedder
from memoar.core.generation import extract_citations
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
        self._sessions = SessionStore()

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
        top_k: int = 5,
        candidate_k: int = 12,
    ) -> dict[str, Any]:
        """Retrieve ranked chunks from the local knowledge base without calling an LLM."""
        if not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")

        t0 = time.perf_counter()
        active_strategy = strategy or self.config.strategy
        qs = self._build_query_service(need_embedder=(active_strategy != "bm25"))
        hits = qs.retrieve(
            query,
            top_k=top_k,
            strategy=active_strategy,
            candidate_k=candidate_k,
        )
        # Keep cached reranker reference if lazy-loaded during retrieve
        if qs._reranker is not None:
            self._reranker = qs._reranker

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "query": query,
            "strategy": active_strategy,
            "top_k": len(hits),
            "latency_ms": latency_ms,
            "results": [
                {
                    "rank": rank,
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "score": round(float(score), 6),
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
        top_k: int = 5,
        candidate_k: int = 12,
        model: str | None = None,
        llm: str = "ollama",
        session_id: str | None = None,
        rewrite_query: bool = True,
    ) -> dict[str, Any]:
        """Retrieve context chunks and generate a grounded answer via local Ollama."""
        if not question.strip():
            raise ValueError("Question must not be empty.")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")

        t0 = time.perf_counter()
        active_strategy = strategy or self.config.strategy
        active_model = model or self.config.ollama_model
        memory = self._sessions.get_or_create(session_id) if session_id is not None else None
        history = memory.turns if memory is not None else None

        qs = self._build_query_service(need_embedder=(active_strategy != "bm25"))
        result = qs.ask(
            question,
            top_k=top_k,
            strategy=active_strategy,
            candidate_k=candidate_k,
            llm=llm,
            ollama_model=active_model,
            ollama_url=self.config.ollama_url,
            history=history,
            rewrite_query=rewrite_query,
        )
        if qs._reranker is not None:
            self._reranker = qs._reranker

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        citations = extract_citations(result.llm_answer) if result.llm_answer else []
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
            "session_id": session_id.strip() if session_id is not None else None,
            "turn_count": len(memory) if memory is not None else 0,
            "strategy": active_strategy,
            "model": active_model,
            "answer": result.llm_answer,
            "ollama_error": result.ollama_error,
            "citations": citations,
            "latency_ms": latency_ms,
            "retrieved": [
                {
                    "rank": rank,
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "score": round(float(score), 6),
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
        chunk_size: int = 400,
        overlap: int = 80,
        data_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Re-index Markdown files into index_dir and refresh in-memory caches."""
        t0 = time.perf_counter()
        target_data_dir = (
            Path(data_dir).expanduser().resolve()
            if data_dir is not None
            else self.config.data_dir
        )
        embedder = self._get_embedder(self.config.embedding_model)
        result = run_ingest(
            data_dir=target_data_dir,
            index_dir=self.config.index_dir,
            chunk_size=chunk_size,
            overlap=overlap,
            model=self.config.embedding_model,
            embedder=embedder,
        )
        # Force reload of index + BM25 on next access (or immediately)
        self._index = None
        self._index_mtime = None
        self._ensure_index_loaded()

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "num_files": result.num_files,
            "num_chunks": result.num_chunks,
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
            md_files = (
                sorted(p.name for p in self.config.data_dir.glob("*.md"))
                if self.config.data_dir.is_dir()
                else []
            )
            return {
                "indexed": False,
                "data_dir": str(self.config.data_dir),
                "index_dir": str(self.config.index_dir),
                "total_files": len(md_files),
                "total_chunks": 0,
                "sources": [{"source": name, "chunk_count": 0} for name in md_files],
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
        """Read full Markdown content of a document inside data_dir."""
        doc_path = self._resolve_doc_path(source)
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
        active_model = self.config.embedding_model
        if mtime is not None:
            index = self._ensure_index_loaded()
            num_files = len({chunk.source for chunk in index.chunks})
            num_chunks = len(index.chunks)
            active_model = index.model

        return {
            "indexed": mtime is not None,
            "data_dir": str(self.config.data_dir),
            "index_dir": str(self.config.index_dir),
            "eval_dir": str(self.config.eval_dir),
            "strategy": self.config.strategy,
            "embedding_model": active_model,
            "reranker_model": self.config.reranker_model,
            "ollama_model": self.config.ollama_model,
            "ollama_url": self.config.ollama_url,
            "num_files": num_files,
            "num_chunks": num_chunks,
            "last_modified": last_modified,
        }
