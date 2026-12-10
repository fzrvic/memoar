"""Dense, sparse BM25, RRF hybrid, and cross-encoder reranking retrieval."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from memoar.config import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_RERANKER_MODEL,
    AgentConfig,
    CorrectiveConfig,
    MemoarConfig,
)
from memoar.core.agent import AgentTrace, run_agentic_rag
from memoar.core.agent_tools import AgentToolkit
from memoar.core.bm25 import BM25Index
from memoar.core.chunking import Chunk
from memoar.core.conversation import rewrite_standalone_query
from memoar.core.corrective import CorrectiveTrace, run_corrective_rag
from memoar.core.embeddings import LocalEmbedder, cosine_similarity
from memoar.core.generation import (
    LLMConfig,
    QueryResult,
    build_grounded_prompt,
    call_llm,
    call_ollama,
    resolve_llm_config,
)
from memoar.core.hierarchical import ParentSection, expand_to_parents
from memoar.core.metadata import (
    FilterGroup,
    extract_self_query,
    filter_chunk_indices,
    infer_metadata_schema,
    parse_filter_expression,
)
from memoar.core.query_transform import QUERY_TRANSFORMS, TransformResult, transform_query
from memoar.core.rerank import CrossEncoderReranker, reciprocal_rank_fusion
from memoar.core.store import load_index

if TYPE_CHECKING:
    from memoar.core.conversation import ConversationTurn
    from memoar.core.web_search import WebSearchResult

RETRIEVAL_STRATEGIES = ("naive", "bm25", "hybrid", "hybrid-rerank")


def retrieve_top_k(
    question: str,
    embedder: LocalEmbedder,
    chunks: list[Chunk],
    matrix: np.ndarray,
    top_k: int,
) -> list[tuple[Chunk, float]]:
    """Return top-k (Chunk, cosine_score) pairs sorted by descending similarity."""
    query_vec = embedder.embed_query(question)
    scores = cosine_similarity(query_vec, matrix)
    k = max(1, min(top_k, len(chunks)))
    top_indices = np.argsort(scores)[::-1][:k]
    return [(chunks[int(idx)], float(scores[int(idx)])) for idx in top_indices]


class QueryService:
    """Stateful query runner over an in-memory index, BM25 scorer, and local models."""

    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedder: LocalEmbedder | None = None,
        *,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
        bm25: BM25Index | None = None,
        reranker: CrossEncoderReranker | None = None,
        metadata_schema: dict[str, Any] | None = None,
        parents: dict[str, ParentSection] | None = None,
    ) -> None:
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder
        self.bm25 = bm25 if bm25 is not None else BM25Index.from_chunks(chunks)
        self.reranker_model = reranker_model
        self._reranker: CrossEncoderReranker | None = reranker
        self.metadata_schema: dict[str, Any] = (
            dict(metadata_schema) if metadata_schema is not None else infer_metadata_schema(chunks)
        )
        self.parents: dict[str, ParentSection] = dict(parents) if parents else {}

    def _should_expand_parents(self, expand_parents: bool | None) -> bool:
        if not self.parents:
            return False
        return True if expand_parents is None else bool(expand_parents)

    def _get_reranker(self) -> CrossEncoderReranker:
        if self._reranker is None or self._reranker.model_name != self.reranker_model:
            self._reranker = CrossEncoderReranker(model_name=self.reranker_model)
        return self._reranker

    @classmethod
    def from_index_dir(
        cls,
        index_dir: Path | None = None,
        *,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ) -> QueryService:
        """Load the index and initialize the matching local embedder and BM25 index."""
        resolved_index_dir = (
            index_dir if index_dir is not None else MemoarConfig.resolve().index_dir
        )
        index = load_index(resolved_index_dir)
        embedder = LocalEmbedder(model_name=index.model)
        return cls(
            chunks=index.chunks,
            embeddings=index.embeddings,
            embedder=embedder,
            reranker_model=reranker_model,
            metadata_schema=index.metadata_schema,
            parents=index.parents,
        )

    def _retrieve_indices(
        self,
        question: str,
        *,
        top_k: int = 3,
        strategy: str = "hybrid-rerank",
        candidate_k: int = 20,
        rrf_k: int = 60,
        dense_query: str | None = None,
        rerank_query: str | None = None,
        allowed_indices: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Retrieve top-k (chunk_idx, score) pairs using the requested strategy."""
        if strategy not in RETRIEVAL_STRATEGIES:
            raise ValueError(
                f"Unknown retrieval strategy '{strategy}'. Choose from {RETRIEVAL_STRATEGIES}."
            )
        if not self.chunks:
            return []
        if allowed_indices is not None and not allowed_indices:
            return []

        eligible_count = len(allowed_indices) if allowed_indices is not None else len(self.chunks)
        k = max(1, min(top_k, eligible_count))
        if strategy == "bm25":
            bm25_scores = self.bm25.score_all(question)
            if allowed_indices is not None:
                ranked = sorted(allowed_indices, key=lambda idx: float(bm25_scores[idx]), reverse=True)[:k]
                return [(int(idx), float(bm25_scores[idx])) for idx in ranked]
            top_indices = np.argsort(bm25_scores)[::-1][:k]
            return [(int(idx), float(bm25_scores[int(idx)])) for idx in top_indices]

        if self.embedder is None:
            raise RuntimeError("LocalEmbedder is required for dense and hybrid retrieval.")

        dense_text = dense_query if dense_query is not None else question
        query_vec = self.embedder.embed_query(dense_text)
        dense_scores = cosine_similarity(query_vec, self.embeddings)

        if strategy == "naive":
            if allowed_indices is not None:
                ranked = sorted(allowed_indices, key=lambda idx: float(dense_scores[idx]), reverse=True)[:k]
                return [(int(idx), float(dense_scores[idx])) for idx in ranked]
            top_indices = np.argsort(dense_scores)[::-1][:k]
            return [(int(idx), float(dense_scores[int(idx)])) for idx in top_indices]

        pool = min(max(candidate_k, k), eligible_count)
        if allowed_indices is not None:
            dense_ranked = sorted(allowed_indices, key=lambda idx: float(dense_scores[idx]), reverse=True)[:pool]
            bm25_scores = self.bm25.score_all(question)
            bm25_ranked = [
                idx
                for idx in sorted(allowed_indices, key=lambda idx: float(bm25_scores[idx]), reverse=True)[:pool]
                if bm25_scores[idx] > 0
            ]
        else:
            dense_ranked = [int(i) for i in np.argsort(dense_scores)[::-1][:pool]]
            bm25_scores = self.bm25.score_all(question)
            bm25_ranked = [
                int(i) for i in np.argsort(bm25_scores)[::-1][:pool] if bm25_scores[int(i)] > 0
            ]

        fused = reciprocal_rank_fusion([dense_ranked, bm25_ranked], k=rrf_k)
        if strategy == "hybrid":
            return fused[:k]

        candidate_indices = [idx for idx, _score in fused[:pool]]
        candidates = [self.chunks[idx] for idx in candidate_indices]
        chunk_to_idx = {id(self.chunks[idx]): idx for idx in candidate_indices}
        reranked = self._get_reranker().rerank(
            rerank_query if rerank_query is not None else question,
            candidates,
            top_k=k,
        )
        return [(chunk_to_idx[id(chunk)], score) for chunk, score in reranked]

    @staticmethod
    def _round_robin_merge(
        per_query_hits: list[list[tuple[int, float]]],
        *,
        top_k: int,
    ) -> list[tuple[int, float]]:
        """Interleave unique chunk indices across sub-question result lists."""
        merged: list[tuple[int, float]] = []
        seen: set[int] = set()
        max_len = max((len(hits) for hits in per_query_hits), default=0)
        for rank in range(max_len):
            for hits in per_query_hits:
                if rank >= len(hits):
                    continue
                idx, score = hits[rank]
                if idx not in seen:
                    seen.add(idx)
                    merged.append((idx, score))
                    if len(merged) >= top_k:
                        return merged
        return merged

    def retrieve(
        self,
        question: str,
        *,
        top_k: int = 3,
        strategy: str = "hybrid-rerank",
        candidate_k: int = 20,
        rrf_k: int = 60,
        allowed_indices: set[int] | None = None,
        expand_parents: bool | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Retrieve top-k chunks using naive, bm25, hybrid (RRF), or hybrid-rerank."""
        do_expand = self._should_expand_parents(expand_parents)
        child_top_k = max(top_k * 2, top_k) if do_expand else top_k
        hits = self._retrieve_indices(
            question,
            top_k=child_top_k,
            strategy=strategy,
            candidate_k=max(candidate_k, child_top_k),
            rrf_k=rrf_k,
            allowed_indices=allowed_indices,
        )
        chunk_hits = [(self.chunks[idx], score) for idx, score in hits]
        if do_expand:
            return expand_to_parents(chunk_hits, self.parents, top_k=top_k)
        return chunk_hits

    def retrieve_transformed(
        self,
        question: str,
        *,
        transform: str = "none",
        top_k: int = 3,
        strategy: str = "hybrid-rerank",
        candidate_k: int = 20,
        rrf_k: int = 60,
        num_variations: int = 3,
        max_subquestions: int = 4,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        llm_config: LLMConfig | None = None,
        allowed_indices: set[int] | None = None,
        expand_parents: bool | None = None,
    ) -> tuple[list[tuple[Chunk, float]], TransformResult]:
        """Transform a query (multi-query, HyDE, decompose, or auto) and retrieve top-k chunks."""
        if transform not in QUERY_TRANSFORMS:
            raise ValueError(
                f"Unknown query transform '{transform}'. Choose from {QUERY_TRANSFORMS}."
            )

        tr = transform_query(
            question,
            mode=transform,
            num_variations=num_variations,
            max_subquestions=max_subquestions,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            llm_config=llm_config,
        )
        if not self.chunks or (allowed_indices is not None and not allowed_indices):
            return [], tr

        do_expand = self._should_expand_parents(expand_parents)
        eligible_count = len(allowed_indices) if allowed_indices is not None else len(self.chunks)
        k = max(1, min(top_k, eligible_count))
        child_k = max(k * 2, k) if do_expand else k
        child_k = min(child_k, eligible_count)

        def _maybe_expand(hits: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
            return expand_to_parents(hits, self.parents, top_k=k) if do_expand else hits

        if tr.mode_applied == "none":
            return (
                self.retrieve(
                    question,
                    top_k=k,
                    strategy=strategy,
                    candidate_k=candidate_k,
                    rrf_k=rrf_k,
                    allowed_indices=allowed_indices,
                    expand_parents=expand_parents,
                ),
                tr,
            )

        if tr.mode_applied == "hyde":
            bm25_q = (
                f"{question} {tr.hypothetical_doc}"
                if strategy == "bm25" and tr.hypothetical_doc
                else question
            )
            hits = self._retrieve_indices(
                bm25_q,
                top_k=child_k,
                strategy=strategy,
                candidate_k=max(candidate_k, child_k),
                rrf_k=rrf_k,
                dense_query=tr.hypothetical_doc or question,
                rerank_query=question,
                allowed_indices=allowed_indices,
            )
            return _maybe_expand([(self.chunks[idx], score) for idx, score in hits]), tr

        if tr.mode_applied == "multi-query":
            pool = min(max(candidate_k, child_k), eligible_count)
            base_strategy = "hybrid" if strategy == "hybrid-rerank" else strategy
            ranked_lists = [
                [
                    idx
                    for idx, _score in self._retrieve_indices(
                        variant,
                        top_k=pool,
                        strategy=base_strategy,
                        candidate_k=candidate_k,
                        rrf_k=rrf_k,
                        allowed_indices=allowed_indices,
                    )
                ]
                for variant in tr.queries
            ]
            fused = reciprocal_rank_fusion(ranked_lists, k=rrf_k)
            if strategy == "hybrid-rerank":
                candidates = [self.chunks[idx] for idx, _score in fused[:pool]]
                reranked = self._get_reranker().rerank(question, candidates, top_k=child_k)
                return _maybe_expand(reranked), tr
            return _maybe_expand([(self.chunks[idx], score) for idx, score in fused[:child_k]]), tr

        # mode_applied == "decompose": retrieve per sub-question and merge round-robin.
        per_sub_hits = [
            self._retrieve_indices(
                sub_q,
                top_k=child_k,
                strategy=strategy,
                candidate_k=max(candidate_k, child_k),
                rrf_k=rrf_k,
                allowed_indices=allowed_indices,
            )
            for sub_q in tr.queries
        ]
        merged = self._round_robin_merge(per_sub_hits, top_k=child_k)
        return _maybe_expand([(self.chunks[idx], score) for idx, score in merged]), tr

    def resolve_filter_and_query(
        self,
        question: str,
        *,
        self_query: bool = False,
        metadata_filter: FilterGroup | dict[str, Any] | str | None = None,
        reference_date: date | None = None,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        llm_config: LLMConfig | None = None,
    ) -> tuple[str, FilterGroup | None, set[int] | None]:
        """Resolve explicit or LLM-extracted metadata filters and matching chunk indices."""
        explicit_group: FilterGroup | None = None
        if metadata_filter is not None:
            parsed = parse_filter_expression(metadata_filter)
            if not parsed.is_empty():
                explicit_group = parsed

        semantic_query = question
        sq_group: FilterGroup | None = None
        if self_query and self.metadata_schema:
            plan = extract_self_query(
                question,
                self.metadata_schema,
                reference_date=reference_date,
                ollama_model=ollama_model,
                ollama_url=ollama_url,
                llm_config=llm_config,
            )
            semantic_query = plan.semantic_query or question
            sq_group = plan.filter

        if explicit_group is not None and sq_group is not None:
            active_filter: FilterGroup | None = FilterGroup(
                logic="and", conditions=[explicit_group, sq_group]
            )
        else:
            active_filter = explicit_group or sq_group

        if active_filter is None or active_filter.is_empty():
            return semantic_query, None, None

        allowed = filter_chunk_indices(self.chunks, active_filter)
        return semantic_query, active_filter, allowed

    def ask(
        self,
        question: str,
        *,
        top_k: int = 3,
        strategy: str = "hybrid-rerank",
        candidate_k: int = 20,
        llm: str = "auto",
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        llm_config: LLMConfig | None = None,
        history: Sequence[ConversationTurn] | str | None = None,
        rewrite_query: bool = True,
        include_history_in_prompt: bool = True,
        transform: str = "none",
        num_variations: int = 3,
        self_query: bool = False,
        metadata_filter: FilterGroup | dict[str, Any] | str | None = None,
        reference_date: date | None = None,
        expand_parents: bool | None = None,
        crag: bool = False,
        web_search: bool | None = None,
        self_rag: bool | None = None,
        corrective_config: CorrectiveConfig | None = None,
        web_search_fn: Callable[[str, int], tuple[list[WebSearchResult], str | None]] | None = None,
        agent: bool = False,
        max_steps: int | None = None,
        agent_config: AgentConfig | None = None,
        sqlite_path: Path | None = None,
        issues_path: Path | None = None,
        agent_llm_fn: Callable[[str, LLMConfig, bool], tuple[str | None, str | None]] | None = None,
        agent_openai_client: Any | None = None,
    ) -> QueryResult:
        """Retrieve top-k chunks and optionally generate a grounded answer via configured LLM."""
        active_llm_config = resolve_llm_config(
            llm_config,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
        )
        if llm == "ollama" and active_llm_config.provider != "ollama":
            active_llm_config = LLMConfig(
                provider="ollama",
                model=ollama_model,
                url=ollama_url,
                timeout=active_llm_config.timeout,
            )
        elif llm == "openai" and active_llm_config.provider != "openai":
            raise ValueError(
                "Requested '--llm openai', but no OpenAI-compatible LLMConfig was provided."
            )
        llm_enabled = llm in ("auto", "ollama", "openai")

        if history is None:
            history_text = ""
        elif isinstance(history, str):
            history_text = history.strip()
        else:
            history_text = "\n\n".join(turn.format_pair() for turn in history).strip()

        search_query = question
        rewritten_query: str | None = None
        if history_text and rewrite_query and llm_enabled:
            candidate = rewrite_standalone_query(
                question,
                history_text,
                ollama_model=ollama_model,
                ollama_url=ollama_url,
                llm_config=active_llm_config,
            )
            search_query = candidate
            if candidate and candidate != question.strip():
                rewritten_query = candidate

        history_for_prompt = history_text if (history_text and include_history_in_prompt) else None

        if agent:
            active_agent_cfg = agent_config or AgentConfig()
            active_corr_cfg = corrective_config or CorrectiveConfig()
            effective_sqlite = sqlite_path if sqlite_path is not None else active_agent_cfg.sqlite_path
            effective_issues = issues_path if issues_path is not None else active_agent_cfg.issues_path
            allow_web = (
                web_search
                if web_search is not None
                else active_agent_cfg.web_search_enabled
            )
            ws_provider = active_corr_cfg.web_search_provider if allow_web else "none"

            def _agent_retrieve(q: str, k: int) -> list[tuple[Chunk, float]]:
                return self.retrieve(
                    q,
                    top_k=k,
                    strategy=strategy,
                    candidate_k=candidate_k,
                    expand_parents=expand_parents,
                )

            toolkit = AgentToolkit(
                retrieve_fn=_agent_retrieve,
                sqlite_path=effective_sqlite,
                issues_path=effective_issues,
                web_search_fn=web_search_fn if allow_web else None,
                default_top_k=top_k,
                max_sql_rows=active_agent_cfg.max_sql_rows,
                max_issue_results=active_agent_cfg.max_issue_results,
                web_search_provider=ws_provider,
                web_search_max_results=active_corr_cfg.web_search_max_results,
                web_search_api_key=active_corr_cfg.web_search_api_key,
            )
            agent_chunks, agent_prompt, agent_answer, agent_err, agent_trace = run_agentic_rag(
                search_query,
                toolkit,
                llm_config=active_llm_config,
                llm_enabled=llm_enabled,
                agent_config=active_agent_cfg,
                max_steps=max_steps,
                history=history_for_prompt,
                llm_fn=agent_llm_fn,
                openai_client=agent_openai_client,
            )
            return QueryResult(
                question=question,
                retrieved=agent_chunks,
                prompt=agent_prompt,
                llm_answer=agent_answer,
                ollama_error=agent_err,
                strategy=strategy,
                rewritten_query=rewritten_query,
                transform_mode="none",
                parent_expanded=self._should_expand_parents(expand_parents),
                llm_provider=active_llm_config.provider,
                llm_model=active_llm_config.model,
                llm_error=agent_err,
                agent_trace=agent_trace,
            )

        semantic_query, active_filter, allowed_indices = self.resolve_filter_and_query(
            search_query,
            self_query=self_query and llm_enabled,
            metadata_filter=metadata_filter,
            reference_date=reference_date,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            llm_config=active_llm_config,
        )
        matched_chunk_count = len(allowed_indices) if allowed_indices is not None else None
        applied_filter_dict = active_filter.to_dict() if active_filter is not None else None

        parent_expanded = self._should_expand_parents(expand_parents)
        if allowed_indices is not None and not allowed_indices:
            retrieved: list[tuple[Chunk, float]] = []
            transform_mode = "none"
            transformed_queries: list[str] = []
            hypothetical_doc: str | None = None
        elif transform != "none":
            retrieved, tr = self.retrieve_transformed(
                semantic_query,
                transform=transform,
                top_k=top_k,
                strategy=strategy,
                candidate_k=candidate_k,
                num_variations=num_variations,
                ollama_model=ollama_model,
                ollama_url=ollama_url,
                llm_config=active_llm_config,
                allowed_indices=allowed_indices,
                expand_parents=expand_parents,
            )
            transform_mode = tr.mode_applied
            transformed_queries = list(tr.queries)
            hypothetical_doc = tr.hypothetical_doc
        else:
            retrieved = self.retrieve(
                semantic_query,
                top_k=top_k,
                strategy=strategy,
                candidate_k=candidate_k,
                allowed_indices=allowed_indices,
                expand_parents=expand_parents,
            )
            transform_mode = "none"
            transformed_queries = []
            hypothetical_doc = None

        corrective_trace: CorrectiveTrace | None = None

        if crag and not (not retrieved and active_filter is not None):
            def _crag_retrieve(next_query: str) -> list[tuple[Chunk, float]]:
                if transform != "none":
                    hits, _tr = self.retrieve_transformed(
                        next_query,
                        transform=transform,
                        top_k=top_k,
                        strategy=strategy,
                        candidate_k=candidate_k,
                        num_variations=num_variations,
                        ollama_model=ollama_model,
                        ollama_url=ollama_url,
                        llm_config=active_llm_config,
                        allowed_indices=allowed_indices,
                        expand_parents=expand_parents,
                    )
                    return hits
                return self.retrieve(
                    next_query,
                    top_k=top_k,
                    strategy=strategy,
                    candidate_k=candidate_k,
                    allowed_indices=allowed_indices,
                    expand_parents=expand_parents,
                )

            retrieved, prompt, llm_answer, llm_error, corrective_trace = run_corrective_rag(
                question,
                retrieved,
                retrieve_fn=_crag_retrieve,
                history_for_prompt=history_for_prompt,
                corrective_config=corrective_config,
                reference_date=reference_date,
                llm_config=active_llm_config,
                llm_enabled=llm_enabled,
                web_search_enabled=web_search,
                self_rag_enabled=self_rag,
                web_search_fn=web_search_fn,
            )
        else:
            prompt = build_grounded_prompt(
                question,
                retrieved,
                history=history_for_prompt,
            )

            llm_answer = None
            llm_error = None
            if not retrieved and active_filter is not None:
                if llm_enabled:
                    llm_answer = "No indexed documents match the requested metadata filters."
            elif llm_enabled:
                if active_llm_config.provider != "ollama":
                    llm_answer, err = call_llm(prompt, active_llm_config)
                else:
                    llm_answer, err = call_ollama(
                        prompt, active_llm_config.model, active_llm_config.url
                    )
                if llm_answer is None and err is not None:
                    if (
                        llm in ("ollama", "openai")
                        or active_llm_config.provider != "ollama"
                        or err.startswith("[!] Ollama returned HTTP")
                    ):
                        llm_error = err

        return QueryResult(
            question=question,
            retrieved=retrieved,
            prompt=prompt,
            llm_answer=llm_answer,
            ollama_error=llm_error,
            strategy=strategy,
            rewritten_query=rewritten_query,
            transform_mode=transform_mode,
            transformed_queries=transformed_queries,
            hypothetical_doc=hypothetical_doc,
            semantic_query=semantic_query if (self_query or active_filter is not None) else None,
            applied_filter=applied_filter_dict,
            matched_chunk_count=matched_chunk_count,
            parent_expanded=parent_expanded,
            parent_count=len(retrieved) if parent_expanded else None,
            llm_provider=active_llm_config.provider,
            llm_model=active_llm_config.model,
            llm_error=llm_error,
            corrective_trace=corrective_trace,
        )
