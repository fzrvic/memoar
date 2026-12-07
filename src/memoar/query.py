"""Retrieval, grounded prompt construction, and optional local Ollama generation."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from memoar.bm25 import BM25Index
from memoar.chunking import Chunk
from memoar.embeddings import LocalEmbedder, cosine_similarity
from memoar.rerank import DEFAULT_RERANKER_MODEL, CrossEncoderReranker, reciprocal_rank_fusion
from memoar.store import DEFAULT_INDEX_DIR, load_index

DEFAULT_OLLAMA_MODEL = "phi4-mini"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
RETRIEVAL_STRATEGIES = ("naive", "bm25", "hybrid", "hybrid-rerank")
_STRATEGY_SCORE_LABELS = {
    "naive": "cosine",
    "bm25": "bm25",
    "hybrid": "rrf",
    "hybrid-rerank": "rerank",
}


@dataclass
class QueryResult:
    """Result of retrieving chunks and optionally generating a grounded LLM answer."""

    question: str
    retrieved: list[tuple[Chunk, float]]
    prompt: str
    llm_answer: str | None
    ollama_error: str | None
    strategy: str = "hybrid-rerank"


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


def build_grounded_prompt(question: str, retrieved: list[tuple[Chunk, float]]) -> str:
    """Construct a strict grounded prompt instructing citation from retrieved chunks."""
    context_blocks: list[str] = []
    for chunk, _score in retrieved:
        context_blocks.append(
            f"Source: [{chunk.source}] (chars {chunk.start_char}-{chunk.end_char})\n"
            f"{chunk.text.strip()}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    return (
        "You are a concise engineering runbook assistant.\n"
        "Rules:\n"
        "1. Answer the question using ONLY the context excerpts below. Note that consecutive excerpts "
        "from the same source may overlap at character boundaries—read them together carefully.\n"
        "2. Cite every factual claim inline with the exact bracketed source filename shown in "
        "'Source: [...]', for example [nginx-runbook.md].\n"
        "3. If the excerpts do not contain enough information to answer, reply with exact text: "
        '"I don\'t have enough information in the indexed notes to answer that."\n\n'
        f"Context Excerpts:\n{context_text}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def call_ollama(
    prompt: str,
    model: str,
    url: str,
    timeout: int = 120,
    *,
    json_mode: bool = False,
) -> tuple[str | None, str | None]:
    """Send a prompt to a local Ollama server; return (answer, error_message)."""
    payload: dict[str, object] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0},
    }
    if json_mode:
        payload["format"] = "json"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return str(data.get("response", "")).strip(), None
    except urllib.error.HTTPError as exc:
        raw_body = exc.read().decode("utf-8", errors="replace").strip()
        detail = raw_body or exc.reason
        try:
            err_json = json.loads(raw_body)
            if isinstance(err_json, dict) and err_json.get("error"):
                detail = str(err_json["error"])
        except json.JSONDecodeError:
            pass
        return None, f"[!] Ollama returned HTTP {exc.code} ({url}): {detail}"
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return None, f"[!] Could not reach Ollama at {url} ({exc})."


class QueryService:
    """Stateful query runner that loads the index, BM25 scorer, and embedding/rerank models."""

    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedder: LocalEmbedder,
        *,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ) -> None:
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder
        self.bm25 = BM25Index.from_chunks(chunks)
        self.reranker_model = reranker_model
        self._reranker: CrossEncoderReranker | None = None

    def _get_reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(model_name=self.reranker_model)
        return self._reranker

    @classmethod
    def from_index_dir(
        cls,
        index_dir: Path = DEFAULT_INDEX_DIR,
        *,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ) -> QueryService:
        """Load the index and initialize the matching local embedder and BM25 index."""
        index = load_index(index_dir)
        embedder = LocalEmbedder(model_name=index.model)
        return cls(
            chunks=index.chunks,
            embeddings=index.embeddings,
            embedder=embedder,
            reranker_model=reranker_model,
        )

    def retrieve(
        self,
        question: str,
        *,
        top_k: int = 3,
        strategy: str = "hybrid-rerank",
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> list[tuple[Chunk, float]]:
        """Retrieve top-k chunks using naive, bm25, hybrid (RRF), or hybrid-rerank."""
        if strategy not in RETRIEVAL_STRATEGIES:
            raise ValueError(
                f"Unknown retrieval strategy '{strategy}'. Choose from {RETRIEVAL_STRATEGIES}."
            )
        if not self.chunks:
            return []

        k = max(1, min(top_k, len(self.chunks)))
        if strategy == "naive":
            return retrieve_top_k(question, self.embedder, self.chunks, self.embeddings, k)

        if strategy == "bm25":
            bm25_scores = self.bm25.score_all(question)
            top_indices = np.argsort(bm25_scores)[::-1][:k]
            return [(self.chunks[int(idx)], float(bm25_scores[int(idx)])) for idx in top_indices]

        pool = min(max(candidate_k, k), len(self.chunks))
        query_vec = self.embedder.embed_query(question)
        dense_scores = cosine_similarity(query_vec, self.embeddings)
        dense_ranked = [int(i) for i in np.argsort(dense_scores)[::-1][:pool]]

        bm25_scores = self.bm25.score_all(question)
        bm25_ranked = [
            int(i) for i in np.argsort(bm25_scores)[::-1][:pool] if bm25_scores[int(i)] > 0
        ]

        fused = reciprocal_rank_fusion([dense_ranked, bm25_ranked], k=rrf_k)
        if strategy == "hybrid":
            return [(self.chunks[idx], score) for idx, score in fused[:k]]

        candidates = [self.chunks[idx] for idx, _score in fused[:pool]]
        return self._get_reranker().rerank(question, candidates, top_k=k)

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
    ) -> QueryResult:
        """Retrieve top-k chunks and optionally generate a grounded answer via Ollama."""
        retrieved = self.retrieve(
            question, top_k=top_k, strategy=strategy, candidate_k=candidate_k
        )
        prompt = build_grounded_prompt(question, retrieved)

        llm_answer: str | None = None
        ollama_error: str | None = None
        if llm in ("auto", "ollama"):
            llm_answer, err = call_ollama(prompt, ollama_model, ollama_url)
            if llm_answer is None and err is not None:
                if llm == "ollama" or err.startswith("[!] Ollama returned HTTP"):
                    ollama_error = err

        return QueryResult(
            question=question,
            retrieved=retrieved,
            prompt=prompt,
            llm_answer=llm_answer,
            ollama_error=ollama_error,
            strategy=strategy,
        )


def format_query_result(
    result: QueryResult,
    *,
    llm: str,
    ollama_model: str,
    show_prompt: bool,
) -> str:
    """Format retrieved chunks, optional LLM answer, and grounded prompt for display."""
    score_label = _STRATEGY_SCORE_LABELS.get(result.strategy, "score")
    lines: list[str] = [
        f"\nQuestion: {result.question}",
        "=" * 72,
        f"Top-{len(result.retrieved)} Retrieved Chunks [strategy={result.strategy}]:",
    ]

    for rank, (chunk, score) in enumerate(result.retrieved, start=1):
        lines.append(
            f"\n[{rank}] {chunk.source} "
            f"(chars {chunk.start_char}-{chunk.end_char}) | {score_label}={score:.4f}"
        )
        lines.append("-" * 72)
        lines.append(chunk.text.strip())

    if result.llm_answer is not None:
        lines.extend(
            [
                "\n" + "=" * 72,
                f"Grounded Answer (Ollama: {ollama_model}):",
                result.llm_answer,
            ]
        )
        if show_prompt:
            lines.extend(["\n" + "=" * 72, "Grounded Prompt:", result.prompt])
        return "\n".join(lines)

    if show_prompt or llm == "none":
        lines.extend(
            [
                "\n" + "=" * 72,
                "Grounded Prompt (ready for any LLM):",
                result.prompt,
            ]
        )

    if llm == "none":
        lines.append("\n[Note] LLM generation disabled (--llm none).")
    elif not result.ollama_error:
        lines.append(
            "\n[Note] Local Ollama server not detected. "
            f"Run 'brew services start ollama' and 'ollama pull {ollama_model}' "
            "to enable local generation."
        )
    return "\n".join(lines)
