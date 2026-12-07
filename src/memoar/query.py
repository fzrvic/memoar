"""Retrieval, grounded prompt construction, and optional local Ollama generation."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from memoar.chunking import Chunk
from memoar.embeddings import LocalEmbedder, cosine_similarity
from memoar.store import DEFAULT_INDEX_DIR, load_index

DEFAULT_OLLAMA_MODEL = "phi4-mini"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"


@dataclass
class QueryResult:
    """Result of retrieving chunks and optionally generating a grounded LLM answer."""

    question: str
    retrieved: list[tuple[Chunk, float]]
    prompt: str
    llm_answer: str | None
    ollama_error: str | None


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
    """Stateful query runner that loads the index and embedding model once."""

    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, embedder: LocalEmbedder) -> None:
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder

    @classmethod
    def from_index_dir(cls, index_dir: Path = DEFAULT_INDEX_DIR) -> QueryService:
        """Load the index and initialize the matching local embedder."""
        index = load_index(index_dir)
        embedder = LocalEmbedder(model_name=index.model)
        return cls(chunks=index.chunks, embeddings=index.embeddings, embedder=embedder)

    def ask(
        self,
        question: str,
        *,
        top_k: int = 3,
        llm: str = "auto",
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
    ) -> QueryResult:
        """Retrieve top-k chunks and optionally generate a grounded answer via Ollama."""
        retrieved = retrieve_top_k(question, self.embedder, self.chunks, self.embeddings, top_k)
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
        )


def format_query_result(
    result: QueryResult,
    *,
    llm: str,
    ollama_model: str,
    show_prompt: bool,
) -> str:
    """Format retrieved chunks, optional LLM answer, and grounded prompt for display."""
    lines: list[str] = [
        f"\nQuestion: {result.question}",
        "=" * 72,
        f"Top-{len(result.retrieved)} Retrieved Chunks:",
    ]

    for rank, (chunk, score) in enumerate(result.retrieved, start=1):
        lines.append(
            f"\n[{rank}] {chunk.source} "
            f"(chars {chunk.start_char}-{chunk.end_char}) | cosine={score:.4f}"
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
