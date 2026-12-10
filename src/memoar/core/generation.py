"""Grounded prompt construction, local Ollama client, and CLI formatting."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from memoar.core.chunking import Chunk

_STRATEGY_SCORE_LABELS = {
    "naive": "cosine",
    "bm25": "bm25",
    "hybrid": "rrf",
    "hybrid-rerank": "rerank",
}
_CITATION_RE = re.compile(r"\[([A-Za-z0-9._-]+\.(?:md|pdf))\]")


@dataclass
class QueryResult:
    """Result of retrieving chunks and optionally generating a grounded LLM answer."""

    question: str
    retrieved: list[tuple[Chunk, float]]
    prompt: str
    llm_answer: str | None
    ollama_error: str | None
    strategy: str = "hybrid-rerank"
    rewritten_query: str | None = None
    transform_mode: str = "none"
    transformed_queries: list[str] = field(default_factory=list)
    hypothetical_doc: str | None = None
    semantic_query: str | None = None
    applied_filter: dict[str, Any] | None = None
    matched_chunk_count: int | None = None
    parent_expanded: bool = False
    parent_count: int | None = None


def extract_citations(text: str) -> list[str]:
    """Return unique bracketed Markdown source filenames cited in text, preserving order."""
    seen: set[str] = set()
    citations: list[str] = []
    for match in _CITATION_RE.findall(text):
        if match not in seen:
            seen.add(match)
            citations.append(match)
    return citations


def build_grounded_prompt(
    question: str,
    retrieved: list[tuple[Chunk, float]],
    *,
    history: str | None = None,
) -> str:
    """Construct a strict grounded prompt instructing citation from retrieved chunks."""
    context_blocks: list[str] = []
    for chunk, _score in retrieved:
        section_suffix = f" | Section: {chunk.section_title}" if chunk.section_title else ""
        meta_suffix = (
            f" | Metadata: {json.dumps(chunk.metadata, ensure_ascii=False)}"
            if chunk.metadata
            else ""
        )
        context_blocks.append(
            f"Source: [{chunk.source}]{section_suffix} (chars {chunk.start_char}-{chunk.end_char}){meta_suffix}\n"
            f"{chunk.text.strip()}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)
    history_section = (
        f"Recent Conversation:\n{history.strip()}\n\n"
        if history and history.strip()
        else ""
    )

    return (
        "You are a concise engineering runbook and study tutor assistant.\n"
        "Rules:\n"
        "1. Answer the question using ONLY the Context Excerpts below. Note that consecutive excerpts "
        "from the same source may overlap at character boundaries—read them together carefully.\n"
        "2. Cite every factual claim inline with the exact bracketed source filename shown in "
        "'Source: [...]', for example [nginx-runbook.md].\n"
        "3. You may use Recent Conversation only to understand follow-up context, never as a factual source.\n"
        "4. If the excerpts do not contain enough information to answer, reply with exact text: "
        '"I don\'t have enough information in the indexed notes to answer that."\n\n'
        f"Context Excerpts:\n{context_text}\n\n"
        f"{history_section}"
        f"Question: {question}\n"
        "Answer:"
    )


def call_ollama(
    prompt: str,
    model: str,
    url: str,
    timeout: int = 120,
    *,
    temperature: float = 0.0,
    json_mode: bool = False,
) -> tuple[str | None, str | None]:
    """Send a prompt to a local Ollama server; return (answer, error_message)."""
    payload: dict[str, object] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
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


def format_query_result(
    result: QueryResult,
    *,
    llm: str,
    ollama_model: str,
    show_prompt: bool,
) -> str:
    """Format retrieved chunks, optional LLM answer, and grounded prompt for display."""
    score_label = _STRATEGY_SCORE_LABELS.get(result.strategy, "score")
    lines: list[str] = [f"\nQuestion: {result.question}"]
    if result.rewritten_query:
        lines.append(f"Rewritten Query: {result.rewritten_query}")
    if result.semantic_query and result.semantic_query != result.question.strip():
        lines.append(f"Semantic Query: {result.semantic_query}")
    if result.applied_filter is not None:
        lines.append(f"Applied Filter: {json.dumps(result.applied_filter, ensure_ascii=False)}")
    if result.matched_chunk_count is not None:
        lines.append(f"Matched Chunks: {result.matched_chunk_count}")
    if result.parent_expanded:
        lines.append(f"Parent Expansion: enabled ({len(result.retrieved)} section(s))")
    if result.transform_mode != "none":
        lines.append(f"Query Transform: {result.transform_mode}")
        if result.hypothetical_doc:
            preview = " ".join(result.hypothetical_doc.split())
            if len(preview) > 180:
                preview = preview[:177] + "..."
            lines.append(f"  HyDE Passage: {preview}")
        elif result.transformed_queries:
            for idx, tq in enumerate(result.transformed_queries, start=1):
                lines.append(f"  [{idx}] {tq}")
    lines.extend(
        [
            "=" * 72,
            f"Top-{len(result.retrieved)} Retrieved Chunks [strategy={result.strategy}]:",
        ]
    )

    for rank, (chunk, score) in enumerate(result.retrieved, start=1):
        lines.append(
            f"\n[{rank}] {chunk.source} "
            f"(chars {chunk.start_char}-{chunk.end_char}) | {score_label}={score:.4f}"
        )
        if chunk.section_title:
            lines.append(f"Section: {chunk.section_title}")
        if chunk.metadata:
            lines.append(f"Metadata: {json.dumps(chunk.metadata, ensure_ascii=False)}")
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
