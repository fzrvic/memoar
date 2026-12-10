"""Grounded prompt construction, LLM clients (Ollama & OpenAI-compatible), and CLI formatting."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import openai

from memoar.config import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL
from memoar.core.chunking import Chunk

if TYPE_CHECKING:
    from memoar.core.agent import AgentTrace
    from memoar.core.corrective import CorrectiveTrace
    from memoar.core.web_search import WebSearchResult

_STRATEGY_SCORE_LABELS = {
    "naive": "cosine",
    "bm25": "bm25",
    "hybrid": "rrf",
    "hybrid-rerank": "rerank",
}
_CITATION_RE = re.compile(r"\[([A-Za-z0-9._-]+\.(?:md|pdf))\]")
_WEB_CITATION_RE = re.compile(r"\[(web:\d+)\]")


@dataclass(frozen=True)
class LLMConfig:
    """Runtime configuration for LLM generation (Ollama or OpenAI-compatible)."""

    provider: str = "ollama"
    model: str = DEFAULT_OLLAMA_MODEL
    url: str = DEFAULT_OLLAMA_URL
    api_key: str | None = None
    timeout: int = 120


def resolve_llm_config(
    llm_config: LLMConfig | None = None,
    *,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> LLMConfig:
    """Return llm_config if provided, otherwise build a default Ollama LLMConfig."""
    if llm_config is not None:
        return llm_config
    return LLMConfig(provider="ollama", model=ollama_model, url=ollama_url)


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
    llm_provider: str = "ollama"
    llm_model: str | None = None
    llm_error: str | None = None
    corrective_trace: CorrectiveTrace | None = None
    agent_trace: AgentTrace | None = None

    def __post_init__(self) -> None:
        if self.llm_error is None and self.ollama_error is not None:
            self.llm_error = self.ollama_error
        elif self.ollama_error is None and self.llm_error is not None:
            self.ollama_error = self.llm_error


def extract_citations(text: str) -> list[str]:
    """Return unique bracketed Markdown source filenames cited in text, preserving order."""
    seen: set[str] = set()
    citations: list[str] = []
    for match in _CITATION_RE.findall(text):
        if match not in seen:
            seen.add(match)
            citations.append(match)
    return citations


def extract_web_citations(text: str) -> list[str]:
    """Return unique bracketed web citations (e.g. 'web:1') cited in text, preserving order."""
    seen: set[str] = set()
    citations: list[str] = []
    for match in _WEB_CITATION_RE.findall(text):
        if match not in seen:
            seen.add(match)
            citations.append(match)
    return citations


def build_grounded_prompt(
    question: str,
    retrieved: list[tuple[Chunk, float]],
    *,
    history: str | None = None,
    web_results: Sequence[WebSearchResult] | None = None,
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
    for idx, web in enumerate(web_results or (), start=1):
        context_blocks.append(
            f"Web Source: [web:{idx}] {web.title} ({web.url})\n"
            f"{web.snippet.strip()}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)
    history_section = (
        f"Recent Conversation:\n{history.strip()}\n\n"
        if history and history.strip()
        else ""
    )
    web_rule = (
        " or [web:N] for Web Sources (for example [web:1])"
        if web_results
        else ""
    )

    return (
        "You are a concise engineering runbook and study tutor assistant.\n"
        "Rules:\n"
        "1. Answer the question using ONLY the Context Excerpts below. Note that consecutive excerpts "
        "from the same source may overlap at character boundaries—read them together carefully.\n"
        "2. Cite every factual claim inline with the exact bracketed source filename shown in "
        f"'Source: [...]', for example [nginx-runbook.md]{web_rule}.\n"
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


def _is_local_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _extract_openai_message_text(message_content: Any) -> str:
    if isinstance(message_content, str):
        return message_content.strip()
    if isinstance(message_content, list):
        parts: list[str] = []
        for item in message_content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif hasattr(item, "text"):
                parts.append(str(getattr(item, "text", "")))
        return "".join(parts).strip()
    return str(message_content or "").strip()


def call_openai_compatible(
    prompt: str,
    model: str,
    base_url: str,
    api_key: str | None = None,
    timeout: int = 120,
    *,
    temperature: float = 0.0,
    json_mode: bool = False,
) -> tuple[str | None, str | None]:
    """Send a prompt to an OpenAI-compatible /chat/completions endpoint via the openai SDK."""
    cleaned_key = api_key.strip() if isinstance(api_key, str) else ""
    if not cleaned_key and not _is_local_url(base_url):
        return (
            None,
            f"[!] Missing API key for OpenAI-compatible endpoint ({base_url}). "
            "Set 'models.api_key' or 'models.api_key_env' in config / .env.",
        )

    client = openai.OpenAI(
        api_key=cleaned_key or "not-needed",
        base_url=base_url,
        timeout=float(timeout),
    )
    request_kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    if json_mode:
        request_kwargs["response_format"] = {"type": "json_object"}

    try:
        response = client.chat.completions.create(**request_kwargs)
        choices = getattr(response, "choices", None) or []
        if not choices:
            return None, f"[!] OpenAI-compatible API ({base_url}) returned no choices."
        message = getattr(choices[0], "message", None)
        content = _extract_openai_message_text(getattr(message, "content", None))
        return content, None
    except openai.APIStatusError as exc:
        detail = str(exc)
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            err_obj = body.get("error")
            if isinstance(err_obj, dict) and err_obj.get("message"):
                detail = str(err_obj["message"])
            elif err_obj:
                detail = str(err_obj)
        return (
            None,
            f"[!] OpenAI-compatible API returned HTTP {exc.status_code} ({base_url}): {detail}",
        )
    except (openai.APIConnectionError, openai.APITimeoutError, openai.OpenAIError) as exc:
        return None, f"[!] Could not reach OpenAI-compatible API at {base_url} ({exc})."


def call_llm(
    prompt: str,
    llm_config: LLMConfig | None = None,
    *,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    temperature: float = 0.0,
    json_mode: bool = False,
) -> tuple[str | None, str | None]:
    """Dispatch an LLM generation request to Ollama or an OpenAI-compatible endpoint."""
    cfg = resolve_llm_config(
        llm_config,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
    )
    if cfg.provider == "openai":
        return call_openai_compatible(
            prompt,
            cfg.model,
            cfg.url,
            api_key=cfg.api_key,
            timeout=cfg.timeout,
            temperature=temperature,
            json_mode=json_mode,
        )
    return call_ollama(
        prompt,
        cfg.model,
        cfg.url,
        timeout=cfg.timeout,
        temperature=temperature,
        json_mode=json_mode,
    )


def format_query_result(
    result: QueryResult,
    *,
    llm: str,
    ollama_model: str,
    show_prompt: bool,
    llm_provider: str | None = None,
    llm_model: str | None = None,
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
    if result.corrective_trace is not None:
        ct = result.corrective_trace
        lines.append(
            f"CRAG Decision: {ct.initial_decision} -> action={ct.final_action}"
        )
        if ct.rewritten_query:
            lines.append(f"CRAG Rewritten Query: {ct.rewritten_query}")
        if ct.web_query:
            lines.append(f"CRAG Web Query: {ct.web_query}")
        for g in ct.grades:
            outdated_tag = " [OUTDATED]" if g.outdated else ""
            lines.append(
                f"  Grade [{g.source}]: {g.verdict} (score={g.score:.2f}){outdated_tag}"
                + (f" — {g.reason}" if g.reason else "")
            )
        for idx, web in enumerate(ct.web_results, start=1):
            lines.append(f"  [web:{idx}] {web.title} ({web.url})")
        if ct.web_error:
            lines.append(f"  Web Search Note: {ct.web_error}")
        for check in ct.self_rag_checks:
            rev_tag = " [revised]" if check.revised else ""
            lines.append(
                f"Self-RAG Check{rev_tag}: support={check.support_verdict} | "
                f"utility={check.utility_verdict}"
                + (f" — {check.reason}" if check.reason else "")
            )
    if result.agent_trace is not None:
        at = result.agent_trace
        tools_str = ", ".join(at.tools_used) if at.tools_used else "(none)"
        lines.append(
            f"Agentic RAG [mode={at.mode}, steps={at.total_steps}, stopped={at.stopped_reason}, tools={tools_str}]:"
        )
        for step in at.steps:
            if step.thought:
                lines.append(f"  [Step {step.step}] Thought: {step.thought}")
            for tc in step.tool_calls:
                status_tag = "ok" if tc.ok else "err"
                lines.append(
                    f"    -> {tc.tool_name}({json.dumps(tc.arguments, ensure_ascii=False)}) "
                    f"[{status_tag}] {tc.observation_preview}"
                )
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

    active_provider = llm_provider or result.llm_provider or "ollama"
    active_model = llm_model or result.llm_model or ollama_model
    provider_label = "OpenAI-compatible" if active_provider == "openai" else "Ollama"

    if result.llm_answer is not None:
        lines.extend(
            [
                "\n" + "=" * 72,
                f"Grounded Answer ({provider_label}: {active_model}):",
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
    elif not (result.llm_error or result.ollama_error):
        if active_provider == "openai":
            lines.append(
                "\n[Note] OpenAI-compatible generation did not produce an answer. "
                "Check 'models.openai_base_url', 'models.openai_model', and API key configuration."
            )
        else:
            lines.append(
                "\n[Note] Local Ollama server not detected. "
                f"Run 'brew services start ollama' and 'ollama pull {active_model}' "
                "to enable local generation."
            )
    return "\n".join(lines)
