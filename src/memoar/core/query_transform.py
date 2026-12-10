"""Pre-retrieval query transformations: Multi-Query expansion, HyDE, and Decomposition."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from memoar.config import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL
from memoar.core.generation import LLMConfig, call_llm, call_ollama, resolve_llm_config

QUERY_TRANSFORMS = ("none", "multi-query", "hyde", "decompose", "auto")
_AUTO_CHOICES = ("none", "multi-query", "hyde", "decompose")

_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s*")
_PREFIX_LABEL_RE = re.compile(
    r"^(?:query|variation|sub-?question|question|search\s+query)\s*\d*\s*:\s*",
    re.IGNORECASE,
)
_EXACT_TOKEN_RE = re.compile(r"\bERR_[A-Z0-9_]+\b|(?:^|\s)--[a-z0-9][a-z0-9-]*")


@dataclass(frozen=True)
class TransformResult:
    """Metadata and generated queries/passages produced by a query transformation."""

    mode_requested: str
    mode_applied: str
    original_query: str
    queries: list[str] = field(default_factory=list)
    hypothetical_doc: str | None = None
    fallback_used: bool = False


def _strip_quotes(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'", "`"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _clean_line(line: str) -> str:
    cleaned = _LIST_MARKER_RE.sub("", line.strip())
    cleaned = _PREFIX_LABEL_RE.sub("", cleaned).strip()
    cleaned = _strip_quotes(cleaned)
    cleaned = _PREFIX_LABEL_RE.sub("", cleaned).strip()
    return cleaned


def _parse_query_lines(
    raw: str,
    *,
    max_items: int,
    seed_items: list[str] | None = None,
) -> list[str]:
    """Parse newline-separated LLM queries into a deduplicated list."""
    results: list[str] = []
    seen: set[str] = set()

    for seed in seed_items or []:
        s = seed.strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            results.append(s)

    for raw_line in raw.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        # Skip conversational preamble lines like "Here are 3 query variations:"
        if stripped.endswith(":") and len(stripped.split()) <= 10:
            continue
        cleaned = _clean_line(stripped)
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        results.append(cleaned)
        if len(results) >= max_items:
            break

    return results


def generate_multi_queries(
    question: str,
    *,
    num_variations: int = 3,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> list[str]:
    """Generate diverse search query variations, always keeping the original question first."""
    raw_q = question.strip()
    if not raw_q:
        return [question]
    if num_variations <= 0:
        return [raw_q]

    prompt = (
        f"Generate {num_variations} distinct search query variations for the user's question to "
        "improve document retrieval.\n"
        "Rules:\n"
        "- Do NOT answer the question.\n"
        "- Expand vague words into concrete technical terms, synonyms, and alternative phrasings.\n"
        "- Keep each query concise and self-contained.\n"
        f"- Output ONLY {num_variations} lines, one query per line, with no numbering or preamble.\n\n"
        f"User Question: {raw_q}\n"
        "Query Variations:"
    )

    if llm_config is not None and llm_config.provider != "ollama":
        response, err = call_llm(prompt, llm_config, temperature=0.2)
    else:
        cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
        response, err = call_ollama(prompt, cfg.model, cfg.url, temperature=0.2)
    if err is not None or not response:
        return [raw_q]

    parsed = _parse_query_lines(
        response,
        max_items=1 + num_variations,
        seed_items=[raw_q],
    )
    return parsed or [raw_q]


def generate_hypothetical_document(
    question: str,
    *,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> str | None:
    """Generate a concise hypothetical document excerpt (HyDE) to bridge vocabulary gaps."""
    raw_q = question.strip()
    if not raw_q:
        return None

    prompt = (
        "Write a concise, technical excerpt (1 short paragraph, ~80-140 words) as if taken directly "
        "from a research paper or engineering manual that answers the question below.\n"
        "Rules:\n"
        "- Write directly in the style and vocabulary of a source document.\n"
        "- Do NOT include meta-commentary like 'Here is a hypothetical passage' or 'According to...'.\n"
        "- Output ONLY the passage text.\n\n"
        f"Question: {raw_q}\n"
        "Passage:"
    )

    if llm_config is not None and llm_config.provider != "ollama":
        response, err = call_llm(prompt, llm_config, temperature=0.2)
    else:
        cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
        response, err = call_ollama(prompt, cfg.model, cfg.url, temperature=0.2)
    if err is not None or not response:
        return None

    cleaned = _strip_quotes(response)
    return cleaned or None


def decompose_question(
    question: str,
    *,
    max_subquestions: int = 4,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> list[str]:
    """Break a complex or multi-part question into 2-4 focused sub-questions."""
    raw_q = question.strip()
    if not raw_q:
        return [question]
    if max_subquestions < 2:
        return [raw_q]

    prompt = (
        f"Break the complex or multi-part question below into 2 to {max_subquestions} focused, "
        "self-contained sub-questions for independent document retrieval.\n"
        "Rules:\n"
        "- Do NOT answer any sub-question.\n"
        "- Each sub-question must resolve all references so it makes sense on its own.\n"
        "- If the question is already simple and single-topic, output only that single question.\n"
        "- Output ONLY the sub-questions, one per line, with no numbering or preamble.\n\n"
        f"Question: {raw_q}\n"
        "Sub-questions:"
    )

    if llm_config is not None and llm_config.provider != "ollama":
        response, err = call_llm(prompt, llm_config, temperature=0.0)
    else:
        cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
        response, err = call_ollama(prompt, cfg.model, cfg.url, temperature=0.0)
    if err is not None or not response:
        return [raw_q]

    parsed = _parse_query_lines(response, max_items=max_subquestions)
    return parsed or [raw_q]


def classify_query_transform(
    question: str,
    *,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> str:
    """Choose the best query transformation strategy ('none', 'multi-query', 'hyde', or 'decompose')."""
    raw_q = question.strip()
    if not raw_q:
        return "none"
    if _EXACT_TOKEN_RE.search(raw_q):
        return "none"

    prompt = (
        "Classify the best retrieval query transformation for the question below.\n"
        "Choices:\n"
        "- none: specific lookup with clear keywords or exact terms\n"
        "- multi-query: vague, short, or ambiguous prompt needing synonym/phrasing expansion\n"
        "- hyde: conceptual 'how/why' question where academic or technical phrasing differs from the prompt\n"
        "- decompose: multi-part, comparative, or compound question covering multiple distinct sub-topics\n\n"
        "Output ONLY one label from: none, multi-query, hyde, decompose.\n\n"
        f"Question: {raw_q}\n"
        "Choice:"
    )

    if llm_config is not None and llm_config.provider != "ollama":
        response, err = call_llm(prompt, llm_config, temperature=0.0)
    else:
        cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
        response, err = call_ollama(prompt, cfg.model, cfg.url, temperature=0.0)
    if err is not None or not response:
        return "none"

    first_token = response.strip().lower().splitlines()[0].strip(" .:`'\"")
    if first_token in _AUTO_CHOICES:
        return first_token
    for choice in _AUTO_CHOICES:
        if choice in first_token:
            return choice
    return "multi-query"


def transform_query(
    question: str,
    *,
    mode: str = "none",
    num_variations: int = 3,
    max_subquestions: int = 4,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> TransformResult:
    """Apply the requested query transformation mode with safe fallback."""
    if mode not in QUERY_TRANSFORMS:
        raise ValueError(
            f"Unknown query transform '{mode}'. Choose from {QUERY_TRANSFORMS}."
        )

    raw_q = question.strip()
    applied_mode = mode
    if mode == "auto":
        applied_mode = classify_query_transform(
            raw_q,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            llm_config=llm_config,
        )

    if applied_mode == "none":
        return TransformResult(
            mode_requested=mode,
            mode_applied="none",
            original_query=raw_q,
            queries=[raw_q] if raw_q else [question],
        )

    if applied_mode == "multi-query":
        queries = generate_multi_queries(
            raw_q,
            num_variations=num_variations,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            llm_config=llm_config,
        )
        return TransformResult(
            mode_requested=mode,
            mode_applied="multi-query",
            original_query=raw_q,
            queries=queries,
            fallback_used=(len(queries) <= 1),
        )

    if applied_mode == "hyde":
        hypothetical = generate_hypothetical_document(
            raw_q,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            llm_config=llm_config,
        )
        return TransformResult(
            mode_requested=mode,
            mode_applied="hyde",
            original_query=raw_q,
            queries=[raw_q] if raw_q else [question],
            hypothetical_doc=hypothetical,
            fallback_used=(hypothetical is None),
        )

    subquestions = decompose_question(
        raw_q,
        max_subquestions=max_subquestions,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
        llm_config=llm_config,
    )
    fallback_used = len(subquestions) == 1 and subquestions[0] == raw_q
    return TransformResult(
        mode_requested=mode,
        mode_applied="decompose",
        original_query=raw_q,
        queries=subquestions,
        fallback_used=fallback_used,
    )
