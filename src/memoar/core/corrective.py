"""Corrective RAG (CRAG) retrieval grading, query rewriting, web fallback, and Self-RAG critique."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Literal

from memoar.config import (
    DEFAULT_CRAG_MAX_REWRITES,
    DEFAULT_CRAG_RELEVANCE_THRESHOLD,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_SELF_RAG_MAX_RETRIES,
    DEFAULT_WEB_SEARCH_MAX_RESULTS,
    DEFAULT_WEB_SEARCH_PROVIDER,
    CorrectiveConfig,
)
from memoar.core.chunking import Chunk
from memoar.core.generation import (
    LLMConfig,
    build_grounded_prompt,
    call_llm,
    resolve_llm_config,
)
from memoar.core.web_search import WebSearchResult, search_web

GradeVerdict = Literal["relevant", "ambiguous", "irrelevant"]
CragDecision = Literal["correct", "ambiguous", "incorrect"]
SupportVerdict = Literal["fully_supported", "partially_supported", "unsupported"]
UtilityVerdict = Literal["useful", "incomplete"]

_VALID_VERDICTS = frozenset({"relevant", "ambiguous", "irrelevant"})
_VALID_SUPPORT = frozenset({"fully_supported", "partially_supported", "unsupported"})
_VALID_UTILITY = frozenset({"useful", "incomplete"})
_REFUSAL_TEXT = "I don't have enough information in the indexed notes to answer that."


@dataclass(frozen=True)
class ChunkGrade:
    """Relevance and freshness grade assigned to a single retrieved chunk."""

    chunk_id: str
    source: str
    verdict: GradeVerdict
    score: float
    outdated: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SelfRagCheck:
    """Self-RAG reflection check on whether an answer is supported and useful."""

    support_verdict: SupportVerdict
    utility_verdict: UtilityVerdict
    unsupported_claims: list[str] = field(default_factory=list)
    reason: str = ""
    revised: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class CorrectiveTrace:
    """Diagnostic trace of CRAG grading, corrective actions, web fallback, and Self-RAG checks."""

    initial_decision: CragDecision
    final_action: str
    grades: list[ChunkGrade] = field(default_factory=list)
    rewritten_query: str | None = None
    web_query: str | None = None
    web_results: list[WebSearchResult] = field(default_factory=list)
    web_error: str | None = None
    self_rag_checks: list[SelfRagCheck] = field(default_factory=list)
    fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "initial_decision": self.initial_decision,
            "final_action": self.final_action,
            "grades": [g.to_dict() for g in self.grades],
            "rewritten_query": self.rewritten_query,
            "web_query": self.web_query,
            "web_results": [w.to_dict() for w in self.web_results],
            "web_error": self.web_error,
            "self_rag_checks": [c.to_dict() for c in self.self_rag_checks],
            "fallback_used": self.fallback_used,
        }


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _heuristic_grade_chunks(
    retrieved: Sequence[tuple[Chunk, float]],
    *,
    relevance_threshold: float = DEFAULT_CRAG_RELEVANCE_THRESHOLD,
) -> list[ChunkGrade]:
    """Deterministic fallback grader when LLM grading is disabled or fails."""
    grades: list[ChunkGrade] = []
    for chunk, raw_score in retrieved:
        # Cross-encoder logits can be negative or > 1; map monotonically to [0, 1] when needed.
        if 0.0 <= raw_score <= 1.0:
            norm_score = float(raw_score)
        else:
            norm_score = 1.0 / (1.0 + pow(2.718281828, -max(-20.0, min(20.0, float(raw_score)))))

        if norm_score >= relevance_threshold:
            verdict: GradeVerdict = "relevant"
        elif norm_score >= relevance_threshold * 0.5:
            verdict = "ambiguous"
        else:
            verdict = "irrelevant"
        grades.append(
            ChunkGrade(
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                verdict=verdict,
                score=round(norm_score, 4),
                outdated=False,
                reason="Heuristic score fallback",
            )
        )
    return grades


def grade_chunks(
    question: str,
    retrieved: Sequence[tuple[Chunk, float]],
    *,
    reference_date: date | None = None,
    relevance_threshold: float = DEFAULT_CRAG_RELEVANCE_THRESHOLD,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
    llm_enabled: bool = True,
) -> tuple[list[ChunkGrade], bool]:
    """Grade retrieved chunks for relevance and freshness; returns (grades, fallback_used)."""
    if not retrieved:
        return [], False
    if not llm_enabled:
        return _heuristic_grade_chunks(retrieved, relevance_threshold=relevance_threshold), True

    ref_date = (reference_date or date.today()).isoformat()
    chunk_blocks: list[str] = []
    for idx, (chunk, score) in enumerate(retrieved, start=1):
        meta = json.dumps(chunk.metadata, ensure_ascii=False) if chunk.metadata else "{}"
        section = f" | Section: {chunk.section_title}" if chunk.section_title else ""
        excerpt = " ".join(chunk.text.strip().split())[:700]
        chunk_blocks.append(
            f"[{idx}] chunk_id={chunk.chunk_id} | source={chunk.source}{section} | "
            f"retrieval_score={score:.4f} | metadata={meta}\n"
            f"Text: {excerpt}"
        )

    prompt = (
        "You are a strict retrieval grader for Corrective RAG (CRAG).\n"
        f"Current reference date: {ref_date}\n"
        "For each numbered chunk below, grade whether it helps answer the Question and whether "
        "it appears outdated (for example, old `last_updated` metadata or deprecated versions when "
        "the question asks about current/latest practices).\n\n"
        "Return ONLY valid JSON with this exact shape:\n"
        '{"grades": [{"index": 1, "verdict": "relevant|ambiguous|irrelevant", '
        '"score": 0.0, "outdated": false, "reason": "short phrase"}]}\n\n'
        "Rules:\n"
        '- "relevant" (score 0.7-1.0): directly contains facts needed to answer the question.\n'
        '- "ambiguous" (score 0.35-0.69): partially related or uses different terminology.\n'
        '- "irrelevant" (score 0.0-0.34): off-topic or missing the target subject.\n'
        "- Set outdated=true ONLY if the document's date/version is clearly superseded for a "
        "time-sensitive or 'latest/current' question.\n\n"
        f"Question: {question.strip()}\n\n"
        "Retrieved Chunks:\n" + "\n\n".join(chunk_blocks)
    )

    cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
    raw, err = call_llm(prompt, cfg, temperature=0.0, json_mode=True)
    if err is not None or not raw:
        return _heuristic_grade_chunks(retrieved, relevance_threshold=relevance_threshold), True

    parsed = _extract_json_object(raw)
    raw_grades = parsed.get("grades") if parsed is not None else None
    if not isinstance(raw_grades, list):
        return _heuristic_grade_chunks(retrieved, relevance_threshold=relevance_threshold), True

    by_index: dict[int, dict[str, Any]] = {}
    for entry in raw_grades:
        if isinstance(entry, dict) and isinstance(entry.get("index"), int):
            by_index[int(entry["index"])] = entry

    grades: list[ChunkGrade] = []
    for idx, (chunk, fallback_score) in enumerate(retrieved, start=1):
        entry = by_index.get(idx)
        if entry is None:
            grades.extend(
                _heuristic_grade_chunks([(chunk, fallback_score)], relevance_threshold=relevance_threshold)
            )
            continue
        verdict_raw = str(entry.get("verdict", "ambiguous")).strip().lower()
        verdict: GradeVerdict = (
            verdict_raw if verdict_raw in _VALID_VERDICTS else "ambiguous"  # type: ignore[assignment]
        )
        try:
            score = float(entry.get("score", 0.5))
        except (TypeError, ValueError):
            score = 0.5
        score = max(0.0, min(1.0, score))
        outdated = bool(entry.get("outdated", False))
        reason = str(entry.get("reason", "")).strip()
        grades.append(
            ChunkGrade(
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                verdict=verdict,
                score=round(score, 4),
                outdated=outdated,
                reason=reason,
            )
        )
    return grades, False


def decide_crag_action(
    grades: Sequence[ChunkGrade],
    *,
    relevance_threshold: float = DEFAULT_CRAG_RELEVANCE_THRESHOLD,
) -> CragDecision:
    """Decide CRAG route ('correct', 'ambiguous', or 'incorrect') from chunk grades."""
    if not grades:
        return "incorrect"

    fresh_relevant = [
        g for g in grades if g.verdict == "relevant" and not g.outdated and g.score >= relevance_threshold
    ]
    if fresh_relevant:
        return "correct"

    fresh_ambiguous = [
        g for g in grades if g.verdict in {"relevant", "ambiguous"} and not g.outdated
    ]
    if fresh_ambiguous:
        return "ambiguous"

    return "incorrect"


def filter_kept_chunks(
    retrieved: Sequence[tuple[Chunk, float]],
    grades: Sequence[ChunkGrade],
) -> list[tuple[Chunk, float]]:
    """Drop irrelevant and outdated chunks when keeping local evidence."""
    kept: list[tuple[Chunk, float]] = []
    for (chunk, score), grade in zip(retrieved, grades, strict=False):
        if grade.outdated:
            continue
        if grade.verdict in {"relevant", "ambiguous"}:
            kept.append((chunk, score))
    return kept


def rewrite_corrective_query(
    question: str,
    grades: Sequence[ChunkGrade],
    *,
    target: Literal["local", "web"] = "local",
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
    llm_enabled: bool = True,
) -> str:
    """Rewrite a weak query for either local re-retrieval or web search fallback."""
    cleaned_q = question.strip()
    if not cleaned_q or not llm_enabled:
        return cleaned_q

    reasons = "; ".join(
        f"{g.source}: {g.verdict}{' (outdated)' if g.outdated else ''}"
        for g in grades[:4]
    )
    if target == "web":
        instruction = (
            "Rewrite the user's question into a concise, keyword-rich web search query "
            "(5-12 words) to find authoritative technical documentation or current releases.\n"
        )
    else:
        instruction = (
            "The initial local knowledge base search returned weak or ambiguous matches. "
            "Rewrite the question into a sharper search query using concrete technical synonyms, "
            "component names, or error/config terms to improve local retrieval.\n"
        )

    prompt = (
        f"{instruction}"
        "Rules:\n"
        "- Do NOT answer the question.\n"
        "- Output ONLY the single rewritten search query on one line, with no quotes or prefix.\n\n"
        f"Previous retrieval summary: {reasons or 'no matches'}\n"
        f"Original Question: {cleaned_q}\n"
        "Rewritten Query:"
    )

    cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
    raw, err = call_llm(prompt, cfg, temperature=0.0)
    if err is not None or not raw:
        return cleaned_q

    first_line = raw.strip().splitlines()[0].strip().strip("\"'`")
    first_line = re.sub(r"^(?:rewritten\s+query|query)\s*:\s*", "", first_line, flags=re.IGNORECASE)
    return first_line.strip() or cleaned_q


def verify_answer_grounding(
    question: str,
    answer: str,
    local_chunks: Sequence[tuple[Chunk, float]],
    web_results: Sequence[WebSearchResult],
    *,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
    llm_enabled: bool = True,
) -> SelfRagCheck:
    """Run Self-RAG grounding (ISSUP) and utility (ISUSE) verification on a draft answer."""
    if not llm_enabled:
        return SelfRagCheck(
            support_verdict="fully_supported",
            utility_verdict="useful",
            unsupported_claims=[],
            reason="Self-RAG check skipped (LLM disabled).",
            revised=False,
        )

    evidence_blocks: list[str] = []
    for chunk, _score in local_chunks:
        evidence_blocks.append(f"[{chunk.source}]\n{chunk.text.strip()}")
    for idx, web in enumerate(web_results, start=1):
        evidence_blocks.append(f"[web:{idx}] {web.title} ({web.url})\n{web.snippet.strip()}")

    evidence_text = "\n\n---\n\n".join(evidence_blocks) or "(no evidence provided)"

    prompt = (
        "You are a Self-RAG grounding and hallucination critic.\n"
        "Check whether every factual claim in the Draft Answer is directly supported by the "
        "Evidence below (ISSUP), and whether the answer addresses the Question (ISUSE).\n\n"
        "Return ONLY valid JSON with this exact shape:\n"
        '{"support_verdict": "fully_supported|partially_supported|unsupported", '
        '"utility_verdict": "useful|incomplete", '
        '"unsupported_claims": ["claim 1"], '
        '"reason": "one short sentence"}\n\n'
        "Rules:\n"
        "- If the Draft Answer states it does not have enough information and no evidence supports "
        'answering, mark support_verdict="fully_supported" and utility_verdict="useful".\n'
        "- Mark partially_supported or unsupported if the Draft Answer introduces specific facts, "
        "numbers, flags, or claims not present in Evidence.\n\n"
        f"Question: {question.strip()}\n\n"
        f"Evidence:\n{evidence_text}\n\n"
        f"Draft Answer:\n{answer.strip()}"
    )

    cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
    raw, err = call_llm(prompt, cfg, temperature=0.0, json_mode=True)
    if err is not None or not raw:
        return SelfRagCheck(
            support_verdict="fully_supported",
            utility_verdict="useful",
            unsupported_claims=[],
            reason="Self-RAG verification fallback (LLM unavailable).",
            revised=False,
        )

    parsed = _extract_json_object(raw)
    if parsed is None:
        return SelfRagCheck(
            support_verdict="fully_supported",
            utility_verdict="useful",
            unsupported_claims=[],
            reason="Self-RAG verification fallback (malformed JSON).",
            revised=False,
        )

    sup_raw = str(parsed.get("support_verdict", "fully_supported")).strip().lower()
    util_raw = str(parsed.get("utility_verdict", "useful")).strip().lower()
    support_verdict: SupportVerdict = (
        sup_raw if sup_raw in _VALID_SUPPORT else "fully_supported"  # type: ignore[assignment]
    )
    utility_verdict: UtilityVerdict = (
        util_raw if util_raw in _VALID_UTILITY else "useful"  # type: ignore[assignment]
    )
    raw_claims = parsed.get("unsupported_claims") or []
    claims = [str(c).strip() for c in raw_claims if str(c).strip()] if isinstance(raw_claims, list) else []
    reason = str(parsed.get("reason", "")).strip()

    return SelfRagCheck(
        support_verdict=support_verdict,
        utility_verdict=utility_verdict,
        unsupported_claims=claims,
        reason=reason,
        revised=False,
    )


def revise_ungrounded_answer(
    question: str,
    draft_answer: str,
    check: SelfRagCheck,
    local_chunks: Sequence[tuple[Chunk, float]],
    web_results: Sequence[WebSearchResult],
    *,
    history: str | None = None,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> str | None:
    """Regenerate an answer constrained by Self-RAG critique feedback."""
    base_prompt = build_grounded_prompt(
        question,
        list(local_chunks),
        history=history,
        web_results=list(web_results),
    )
    claims_note = (
        "\n- Unsupported claims to remove or fix: " + "; ".join(check.unsupported_claims)
        if check.unsupported_claims
        else ""
    )
    revision_prompt = (
        f"{base_prompt}\n\n"
        "SELF-CORRECTION FEEDBACK:\n"
        f"- Previous draft verdict: {check.support_verdict} ({check.utility_verdict})\n"
        f"- Critique: {check.reason or 'Ensure every claim is strictly supported by the excerpts.'}"
        f"{claims_note}\n"
        f"- Previous draft:\n{draft_answer.strip()}\n\n"
        "Write a strictly grounded revised answer using ONLY the provided excerpts and web sources. "
        f'If the evidence is insufficient, reply with exact text: "{_REFUSAL_TEXT}"\n'
        "Revised Answer:"
    )

    cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
    revised, err = call_llm(revision_prompt, cfg, temperature=0.0)
    if err is not None or not revised:
        return None
    return revised.strip()


def run_corrective_rag(
    question: str,
    initial_retrieved: list[tuple[Chunk, float]],
    *,
    retrieve_fn: Callable[[str], list[tuple[Chunk, float]]],
    history_for_prompt: str | None = None,
    corrective_config: CorrectiveConfig | None = None,
    reference_date: date | None = None,
    llm_config: LLMConfig | None = None,
    llm_enabled: bool = True,
    web_search_enabled: bool | None = None,
    self_rag_enabled: bool | None = None,
    web_search_fn: Callable[[str, int], tuple[list[WebSearchResult], str | None]] | None = None,
) -> tuple[list[tuple[Chunk, float]], str, str | None, str | None, CorrectiveTrace]:
    """Execute CRAG grading -> optional rewrite/web fallback -> generation -> Self-RAG check."""
    cfg = corrective_config or CorrectiveConfig()
    allow_web = cfg.web_search_enabled if web_search_enabled is None else web_search_enabled
    allow_self_rag = cfg.self_rag_enabled if self_rag_enabled is None else self_rag_enabled

    grades, grade_fallback = grade_chunks(
        question,
        initial_retrieved,
        reference_date=reference_date,
        relevance_threshold=cfg.relevance_threshold,
        llm_config=llm_config,
        llm_enabled=llm_enabled,
    )
    initial_decision = decide_crag_action(grades, relevance_threshold=cfg.relevance_threshold)

    active_chunks = initial_retrieved
    active_grades = grades
    rewritten_query: str | None = None
    web_query: str | None = None
    web_results: list[WebSearchResult] = []
    web_error: str | None = None
    final_action: str = initial_decision

    if initial_decision == "correct":
        kept = filter_kept_chunks(active_chunks, active_grades)
        active_chunks = kept or active_chunks
    elif initial_decision == "ambiguous" and cfg.max_rewrites > 0 and llm_enabled:
        rewritten_query = rewrite_corrective_query(
            question,
            active_grades,
            target="local",
            llm_config=llm_config,
            llm_enabled=llm_enabled,
        )
        if rewritten_query and rewritten_query.lower() != question.strip().lower():
            re_retrieved = retrieve_fn(rewritten_query)
            re_grades, re_fallback = grade_chunks(
                rewritten_query,
                re_retrieved,
                reference_date=reference_date,
                relevance_threshold=cfg.relevance_threshold,
                llm_config=llm_config,
                llm_enabled=llm_enabled,
            )
            grade_fallback = grade_fallback or re_fallback
            re_decision = decide_crag_action(
                re_grades, relevance_threshold=cfg.relevance_threshold
            )
            if re_decision == "correct":
                active_chunks = filter_kept_chunks(re_retrieved, re_grades) or re_retrieved
                active_grades = re_grades
                final_action = "local_rewrite"
            else:
                kept = filter_kept_chunks(re_retrieved, re_grades)
                if kept:
                    active_chunks = kept
                    active_grades = re_grades
                if allow_web and cfg.web_search_provider != "none":
                    final_action = "web_fallback"
                else:
                    final_action = "local_rewrite"
        elif allow_web and cfg.web_search_provider != "none":
            final_action = "web_fallback"
    elif initial_decision == "incorrect" or (
        initial_decision == "ambiguous" and allow_web and cfg.web_search_provider != "none"
    ):
        if allow_web and cfg.web_search_provider != "none":
            final_action = "web_fallback"
        else:
            active_chunks = filter_kept_chunks(active_chunks, active_grades)
            final_action = "refused_no_evidence" if not active_chunks else "ambiguous"

    if final_action == "web_fallback":
        web_query = rewrite_corrective_query(
            question,
            active_grades,
            target="web",
            llm_config=llm_config,
            llm_enabled=llm_enabled,
        )
        if web_search_fn is not None:
            web_results, web_error = web_search_fn(web_query, cfg.web_search_max_results)
        else:
            web_results, web_error = search_web(
                web_query,
                provider=cfg.web_search_provider,
                max_results=cfg.web_search_max_results,
                api_key=cfg.web_search_api_key,
            )
        # Drop outdated/irrelevant local chunks when falling back to web search.
        active_chunks = [
            (chunk, score)
            for (chunk, score), grade in zip(active_chunks, active_grades, strict=False)
            if grade.verdict == "relevant" and not grade.outdated
        ]

    prompt = build_grounded_prompt(
        question,
        active_chunks,
        history=history_for_prompt,
        web_results=web_results,
    )

    llm_answer: str | None = None
    llm_error: str | None = None
    self_rag_checks: list[SelfRagCheck] = []

    if not active_chunks and not web_results:
        if llm_enabled:
            llm_answer = _REFUSAL_TEXT
    elif llm_enabled:
        active_cfg = resolve_llm_config(llm_config)
        llm_answer, err = call_llm(prompt, active_cfg, temperature=0.0)
        if llm_answer is None and err is not None:
            llm_error = err
        elif llm_answer is not None and allow_self_rag:
            check = verify_answer_grounding(
                question,
                llm_answer,
                active_chunks,
                web_results,
                llm_config=active_cfg,
                llm_enabled=llm_enabled,
            )
            self_rag_checks.append(check)
            if (
                check.support_verdict != "fully_supported"
                and cfg.max_self_rag_retries > 0
            ):
                revised = revise_ungrounded_answer(
                    question,
                    llm_answer,
                    check,
                    active_chunks,
                    web_results,
                    history=history_for_prompt,
                    llm_config=active_cfg,
                )
                if revised:
                    llm_answer = revised
                    recheck = verify_answer_grounding(
                        question,
                        llm_answer,
                        active_chunks,
                        web_results,
                        llm_config=active_cfg,
                        llm_enabled=llm_enabled,
                    )
                    self_rag_checks.append(
                        SelfRagCheck(
                            support_verdict=recheck.support_verdict,
                            utility_verdict=recheck.utility_verdict,
                            unsupported_claims=recheck.unsupported_claims,
                            reason=recheck.reason,
                            revised=True,
                        )
                    )

    trace = CorrectiveTrace(
        initial_decision=initial_decision,
        final_action=final_action,
        grades=active_grades,
        rewritten_query=rewritten_query,
        web_query=web_query,
        web_results=web_results,
        web_error=web_error,
        self_rag_checks=self_rag_checks,
        fallback_used=grade_fallback,
    )
    return active_chunks, prompt, llm_answer, llm_error, trace
