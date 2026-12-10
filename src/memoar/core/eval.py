"""Standardized RAG benchmark loader, retrieval metrics, and local LLM-as-a-judge evaluation."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from memoar.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    MemoarConfig,
)
from memoar.core.chunking import Chunk
from memoar.core.generation import LLMConfig, call_llm, call_ollama, resolve_llm_config
from memoar.core.ingest import run_ingest
from memoar.core.retrieval import QueryService

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
DEFAULT_DATASET = "galileo-ai/ragbench"
DEFAULT_SUBSET = "techqa"
DEFAULT_SPLIT = "test"
DEFAULT_NUM_QUESTIONS = 15

_REFUSAL_PHRASES = (
    "don't have enough information",
    "do not have enough information",
    "not enough information",
    "cannot answer",
)
_CITATION_PATTERN = re.compile(r"\[doc_\d+\.md\]")


@dataclass
class EvalQuestion:
    """Single standardized benchmark question and ground-truth evidence."""

    question_id: str
    question: str
    expected_sources: list[str]
    gold_sentences: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalQuestion:
        """Deserialize from a benchmark JSON dictionary."""
        return cls(
            question_id=str(data["question_id"]),
            question=str(data["question"]),
            expected_sources=[str(x) for x in data.get("expected_sources", [])],
            gold_sentences=[str(x) for x in data.get("gold_sentences", [])],
        )


@dataclass
class QuestionEvalResult:
    """Evaluation scores for a single benchmark question."""

    question_id: str
    answerable: bool
    doc_recall: float | None
    mrr: float | None
    evidence_recall: float | None
    refused: bool | None
    has_citation: bool | None
    faithfulness: float | None
    answer_relevance: float | None
    crag_score: int | None
    judge_reason: str


@dataclass
class EvalSummary:
    """Aggregate benchmark report across retrieval and optional LLM generation."""

    dataset: str
    subset: str
    split: str
    num_questions: int
    num_answerable: int
    num_unanswerable: int
    num_corpus_docs: int
    num_chunks: int
    chunk_size: int
    overlap: int
    top_k: int
    strategy: str
    candidate_k: int
    embedding_model: str
    ollama_model: str
    retrieval_only: bool
    doc_recall_at_k: float
    mrr_at_k: float
    evidence_recall_at_k: float
    faithfulness: float | None
    answer_relevance: float | None
    citation_rate: float | None
    negative_rejection_rate: float | None
    crag_score: float | None
    results_path: Path
    results: list[QuestionEvalResult]
    transform: str = "none"


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _is_refusal(answer: str) -> bool:
    norm = _normalize(answer)
    return any(phrase in norm for phrase in _REFUSAL_PHRASES)


def _fetch_hf_rows(
    *,
    dataset: str,
    subset: str,
    split: str,
    num_questions: int,
) -> list[dict[str, Any]]:
    query_str = urllib.parse.urlencode(
        {
            "dataset": dataset,
            "config": subset,
            "split": split,
            "offset": 0,
            "length": num_questions,
        }
    )
    url = f"{HF_ROWS_URL}?{query_str}"
    req = urllib.request.Request(url, headers={"User-Agent": "memoar-eval/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    rows = [item["row"] for item in payload.get("rows", [])]
    if not rows:
        raise ValueError(f"No rows returned from {url}")
    return rows


def ensure_eval_dataset(
    *,
    eval_dir: Path | None = None,
    dataset: str = DEFAULT_DATASET,
    subset: str = DEFAULT_SUBSET,
    split: str = DEFAULT_SPLIT,
    num_questions: int = DEFAULT_NUM_QUESTIONS,
    refresh: bool = False,
) -> tuple[dict[str, Any], list[EvalQuestion]]:
    """Load cached standardized eval dataset, or download and prepare it from HuggingFace."""
    resolved_eval_dir = eval_dir if eval_dir is not None else MemoarConfig.resolve().eval_dir
    benchmark_path = resolved_eval_dir / "benchmark.json"
    corpus_dir = resolved_eval_dir / "corpus"

    if not refresh and benchmark_path.is_file() and corpus_dir.is_dir():
        cached = json.loads(benchmark_path.read_text(encoding="utf-8"))
        if (
            cached.get("dataset") == dataset
            and cached.get("subset") == subset
            and cached.get("split") == split
            and cached.get("num_questions") == num_questions
            and any(corpus_dir.glob("*.md"))
        ):
            questions = [EvalQuestion.from_dict(item) for item in cached["questions"]]
            return cached, questions

    rows = _fetch_hf_rows(
        dataset=dataset,
        subset=subset,
        split=split,
        num_questions=num_questions,
    )

    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)

    hash_to_doc_name: dict[str, str] = {}
    questions: list[EvalQuestion] = []

    for row in rows:
        row_doc_names: list[str] = []
        for raw_doc in row.get("documents", []):
            doc_text = str(raw_doc).strip()
            digest = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()
            doc_name = hash_to_doc_name.get(digest)
            if doc_name is None:
                doc_idx = len(hash_to_doc_name)
                doc_name = f"doc_{doc_idx:03d}.md"
                hash_to_doc_name[digest] = doc_name
                (corpus_dir / doc_name).write_text(doc_text, encoding="utf-8")
            row_doc_names.append(doc_name)

        sentence_lookup: dict[str, tuple[str, str]] = {}
        for doc_idx, doc_sents in enumerate(row.get("documents_sentences") or []):
            if doc_idx >= len(row_doc_names):
                continue
            doc_name = row_doc_names[doc_idx]
            for item in doc_sents:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    sentence_lookup[str(item[0])] = (doc_name, str(item[1]))

        expected_sources: list[str] = []
        seen_sources: set[str] = set()
        gold_sentences: list[str] = []

        for key in row.get("all_relevant_sentence_keys") or []:
            entry = sentence_lookup.get(str(key))
            if entry is None:
                continue
            doc_name, sent_text = entry
            if doc_name not in seen_sources:
                seen_sources.add(doc_name)
                expected_sources.append(doc_name)
            cleaned_sent = sent_text.strip()
            if cleaned_sent:
                gold_sentences.append(cleaned_sent)

        questions.append(
            EvalQuestion(
                question_id=str(row["id"]),
                question=str(row["question"]).strip(),
                expected_sources=expected_sources,
                gold_sentences=gold_sentences,
            )
        )

    metadata: dict[str, Any] = {
        "dataset": dataset,
        "subset": subset,
        "split": split,
        "num_questions": len(questions),
        "num_corpus_docs": len(hash_to_doc_name),
        "questions": [q.to_dict() for q in questions],
    }
    resolved_eval_dir.mkdir(parents=True, exist_ok=True)
    benchmark_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata, questions


def ensure_eval_index(
    *,
    eval_dir: Path | None = None,
    chunk_size: int = 400,
    overlap: int = 80,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    refresh: bool = False,
) -> int:
    """Build or reuse the vector index for the cached eval corpus; return chunk count."""
    resolved_eval_dir = eval_dir if eval_dir is not None else MemoarConfig.resolve().eval_dir
    index_dir = resolved_eval_dir / "index"
    chunks_path = index_dir / "chunks.json"
    embeddings_path = index_dir / "embeddings.npy"

    if not refresh and chunks_path.is_file() and embeddings_path.is_file():
        payload = json.loads(chunks_path.read_text(encoding="utf-8"))
        if (
            payload.get("model") == embedding_model
            and payload.get("chunk_size") == chunk_size
            and payload.get("overlap") == overlap
        ):
            return len(payload.get("chunks", []))

    ingest_result = run_ingest(
        data_dir=resolved_eval_dir / "corpus",
        index_dir=index_dir,
        chunk_size=chunk_size,
        overlap=overlap,
        model=embedding_model,
    )
    return ingest_result.num_chunks


def _covered_text(retrieved: list[tuple[Chunk, float]], corpus_texts: dict[str, str]) -> str:
    """Merge overlapping retrieved character spans per document into contiguous excerpts."""
    spans_by_source: dict[str, list[tuple[int, int]]] = {}
    for chunk, _score in retrieved:
        spans_by_source.setdefault(chunk.source, []).append((chunk.start_char, chunk.end_char))

    parts: list[str] = []
    for source, spans in spans_by_source.items():
        raw = corpus_texts.get(source, "")
        if not raw:
            continue
        sorted_spans = sorted(spans)
        merged: list[list[int]] = [[sorted_spans[0][0], sorted_spans[0][1]]]
        for start, end in sorted_spans[1:]:
            if start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        for start, end in merged:
            parts.append(raw[start:end])
    return "\n".join(parts)


def _coerce_binary(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return 1.0 if float(value) >= 0.5 else 0.0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "pass"}:
            return 1.0
    return 0.0


def _parse_judge_json(raw: str) -> tuple[float, float, str]:
    text = raw.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return 0.0, 0.0, f"Malformed judge JSON: {raw[:120]}"

    if not isinstance(parsed, dict):
        return 0.0, 0.0, f"Unexpected judge JSON type: {type(parsed).__name__}"

    faithfulness = _coerce_binary(parsed.get("faithfulness", 0))
    relevance = _coerce_binary(parsed.get("answer_relevance", 0))
    reason = str(parsed.get("reason", "")).strip()
    return faithfulness, relevance, reason


def _judge_answer(
    *,
    question: str,
    retrieved: list[tuple[Chunk, float]],
    gold_sentences: list[str],
    answer: str,
    ollama_model: str,
    ollama_url: str,
    llm_config: LLMConfig | None = None,
) -> tuple[float, float, str]:
    excerpts = "\n---\n".join(
        f"[{chunk.source}]\n{chunk.text.strip()}" for chunk, _score in retrieved
    )
    gold_block = "\n".join(f"- {sent}" for sent in gold_sentences[:8]) or "(none provided)"
    judge_prompt = (
        "You are a strict RAG evaluator. Return ONLY valid JSON with keys "
        '"faithfulness" (0 or 1), "answer_relevance" (0 or 1), and "reason" (one short sentence).\n'
        "Scoring rules:\n"
        '- faithfulness = 1 ONLY if every factual claim in Answer is directly supported by Retrieved Excerpts; otherwise 0.\n'
        '- answer_relevance = 1 ONLY if Answer directly addresses the Question and aligns with Gold Evidence; otherwise 0.\n\n'
        f"Question: {question}\n\n"
        f"Gold Evidence:\n{gold_block}\n\n"
        f"Retrieved Excerpts:\n{excerpts}\n\n"
        f"Answer:\n{answer}\n"
    )
    if llm_config is not None and llm_config.provider != "ollama":
        raw, err = call_llm(judge_prompt, llm_config, json_mode=True)
    else:
        cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
        raw, err = call_ollama(judge_prompt, cfg.model, cfg.url, json_mode=True)
    if raw is None:
        raise RuntimeError(err or "LLM judge call failed.")
    return _parse_judge_json(raw)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_eval(
    *,
    eval_dir: Path | None = None,
    dataset: str = DEFAULT_DATASET,
    subset: str = DEFAULT_SUBSET,
    split: str = DEFAULT_SPLIT,
    num_questions: int = DEFAULT_NUM_QUESTIONS,
    chunk_size: int = 400,
    overlap: int = 80,
    top_k: int = 3,
    strategy: str = "hybrid-rerank",
    candidate_k: int = 20,
    transform: str = "none",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
    retrieval_only: bool = False,
    refresh: bool = False,
    crag: bool = False,
    web_search: bool = False,
    self_rag: bool = True,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> EvalSummary:
    """Run standardized RAG evaluation and persist latest_results.json."""
    active_llm_config = resolve_llm_config(
        llm_config,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
    )
    resolved_eval_dir = eval_dir if eval_dir is not None else MemoarConfig.resolve().eval_dir
    metadata, questions = ensure_eval_dataset(
        eval_dir=resolved_eval_dir,
        dataset=dataset,
        subset=subset,
        split=split,
        num_questions=num_questions,
        refresh=refresh,
    )
    num_chunks = ensure_eval_index(
        eval_dir=resolved_eval_dir,
        chunk_size=chunk_size,
        overlap=overlap,
        embedding_model=embedding_model,
        refresh=refresh,
    )

    corpus_dir = resolved_eval_dir / "corpus"
    corpus_texts = {
        path.name: path.read_text(encoding="utf-8") for path in sorted(corpus_dir.glob("*.md"))
    }
    service = QueryService.from_index_dir(resolved_eval_dir / "index")

    results: list[QuestionEvalResult] = []
    total = len(questions)

    for idx, q in enumerate(questions, start=1):
        if on_progress is not None:
            on_progress(idx, total, q.question_id)

        res = None
        if transform != "none" or crag:
            res = service.ask(
                q.question,
                top_k=top_k,
                strategy=strategy,
                candidate_k=candidate_k,
                llm=("none" if retrieval_only else active_llm_config.provider),
                ollama_model=ollama_model,
                ollama_url=ollama_url,
                llm_config=active_llm_config,
                transform=transform,
                crag=crag,
                web_search=web_search,
                self_rag=self_rag,
            )
            retrieved = res.retrieved
        else:
            retrieved = service.retrieve(
                q.question, top_k=top_k, strategy=strategy, candidate_k=candidate_k
            )
        answerable = bool(q.expected_sources)

        doc_recall: float | None = None
        mrr: float | None = None
        evidence_recall: float | None = None

        if answerable:
            expected_set = set(q.expected_sources)
            retrieved_sources = [chunk.source for chunk, _score in retrieved]
            doc_recall = len(set(retrieved_sources) & expected_set) / len(expected_set)

            mrr = 0.0
            for rank, src in enumerate(retrieved_sources, start=1):
                if src in expected_set:
                    mrr = 1.0 / rank
                    break

            norm_covered = _normalize(_covered_text(retrieved, corpus_texts))
            norm_gold = [_normalize(sent) for sent in q.gold_sentences if _normalize(sent)]
            if norm_gold:
                hits = sum(1 for sent in norm_gold if sent in norm_covered)
                evidence_recall = hits / len(norm_gold)
            else:
                evidence_recall = doc_recall

        refused: bool | None = None
        has_citation: bool | None = None
        faithfulness: float | None = None
        answer_relevance: float | None = None
        crag_score: int | None = None
        judge_reason = ""

        if not retrieval_only:
            if res is None:
                res = service.ask(
                    q.question,
                    top_k=top_k,
                    strategy=strategy,
                    candidate_k=candidate_k,
                    llm=active_llm_config.provider,
                    ollama_model=ollama_model,
                    ollama_url=ollama_url,
                    llm_config=active_llm_config,
                )
            if res.llm_answer is None:
                raise RuntimeError(
                    res.llm_error
                    or res.ollama_error
                    or "LLM generation failed. Start Ollama / check external API config or pass --retrieval-only."
                )

            answer = res.llm_answer
            refused = _is_refusal(answer)
            has_citation = bool(_CITATION_PATTERN.search(answer))

            if not answerable:
                if refused:
                    faithfulness, answer_relevance, crag_score = 1.0, 1.0, 0
                    judge_reason = "Correctly refused unanswerable question."
                else:
                    faithfulness, answer_relevance, crag_score = 0.0, 0.0, -1
                    judge_reason = "Answered despite no supporting evidence in dataset."
            elif refused:
                faithfulness, answer_relevance, crag_score = 1.0, 0.0, 0
                judge_reason = "Abstained on an answerable question."
            else:
                faithfulness, answer_relevance, judge_reason = _judge_answer(
                    question=q.question,
                    retrieved=res.retrieved,
                    gold_sentences=q.gold_sentences,
                    answer=answer,
                    ollama_model=ollama_model,
                    ollama_url=ollama_url,
                    llm_config=active_llm_config,
                )
                crag_score = 1 if (faithfulness == 1.0 and answer_relevance == 1.0) else -1

        results.append(
            QuestionEvalResult(
                question_id=q.question_id,
                answerable=answerable,
                doc_recall=doc_recall,
                mrr=mrr,
                evidence_recall=evidence_recall,
                refused=refused,
                has_citation=has_citation,
                faithfulness=faithfulness,
                answer_relevance=answer_relevance,
                crag_score=crag_score,
                judge_reason=judge_reason,
            )
        )

    answerable_results = [r for r in results if r.answerable]
    unanswerable_results = [r for r in results if not r.answerable]

    doc_recall_at_k = _mean([r.doc_recall for r in answerable_results if r.doc_recall is not None])
    mrr_at_k = _mean([r.mrr for r in answerable_results if r.mrr is not None])
    evidence_recall_at_k = _mean(
        [r.evidence_recall for r in answerable_results if r.evidence_recall is not None]
    )

    faithfulness_avg: float | None = None
    relevance_avg: float | None = None
    citation_rate: float | None = None
    neg_rejection_rate: float | None = None
    crag_avg: float | None = None

    if not retrieval_only:
        faithfulness_avg = _mean([r.faithfulness for r in results if r.faithfulness is not None])
        relevance_avg = _mean(
            [r.answer_relevance for r in results if r.answer_relevance is not None]
        )
        cited_candidates = [r for r in answerable_results if r.refused is False]
        citation_rate = _mean([1.0 if r.has_citation else 0.0 for r in cited_candidates])
        neg_rejection_rate = _mean(
            [1.0 if r.refused else 0.0 for r in unanswerable_results]
        )
        crag_avg = _mean([float(r.crag_score) for r in results if r.crag_score is not None])

    results_path = resolved_eval_dir / "latest_results.json"
    summary = EvalSummary(
        dataset=str(metadata["dataset"]),
        subset=str(metadata["subset"]),
        split=str(metadata["split"]),
        num_questions=len(results),
        num_answerable=len(answerable_results),
        num_unanswerable=len(unanswerable_results),
        num_corpus_docs=int(metadata["num_corpus_docs"]),
        num_chunks=num_chunks,
        chunk_size=chunk_size,
        overlap=overlap,
        top_k=top_k,
        strategy=strategy,
        candidate_k=candidate_k,
        embedding_model=embedding_model,
        ollama_model=active_llm_config.model,
        retrieval_only=retrieval_only,
        doc_recall_at_k=doc_recall_at_k,
        mrr_at_k=mrr_at_k,
        evidence_recall_at_k=evidence_recall_at_k,
        faithfulness=faithfulness_avg,
        answer_relevance=relevance_avg,
        citation_rate=citation_rate,
        negative_rejection_rate=neg_rejection_rate,
        crag_score=crag_avg,
        results_path=results_path,
        results=results,
        transform=transform,
    )

    serialized = asdict(summary)
    serialized["results_path"] = str(results_path)
    encoded = json.dumps(serialized, indent=2)
    results_path.write_text(encoded, encoding="utf-8")
    result_slug = f"{strategy}_{transform}" if transform != "none" else strategy
    (resolved_eval_dir / f"results_{result_slug}.json").write_text(encoded, encoding="utf-8")
    return summary


def format_eval_report(summary: EvalSummary) -> str:
    """Render an EvalSummary as a readable terminal benchmark report."""
    lines: list[str] = [
        "\nStandardized RAG Benchmark Report",
        "=" * 78,
        f"Dataset         : {summary.dataset} ({summary.subset} / {summary.split})",
        f"Strategy        : {summary.strategy} (candidate_k={summary.candidate_k}, transform={summary.transform})",
        (
            f"Questions       : {summary.num_questions} "
            f"({summary.num_answerable} answerable, {summary.num_unanswerable} unanswerable)"
        ),
        (
            f"Corpus / Index  : {summary.num_corpus_docs} docs -> {summary.num_chunks} chunks "
            f"(size={summary.chunk_size}, overlap={summary.overlap}, top_k={summary.top_k})"
        ),
        f"Embedding Model : {summary.embedding_model}",
    ]
    if not summary.retrieval_only:
        lines.append(f"Generator/Judge : Ollama ({summary.ollama_model})")

    lines.extend(
        [
            "\nRetrieval Metrics (on answerable questions):",
            f"  Doc Recall@{summary.top_k}      : {summary.doc_recall_at_k:.1%}",
            f"  MRR@{summary.top_k}             : {summary.mrr_at_k:.4f}",
            f"  Evidence Recall@{summary.top_k} : {summary.evidence_recall_at_k:.1%}",
        ]
    )

    if not summary.retrieval_only:
        lines.extend(
            [
                "\nGeneration & Grounding Metrics (LLM-as-a-judge):",
                f"  Faithfulness        : {summary.faithfulness or 0.0:.1%}",
                f"  Answer Relevance    : {summary.answer_relevance or 0.0:.1%}",
                f"  Citation Rate       : {summary.citation_rate or 0.0:.1%}",
                (
                    f"  Negative Rejection  : {summary.negative_rejection_rate or 0.0:.1%}"
                    if summary.num_unanswerable > 0
                    else "  Negative Rejection  : n/a (0 unanswerable questions in slice)"
                ),
                f"  CRAG Score (+1/0/-1): {summary.crag_score or 0.0:+.3f}",
            ]
        )

    lines.extend(
        [
            "\nPer-Question Breakdown:",
            f"  {'ID':<16} {'Type':<12} {'DocRec':>7} {'MRR':>6} {'EvidRec':>8}"
            + ("" if summary.retrieval_only else f" {'Faith':>6} {'Rel':>5} {'Cite':>5} {'CRAG':>5}"),
            "  " + "-" * (54 if summary.retrieval_only else 78),
        ]
    )

    for r in summary.results:
        qtype = "answerable" if r.answerable else "no-evidence"
        doc_rec = f"{r.doc_recall:.0%}" if r.doc_recall is not None else "-"
        mrr = f"{r.mrr:.2f}" if r.mrr is not None else "-"
        evid = f"{r.evidence_recall:.0%}" if r.evidence_recall is not None else "-"
        row_str = f"  {r.question_id:<16} {qtype:<12} {doc_rec:>7} {mrr:>6} {evid:>8}"
        if not summary.retrieval_only:
            faith = f"{r.faithfulness:.0%}" if r.faithfulness is not None else "-"
            rel = f"{r.answer_relevance:.0%}" if r.answer_relevance is not None else "-"
            cite = ("yes" if r.has_citation else "no") if (r.answerable and not r.refused) else "-"
            crag = f"{r.crag_score:+d}" if r.crag_score is not None else "-"
            row_str += f" {faith:>6} {rel:>5} {cite:>5} {crag:>5}"
        lines.append(row_str)

    lines.append(f"\nSaved full JSON results: {summary.results_path}")
    return "\n".join(lines)
