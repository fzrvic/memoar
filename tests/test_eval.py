"""Unit tests for eval.py classes, metric helpers, dataset caching, and run_eval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from memoar.core.chunking import Chunk
from memoar.core.eval import (
    EvalQuestion,
    _coerce_binary,
    _covered_text,
    _is_refusal,
    _parse_judge_json,
    ensure_eval_dataset,
    format_eval_report,
    run_eval,
)
from memoar.core.retrieval import QueryService
from memoar.core.store import save_index


def test_eval_question_roundtrip_and_helpers() -> None:
    q = EvalQuestion(
        question_id="q1",
        question="How do I reload?",
        expected_sources=["doc_000.md"],
        gold_sentences=["Run nginx -s reload."],
    )
    assert EvalQuestion.from_dict(q.to_dict()) == q

    assert _is_refusal("I don't have enough information in the notes.") is True
    assert _is_refusal("Run nginx -s reload [doc_000.md].") is False

    assert _coerce_binary(True) == 1.0
    assert _coerce_binary(0.6) == 1.0
    assert _coerce_binary("yes") == 1.0
    assert _coerce_binary("no") == 0.0

    assert _parse_judge_json('Result: {"faithfulness": 1, "answer_relevance": "true", "reason": "ok"}') == (
        1.0,
        1.0,
        "ok",
    )
    f, r, reason = _parse_judge_json("not json")
    assert f == 0.0 and r == 0.0 and "Malformed judge JSON" in reason

    f2, r2, reason2 = _parse_judge_json("[1, 2]")
    assert f2 == 0.0 and r2 == 0.0 and "Unexpected judge JSON type" in reason2


def test_covered_text_merges_overlapping_spans() -> None:
    corpus = {"doc_000.md": "0123456789ABCDEF"}
    retrieved = [
        (Chunk("doc_000.md::0", "doc_000.md", "012345", 0, 6), 1.0),
        (Chunk("doc_000.md::1", "doc_000.md", "456789", 4, 10), 0.9),
        (Chunk("doc_000.md::2", "doc_000.md", "CDEF", 12, 16), 0.8),
    ]
    covered = _covered_text(retrieved, corpus)
    assert covered == "0123456789\nCDEF"


def test_ensure_eval_dataset_deduplicates_and_uses_cache(monkeypatch, tmp_path: Path) -> None:
    fetch_calls = 0

    def _fake_fetch(**kwargs):
        nonlocal fetch_calls
        fetch_calls += 1
        return [
            {
                "id": "q1",
                "question": "How to reload?",
                "documents": ["Reload nginx gracefully.", "Duplicate doc"],
                "documents_sentences": [
                    [["s0", "Reload nginx gracefully."]],
                    [["s1", "Duplicate doc"]],
                ],
                "all_relevant_sentence_keys": ["s0"],
            },
            {
                "id": "q2",
                "question": "Unanswerable?",
                "documents": ["Reload nginx gracefully."],  # duplicate of doc_000.md
                "documents_sentences": [[["s0", "Reload nginx gracefully."]]],
                "all_relevant_sentence_keys": [],
            },
        ]

    monkeypatch.setattr("memoar.core.eval._fetch_hf_rows", _fake_fetch)
    meta, questions = ensure_eval_dataset(eval_dir=tmp_path, num_questions=2)
    assert fetch_calls == 1
    assert meta["num_corpus_docs"] == 2
    assert len(questions) == 2
    assert questions[0].expected_sources == ["doc_000.md"]
    assert questions[1].expected_sources == []

    # Second call with matching params hits disk cache without fetching
    meta2, questions2 = ensure_eval_dataset(eval_dir=tmp_path, num_questions=2)
    assert fetch_calls == 1
    assert len(questions2) == 2
    assert meta2["num_corpus_docs"] == 2


def test_run_eval_retrieval_only_and_judged_offline(monkeypatch, tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    corpus_dir = eval_dir / "corpus"
    index_dir = eval_dir / "index"
    corpus_dir.mkdir(parents=True)
    doc0 = "Reload nginx gracefully without dropping traffic."
    (corpus_dir / "doc_000.md").write_text(doc0, encoding="utf-8")

    benchmark = {
        "dataset": "ds",
        "subset": "sub",
        "split": "test",
        "num_questions": 2,
        "num_corpus_docs": 1,
        "questions": [
            {
                "question_id": "q1",
                "question": "How do I reload nginx?",
                "expected_sources": ["doc_000.md"],
                "gold_sentences": ["Reload nginx gracefully"],
            },
            {
                "question_id": "q2",
                "question": "What is the secret password?",
                "expected_sources": [],
                "gold_sentences": [],
            },
        ],
    }
    (eval_dir / "benchmark.json").write_text(json.dumps(benchmark), encoding="utf-8")

    chunks = [Chunk("doc_000.md::0", "doc_000.md", doc0, 0, len(doc0))]
    save_index(
        index_dir,
        model="fake-embed",
        chunk_size=400,
        overlap=80,
        chunks=chunks,
        embeddings=np.ones((1, 4), dtype=np.float32),
    )

    monkeypatch.setattr(
        "memoar.core.eval.QueryService.from_index_dir",
        classmethod(lambda cls, *_a, **_kw: QueryService(chunks=chunks, embeddings=np.ones((1, 4), dtype=np.float32))),
    )

    summary = run_eval(
        eval_dir=eval_dir,
        dataset="ds",
        subset="sub",
        split="test",
        num_questions=2,
        strategy="bm25",
        embedding_model="fake-embed",
        retrieval_only=True,
    )
    assert summary.doc_recall_at_k == 1.0
    assert summary.mrr_at_k == 1.0
    assert summary.evidence_recall_at_k == 1.0
    assert summary.retrieval_only is True
    assert (eval_dir / "latest_results.json").is_file()

    # Now test full generation + judge path with mocked Ollama
    def _fake_ask(self, question, **kwargs):
        if "secret" in question:
            ans = "I don't have enough information in the indexed notes to answer that."
        else:
            ans = "Reload nginx gracefully [doc_000.md]."
        return type(
            "Res",
            (),
            {
                "retrieved": [(chunks[0], 1.0)],
                "llm_answer": ans,
                "ollama_error": None,
            },
        )()

    monkeypatch.setattr("memoar.core.eval.QueryService.ask", _fake_ask)
    monkeypatch.setattr(
        "memoar.core.eval._judge_answer",
        lambda **kwargs: (1.0, 1.0, "grounded"),
    )

    judged = run_eval(
        eval_dir=eval_dir,
        dataset="ds",
        subset="sub",
        split="test",
        num_questions=2,
        strategy="bm25",
        embedding_model="fake-embed",
        retrieval_only=False,
    )
    assert judged.faithfulness == 1.0
    assert judged.answer_relevance == 1.0
    assert judged.citation_rate == 1.0
    assert judged.negative_rejection_rate == 1.0
    assert judged.crag_score == 0.5

    report = format_eval_report(judged)
    assert "Doc Recall@3" in report
    assert "CRAG Score" in report
