"""Offline unit tests for Corrective RAG (CRAG) and Self-RAG."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from memoar.config import CorrectiveConfig, MemoarConfig
from memoar.core.chunking import Chunk
from memoar.core.compare import run_corrective_comparison
from memoar.core.corrective import (
    ChunkGrade,
    decide_crag_action,
    grade_chunks,
    rewrite_corrective_query,
    verify_answer_grounding,
)
from memoar.core.generation import format_query_result
from memoar.core.retrieval import QueryService
from memoar.core.service import MemoarService
from memoar.core.store import save_index
from memoar.core.web_search import WebSearchResult


class _FakeEmbedder:
    model_name = "fake-embedder"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_query(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        lowered = text.lower()
        vec = np.array(
            [
                1.0 if "gateway" in lowered or "4012" in lowered or "spiffe" in lowered else 0.05,
                1.0 if "pgbouncer" in lowered or "transaction" in lowered else 0.05,
                1.0 if "pydantic" in lowered or "2022" in lowered else 0.05,
                0.2,
            ],
            dtype=np.float32,
        )
        return vec / np.linalg.norm(vec)


def _sample_chunks() -> tuple[list[Chunk], np.ndarray]:
    chunks = [
        Chunk(
            chunk_id="internal-gateway-auth.md#0",
            source="internal-gateway-auth.md",
            text="ERR_GATEWAY_4012 means the SPIFFE SVID expired. Restart spire-agent DaemonSet.",
            start_char=0,
            end_char=120,
            metadata={"last_updated": "2026-10-15"},
        ),
        Chunk(
            chunk_id="pgbouncer-session-pooling.md#0",
            source="pgbouncer-session-pooling.md",
            text="PgBouncer pool_mode = transaction disables prepared statements. Use port 5433 for migrations.",
            start_char=0,
            end_char=120,
            metadata={"last_updated": "2026-09-20"},
        ),
        Chunk(
            chunk_id="pydantic-v1-migration-notes.md#0",
            source="pydantic-v1-migration-notes.md",
            text="Pydantic v1 uses model.dict() and @validator.",
            start_char=0,
            end_char=120,
            metadata={"last_updated": "2022-09-01"},
        ),
    ]
    embedder = _FakeEmbedder()
    matrix = embedder.embed_texts([c.text for c in chunks])
    return chunks, matrix


def test_grade_chunks_parses_json_and_heuristic_fallback(monkeypatch) -> None:
    chunks, _ = _sample_chunks()
    retrieved = [(chunks[0], 0.91), (chunks[2], 0.12)]

    # Heuristic fallback when llm_enabled=False
    h_grades, fallback = grade_chunks("ERR_GATEWAY_4012", retrieved, llm_enabled=False)
    assert fallback is True
    assert h_grades[0].verdict == "relevant"
    assert h_grades[1].verdict == "irrelevant"

    # LLM JSON grading
    def _fake_call_llm(*_args: object, **_kwargs: object) -> tuple[str, None]:
        return (
            json.dumps(
                {
                    "grades": [
                        {
                            "index": 1,
                            "verdict": "relevant",
                            "score": 0.95,
                            "outdated": False,
                            "reason": "Direct match on ERR_GATEWAY_4012",
                        },
                        {
                            "index": 2,
                            "verdict": "irrelevant",
                            "score": 0.1,
                            "outdated": True,
                            "reason": "Legacy 2022 Pydantic v1 doc",
                        },
                    ]
                }
            ),
            None,
        )

    monkeypatch.setattr("memoar.core.corrective.call_llm", _fake_call_llm)
    grades, used_fb = grade_chunks(
        "What does ERR_GATEWAY_4012 mean?",
        retrieved,
        reference_date=date(2026, 12, 10),
    )
    assert used_fb is False
    assert grades[0].verdict == "relevant"
    assert grades[1].outdated is True


def test_decide_crag_action_routes() -> None:
    assert decide_crag_action([]) == "incorrect"
    assert (
        decide_crag_action(
            [ChunkGrade("a#0", "a.md", "relevant", 0.85, outdated=False)]
        )
        == "correct"
    )
    assert (
        decide_crag_action(
            [ChunkGrade("a#0", "a.md", "ambiguous", 0.45, outdated=False)]
        )
        == "ambiguous"
    )
    assert (
        decide_crag_action(
            [ChunkGrade("a#0", "a.md", "relevant", 0.9, outdated=True)]
        )
        == "incorrect"
    )


def test_query_service_crag_correct_and_self_rag_revision(monkeypatch) -> None:
    chunks, matrix = _sample_chunks()
    qs = QueryService(chunks=chunks, embeddings=matrix, embedder=_FakeEmbedder())

    calls: list[str] = []

    def _fake_call_llm(prompt: str, *_args: object, **_kwargs: object) -> tuple[str, None]:
        if "strict retrieval grader" in prompt:
            calls.append("grade")
            return (
                json.dumps(
                    {
                        "grades": [
                            {"index": 1, "verdict": "relevant", "score": 0.94, "outdated": False, "reason": "exact match"},
                            {"index": 2, "verdict": "irrelevant", "score": 0.1, "outdated": False, "reason": "off-topic"},
                        ]
                    }
                ),
                None,
            )
        if "Self-RAG grounding" in prompt:
            calls.append("self_rag")
            if "SELF-CORRECTION" not in prompt and calls.count("self_rag") == 1:
                return (
                    json.dumps(
                        {
                            "support_verdict": "unsupported",
                            "utility_verdict": "useful",
                            "unsupported_claims": ["Restart Kubernetes cluster"],
                            "reason": "Draft invented cluster restart.",
                        }
                    ),
                    None,
                )
            return (
                json.dumps(
                    {
                        "support_verdict": "fully_supported",
                        "utility_verdict": "useful",
                        "unsupported_claims": [],
                        "reason": "All claims grounded.",
                    }
                ),
                None,
            )
        if "SELF-CORRECTION FEEDBACK" in prompt:
            calls.append("revise")
            return "Restart spire-agent DaemonSet [internal-gateway-auth.md].", None
        calls.append("draft")
        return "Restart the entire Kubernetes cluster and spire-agent [internal-gateway-auth.md].", None

    monkeypatch.setattr("memoar.core.corrective.call_llm", _fake_call_llm)

    res = qs.ask(
        "What does ERR_GATEWAY_4012 mean?",
        top_k=2,
        strategy="naive",
        crag=True,
        web_search=False,
        self_rag=True,
    )
    assert res.corrective_trace is not None
    assert res.corrective_trace.initial_decision == "correct"
    assert res.corrective_trace.final_action == "correct"
    assert len(res.retrieved) == 1
    assert res.retrieved[0][0].source == "internal-gateway-auth.md"
    assert res.llm_answer == "Restart spire-agent DaemonSet [internal-gateway-auth.md]."
    assert len(res.corrective_trace.self_rag_checks) == 2
    assert res.corrective_trace.self_rag_checks[-1].revised is True

    formatted = format_query_result(
        res, llm="auto", ollama_model="phi4-mini", show_prompt=False
    )
    assert "CRAG Decision: correct -> action=correct" in formatted
    assert "Self-RAG Check [revised]: support=fully_supported" in formatted


def test_query_service_crag_local_rewrite_and_web_fallback(monkeypatch) -> None:
    chunks, matrix = _sample_chunks()
    qs = QueryService(chunks=chunks, embeddings=matrix, embedder=_FakeEmbedder())

    # 1) Ambiguous -> local_rewrite succeeds without web search
    grade_round = {"n": 0}

    def _fake_llm_rewrite(prompt: str, *_args: object, **_kwargs: object) -> tuple[str, None]:
        if "strict retrieval grader" in prompt:
            grade_round["n"] += 1
            if grade_round["n"] == 1:
                return (
                    json.dumps(
                        {
                            "grades": [
                                {"index": 1, "verdict": "ambiguous", "score": 0.45, "outdated": False, "reason": "partial"},
                            ]
                        }
                    ),
                    None,
                )
            return (
                json.dumps(
                    {
                        "grades": [
                            {"index": 1, "verdict": "relevant", "score": 0.92, "outdated": False, "reason": "pgbouncer match"},
                        ]
                    }
                ),
                None,
            )
        if "Rewritten Query:" in prompt:
            return "pgbouncer transaction pooling prepared statements", None
        if "Self-RAG grounding" in prompt:
            return (
                json.dumps(
                    {
                        "support_verdict": "fully_supported",
                        "utility_verdict": "useful",
                        "unsupported_claims": [],
                        "reason": "Grounded.",
                    }
                ),
                None,
            )
        return "Use port 5433 for migrations [pgbouncer-session-pooling.md].", None

    monkeypatch.setattr("memoar.core.corrective.call_llm", _fake_llm_rewrite)
    web_called = {"count": 0}

    def _mock_web(q: str, max_results: int) -> tuple[list[WebSearchResult], None]:
        web_called["count"] += 1
        return (
            [WebSearchResult("HTTP/3 QUIC", "https://example.com/quic", "QUIC 0-RTT sends early data.", "duckduckgo")],
            None,
        )

    res_rw = qs.ask(
        "Why do migrations hang with prepared statements?",
        top_k=1,
        strategy="naive",
        crag=True,
        web_search=True,
        self_rag=True,
        web_search_fn=_mock_web,
    )
    assert res_rw.corrective_trace is not None
    assert res_rw.corrective_trace.final_action == "local_rewrite"
    assert res_rw.corrective_trace.rewritten_query == "pgbouncer transaction pooling prepared statements"
    assert web_called["count"] == 0

    # 2) Outdated / incorrect -> web_fallback
    def _fake_llm_web(prompt: str, *_args: object, **_kwargs: object) -> tuple[str, None]:
        if "strict retrieval grader" in prompt:
            return (
                json.dumps(
                    {
                        "grades": [
                            {"index": 1, "verdict": "irrelevant", "score": 0.1, "outdated": True, "reason": "outdated 2022 doc"},
                        ]
                    }
                ),
                None,
            )
        if "Rewritten Query:" in prompt:
            return "HTTP/3 QUIC 0-RTT connection resumption", None
        if "Self-RAG grounding" in prompt:
            return (
                json.dumps(
                    {
                        "support_verdict": "fully_supported",
                        "utility_verdict": "useful",
                        "unsupported_claims": [],
                        "reason": "Grounded in web:1.",
                    }
                ),
                None,
            )
        return "QUIC 0-RTT sends early data using cached tickets [web:1].", None

    monkeypatch.setattr("memoar.core.corrective.call_llm", _fake_llm_web)
    res_web = qs.ask(
        "How does HTTP/3 QUIC 0-RTT work?",
        top_k=1,
        strategy="naive",
        crag=True,
        web_search=True,
        self_rag=True,
        web_search_fn=_mock_web,
    )
    assert res_web.corrective_trace is not None
    assert res_web.corrective_trace.final_action == "web_fallback"
    assert web_called["count"] == 1
    assert len(res_web.corrective_trace.web_results) == 1
    assert "[web:1]" in (res_web.llm_answer or "")


def test_memoar_service_ask_crag_and_compare_corrective(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "tech_docs"
    index_dir = tmp_path / "index_tech"
    data_dir.mkdir()
    chunks = [
        Chunk(
            chunk_id="internal-gateway-auth.md#0",
            source="internal-gateway-auth.md",
            text="ERR_GATEWAY_4012 requires restarting spire-agent.",
            start_char=0,
            end_char=50,
            metadata={"last_updated": "2026-10-15"},
        )
    ]
    embedder = _FakeEmbedder()
    save_index(
        index_dir,
        model=embedder.model_name,
        chunk_size=400,
        overlap=80,
        chunks=chunks,
        embeddings=embedder.embed_texts([c.text for c in chunks]),
    )

    cfg_path = tmp_path / "memoar.json"
    cfg_path.write_text(
        json.dumps(
            {
                "paths": {"data_dir": str(data_dir), "index_dir": str(index_dir)},
                "models": {"llm_provider": "ollama"},
            }
        ),
        encoding="utf-8",
    )
    cfg = MemoarConfig.resolve(config_path=cfg_path)
    svc = MemoarService(config=cfg)
    monkeypatch.setattr(svc, "_get_embedder", lambda *_a, **_kw: _FakeEmbedder())
    monkeypatch.setattr(
        "memoar.core.corrective.call_llm",
        lambda prompt, *_a, **_kw: (
            json.dumps(
                {
                    "grades": [
                        {"index": 1, "verdict": "relevant", "score": 0.9, "outdated": False, "reason": "match"}
                    ]
                }
            )
            if "strict retrieval grader" in prompt
            else (
                json.dumps(
                    {
                        "support_verdict": "fully_supported",
                        "utility_verdict": "useful",
                        "unsupported_claims": [],
                        "reason": "ok",
                    }
                )
                if "Self-RAG grounding" in prompt
                else "Restart spire-agent [internal-gateway-auth.md]."
            ),
            None,
        ),
    )

    out = svc.ask(
        "What does ERR_GATEWAY_4012 mean?",
        strategy="naive",
        top_k=1,
        crag=True,
        web_search=False,
        self_rag=True,
    )
    assert out["crag"] is not None
    assert out["crag"]["final_action"] == "correct"
    assert out["citations"] == ["internal-gateway-auth.md"]

    # Also test rewrite_corrective_query & verify_answer_grounding offline fallbacks
    assert rewrite_corrective_query("test query", [], llm_enabled=False) == "test query"
    chk = verify_answer_grounding("q", "a", [], [], llm_enabled=False)
    assert chk.support_verdict == "fully_supported"

    # Compare corrective with mocked QueryService.from_index_dir
    qs = QueryService(
        chunks=svc._ensure_index_loaded().chunks,
        embeddings=svc._ensure_index_loaded().embeddings,
        embedder=_FakeEmbedder(),
    )
    monkeypatch.setattr("memoar.core.compare.QueryService.from_index_dir", lambda *_a, **_kw: qs)
    report = run_corrective_comparison(
        index_dir=index_dir,
        strategy="naive",
        top_k=1,
        web_search=False,
        corrective_config=CorrectiveConfig(enabled=True, web_search_enabled=False),
        cases=[("What does ERR_GATEWAY_4012 mean?", "correct", ["internal-gateway-auth.md"])],
    )
    assert report.crag_route_accuracy == 1.0
    assert report.self_rag_supported_rate == 1.0
