"""Offline unit tests for Agentic RAG orchestration, CLI/Service integration, and citations."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openai

from memoar.config import AgentConfig, MemoarConfig
from memoar.core.agent import (
    extract_db_citations,
    extract_issue_citations,
    run_agentic_rag,
)
from memoar.core.agent_tools import AgentToolkit
from memoar.core.chunking import Chunk
from memoar.core.compare import format_agentic_comparison_report, run_agentic_comparison
from memoar.core.generation import LLMConfig, QueryResult, format_query_result
from memoar.core.retrieval import QueryService
from memoar.core.service import MemoarService
from memoar.core.store import save_index


def _setup_project_fixtures(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "troubleshooting-guide.md").write_text(
        "# Troubleshooting\n\nERR_LEDGER_429 mitigation: run ledgerctl pause-batch.\n",
        encoding="utf-8",
    )
    (docs_dir / "deployment-runbook.md").write_text(
        "# Deployment\n\nRollback triggers: error rate > 1.5% or p99 latency > 350ms.\n",
        encoding="utf-8",
    )

    chunks = [
        Chunk(
            chunk_id="troubleshooting-guide.md::0",
            source="troubleshooting-guide.md",
            start_char=0,
            end_char=65,
            text="ERR_LEDGER_429 mitigation: run ledgerctl pause-batch.",
        ),
        Chunk(
            chunk_id="deployment-runbook.md::0",
            source="deployment-runbook.md",
            start_char=0,
            end_char=68,
            text="Rollback triggers: error rate > 1.5% or p99 latency > 350ms.",
        ),
    ]
    index_dir = tmp_path / "index_project"
    save_index(
        index_dir,
        model="mock-model",
        chunk_size=400,
        overlap=80,
        chunks=chunks,
        embeddings=np.eye(2, dtype=np.float32),
    )

    db_path = tmp_path / "project.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE services (id INTEGER PRIMARY KEY, name TEXT, tier TEXT, sla_target_pct REAL);
            CREATE TABLE metrics_weekly (id INTEGER PRIMARY KEY, service_id INTEGER, week_start TEXT, p99_latency_ms INTEGER, error_rate_pct REAL, uptime_pct REAL);
            INSERT INTO services VALUES (1, 'ledger-worker', 'tier-1', 99.95);
            INSERT INTO services VALUES (2, 'auth-gateway', 'tier-1', 99.95);
            INSERT INTO metrics_weekly VALUES (1, 1, '2026-12-07', 412, 2.45, 99.82);
            INSERT INTO metrics_weekly VALUES (2, 2, '2026-12-07', 310, 0.85, 99.91);
            """
        )
        conn.commit()
    finally:
        conn.close()

    issues_path = tmp_path / "issues.json"
    issues_path.write_text(
        json.dumps(
            [
                {
                    "id": "INC-108",
                    "title": "ERR_LEDGER_429 PgBouncer pool exhaustion",
                    "service": "ledger-worker",
                    "team": "payments",
                    "severity": "P0",
                    "status": "open",
                    "assignee": "Devon Patel",
                    "tags": ["ERR_LEDGER_429"],
                    "summary": "Error rate hit 2.45%.",
                    "root_cause": "Unindexed batch query.",
                    "blocker": "DBA review PR #482.",
                    "linked_doc": "troubleshooting-guide.md",
                }
            ]
        ),
        encoding="utf-8",
    )
    return docs_dir, index_dir, db_path, issues_path


def test_agent_react_json_multi_hop_and_citations(tmp_path: Path) -> None:
    _docs_dir, _index_dir, db_path, issues_path = _setup_project_fixtures(tmp_path)
    chunk = Chunk(
        chunk_id="troubleshooting-guide.md::0",
        source="troubleshooting-guide.md",
        start_char=0,
        end_char=53,
        text="ERR_LEDGER_429 mitigation: run ledgerctl pause-batch.",
    )
    toolkit = AgentToolkit(
        retrieve_fn=lambda q, k: [(chunk, 0.9)],
        sqlite_path=db_path,
        issues_path=issues_path,
        web_search_provider="none",
    )

    responses = iter(
        [
            json.dumps(
                {
                    "thought": "Check SQLite metrics for highest error rate.",
                    "action": "tool_call",
                    "tool": "sql_query",
                    "arguments": {
                        "sql": "SELECT s.name, m.error_rate_pct FROM services s JOIN metrics_weekly m ON s.id = m.service_id ORDER BY m.error_rate_pct DESC LIMIT 1"
                    },
                }
            ),
            json.dumps(
                {
                    "thought": "Look up open issues for ledger-worker.",
                    "action": "tool_call",
                    "tool": "issue_lookup",
                    "arguments": {"service": "ledger-worker", "status": "open"},
                }
            ),
            json.dumps(
                {
                    "thought": "Search runbooks for ERR_LEDGER_429 mitigation.",
                    "action": "tool_call",
                    "tool": "vector_search",
                    "arguments": {"query": "ERR_LEDGER_429 mitigation"},
                }
            ),
            json.dumps(
                {
                    "thought": "Combine all three observations.",
                    "action": "final_answer",
                    "answer": (
                        "ledger-worker had the highest error rate at 2.45% [db:sqlite], "
                        "has open P0 issue [issue:INC-108], and can be mitigated with "
                        "ledgerctl pause-batch [troubleshooting-guide.md]."
                    ),
                }
            ),
        ]
    )

    chunks, _prompt, answer, err, trace = run_agentic_rag(
        "Which service had the highest error rate, what open issues exist, and how to mitigate?",
        toolkit,
        llm_config=LLMConfig(provider="ollama", model="phi4-mini"),
        llm_fn=lambda p, c, jm: (next(responses), None),
    )

    assert err is None
    assert answer is not None
    assert trace.tools_used == ["sql_query", "issue_lookup", "vector_search"]
    assert trace.total_steps == 4
    assert trace.stopped_reason == "final_answer"
    assert len(chunks) == 1
    assert extract_db_citations(answer) == ["db:sqlite"]
    assert extract_issue_citations(answer) == ["issue:INC-108"]


def test_agent_duplicate_guard_and_max_steps_synthesis(tmp_path: Path) -> None:
    _docs_dir, _index_dir, db_path, issues_path = _setup_project_fixtures(tmp_path)
    toolkit = AgentToolkit(
        retrieve_fn=lambda q, k: [],
        sqlite_path=db_path,
        issues_path=issues_path,
        web_search_provider="none",
    )

    calls: list[bool] = []

    def _mock_llm(_prompt: str, _cfg: LLMConfig, json_mode: bool) -> tuple[str | None, str | None]:
        calls.append(json_mode)
        if json_mode:
            return (
                json.dumps(
                    {
                        "thought": "Lookup open issues",
                        "action": "tool_call",
                        "tool": "issue_lookup",
                        "arguments": {"status": "open"},
                    }
                ),
                None,
            )
        return "Synthesized after max_steps [issue:INC-108].", None

    _chunks, _prompt, answer, err, trace = run_agentic_rag(
        "Open issues?",
        toolkit,
        llm_config=LLMConfig(provider="ollama", model="phi4-mini"),
        max_steps=2,
        llm_fn=_mock_llm,
    )

    assert err is None
    assert answer == "Synthesized after max_steps [issue:INC-108]."
    assert trace.stopped_reason == "max_steps"
    assert trace.steps[1].tool_calls[0].ok is False
    assert "Duplicate" in trace.steps[1].tool_calls[0].error


def test_agent_openai_native_tool_calling_and_fallback(tmp_path: Path) -> None:
    _docs_dir, _index_dir, db_path, issues_path = _setup_project_fixtures(tmp_path)
    toolkit = AgentToolkit(
        retrieve_fn=lambda q, k: [],
        sqlite_path=db_path,
        issues_path=issues_path,
        web_search_provider="none",
    )

    # 1) Native OpenAI tool calling
    class _FakeCompletions:
        def __init__(self) -> None:
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                tc = SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(
                        name="issue_lookup",
                        arguments=json.dumps({"issue_id": "INC-108"}),
                    ),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="INC-108 is P0 open [issue:INC-108].",
                            tool_calls=[],
                        )
                    )
                ]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    _chunks, _prompt, answer, err, trace = run_agentic_rag(
        "Status of INC-108?",
        toolkit,
        llm_config=LLMConfig(provider="openai", model="qwen4-35b-a3b-compact", url="http://localhost:8080/v1"),
        openai_client=fake_client,
    )
    assert err is None
    assert "INC-108" in (answer or "")
    assert trace.mode == "openai_tools"
    assert trace.tools_used == ["issue_lookup"]

    # 2) Unsupported tools= HTTP 400 falls back to react_json
    class _FakeBadRequest(openai.APIStatusError):
        def __init__(self) -> None:
            Exception.__init__(self, "tools not supported")
            self.status_code = 400

    class _UnsupportedToolsCompletions:
        def create(self, **kwargs):
            raise _FakeBadRequest()

    bad_client = SimpleNamespace(chat=SimpleNamespace(completions=_UnsupportedToolsCompletions()))
    _c2, _p2, ans2, err2, trace2 = run_agentic_rag(
        "Status?",
        toolkit,
        llm_config=LLMConfig(provider="openai", model="qwen4-35b-a3b-compact", url="http://localhost:8080/v1"),
        openai_client=bad_client,
        llm_fn=None,
    )
    # Since llm_fn is None, it calls call_llm which won't reach localhost:8080 in offline test,
    # OR we can test unsupported flag directly; verify mode switched to react_json!
    assert trace2.mode == "react_json"
    assert ans2 is None or err2 is not None or trace2.stopped_reason in {"llm_error", "final_answer"}


def test_agent_offline_heuristic_and_service_integration(tmp_path: Path, monkeypatch) -> None:
    docs_dir, index_dir, db_path, issues_path = _setup_project_fixtures(tmp_path)
    cfg_path = tmp_path / "memoar.project.json"
    cfg_path.write_text(
        json.dumps(
            {
                "paths": {"data_dir": str(docs_dir), "index_dir": str(index_dir)},
                "agent": {
                    "enabled": True,
                    "max_steps": 4,
                    "sqlite_path": str(db_path),
                    "issues_path": str(issues_path),
                    "web_search_enabled": False,
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = MemoarConfig.resolve(config_path=cfg_path)
    service = MemoarService(config=cfg)

    # Avoid loading real SentenceTransformer in offline test
    monkeypatch.setattr(
        service,
        "_build_query_service",
        lambda need_embedder=True: QueryService(
            chunks=[
                Chunk(
                    chunk_id="troubleshooting-guide.md::0",
                    source="troubleshooting-guide.md",
                    start_char=0,
                    end_char=53,
                    text="ERR_LEDGER_429 mitigation: run ledgerctl pause-batch.",
                )
            ],
            embeddings=np.ones((1, 2), dtype=np.float32),
            embedder=None,
        ),
    )

    status = service.index_status()
    assert status["agent_sources"]["enabled"] is True
    assert status["agent_sources"]["sqlite_ready"] is True
    assert status["agent_sources"]["issues_ready"] is True

    res = service.ask("What open P0 issues exist and what is the SLA metric?", strategy="bm25", llm="none")
    assert res["agent"] is not None
    assert res["agent"]["fallback_used"] is True
    assert "issue_lookup" in res["agent"]["tools_used"]
    assert "sql_query" in res["agent"]["tools_used"]


def test_format_query_result_and_compare_agentic(tmp_path: Path, monkeypatch) -> None:
    _docs_dir, index_dir, db_path, issues_path = _setup_project_fixtures(tmp_path)

    fake_qs = QueryService(
        chunks=[
            Chunk(
                chunk_id="deployment-runbook.md::0",
                source="deployment-runbook.md",
                start_char=0,
                end_char=60,
                text="Rollback triggers: error rate > 1.5% or p99 latency > 350ms.",
            )
        ],
        embeddings=np.ones((1, 2), dtype=np.float32),
        embedder=None,
    )
    monkeypatch.setattr("memoar.core.compare.QueryService.from_index_dir", lambda _dir: fake_qs)
    monkeypatch.setattr(
        "memoar.core.retrieval.call_ollama",
        lambda prompt, model, url: ("1.5% and 350ms [deployment-runbook.md]", None),
    )

    def _mock_agent_llm(prompt: str, _cfg: LLMConfig, json_mode: bool) -> tuple[str | None, str | None]:
        if json_mode:
            return (
                json.dumps(
                    {
                        "thought": "Answer directly",
                        "action": "final_answer",
                        "answer": "ledger-worker [issue:INC-108] pause-batch 1.5% 350ms auth-gateway INC-107",
                    }
                ),
                None,
            )
        return "ok", None

    # Use bm25 + mocked agent_llm_fn and mocked call_llm for baseline
    report = run_agentic_comparison(
        index_dir=index_dir,
        sqlite_path=db_path,
        issues_path=issues_path,
        strategy="bm25",
        top_k=2,
        web_search=False,
        agent_config=AgentConfig(enabled=True, native_tool_calling=False, web_search_enabled=False),
        llm_config=LLMConfig(provider="ollama", model="phi4-mini"),
        agent_llm_fn=_mock_agent_llm,
        cases=[("Rollback triggers?", [], ["1.5%", "350ms"])],
    )
    formatted = format_agentic_comparison_report(report)
    assert "Agentic RAG (Multi-Source Project Assistant) Comparison" in formatted
    assert report.agent_avg_fact_recall == 1.0

    # format_query_result with AgentTrace
    from memoar.core.agent import AgentStep, AgentTrace, ToolCallRecord

    trace = AgentTrace(
        steps=[
            AgentStep(
                step=1,
                thought="Check DB",
                action="tool_call",
                tool_calls=[
                    ToolCallRecord(
                        step=1,
                        tool_name="sql_query",
                        arguments={"sql": "SELECT 1"},
                        ok=True,
                        observation_preview="1 row",
                        citations=["db:sqlite"],
                    )
                ],
            )
        ],
        tools_used=["sql_query"],
        total_steps=1,
        stopped_reason="final_answer",
        mode="react_json",
    )
    rendered = format_query_result(
        QueryResult(
            question="q",
            retrieved=[],
            prompt="p",
            llm_answer="done [db:sqlite]",
            ollama_error=None,
            agent_trace=trace,
        ),
        llm="ollama",
        ollama_model="phi4-mini",
        show_prompt=False,
    )
    assert "Agentic RAG [mode=react_json, steps=1, stopped=final_answer, tools=sql_query]" in rendered
    assert "sql_query" in rendered
