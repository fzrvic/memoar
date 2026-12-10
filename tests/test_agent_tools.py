"""Offline unit tests for Agentic RAG multi-source retrieval tools."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from memoar.core.agent_tools import (
    AgentToolkit,
    execute_issue_lookup,
    execute_sql_query,
    introspect_sqlite_schema,
    validate_read_only_sql,
)
from memoar.core.chunking import Chunk
from memoar.core.web_search import WebSearchResult


def _create_sample_db(db_path: Path) -> Path:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE services (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                tier TEXT NOT NULL,
                uptime_pct REAL NOT NULL
            );
            INSERT INTO services VALUES (1, 'checkout-api', 'tier-1', 99.97);
            INSERT INTO services VALUES (2, 'ledger-worker', 'tier-1', 99.82);
            INSERT INTO services VALUES (3, 'webhook-dispatcher', 'tier-2', 99.92);
            """
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def _create_sample_issues(issues_path: Path) -> Path:
    issues = [
        {
            "id": "INC-107",
            "title": "Apple Pay timeout retry",
            "service": "checkout-api",
            "team": "checkout",
            "severity": "P1",
            "status": "open",
            "assignee": "Maya Lin",
            "tags": ["apple-pay", "idempotency"],
            "summary": "Duplicate pending intents on timeout.",
            "root_cause": "SDK regenerated UUID.",
            "blocker": "Waiting for iOS SDK v4.2.1.",
            "linked_doc": "architecture-overview.md",
        },
        {
            "id": "INC-108",
            "title": "ERR_LEDGER_429 pool exhaustion",
            "service": "ledger-worker",
            "team": "payments",
            "severity": "P0",
            "status": "open",
            "assignee": "Devon Patel",
            "tags": ["ERR_LEDGER_429", "pgbouncer"],
            "summary": "Error rate hit 2.45%.",
            "root_cause": "Unindexed batch query.",
            "blocker": "DBA review of PR #482.",
            "linked_doc": "troubleshooting-guide.md",
        },
        {
            "id": "INC-103",
            "title": "Stale JWKS cache",
            "service": "auth-gateway",
            "team": "platform",
            "severity": "P1",
            "status": "resolved",
            "assignee": "Sofia Reyes",
            "tags": ["ERR_AUTH_301"],
            "summary": "401 after key rotation.",
            "root_cause": "TTL too long.",
            "blocker": None,
            "linked_doc": "troubleshooting-guide.md",
        },
    ]
    issues_path.write_text(json.dumps(issues), encoding="utf-8")
    return issues_path


def test_sqlite_schema_introspection_and_readonly_queries(tmp_path: Path) -> None:
    db_path = _create_sample_db(tmp_path / "project.db")

    schema = introspect_sqlite_schema(db_path)
    assert "services (3 rows)" in schema
    assert "uptime_pct (REAL)" in schema

    obs = execute_sql_query(
        db_path,
        "SELECT name, uptime_pct FROM services WHERE tier = 'tier-1' ORDER BY uptime_pct ASC;",
    )
    assert obs.ok is True
    assert obs.citations == ["db:sqlite"]
    assert len(obs.data) == 2
    assert obs.data[0]["name"] == "ledger-worker"

    # Row cap truncation
    capped = execute_sql_query(db_path, "SELECT name FROM services ORDER BY id", max_rows=2)
    assert capped.ok is True
    assert len(capped.data) == 2
    assert "truncated" in capped.summary


def test_sqlite_blocks_mutations_and_multi_statement(tmp_path: Path) -> None:
    db_path = _create_sample_db(tmp_path / "project.db")

    for bad_sql in (
        "",
        "   ",
        "DROP TABLE services",
        "INSERT INTO services VALUES (4, 'x', 'tier-1', 99.0)",
        "UPDATE services SET uptime_pct = 100.0",
        "DELETE FROM services",
        "PRAGMA journal_mode=WAL",
        "SELECT * FROM services; DROP TABLE services",
    ):
        with pytest.raises(ValueError):
            validate_read_only_sql(bad_sql)
        obs = execute_sql_query(db_path, bad_sql)
        assert obs.ok is False
        assert obs.error is not None

    # WITH CTE is allowed
    cte_obs = execute_sql_query(
        db_path,
        "WITH t1 AS (SELECT name FROM services WHERE tier = 'tier-1') SELECT * FROM t1",
    )
    assert cte_obs.ok is True
    assert len(cte_obs.data) == 2


def test_issue_lookup_filters_and_error_handling(tmp_path: Path) -> None:
    issues_path = _create_sample_issues(tmp_path / "issues.json")

    obs_open = execute_issue_lookup(issues_path, status="open", severity="P0")
    assert obs_open.ok is True
    assert obs_open.citations == ["issue:INC-108"]
    assert len(obs_open.data) == 1

    obs_kw = execute_issue_lookup(issues_path, query="pgbouncer")
    assert obs_kw.ok is True
    assert obs_kw.data[0]["id"] == "INC-108"

    obs_tag = execute_issue_lookup(issues_path, tag="apple-pay")
    assert obs_tag.ok is True
    assert obs_tag.data[0]["id"] == "INC-107"

    obs_none = execute_issue_lookup(issues_path, service="nonexistent")
    assert obs_none.ok is True
    assert obs_none.data == []

    missing_obs = execute_issue_lookup(tmp_path / "missing.json")
    assert missing_obs.ok is False
    assert missing_obs.error is not None


def test_agent_toolkit_registration_dedup_and_web_search(tmp_path: Path) -> None:
    db_path = _create_sample_db(tmp_path / "project.db")
    issues_path = _create_sample_issues(tmp_path / "issues.json")
    chunk = Chunk(
        chunk_id="troubleshooting-guide.md::0",
        source="troubleshooting-guide.md",
        start_char=0,
        end_char=80,
        text="Mitigate ERR_LEDGER_429 with ledgerctl pause-batch.",
        section_title="ERR_LEDGER_429",
    )

    toolkit = AgentToolkit(
        retrieve_fn=lambda q, k: [(chunk, 0.91)],
        sqlite_path=db_path,
        issues_path=issues_path,
        web_search_fn=lambda q, n: (
            [WebSearchResult(title="GCRA", url="https://example.com", snippet="Token bucket", provider="mock")],
            None,
        ),
    )

    assert set(toolkit.tools.keys()) == {"vector_search", "sql_query", "issue_lookup", "web_search"}
    assert len(toolkit.to_openai_tools()) == 4
    assert "vector_search" in toolkit.format_tool_descriptions()

    # Calling vector_search twice with same chunk deduplicates collected_chunks
    obs1 = toolkit.execute("vector_search", {"query": "ERR_LEDGER_429"})
    obs2 = toolkit.execute("vector_search", {"query": "pause-batch"})
    assert obs1.ok and obs2.ok
    assert len(toolkit.collected_chunks) == 1

    web_obs = toolkit.execute("web_search", {"query": "Redis GCRA"})
    assert web_obs.ok is True
    assert web_obs.citations == ["web:1"]
    assert len(toolkit.collected_web_results) == 1

    unknown_obs = toolkit.execute("missing_tool", {})
    assert unknown_obs.ok is False

    # Minimal toolkit without sqlite, issues, or web
    minimal = AgentToolkit(
        retrieve_fn=lambda q, k: [],
        web_search_provider="none",
    )
    assert set(minimal.tools.keys()) == {"vector_search"}
