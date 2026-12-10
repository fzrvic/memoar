"""Multi-source retrieval tools (vector search, read-only SQLite, JSON issues, web search)."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from memoar.core.chunking import Chunk
from memoar.core.web_search import WebSearchResult, search_web

_MAX_OBSERVATION_CHARS = 3500
_LEADING_COMMENTS_RE = re.compile(r"^(?:\s|--[^\n]*(?:\n|$)|/\*.*?\*/)+", re.DOTALL)
_ALLOWED_SQLITE_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", sqlite3.SQLITE_SELECT),
    }
)


@dataclass(frozen=True)
class ToolObservation:
    """Normalized output returned by executing an agent retrieval tool."""

    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    summary: str
    citations: list[str] = field(default_factory=list)
    data: Any = None
    error: str | None = None

    def to_prompt_text(self, max_chars: int = _MAX_OBSERVATION_CHARS) -> str:
        """Format observation text bounded to max_chars for LLM context injection."""
        text = self.summary.strip()
        if self.error and not text:
            text = f"Tool error: {self.error}"
        if len(text) > max_chars:
            return text[: max_chars - 16].rstrip() + "\n... [truncated]"
        return text


@dataclass(frozen=True)
class AgentToolSpec:
    """Schema and execution handler for a single agent tool."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], ToolObservation]

    def to_openai_tool(self) -> dict[str, Any]:
        """Return an OpenAI Chat Completions tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    resolved = db_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite database not found: {resolved}")
    return sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)


def introspect_sqlite_schema(db_path: Path) -> str:
    """Return a concise text summary of SQLite tables, columns, and row counts."""
    conn = _open_readonly_sqlite(db_path)
    try:
        cur = conn.cursor()
        tables = [
            str(row[0])
            for row in cur.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        if not tables:
            return "SQLite database has no user tables."

        lines: list[str] = []
        for table in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            cols_info = cur.execute(f"PRAGMA table_info({quoted})").fetchall()
            col_desc = ", ".join(f"{row[1]} ({row[2] or 'ANY'})" for row in cols_info)
            count = int(cur.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0])
            lines.append(f"- {table} ({count} rows): {col_desc}")
        return "\n".join(lines)
    finally:
        conn.close()


def validate_read_only_sql(sql: str) -> str:
    """Validate that sql is a single read-only SELECT/WITH statement."""
    cleaned = sql.strip()
    if not cleaned:
        raise ValueError("SQL query must not be empty.")
    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")

    without_leading = _LEADING_COMMENTS_RE.sub("", cleaned).strip()
    if not without_leading:
        raise ValueError("SQL query must contain a SELECT or WITH statement.")
    first_token = without_leading.split(None, 1)[0].upper()
    if first_token not in {"SELECT", "WITH"}:
        raise ValueError(f"Only read-only SELECT/WITH queries are allowed, got '{first_token}'.")
    return cleaned


def execute_sql_query(
    db_path: Path,
    sql: str,
    *,
    max_rows: int = 25,
) -> ToolObservation:
    """Execute a validated read-only SQLite query and return formatted rows."""
    try:
        cleaned_sql = validate_read_only_sql(sql)
    except ValueError as exc:
        return ToolObservation(
            tool_name="sql_query",
            arguments={"sql": sql},
            ok=False,
            summary=f"SQL validation error: {exc}",
            error=str(exc),
        )

    try:
        conn = _open_readonly_sqlite(db_path)
    except FileNotFoundError as exc:
        return ToolObservation(
            tool_name="sql_query",
            arguments={"sql": cleaned_sql},
            ok=False,
            summary=str(exc),
            error=str(exc),
        )

    def _authorizer(
        action: int,
        _arg1: str | None,
        _arg2: str | None,
        _db_name: str | None,
        _trigger: str | None,
    ) -> int:
        return sqlite3.SQLITE_OK if action in _ALLOWED_SQLITE_ACTIONS else sqlite3.SQLITE_DENY

    try:
        conn.set_authorizer(_authorizer)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(cleaned_sql)
        rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        if truncated:
            rows = rows[:max_rows]
        dict_rows = [dict(row) for row in rows]
        if not dict_rows:
            return ToolObservation(
                tool_name="sql_query",
                arguments={"sql": cleaned_sql},
                ok=True,
                summary="Query returned 0 rows. Citation: [db:sqlite]",
                citations=["db:sqlite"],
                data=[],
            )

        columns = list(dict_rows[0].keys())
        lines = [
            f"SQLite results ({len(dict_rows)} row(s){', truncated' if truncated else ''}) [db:sqlite]:",
            " | ".join(columns),
            " | ".join("---" for _ in columns),
        ]
        for row in dict_rows:
            lines.append(" | ".join(str(row.get(col, "")) for col in columns))

        return ToolObservation(
            tool_name="sql_query",
            arguments={"sql": cleaned_sql},
            ok=True,
            summary="\n".join(lines),
            citations=["db:sqlite"],
            data=dict_rows,
        )
    except (sqlite3.Error, ValueError) as exc:
        return ToolObservation(
            tool_name="sql_query",
            arguments={"sql": cleaned_sql},
            ok=False,
            summary=f"SQLite execution error: {exc}",
            error=str(exc),
        )
    finally:
        conn.close()


def load_issues(issues_path: Path) -> list[dict[str, Any]]:
    """Load structured issue records from a JSON array or {'issues': [...]} file."""
    resolved = issues_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Issues log file not found: {resolved}")
    parsed = json.loads(resolved.read_text(encoding="utf-8"))
    if isinstance(parsed, dict) and isinstance(parsed.get("issues"), list):
        items = parsed["issues"]
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError(f"Issues file {resolved} must be a JSON list or contain an 'issues' list.")
    return [item for item in items if isinstance(item, dict)]


def execute_issue_lookup(
    issues_path: Path,
    *,
    issue_id: str | None = None,
    service: str | None = None,
    status: str | None = None,
    severity: str | None = None,
    assignee: str | None = None,
    team: str | None = None,
    tag: str | None = None,
    query: str | None = None,
    limit: int = 10,
) -> ToolObservation:
    """Filter and search structured JSON issue logs."""
    args_used = {
        k: v
        for k, v in {
            "issue_id": issue_id,
            "service": service,
            "status": status,
            "severity": severity,
            "assignee": assignee,
            "team": team,
            "tag": tag,
            "query": query,
            "limit": limit,
        }.items()
        if v is not None
    }
    try:
        issues = load_issues(issues_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        return ToolObservation(
            tool_name="issue_lookup",
            arguments=args_used,
            ok=False,
            summary=f"Issue log error: {exc}",
            error=str(exc),
        )

    def _matches_field(item: dict[str, Any], key: str, expected: str | None) -> bool:
        if not expected or not expected.strip():
            return True
        val = str(item.get(key, "")).strip().lower()
        return val == expected.strip().lower()

    matched: list[dict[str, Any]] = []
    q_lower = query.strip().lower() if query and query.strip() else None
    tag_lower = tag.strip().lower() if tag and tag.strip() else None

    for item in issues:
        if not _matches_field(item, "id", issue_id):
            continue
        if not _matches_field(item, "service", service):
            continue
        if not _matches_field(item, "status", status):
            continue
        if not _matches_field(item, "severity", severity):
            continue
        if not _matches_field(item, "team", team):
            continue
        if assignee and assignee.strip():
            if assignee.strip().lower() not in str(item.get("assignee", "")).lower():
                continue
        if tag_lower:
            tags = [str(t).lower() for t in item.get("tags", []) if t is not None]
            if tag_lower not in tags:
                continue
        if q_lower:
            searchable = " ".join(
                str(item.get(k, ""))
                for k in ("id", "title", "service", "team", "summary", "root_cause", "blocker", "tags")
            ).lower()
            if q_lower not in searchable:
                continue
        matched.append(item)

    capped = matched[: max(1, limit)]
    if not capped:
        return ToolObservation(
            tool_name="issue_lookup",
            arguments=args_used,
            ok=True,
            summary="No issues matched the specified filters.",
            citations=[],
            data=[],
        )

    citations: list[str] = []
    lines = [f"Matched {len(capped)} issue(s) (of {len(matched)} total):"]
    for item in capped:
        iid = str(item.get("id", "UNKNOWN"))
        citations.append(f"issue:{iid}")
        lines.append(
            f"- [issue:{iid}] {item.get('title', '')} | "
            f"service={item.get('service')} | severity={item.get('severity')} | "
            f"status={item.get('status')} | team={item.get('team')} | "
            f"assignee={item.get('assignee')}"
        )
        if item.get("summary"):
            lines.append(f"  Summary: {item['summary']}")
        if item.get("root_cause"):
            lines.append(f"  Root Cause: {item['root_cause']}")
        if item.get("blocker"):
            lines.append(f"  Blocker: {item['blocker']}")
        if item.get("linked_doc"):
            lines.append(f"  Linked Doc: {item['linked_doc']}")

    return ToolObservation(
        tool_name="issue_lookup",
        arguments=args_used,
        ok=True,
        summary="\n".join(lines),
        citations=citations,
        data=capped,
    )


class AgentToolkit:
    """Registry of available retrieval tools for an Agentic RAG session."""

    def __init__(
        self,
        *,
        retrieve_fn: Callable[[str, int], list[tuple[Chunk, float]]],
        sqlite_path: Path | None = None,
        issues_path: Path | None = None,
        web_search_fn: Callable[[str, int], tuple[list[WebSearchResult], str | None]] | None = None,
        default_top_k: int = 3,
        max_sql_rows: int = 25,
        max_issue_results: int = 10,
        web_search_provider: str = "duckduckgo",
        web_search_max_results: int = 3,
        web_search_api_key: str | None = None,
    ) -> None:
        self._retrieve_fn = retrieve_fn
        self._sqlite_path = sqlite_path
        self._issues_path = issues_path
        self._web_search_fn = web_search_fn
        self._default_top_k = max(1, default_top_k)
        self._max_sql_rows = max(1, max_sql_rows)
        self._max_issue_results = max(1, max_issue_results)
        self._web_search_provider = web_search_provider
        self._web_search_max_results = max(1, web_search_max_results)
        self._web_search_api_key = web_search_api_key

        self.collected_chunks: list[tuple[Chunk, float]] = []
        self._seen_chunk_ids: set[str] = set()
        self.collected_web_results: list[WebSearchResult] = []
        self.sqlite_schema: str | None = None
        if sqlite_path is not None and sqlite_path.expanduser().is_file():
            try:
                self.sqlite_schema = introspect_sqlite_schema(sqlite_path)
            except sqlite3.Error:
                self.sqlite_schema = None

        self.tools: dict[str, AgentToolSpec] = self._build_tools()

    def _build_tools(self) -> dict[str, AgentToolSpec]:
        tools: dict[str, AgentToolSpec] = {
            "vector_search": AgentToolSpec(
                name="vector_search",
                description=(
                    "Search unstructured Markdown/PDF engineering docs, architecture guides, "
                    "SLA policies, and runbooks using hybrid semantic + keyword retrieval."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural-language or keyword search query for docs.",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of chunks to return (1-10).",
                        },
                    },
                    "required": ["query"],
                },
                handler=self._run_vector_search,
            )
        }

        if self._sqlite_path is not None and self._sqlite_path.expanduser().is_file():
            schema_hint = f"\nAvailable tables:\n{self.sqlite_schema}" if self.sqlite_schema else ""
            tools["sql_query"] = AgentToolSpec(
                name="sql_query",
                description=(
                    "Run a read-only SQLite SELECT/WITH query against structured project tables "
                    "(services, deployments, weekly metrics) for counts, rankings, or SLA checks."
                    f"{schema_hint}"
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "sql": {
                            "type": "string",
                            "description": "Read-only SQLite SELECT or WITH query.",
                        }
                    },
                    "required": ["sql"],
                },
                handler=self._run_sql_query,
            )

        if self._issues_path is not None and self._issues_path.expanduser().is_file():
            tools["issue_lookup"] = AgentToolSpec(
                name="issue_lookup",
                description=(
                    "Search and filter structured JSON incident/issue logs by service, status, "
                    "severity, team, assignee, tag, or keyword."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "issue_id": {"type": "string", "description": "Exact issue ID, e.g. INC-108."},
                        "service": {"type": "string", "description": "Service name filter."},
                        "status": {"type": "string", "description": "open, investigating, mitigated, resolved."},
                        "severity": {"type": "string", "description": "P0, P1, P2, or P3."},
                        "team": {"type": "string", "description": "Owning team name."},
                        "assignee": {"type": "string", "description": "Assignee name substring."},
                        "tag": {"type": "string", "description": "Exact tag filter."},
                        "query": {"type": "string", "description": "Keyword search across issue text."},
                        "limit": {"type": "integer", "description": "Max issues to return."},
                    },
                },
                handler=self._run_issue_lookup,
            )

        if self._web_search_provider != "none" or self._web_search_fn is not None:
            tools["web_search"] = AgentToolSpec(
                name="web_search",
                description=(
                    "Search external web documentation when local docs, SQLite, and issue logs "
                    "do not cover external standards, algorithms, or public specifications."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Concise web search query.",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of web results (1-5).",
                        },
                    },
                    "required": ["query"],
                },
                handler=self._run_web_search,
            )

        return tools

    def _run_vector_search(self, args: dict[str, Any]) -> ToolObservation:
        query = str(args.get("query", "")).strip()
        if not query:
            return ToolObservation(
                tool_name="vector_search",
                arguments=args,
                ok=False,
                summary="vector_search requires a non-empty 'query'.",
                error="Missing 'query'.",
            )
        raw_k = args.get("top_k", self._default_top_k)
        try:
            top_k = max(1, min(10, int(raw_k)))
        except (TypeError, ValueError):
            top_k = self._default_top_k

        hits = self._retrieve_fn(query, top_k)
        for chunk, score in hits:
            if chunk.chunk_id not in self._seen_chunk_ids:
                self._seen_chunk_ids.add(chunk.chunk_id)
                self.collected_chunks.append((chunk, score))

        if not hits:
            return ToolObservation(
                tool_name="vector_search",
                arguments={"query": query, "top_k": top_k},
                ok=True,
                summary="No matching chunks found in the local document index.",
            )

        citations: list[str] = []
        lines = [f"Retrieved {len(hits)} document chunk(s):"]
        for rank, (chunk, score) in enumerate(hits, start=1):
            if chunk.source not in citations:
                citations.append(chunk.source)
            sec = f" | Section: {chunk.section_title}" if chunk.section_title else ""
            lines.append(
                f"[{rank}] [{chunk.source}]{sec} (score={score:.4f}):\n{chunk.text.strip()}"
            )
        return ToolObservation(
            tool_name="vector_search",
            arguments={"query": query, "top_k": top_k},
            ok=True,
            summary="\n\n".join(lines),
            citations=citations,
            data=[chunk.chunk_id for chunk, _ in hits],
        )

    def _run_sql_query(self, args: dict[str, Any]) -> ToolObservation:
        if self._sqlite_path is None:
            return ToolObservation(
                tool_name="sql_query",
                arguments=args,
                ok=False,
                summary="SQLite database is not configured.",
                error="SQLite database not configured.",
            )
        sql = str(args.get("sql", ""))
        return execute_sql_query(self._sqlite_path, sql, max_rows=self._max_sql_rows)

    def _run_issue_lookup(self, args: dict[str, Any]) -> ToolObservation:
        if self._issues_path is None:
            return ToolObservation(
                tool_name="issue_lookup",
                arguments=args,
                ok=False,
                summary="Issues JSON file is not configured.",
                error="Issues file not configured.",
            )
        raw_limit = args.get("limit", self._max_issue_results)
        try:
            limit = max(1, min(self._max_issue_results, int(raw_limit)))
        except (TypeError, ValueError):
            limit = self._max_issue_results
        return execute_issue_lookup(
            self._issues_path,
            issue_id=str(args["issue_id"]) if args.get("issue_id") is not None else None,
            service=str(args["service"]) if args.get("service") is not None else None,
            status=str(args["status"]) if args.get("status") is not None else None,
            severity=str(args["severity"]) if args.get("severity") is not None else None,
            assignee=str(args["assignee"]) if args.get("assignee") is not None else None,
            team=str(args["team"]) if args.get("team") is not None else None,
            tag=str(args["tag"]) if args.get("tag") is not None else None,
            query=str(args["query"]) if args.get("query") is not None else None,
            limit=limit,
        )

    def _run_web_search(self, args: dict[str, Any]) -> ToolObservation:
        query = str(args.get("query", "")).strip()
        if not query:
            return ToolObservation(
                tool_name="web_search",
                arguments=args,
                ok=False,
                summary="web_search requires a non-empty 'query'.",
                error="Missing 'query'.",
            )
        raw_max = args.get("max_results", self._web_search_max_results)
        try:
            max_results = max(1, min(5, int(raw_max)))
        except (TypeError, ValueError):
            max_results = self._web_search_max_results

        if self._web_search_fn is not None:
            results, err = self._web_search_fn(query, max_results)
        else:
            results, err = search_web(
                query,
                provider=self._web_search_provider,
                max_results=max_results,
                api_key=self._web_search_api_key,
            )

        if err and not results:
            return ToolObservation(
                tool_name="web_search",
                arguments={"query": query, "max_results": max_results},
                ok=False,
                summary=f"Web search unavailable: {err}",
                error=err,
            )

        if not results:
            return ToolObservation(
                tool_name="web_search",
                arguments={"query": query, "max_results": max_results},
                ok=True,
                summary="Web search returned 0 results.",
            )

        citations: list[str] = []
        lines = [f"Web search results ({len(results)}):"]
        for item in results:
            self.collected_web_results.append(item)
            idx = len(self.collected_web_results)
            tag = f"web:{idx}"
            citations.append(tag)
            lines.append(f"[{tag}] {item.title} ({item.url})\n{item.snippet.strip()}")

        return ToolObservation(
            tool_name="web_search",
            arguments={"query": query, "max_results": max_results},
            ok=True,
            summary="\n\n".join(lines),
            citations=citations,
            data=[r.to_dict() for r in results],
        )

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI tool schemas for all active tools."""
        return [spec.to_openai_tool() for spec in self.tools.values()]

    def format_tool_descriptions(self) -> str:
        """Render a concise tool catalog for JSON-mode ReAct prompts."""
        lines: list[str] = []
        for spec in self.tools.values():
            props = spec.parameters_schema.get("properties", {})
            arg_list = ", ".join(
                f"{name}: {meta.get('type', 'any')}" for name, meta in props.items()
            )
            lines.append(f"- {spec.name}({arg_list}): {spec.description}")
        return "\n".join(lines)

    def execute(self, tool_name: str, arguments: dict[str, Any] | None = None) -> ToolObservation:
        """Execute a named tool with arguments and return a ToolObservation."""
        spec = self.tools.get(tool_name)
        if spec is None:
            return ToolObservation(
                tool_name=tool_name,
                arguments=arguments or {},
                ok=False,
                summary=f"Unknown or unconfigured tool '{tool_name}'. Available: {sorted(self.tools)}",
                error=f"Unknown tool '{tool_name}'.",
            )
        return spec.handler(arguments or {})
