# 08. Agentic RAG — Multi-Source Project Assistant (Implementation Plan)

**Trello Card:** [08. Agentic RAG — Multi-Source Project Assistant](https://trello.com/c/bIB3BNEU/10-08-agentic-rag-multi-source-project-assistant)  
**Roadmap Reference:** [`RAG_Learning_Roadmap.md`](file:///Users/vinasa/Documents/development/stairrag/RAG_Learning_Roadmap.md#L53-L56) (Tier 3 — Adaptive, Reasoning & Multimodal RAG)

---

## 1. Goal & Scope

Implement **Project 08: Agentic RAG (*Multi-Source Project Assistant*)** inside Memoar's transport-agnostic core engine ([`src/memoar/core/`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/core)) and expose it through both the **`memoar` CLI** and **`memoar-mcp`**.

Unlike Projects 01–07, where retrieval always executes a fixed pipeline over the vector/BM25 index, Project 08 gives an LLM agent a toolkit of heterogeneous retrieval tools and lets it autonomously decide:
1. **Whether** retrieval is needed at all (or if prior context / direct reasoning suffices),
2. **Which** data source(s) to query — unstructured Markdown/PDF docs (Memoar hybrid vector+BM25+rerank index), structured operational tables (SQLite), structured incident logs (JSON), or live web search, and
3. **How many** iterative search steps to execute to gather and cross-reference evidence before synthesizing a grounded, multi-source cited answer.

---

## 2. Target Agentic RAG Architecture

```mermaid
flowchart TD
    User["User (CLI / MCP)"] --> Ask["QueryService.ask(..., agent=True)"]
    Ask --> Conv{"Session history?"}
    Conv -->|"Yes"| Rewrite["rewrite_standalone_query()"]
    Conv -->|"No"| Init["Initialize Agent Loop (step 0..max_steps)"]
    Rewrite --> Init

    Init --> Decide["Agent Reasoner (OpenAI native tools OR Ollama JSON ReAct)"]
    Decide -->|"action = final_answer"| Synth["Return Grounded Answer + Citations + AgentTrace"]
    Decide -->|"action = tool_call"| Dispatch{"Tool Dispatcher"}

    Dispatch -->|"vector_search"| Vec["QueryService.retrieve() -> [doc.md]"]
    Dispatch -->|"sql_query"| SQL["Read-Only SQLite Engine -> [db:table]"]
    Dispatch -->|"issue_lookup"| JSON["JSON Issue Log Filter/Search -> [issue:ID]"]
    Dispatch -->|"web_search"| Web["search_web() (DuckDuckGo / Tavily) -> [web:N]"]

    Vec --> Obs["Append ToolObservation & Dedupe Guard"]
    SQL --> Obs
    JSON --> Obs
    Web --> Obs

    Obs -->|"step < max_steps"| Decide
    Obs -->|"max_steps reached"| ForceSynth["Synthesize Final Answer from Collected Observations"]
    ForceSynth --> Synth
```

---

## 3. Multi-Source Project Assistant Corpus (`project_data/` → `index_project/`)

Mirroring `tech_docs/` → `index_tech/` + `memoar.tech.json`, add a self-contained **Multi-Source Project Assistant** workspace (e.g., for a fictional payments/cloud platform *NimbusPay*) with dedicated config [`memoar.project.json`](file:///Users/vinasa/Documents/development/stairrag/memoar.project.json):

1. **Unstructured Engineering Docs (`project_data/docs/` → `index_project/`, ~5–6 Markdown files)**
   - `architecture-overview.md`: Service topology (`checkout-api`, `ledger-worker`, `auth-gateway`, `webhook-dispatcher`), retry/idempotency rules, and Redis rate-limiter design.
   - `deployment-runbook.md`: Canary rollout stages, rollback triggers, and migration safety rules.
   - `sla-and-incident-policy.md`: Tier-1 vs. Tier-2 SLA targets, escalation paths, and P0/P1 postmortem timelines.
   - `troubleshooting-guide.md`: Error codes (`ERR_LEDGER_429`, `ERR_WEBHOOK_5042`, `ERR_AUTH_301`) and remediation playbooks.
2. **Structured Operational Database (`project_data/project.db` + reproducible `project_data/seed_db.py`)**
   - **`services`**: `(id, name, owner_team, tier, monthly_budget_usd, sla_target_pct, on_call_lead)`
   - **`deployments`**: `(id, service_id, version, environment, deployed_at, status, rollback_from, notes)`
   - **`metrics_weekly`**: `(id, service_id, week_start, p99_latency_ms, error_rate_pct, uptime_pct, incidents_count)`
   - Designed for queries that vector search cannot reliably answer (numeric filtering, sorting, joins, aggregations across teams/weeks).
3. **Structured Issue Logs (`project_data/issues.json`)**
   - ~10–12 realistic JSON issue records with `id` (e.g., `INC-104`), `title`, `service`, `severity` (`P0`–`P3`), `status` (`open`, `investigating`, `mitigated`, `resolved`), `assignee`, `created_at`, `updated_at`, `tags`, `summary`, `root_cause`, `blocker`, and `linked_doc`.
4. **Cross-Source Queries (Why Agentic RAG Matters)**
   - *Single-source (Vector):* `"What are our canary rollback triggers during deployment?"` → calls `vector_search` only.
   - *Single-source (SQLite):* `"Which tier-1 services missed their SLA uptime target in the latest recorded week?"` → calls `sql_query` only.
   - *Single-source (JSON):* `"What open P0 or P1 issues are assigned to the checkout team and what is blocking them?"` → calls `issue_lookup` only.
   - *Multi-hop (SQLite → JSON → Docs):* `"Which service had the highest error rate last week, what open issues exist for it, and what does the runbook recommend to mitigate that error?"` → chains `sql_query` → `issue_lookup` → `vector_search`.
   - *Hybrid Local + Web:* `"How does our auth-gateway rate limiter compare to Redis GCRA best practices?"` → combines `vector_search` + `web_search`.

---

## 4. Component Design

### 4.1 Configuration ([`src/memoar/config.py`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/config.py))
Add an `AgentConfig` dataclass and `"agent"` top-level config section (default `enabled: false` so existing workflows remain unchanged):

- **`AgentConfig` fields:**
  - `enabled: bool = False`
  - `max_steps: int = 5` (minimum `1`)
  - `sqlite_path: str | None = None` (resolved relative to config/repo root like `paths.*`, or `Path | None` on `MemoarConfig.agent_sqlite_path`)
  - `issues_path: str | None = None`
  - `max_sql_rows: int = 25` (minimum `1`)
  - `max_issue_results: int = 10` (minimum `1`)
  - `web_search_enabled: bool = True`
  - `native_tool_calling: bool = True` (uses OpenAI `tools=` API when `llm_provider == "openai"`, falling back to JSON-mode ReAct for Ollama or models without tool-call support)
- Update `_TOP_LEVEL_KEYS`, `MemoarConfig`, `MemoarConfig.resolve()`, `default_config_dict()`, and `MemoarConfig.to_dict()` (plus `memoar.example.json` and new `memoar.project.json`).

### 4.2 Retrieval Tools & Safety ([`src/memoar/core/agent_tools.py`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/core/agent_tools.py))
Keep tool implementations modular, read-only, and free of `print()` / `sys.exit()` (per [`tests/test_cli.py`](file:///Users/vinasa/Documents/development/stairrag/tests/test_cli.py#L136-L145)):

- **Uniform `ToolObservation` dataclass:** `tool_name`, `arguments`, `ok`, `summary` (bounded char length so context never overflows), `citations` (`list[str]`), `data` (`Any`), `error` (`str | None`).
- **Tool 1 — `vector_search`:**
  - Wraps `QueryService.retrieve(query, top_k=..., strategy=...)`.
  - Returns ranked snippets with `[source.md]` / section titles and scores.
- **Tool 2 — `sql_query` (Read-Only SQLite):**
  - `introspect_sqlite_schema(db_path)` extracts table names, columns, types, and row counts once so the agent always writes valid SQL against real columns.
  - Enforces strict read-only safety:
    1. Rejects empty or multi-statement SQL (`;` outside trailing whitespace).
    2. Requires query to start with `SELECT` or `WITH` (after stripping comments/whitespace).
    3. Opens connection in read-only URI mode (`file:<path>?mode=ro`, `uri=True`) AND installs a `sqlite3` authorizer callback (`conn.set_authorizer`) permitting only `SQLITE_SELECT`, `SQLITE_READ`, and `SQLITE_FUNCTION` (blocking any `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `ATTACH`, `PRAGMA` write).
    4. Caps returned rows to `max_sql_rows` (default `25`) and emits citation tag `[db:<table_names>]` (or `[db:sqlite]`).
- **Tool 3 — `issue_lookup` (JSON Issue Logs):**
  - Loads JSON array (or `{"issues": [...]}`) from `issues_path`.
  - Supports structured filters (`issue_id`, `service`, `status`, `severity`, `assignee`, `tag`) plus case-insensitive keyword search (`query`) over `title`, `summary`, `root_cause`, `blocker`, and `tags`.
  - Returns top `limit` matches with `[issue:<ID>]` citation tags.
- **Tool 4 — `web_search`:**
  - Reuses [`search_web`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/core/web_search.py) (`duckduckgo` / `tavily` / `none`) when `web_search_enabled=True`.
  - Returns snippets tagged `[web:N]` (matching [`generation.py`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/core/generation.py#L30)).
- **`AgentToolkit` registry:**
  - Builds only the tools that are actually configured/available (e.g., omits `sql_query` if `sqlite_path` is unset/missing, omits `issue_lookup` if `issues_path` is unset/missing, omits `web_search` when `--no-web-search` is passed).
  - Exports both OpenAI-compatible JSON schemas (`to_openai_tools()`) and concise text tool descriptions (`format_tool_descriptions()`) for Ollama/ReAct prompts.

### 4.3 Agent Loop & Trace ([`src/memoar/core/agent.py`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/core/agent.py))
- **Data Models:**
  - `ToolCallRecord`: `step`, `tool_name`, `arguments`, `ok`, `observation_preview`, `citations`, `error`
  - `AgentStep`: `step`, `thought`, `action` (`"tool_call"` | `"final_answer"`), `tool_calls: list[ToolCallRecord]`, `answer_preview: str | None`
  - `AgentTrace`: `steps: list[AgentStep]`, `tools_used: list[str]`, `total_steps: int`, `stopped_reason` (`"final_answer"` | `"max_steps"` | `"no_llm_fallback"` | `"llm_error"`), `fallback_used: bool`, `to_dict()`
- **Execution Modes:**
  1. **Native Tool-Calling Mode (`openai` provider + `native_tool_calling=True`):**
     - Uses `openai.OpenAI(...).chat.completions.create(..., tools=toolkit.to_openai_tools(), tool_choice="auto")` with multi-turn `messages` (`system`, `user`, `assistant` `tool_calls`, `tool` observations).
     - Supports parallel or sequential tool calls per step, capped by `max_steps`.
     - If an OpenAI-compatible endpoint rejects `tools=` (some local servers don't support native tool calling), automatically falls back to **JSON ReAct Mode**.
  2. **JSON-Mode ReAct Loop (Ollama `phi4-mini` or fallback):**
     - Calls `call_llm(..., temperature=0.0, json_mode=True)` with system instructions, available tool schemas, SQLite schema summary, and prior step observations.
     - Expects strict JSON:
       - `{"thought": "...", "action": "tool_call", "tool": "<name>", "arguments": {...}}` (also tolerating `"tool_calls": [...]`), or
       - `{"thought": "...", "action": "final_answer", "answer": "..."}`.
     - Includes duplicate-call detection (if the model requests the exact same `(tool, args)` twice, injects a hint to try a different tool/query or conclude) and forced synthesis when `max_steps` is reached without a `final_answer`.
  3. **Offline / `--llm none` Deterministic Fallback:**
     - Heuristic router inspects query keywords (`SELECT`/metrics/SLA/table hints → `sql_query` sample or schema, `issue`/`INC-`/`P0`/`P1`/`open` → `issue_lookup`, otherwise `vector_search`) and builds the grounded prompt with retrieved evidence so `--llm none` and offline tests still produce inspectable `AgentTrace` and retrieved context.

### 4.4 Core Integration ([`generation.py`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/core/generation.py), [`retrieval.py`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/core/retrieval.py), [`service.py`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/core/service.py))
- **`src/memoar/core/generation.py`:**
  - Extend `QueryResult` with `agent_trace: AgentTrace | None = None`.
  - Add citation extractors for `[issue:INC-101]` and `[db:...]` (or unified `extract_all_citations`) alongside existing `extract_citations` (`[doc.md]`) and `extract_web_citations` (`[web:N]`).
  - Update `format_query_result()` to display the agent reasoning/tool trace (`Agent Steps`, tools called, observation summaries, stopped reason) cleanly.
- **`src/memoar/core/retrieval.py` (`QueryService.ask`):**
  - Add `agent: bool = False`, `max_steps: int | None = None`, `agent_config: AgentConfig | None = None`, `sqlite_path: Path | None = None`, `issues_path: Path | None = None`, `web_search: bool | None = None` (plus injectable `web_search_fn` / `llm_chat_fn` for unit testing).
  - When `agent=True`:
    - Run conversational query rewrite first if `history` exists.
    - Build `AgentToolkit` (`vector_search` via `self.retrieve(...)`, `sql_query` if `sqlite_path`, `issue_lookup` if `issues_path`, `web_search` if enabled).
    - Run `run_agentic_rag(...)`, returning `QueryResult` populated with collected vector `Chunk`s, `agent_trace`, `llm_answer`, and `llm_error`.
- **`src/memoar/core/service.py` (`MemoarService.ask` & `index_status`):**
  - Pass `agent`, `max_steps`, `web_search`, and resolved `sqlite_path` / `issues_path` from `MemoarConfig` into `QueryService.ask()`.
  - Include `"agent": result.agent_trace.to_dict() if result.agent_trace else None` and `"issue_citations"` / `"db_citations"` in the returned dict.
  - Surface configured `agent` sources (`sqlite_path` exists/tables, `issues_path` exists/count) in `MemoarService.index_status()`.

### 4.5 Empirical Comparison ([`src/memoar/core/compare.py`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/core/compare.py))
Add `run_agentic_comparison(...)` and `format_agentic_comparison_report(...)` comparing:
- **Baseline:** Single-source `hybrid-rerank` (vector/BM25 docs only)
- **Agentic RAG:** Multi-source agent (`vector_search` + `sql_query` + `issue_lookup` + optional `web_search`)

Evaluated on ~5–6 curated Project Assistant queries spanning docs-only, SQLite-only, JSON-only, and cross-source multi-hop questions, reporting:
- **Tool Routing Recall** (did the agent invoke the expected required source(s)?)
- **Expected Fact / Citation Hit Rate** (did the answer cite/include the ground-truth facts across sources?)
- **Avg Steps & Tool Calls per Query**

### 4.6 CLI & MCP Interfaces ([`src/memoar/cli.py`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/cli.py), [`src/memoar/mcp_server.py`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/mcp_server.py))
- **CLI (`src/memoar/cli.py`):**
  - Add `--agent` / `--no-agent` and `--max-steps` to `memoar query` (and reuse existing `--web-search` / `--no-web-search`).
  - Add `/sources` or `/tools` command in interactive `memoar query` REPL to show active SQLite tables, issue log count, and vector index status.
  - Add `memoar compare_agentic` (alias `compare-agentic`) with `--strategy`, `--top-k`, `--max-steps`, `--no-web-search`.
- **MCP (`src/memoar/mcp_server.py`):**
  - Add `agent: bool | None = None` and `max_steps: int | None = None` to `memoar_ask`.
  - Keep `memoar://index/status` and `memoar://config` reporting active `agent` configuration and connected SQLite/JSON source counts.

---

## 5. Key Design Decisions

| Decision | Choice | Rationale |
| :--- | :--- | :--- |
| **Database & Issue Store** | Built-in `sqlite3` + `json` (zero new dependencies) | Matches Memoar's lightweight stdlib-first philosophy without bloating `pyproject.toml`. |
| **SQLite Safety** | Read-only URI + `SELECT`/`WITH` check + `set_authorizer` | Prevents destructive queries or schema mutation from LLM-generated SQL. |
| **Agent Loop Strategy** | Dual: Native OpenAI `tools` + JSON-mode ReAct fallback | Works seamlessly with both external OpenAI-compatible endpoints (`qwen4-35b-a3b-compact`) and local Ollama (`phi4-mini`). |
| **Bounded Execution** | `max_steps` cap + duplicate-call guard + observation truncation | Prevents infinite tool loops and prompt context overflow on smaller local models. |
| **CRAG vs. Agentic Flag** | Explicit `agent=True` / `--agent` (independent from `--crag`) | Keeps Projects 07 and 08 cleanly decoupled while sharing `web_search.py` and `QueryService`. |

---

## 6. Verification & Deliverables

1. **Offline Unit & Integration Tests (`tests/`):**
   - `tests/test_agent_tools.py`:
     - SQLite read-only safety tests (valid `SELECT`/`WITH` joins, blocking `DROP`/`INSERT`/`UPDATE`/`PRAGMA`/multi-statement, row capping, schema introspection via `tmp_path`).
     - JSON issue lookup tests (filtering by `status`, `severity`, `service`, `assignee`, `tag`, keyword search, missing/malformed file handling).
     - `AgentToolkit` dynamic registration and OpenAI schema / text formatting.
   - `tests/test_agent.py`:
     - Native OpenAI tool-calling loop with mocked `OpenAI` responses (single-source, multi-hop 3-tool chain, direct `final_answer` without retrieval, `max_steps` termination, duplicate-call guard).
     - Ollama JSON ReAct loop with mocked `call_llm` (valid actions, malformed JSON recovery, `--llm none` heuristic fallback).
     - End-to-end `QueryService.ask(..., agent=True)` and `MemoarService.ask(..., agent=True)`.
   - Updates to `tests/test_config.py`, `tests/test_cli.py`, `tests/test_compare.py`, and `tests/test_mcp_stdio.py` (including core `print()`/`sys.exit()` purity check).
2. **Test Suite Gate:**
   - Run `MEMOAR_CONFIG=memoar.example.json uv run --no-sync pytest -v` and verify all existing + new tests pass offline.
3. **Live Mini-Project Verification:**
   - Ingest `project_data/docs/` → `index_project/` via `uv run memoar --config memoar.project.json ingest`.
   - Run `uv run memoar --config memoar.project.json compare_agentic` and live `memoar query --agent` across single-source and multi-hop queries.
4. **Documentation & Trello Board Update:**
   - Write `docs/08-agentic-rag.md`, update `README.md`, and move Trello card `08. Agentic RAG — Multi-Source Project Assistant` to `done` with implemented summary and metrics.
