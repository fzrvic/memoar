# 08. Agentic RAG (*Multi-Source Project Assistant*)

**Roadmap Project:** Tier 3 — Adaptive, Reasoning & Multimodal RAG (`08. Agentic RAG`)  
**Trello Card:** [08. Agentic RAG — Multi-Source Project Assistant](https://trello.com/c/bIB3BNEU/10-08-agentic-rag-multi-source-project-assistant)

---

## Overview

Single-source RAG runs a fixed retrieval pipeline over one vector/keyword index. Project 08 introduces an **Agentic RAG** orchestration loop inside Memoar's shared core engine (`src/memoar/core/agent.py` & `src/memoar/core/agent_tools.py`) that equips the LLM with multiple retrieval tools and lets it decide **when** to retrieve, **which** source(s) to query, and **how many** reasoning steps to take:

1. **`vector_search`** (`QueryService.retrieve`): Hybrid semantic + BM25 + Cross-Encoder reranking over Markdown/PDF docs (`[filename.md]`).
2. **`sql_query`** (`execute_sql_query`): Read-only SQLite execution (`SELECT` / `WITH` only, URI `?mode=ro`, `set_authorizer` blocking all mutations, automatic schema introspection, and row cap) over structured tables (`[db:sqlite]`).
3. **`issue_lookup`** (`execute_issue_lookup`): Structured filtering (`issue_id`, `service`, `status`, `severity`, `team`, `assignee`, `tag`) and keyword search over JSON issue logs (`[issue:ID]`).
4. **`web_search`** (`search_web`): External web search fallback (`[web:N]`) via DuckDuckGo or Tavily when enabled.

### Dual Execution Modes
- **Native Tool Calling (`openai` provider + `native_tool_calling=true`):** Uses OpenAI Chat Completions `tools=` / `tool_calls`, automatically falling back to JSON ReAct if an endpoint rejects `tools=`.
- **JSON-Mode ReAct Loop (Ollama `phi4-mini` / fallback):** Structured `{"thought", "action": "tool_call" | "final_answer", ...}` loop with duplicate-call deduplication and bounded `max_steps` synthesis.
- **Offline Heuristic Fallback (`--llm none`):** Deterministic keyword routing for offline inspection and testing.

---

## Quickstart (*Multi-Source Project Assistant*)

```bash
# 1. (Optional) Re-seed the sample SQLite database
uv run python project_data/seed_db.py

# 2. Ingest project_data/docs/ into index_project/
uv run memoar --profile project ingest

# 3. Query across docs, SQLite metrics, and JSON issue logs
uv run memoar --profile project query \
  "Which service had the highest error rate in week 2026-12-07, what open issues exist for it, and how do we mitigate ERR_LEDGER_429?" \
  --agent

# 4. Compare single-source hybrid-rerank vs. Multi-Source Agentic RAG
uv run memoar --profile project compare_agentic --no-web-search
```

---

## Configuration (`agent` section in `memoar.json`)

```json
"agent": {
  "enabled": false,
  "max_steps": 5,
  "sqlite_path": "./project_data/project.db",
  "issues_path": "./project_data/issues.json",
  "max_sql_rows": 25,
  "max_issue_results": 10,
  "web_search_enabled": true,
  "native_tool_calling": true
}
```

---

## Live Benchmark (`compare_agentic`, `qwen4-35b-a3b-compact`, `memoar.project.json`)

```text
Agentic RAG (Multi-Source Project Assistant) Comparison [strategy=hybrid-rerank, top_k=5, model=qwen4-35b-a3b-compact]
==============================================================================
[1] Canary rollback triggers       -> Tools=[vector_search]                        | Steps=3 | ToolRecall=1.00 | FactRecall=1.00
[2] Tier-1 SLA misses (2026-12-07) -> Tools=[sql_query]                            | Steps=2 | ToolRecall=1.00 | FactRecall=1.00
[3] Open P0/P1 issues & blockers   -> Tools=[issue_lookup]                         | Steps=2 | ToolRecall=1.00 | FactRecall=1.00
[4] Multi-source error+issue+fix   -> Tools=[sql_query, issue_lookup, vector_search] | Steps=3 | ToolRecall=1.00 | FactRecall=1.00

Summary Metrics (4 Queries):
  Baseline Vector-Only Fact Recall : 0.0000
  Agentic Multi-Source Fact Recall : 1.0000
  Agentic Tool Routing Recall      : 1.0000
  Agentic Avg Steps                : 2.50
```
