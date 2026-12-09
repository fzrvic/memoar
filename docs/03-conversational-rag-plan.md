# 03. Conversational RAG — Implementation Plan

## 1. Goal & Scope

Implement **Project 03: Conversational RAG (*Interactive Study Tutor*)** from [`RAG_Learning_Roadmap.md`](../RAG_Learning_Roadmap.md) on top of Memoar's shared core engine (`src/memoar/core/`), exposing multi-turn conversational Q&A across both the **`memoar` CLI** and **`memoar-mcp`**.

### Core Concepts Covered
- **Multi-turn chat history management** with session isolation (`session_id`).
- **Sliding-window memory** bounded by both turn count (`max_turns`) and character budget (`max_chars`) to stay within local LLM (`phi4-mini`) context limits.
- **Standalone query rewriting** via local Ollama so ambiguous follow-up questions with pronouns or ellipsis (e.g., *"How does it handle timeouts?"*) become self-contained search queries before retrieval.

---

## 2. Target Conversational Pipeline

```mermaid
flowchart TD
    User["User (CLI or MCP Client)"] --> Input["Raw Question + session_id"]
    Input --> Memory["SessionStore / ConversationMemory (Sliding Window)"]
    Memory --> Check{"History empty or rewrite disabled?"}
    Check -->|"Yes (Turn 1)"| SearchQuery["Use Raw Question"]
    Check -->|"No (Follow-up)"| Rewriter["rewrite_standalone_query (Ollama phi4-mini)"]
    Rewriter -->|"Success"| SearchQuery2["Standalone Query"]
    Rewriter -->|"Error / Empty Fallback"| SearchQuery

    SearchQuery --> Retrieve["Hybrid Retrieval + Cross-Encoder Rerank"]
    SearchQuery2 --> Retrieve
    Retrieve --> Prompt["build_grounded_prompt (Chunks + Recent History)"]
    Prompt --> Generate["Ollama Grounded Answer + Citations"]
    Generate -->|"Answer produced"| Record["Append Turn to ConversationMemory"]
    Record --> Output["Return Answer, Citations, Rewritten Query"]
```

---

## 3. Component Design

### 3.1 Study Tutor Corpus (`data/distributed-systems-lecture.md`)
- Add a concise, structured lecture-notes document covering **Raft consensus** (leader election, randomized election timeouts, log replication, split votes, and heartbeats).
- Re-index `index/` so `memoar` holds both ops/API runbooks and study lecture notes.
- Having both `api-error-codes.md` (webhook/gateway timeouts) and `distributed-systems-lecture.md` (election timeouts) creates a realistic ambiguity test: without query rewriting, *"How does it handle timeouts?"* pulls API gateway chunks instead of Raft election timeouts.

### 3.2 Core Memory & Query Rewriter (`src/memoar/core/conversation.py`)
- **`ConversationTurn` dataclass**: `question`, `answer`, `rewritten_query`, `citations`, `timestamp`.
- **`ConversationMemory`**:
  - Dual-bounded sliding window: `max_turns` (default `6`) and `max_chars` (default `4000`).
  - After appending a turn, evicts oldest turns until `len(turns) <= max_turns` and total formatted characters `<= max_chars` (preserving at least the most recent turn if it fits, or truncating gracefully).
  - `format_history()` renders compact `User:` / `Tutor:` turns for prompts.
- **`SessionStore`**:
  - Thread-safe / process-local `OrderedDict[str, ConversationMemory]` with `max_sessions` (default `64`) and LRU eviction so long-lived `memoar-mcp` servers stay bounded in memory.
  - Methods: `get_or_create(session_id)`, `get_history(session_id)`, `clear(session_id)`, `list_sessions()`.
- **`rewrite_standalone_query(question, history, ollama_model, ollama_url)`**:
  - Skips LLM call when `history` is empty (Turn 1 has zero extra latency).
  - Prompts Ollama (`temperature=0.0`) to rewrite the follow-up into a single self-contained search query without answering it.
  - Strips accidental quotes/prefixes (e.g., `Standalone query:`) and falls back cleanly to `question` if Ollama is unreachable or returns empty output.

### 3.3 Prompting, Retrieval & Service (`generation.py`, `retrieval.py`, `service.py`)
- **`core/generation.py`**:
  - Add `rewritten_query: str | None = None` to `QueryResult`.
  - Extend `build_grounded_prompt(question, retrieved, *, history=None)` to include a `Recent Conversation:` block before `Question:` while preserving strict inline `[source.md]` citation rules from `Context Excerpts` only.
  - Update `format_query_result(...)` to display `Rewritten Query: ...` when rewriting was performed.
- **`core/retrieval.py`**:
  - Extend `QueryService.ask(..., history=None, rewrite_query=True)` to rewrite `question` into `search_query` for `self.retrieve(...)`, while passing the original `question` + `history` to `build_grounded_prompt(...)`.
- **`core/service.py`**:
  - Add `SessionStore` instance on `MemoarService`.
  - Extend `MemoarService.ask(..., session_id: str | None = None, rewrite_query: bool = True)`:
    - If `session_id` is provided, loads sliding-window history, runs conversational `ask`, records the turn **only when `llm_answer is not None`**, and returns `session_id`, `rewritten_query`, and `turn_count` in the response dict.
  - Add session helpers: `list_sessions()`, `get_session_history(session_id)`, `clear_session(session_id)`.

### 3.4 Empirical Comparison (`src/memoar/core/compare.py`)
- Add `run_conversational_comparison(...)` and `format_conversational_comparison_report(...)` mirroring `compare_tfidf` and `compare_hybrid`:
  - Runs a curated 4-turn Raft study dialogue containing pronoun follow-ups (*"How does it handle timeouts?"*, *"What happens if two candidates split the vote?"*, etc.).
  - Compares **Stateless (raw follow-up)** vs. **Conversational (rewritten standalone query)** side-by-side on retrieval (`Doc Recall@3` and `MRR@3`).

---

## 4. CLI & MCP Interfaces

### 4.1 CLI (`src/memoar/cli.py`)
- **`memoar query` (interactive mode)**:
  - Automatically maintains an in-memory `ConversationMemory` session across turns.
  - Supports interactive slash commands: `/history`, `/clear`, `/help`.
  - Displays the rewritten standalone query whenever a follow-up is rewritten.
- **New `memoar query` flags**:
  - `--max-turns` (default `6`): Sliding-window turn limit.
  - `--no-rewrite`: Disable standalone query rewriting (for A/B testing).
  - `--no-history`: Disable passing history into generation prompt.
- **New subcommand `memoar compare_conversational` (alias `compare-conversational`)**:
  - Runs the 4-turn study dialogue comparison and prints the report.

### 4.2 MCP Server (`src/memoar/mcp_server.py`)
- **`memoar_ask`** (backward-compatible extension):
  - Add optional parameters `session_id: str | None = None` and `rewrite_query: bool = True`.
- **`memoar_session(action, session_id=None)`** (new tool):
  - `action="list"`: List active in-memory sessions and turn counts.
  - `action="history"`: Return recorded turns for `session_id`.
  - `action="clear"`: Clear a `session_id` (or all sessions if `session_id` is omitted).

---

## 5. Key Design Decisions

| Decision | Choice | Rationale |
| :--- | :--- | :--- |
| **Session persistence** | In-memory LRU `SessionStore` | Zero disk clutter for CLI & long-lived MCP server; easy to extend with JSON export later if needed. |
| **Window bounds** | Dual bound (`max_turns=6`, `max_chars=4000`) | Prevents long answers from blowing up `phi4-mini` context even within 6 turns. |
| **Turn recording** | Record only when `llm_answer` is present | Avoids polluting memory with empty turns when `--llm none` or Ollama fails. |
| **Turn 1 optimization** | Skip rewriter when history is empty | Saves a redundant Ollama round-trip on single-turn queries. |

---

## 6. Verification & Deliverables

1. **Automated Tests (`tests/test_conversation.py`, `tests/test_cli.py`, `tests/test_mcp_stdio.py`)**:
   - Sliding-window eviction by `max_turns` and `max_chars`.
   - `SessionStore` isolation and LRU eviction.
   - `rewrite_standalone_query` prompt/cleanup and graceful fallback when Ollama fails.
   - Multi-turn `MemoarService.ask` with mocked Ollama verifying rewritten query drives retrieval.
   - End-to-end stdio MCP test for `memoar_session` (`list`, `history`, `clear`).
2. **Live Verification**:
   - Re-ingest `data/` (`6` → `7` files).
   - Run `memoar compare_conversational` against local Ollama `phi4-mini` and record **Follow-Up Doc Recall@3** and **MRR@3** gains.
   - Run `uv run --no-sync pytest -v`.
3. **Documentation**:
   - Create `docs/03-conversational-rag.md` (architecture + experiment results) and update `README.md`.
   - Update Trello card `03. Conversational RAG — Interactive Study Tutor` with experiment results and mark done.
