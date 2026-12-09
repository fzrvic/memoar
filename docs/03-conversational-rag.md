# 03 — Conversational RAG Architecture (*Interactive Study Tutor*)

## 1. Overview

**Goal:** Implement **Project 03: Conversational RAG (*Interactive Study Tutor*)** from [`RAG_Learning_Roadmap.md`](../RAG_Learning_Roadmap.md) on top of Memoar's shared core engine (`src/memoar/core/`), exposing multi-turn conversational Q&A across both the **`memoar` CLI** and **`memoar-mcp`**.

**Core Concepts:**
- **Multi-turn chat history management** with per-session isolation (`session_id`) via [`SessionStore`](../src/memoar/core/conversation.py).
- **Dual-bounded sliding-window memory** (`max_turns=6`, `max_chars=4000`) via [`ConversationMemory`](../src/memoar/core/conversation.py) so history stays within local `phi4-mini` context limits.
- **Standalone query rewriting** via local Ollama (`rewrite_standalone_query()`) so ambiguous follow-up questions with pronouns or ellipsis (e.g., *"How does it handle timeouts?"*) resolve to self-contained search queries before retrieval.

---

## 2. Conversational Pipeline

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

## 3. Components

### Study Tutor Corpus ([`data/distributed-systems-lecture.md`](../data/distributed-systems-lecture.md))
- Covers **Raft consensus** (Leader/Follower/Candidate roles, randomized election timeouts, split votes, log replication quorum, and term monotonicity).
- Coexists with [`data/api-error-codes.md`](../data/api-error-codes.md) (gateway & webhook timeouts), creating a realistic cross-domain ambiguity test for *"How does it handle timeouts?"*.
- Re-ingesting `data/` expands the local index to `7` files and `35` chunks.

### Core Memory & Query Rewriter ([`src/memoar/core/conversation.py`](../src/memoar/core/conversation.py))
- **`ConversationTurn`**: Frozen dataclass storing `question`, `answer`, `rewritten_query`, `citations`, and UTC `timestamp`.
- **`ConversationMemory`**:
  - Enforces `max_turns` (default `6`) and `max_chars` (default `4000`) after each `append()`.
  - If a single turn exceeds `max_chars`, truncates its answer gracefully so the latest turn is preserved within budget.
  - `format_history()` renders compact `User:` / `Tutor:` blocks for prompts.
- **`SessionStore`**:
  - Thread-safe `OrderedDict[str, ConversationMemory]` with `max_sessions` (default `64`) and LRU eviction.
  - Exposes `get_or_create(session_id)`, `get_history(session_id)`, `clear(session_id=None)`, and `list_sessions()`.
- **`rewrite_standalone_query()`**:
  - Skips Ollama on Turn 1 (empty history) for zero added latency.
  - Calls `call_ollama(..., temperature=0.0)` to rewrite follow-ups into a single standalone search query without answering them.
  - Strips accidental prefixes (`Standalone query:`, etc.) and surrounding quotes; falls back to the raw question if Ollama is unreachable or returns empty output.

### Prompting, Retrieval, Service, CLI & MCP
- **[`generation.py`](../src/memoar/core/generation.py)**: `QueryResult.rewritten_query`, `build_grounded_prompt(..., history=...)` adding a `Recent Conversation:` block while keeping citations strictly grounded in `Context Excerpts`, and `format_query_result()` displaying `Rewritten Query: ...`.
- **[`retrieval.py`](../src/memoar/core/retrieval.py)**: `QueryService.ask(..., history=None, rewrite_query=True, include_history_in_prompt=True)`.
- **[`service.py`](../src/memoar/core/service.py)**: `MemoarService.ask(..., session_id=None, rewrite_query=True)` (records turns only when `llm_answer is not None`) plus `list_sessions()`, `get_session_history()`, and `clear_session()`.
- **[`cli.py`](../src/memoar/cli.py)**: Interactive `memoar query` maintains a `ConversationMemory` with `/history`, `/clear`, `/help`, plus `--max-turns`, `--no-rewrite`, `--no-history`, and `memoar compare_conversational` (`compare-conversational`).
- **[`mcp_server.py`](../src/memoar/mcp_server.py)**: Extends `memoar_ask` with `session_id` and `rewrite_query`, and adds `memoar_session(action, session_id=None)`.

---

## 4. Empirical Comparison (`memoar compare_conversational`)

Run against the 7-document index (`35` chunks) with `strategy=hybrid-rerank`, `top_k=3`, and local Ollama `phi4-mini`:

| Turn | Raw Question | Rewritten Query (`phi4-mini`) | Stateless Top-3 | Conversational Top-3 |
| --- | --- | --- | --- | --- |
| 1 | *What are the three server states in Raft consensus?* | *(none — Turn 1)* | `distributed-systems-lecture.md` (3/3, RR `1.0000`) | `distributed-systems-lecture.md` (3/3, RR `1.0000`) |
| 2 | *How does it handle timeouts?* | *How does Raft consensus handle timeouts in Leader, Follower, and Candidate states?* | `distributed-systems-lecture.md` (2/3) + `api-error-codes.md` (1/3), top score `0.5293` | `distributed-systems-lecture.md` (3/3), top score `4.3451` |
| 3 | *What happens if two candidates split the vote?* | *How does Raft consensus handle a situation where two candidates split the vote during an election?* | `distributed-systems-lecture.md` (3/3, RR `1.0000`) | `distributed-systems-lecture.md` (3/3, RR `1.0000`) |
| 4 | *How does it decide when a log entry is committed?* | *How does Raft consensus determine the commitment of a log entry?* | `distributed-systems-lecture.md` (3/3, RR `1.0000`) | `distributed-systems-lecture.md` (3/3, RR `1.0000`) |

- **All 4 Turns**: Stateless `Doc Recall@3 = 1.0000`, `MRR@3 = 1.0000` | Conversational `Doc Recall@3 = 1.0000`, `MRR@3 = 1.0000`
- **Follow-Up Turns (2–4)**: Stateless `Doc Recall@3 = 1.0000`, `MRR@3 = 1.0000` | Conversational `Doc Recall@3 = 1.0000`, `MRR@3 = 1.0000`
- **Key Observation (Turn 2)**: Without rewriting, *"How does it handle timeouts?"* pulled an unrelated `api-error-codes.md` chunk into Top-3 (`score=-0.9592`) and yielded a weak top rerank score (`0.5293`). With standalone rewriting, all 3 retrieved chunks came from `distributed-systems-lecture.md` with strong cross-encoder relevance (`4.3451`, `3.6967`, `3.5841`).
