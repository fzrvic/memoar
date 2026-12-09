# 05. Metadata-Filtered / Self-Query RAG — Implementation Plan

**Trello Card:** `05. Metadata-Filtered / Self-Query RAG — Recipe or Expense Assistant` ([Trello](https://trello.com/c/tz8JfKOA/7-05-metadata-filtered-self-query-rag-recipe-or-expense-assistant))  
**Roadmap Reference:** [`RAG_Learning_Roadmap.md`](../RAG_Learning_Roadmap.md) (Tier 2 — Smarter Retrieval & Indexing)

---

## 1. Goal & Scope

Implement **Project 05: Metadata-Filtered / Self-Query RAG (*Recipe or Expense Assistant*)** on top of Memoar's shared core engine (`src/memoar/core/`), exposing structured metadata indexing, pre-filtered hybrid retrieval, and LLM self-query extraction across both the **`memoar` CLI** and **`memoar-mcp`**.

### Core Concepts Covered
- **Structured Document Metadata & Schema Inference:** Parsing Markdown YAML frontmatter (`dates`, `categories`, `authors`, `tags`, `numeric` values, `booleans`) at ingest time, propagating metadata onto every `Chunk`, and persisting a compact `metadata_schema` in `chunks.json`.
- **Self-Query Extraction:** Using local Ollama (`phi4-mini` with `json_mode=True`) to decompose a natural-language question into:
  1. A clean **semantic search query** (content intent), and
  2. A structured **metadata filter AST** (`and` / `or` over `eq`, `ne`, `lt`, `lte`, `gt`, `gte`, `contains`, `in`), resolving relative dates (e.g., *"last month"*) against a reference date.
- **Pre-Filtered Hybrid + Rerank Retrieval:** Applying metadata predicates **before** dense cosine, BM25, RRF fusion, and Cross-Encoder reranking so non-matching high-similarity documents never crowd out valid candidates in `top_k`.

---

## 2. Target Self-Query RAG Pipeline

```mermaid
flowchart TD
    User["User (CLI / MCP)"] --> Input["Question (+ optional --self-query / --filter)"]
    Input --> Conv{"Session history present?"}
    Conv -->|"Yes"| Rewrite["rewrite_standalone_query()"]
    Conv -->|"No"| Base["Base Question"]
    Rewrite --> Base

    Base --> Mode{"Filter source"}
    Mode -->|"Explicit --filter"| ParseFilter["parse_filter_expression()"]
    Mode -->|"--self-query"| SelfQuery["extract_self_query(question, metadata_schema, today)"]
    Mode -->|"None"| Unfiltered["Unfiltered Retrieval (allowed_indices = None)"]

    SelfQuery -->|"Valid JSON + schema check"| Plan["semantic_query + FilterGroup"]
    SelfQuery -->|"Ollama offline / invalid JSON"| Fallback["Fallback: semantic_query = question, filter = None"]

    ParseFilter --> PreFilter["filter_chunk_indices(chunks, FilterGroup)"]
    Plan --> PreFilter
    PreFilter -->|"0 matches"| Empty["Grounded Empty-Match Response (no hallucinated fallback)"]
    PreFilter -->|"N matching chunks"| Transform{"--transform active?"}

    Transform -->|"none"| Retrieve["Pre-Filtered Hybrid + Cross-Encoder Rerank"]
    Transform -->|"multi-query / hyde / decompose"| TransformRetrieve["Transform on semantic_query + Pre-Filtered Retrieval"]

    Unfiltered --> Transform
    Retrieve --> Prompt["build_grounded_prompt (Chunks + Metadata + Citations)"]
    TransformRetrieve --> Prompt
    Prompt --> Generate["Ollama Grounded Answer + Citations"]
```

---

## 3. Sample Corpora (*Recipe & Expense Assistants*)

To keep the existing default runbook/lecture index (`data/` → `index/`) and Paper Explorer (`papers/` → `index_papers/`) untouched, add two lightweight, purpose-built Markdown corpora with YAML frontmatter (mirroring `papers/` → `index_papers/`):

1. **`recipes/` → `index_recipes/` (~10 Markdown recipe files)**
   - **Fields:** `title`, `category` (`pasta`, `salad`, `soup`, `dessert`, `stir-fry`), `cuisine` (`italian`, `thai`, `mexican`, `mediterranean`), `dietary` (`[vegan, gluten-free, dairy-free, vegetarian]`), `prep_minutes` (int), `calories` (int), `difficulty` (`easy`, `medium`), `author`, `date` (`YYYY-MM-DD`).
   - **Designed Retrieval Traps:** Include tempting distractors such as a *45-minute vegan mushroom pasta* and a *20-minute non-vegan carbonara pasta* alongside a *20-minute vegan garlic broccoli pasta*, so unfiltered vector search ranks the wrong recipe in `top_k` while self-query pre-filtering nails *"Show vegan pasta recipes under 30 minutes."*
2. **`expenses/` → `index_expenses/` (~10 Markdown receipt/expense files)**
   - **Fields:** `merchant`, `category` (`travel`, `meals`, `software`, `lodging`, `supplies`), `amount` (float), `currency` (`USD`), `date` (`YYYY-MM-DD`), `payment_method`, `reimbursable` (bool), `employee`.
   - **Designed Retrieval Traps:** Include travel receipts under \$50 from last month, travel receipts over \$50 from 3 months ago, and non-travel receipts over \$50 from last month, directly testing *"Travel receipts over $50 from last month."*

---

## 4. Component Design

### 4.1 Metadata Parser, Schema Inference, Filter AST & Self-Query (`src/memoar/core/metadata.py`)
Create a new framework-free module with zero extra dependencies (`pyproject.toml` stays unchanged):

- **Frontmatter Parser (`parse_frontmatter(text: str) -> tuple[dict[str, Any], str]`)**:
  - Parses leading `---` YAML-subset blocks in pure Python into typed values:
    - Booleans (`true`/`false`), ints/floats, ISO dates (`YYYY-MM-DD` kept as normalized ISO strings), inline lists (`[vegan, pasta]`), bullet lists (`- vegan`), and unquoted/quoted strings.
  - Returns `(metadata, body)` so chunking operates on clean document body text (avoiding frontmatter syntax noise inside chunk snippets).
- **Schema Inference (`infer_metadata_schema(chunks: Sequence[Chunk]) -> dict[str, Any]`)**:
  - Scans all chunks' `metadata` dicts and summarizes each field:
    - `type`: `"number"` | `"boolean"` | `"date"` | `"list"` | `"string"`
    - `min` / `max` for numeric and date fields
    - `values` (sorted distinct values, capped at e.g. 20) for categorical/list fields
  - Compact enough to embed directly in the `phi4-mini` self-query prompt and `memoar://index/status`.
- **Filter AST & Evaluator**:
  - `FilterCondition(field: str, op: str, value: Any)` where `op` is one of `eq`, `ne`, `lt`, `lte`, `gt`, `gte`, `contains`, `in`.
  - `FilterGroup(logic: Literal["and", "or"], conditions: list[FilterCondition | FilterGroup])` with `to_dict()` / `from_dict()`.
  - `parse_filter_expression(expr: str) -> FilterGroup`: Supports both JSON filter dicts and simple CLI expressions (e.g., `"category=travel AND amount>50 AND date>=2026-11-01"` or `"dietary~vegan AND prep_minutes<=30"`).
  - `matches_filter(metadata: dict[str, Any], filt: FilterGroup | FilterCondition) -> bool`:
    - Case-insensitive string matching (`eq`, `ne`, `contains`).
    - List membership (`contains` checks item in list; `eq` on a list field also checks membership for LLM resilience).
    - Numeric comparison (`float` coercion) and ISO-8601 date string comparison (`YYYY-MM-DD`).
    - Missing field evaluates to `False` (never crashes on heterogeneous corpora).
  - `filter_chunk_indices(chunks: Sequence[Chunk], filt: FilterGroup) -> set[int]`: Returns matching chunk indices.
- **LLM Self-Query Extractor (`extract_self_query(...) -> SelfQueryPlan`)**:
  - `SelfQueryPlan` dataclass: `semantic_query`, `filter: FilterGroup | None`, `raw_response`, `fallback_used`, `error`.
  - Uses `call_ollama(..., temperature=0.0, json_mode=True)` (leveraging the existing `json_mode` parameter in `src/memoar/core/generation.py`).
  - Prompt provides:
    - The index's `metadata_schema` (exact field names, types, allowed values, min/max).
    - Reference date (`today: date`, defaulting to `date.today()` and injectable for deterministic testing) with explicit instruction for resolving *"last month"*, *"this year"*, *"yesterday"*, etc. into concrete `gte`/`lte` ISO date bounds.
    - Strict JSON schema example: `{"semantic_query": "...", "filter": {"logic": "and", "conditions": [...]}}` (or `"filter": null` when no structured constraints exist).
  - **Sanitization & Fallback:** Strips unknown fields not present in `metadata_schema`, validates operators by field type, drops empty conditions, and falls back to `SelfQueryPlan(semantic_query=question, filter=None, fallback_used=True)` if Ollama is unreachable or returns malformed JSON.

### 4.2 Chunking, Store & Ingest (`chunking.py`, `store.py`, `ingest.py`)
- **`src/memoar/core/chunking.py`**:
  - Add `metadata: dict[str, Any] = field(default_factory=dict)` to `Chunk`, updating `to_dict()` and `from_dict()` (default `{}` for backward compatibility with existing `index/chunks.json` and `index_papers/chunks.json`).
  - Update `fixed_size_chunk(..., metadata: dict[str, Any] | None = None)` to attach a shallow copy of `metadata` to every generated `Chunk`.
  - Add `load_documents_with_metadata(data_dir: Path) -> list[tuple[str, str, dict[str, Any]]]` (parsing frontmatter on `.md` files and extracting basic file/PDF metadata on `.pdf` files), while preserving `load_documents(data_dir)` for existing callers.
- **`src/memoar/core/store.py`**:
  - Add `metadata_schema: dict[str, Any] = field(default_factory=dict)` to `IndexData`, persisted at the top level of `chunks.json` in `save_index()` and loaded with fallback `{}` in `load_index()`.
- **`src/memoar/core/ingest.py`**:
  - Use `load_documents_with_metadata(cfg.data_dir)` during `run_ingest()`, propagate metadata into chunks, compute `infer_metadata_schema(all_chunks)`, and save into `chunks.json`.
  - Surface `metadata_fields: list[str]` in `IngestResult` and `format_ingest_result()`.

### 4.3 Pre-Filtered Retrieval, Prompting & Service (`retrieval.py`, `generation.py`, `service.py`)
- **`src/memoar/core/retrieval.py`**:
  - Add `allowed_indices: set[int] | None = None` to `QueryService._retrieve_indices(...)`:
    - When `allowed_indices` is provided and empty, return `[]` immediately.
    - When `allowed_indices` is non-empty, restrict `bm25` argmax/top-k, `naive` cosine top-k, `hybrid` RRF input lists, and `hybrid-rerank` candidate pool strictly to indices in `allowed_indices`.
  - Propagate `allowed_indices` into `retrieve(...)` and `retrieve_transformed(...)` (so `multi-query`, `hyde`, and `decompose` all respect metadata constraints across every sub-query).
  - Extend `QueryService.ask(...)` with `self_query: bool = False`, `metadata_filter: FilterGroup | dict[str, Any] | str | None = None`, and `reference_date: date | None = None`:
    1. Run conversational query rewrite first if session history exists.
    2. Resolve filter: explicit `metadata_filter` takes precedence (or merges `AND` with `extract_self_query()` if both are passed); if `self_query=True` and `metadata_schema` is non-empty, run `extract_self_query()`.
    3. Compute `allowed_indices = filter_chunk_indices(self.chunks, active_filter)`.
    4. Retrieve within `allowed_indices` using `semantic_query` (falling back to original `search_query` if `semantic_query` is empty, e.g., pure filter query like *"Show all travel receipts over $50"*).
- **`src/memoar/core/generation.py`**:
  - Extend `QueryResult` with:
    - `semantic_query: str | None = None`
    - `applied_filter: dict[str, Any] | None = None`
    - `matched_chunk_count: int | None = None`
  - Include a compact `Metadata: ...` line on each excerpt block in `build_grounded_prompt()` when `chunk.metadata` is non-empty, so `phi4-mini` can read exact numeric/date attributes (e.g., `prep_minutes: 20`, `amount: 84.50`) and cite `[source.md]`.
  - When `retrieved` is empty after strict filtering, return a clear grounded message (`"No indexed documents match the requested metadata filters."`) rather than calling Ollama with an empty context block.
  - Update `format_query_result()` to display `Semantic Query`, `Applied Filter`, and `Matched Chunks`.
- **`src/memoar/core/service.py`**:
  - Add `self_query: bool = False`, `metadata_filter: dict[str, Any] | str | None = None`, and `reference_date: str | None = None` to `MemoarService.search()` and `MemoarService.ask()`.
  - Include `metadata` in each returned chunk dict and `applied_filter` / `semantic_query` / `matched_chunk_count` in top-level response dicts.
  - Expose `metadata_schema` inside `MemoarService.index_status()`.

### 4.4 Empirical Comparison (`src/memoar/core/compare.py`)
- Add `run_self_query_comparison(...)` and `format_self_query_comparison_report(...)` evaluating **Unfiltered `hybrid-rerank`** vs. **Self-Query + Pre-Filtered `hybrid-rerank`** across curated multi-constraint queries on `index_recipes/` and/or `index_expenses/`:
  - **Metrics:** `Filter Precision@k` (fraction of top-k chunks satisfying all ground-truth constraints), `Doc Recall@k`, and `MRR@k`.

### 4.5 CLI & MCP Interfaces (`src/memoar/cli.py`, `src/memoar/mcp_server.py`)
- **`src/memoar/cli.py`**:
  - Add `--self-query` (boolean) and `--filter` (string expression or JSON) to `memoar query`.
  - Add interactive `/schema` command in `memoar query` REPL to print the current index's `metadata_schema`.
  - Add `memoar compare_self_query` (alias `compare-self-query`) subcommand.
  - Support `MEMOAR_SELF_QUERY` env / config default if desired (keeping default `False` for backward compatibility).
- **`src/memoar/mcp_server.py`**:
  - Add optional `self_query: bool = False` and `metadata_filter: dict[str, Any] | str | None = None` to `memoar_search` and `memoar_ask`.
  - `memoar://index/status` automatically exposes `metadata_schema` so MCP clients can inspect filterable fields before querying.

---

## 5. Key Design Decisions

| Decision | Choice | Rationale |
| :--- | :--- | :--- |
| **Frontmatter parser** | Built-in pure-Python YAML-subset parser | Preserves Memoar's minimal, zero-extra-dependency footprint (`pyproject.toml`). |
| **Filter timing** | **Pre-filtering** (`allowed_indices`) before dense/BM25/RRF/rerank | Prevents semantically similar but constraint-violating chunks from filling `top_k` and yielding 0 post-filtered results. |
| **Empty filter matches** | Return 0 chunks + explicit diagnostic message (no silent relaxation) | Returning a 45-minute non-vegan dish for *"vegan under 30 minutes"* breaks user trust; callers can explicitly retry without filters. |
| **Schema-grounded LLM prompt** | Infer `metadata_schema` at ingest and inject into `extract_self_query` | Keeps the self-query extractor domain-agnostic (works identically for recipes, expenses, or future corpora without hardcoded field names). |
| **Structured extraction** | `call_ollama(..., temperature=0.0, json_mode=True)` + field/op validator | Reuses existing Ollama JSON mode (`generation.py`) and safely degrades to unfiltered search if local Ollama is offline or emits invalid JSON. |
| **Backward compatibility** | Default `metadata={}` and `metadata_schema={}` on load | Existing `index/` and `index_papers/` artifacts continue working without re-ingestion. |

---

## 6. Verification & Deliverables

1. **Automated Unit & Integration Tests (`tests/test_metadata.py`, `tests/test_cli.py`, `tests/test_mcp_stdio.py`)**:
   - Frontmatter parsing across strings, ints/floats, booleans, ISO dates, inline/bullet lists, and docs without frontmatter.
   - `chunks.json` backward compatibility (loading legacy indexes without `metadata` / `metadata_schema`).
   - Filter AST evaluation (`eq`, `ne`, `lt`, `lte`, `gt`, `gte`, `contains`, `in`, `and`, `or`) and CLI expression parsing.
   - Pre-filtering proof test: verifies a lower-cosine matching chunk beats a higher-cosine constraint-violating chunk when `allowed_indices` is enforced.
   - `extract_self_query` with mocked Ollama covering relative date resolution (*"last month"*), unknown-field pruning, and offline/invalid-JSON fallback.
   - CLI parser tests for `--self-query`, `--filter`, and `compare_self_query`.
   - End-to-end stdio MCP test for `memoar_search(..., metadata_filter=...)` and `memoar://index/status` schema exposure.
2. **Live Verification**:
   - Ingest `recipes/` → `index_recipes/` and `expenses/` → `index_expenses/`.
   - Run `uv run memoar compare_self_query --index-dir index_recipes` and `uv run memoar query` with `--self-query` against local `phi4-mini` on *"Show vegan pasta recipes under 30 minutes"* and *"Travel receipts over $50 from last month."*
   - Run `uv run --no-sync pytest -v` and confirm all existing + new tests pass.
3. **Documentation & Board Update**:
   - Create `docs/05-metadata-filtered-self-query-rag.md` (architecture + benchmark comparison results) and update `README.md`.
   - Update Trello card `05. Metadata-Filtered / Self-Query RAG — Recipe or Expense Assistant` with results and move to `done`.
