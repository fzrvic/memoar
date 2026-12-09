# 05 — Metadata-Filtered / Self-Query RAG Architecture (*Recipe & Expense Assistants*)

## 1. Overview

**Goal:** Implement **Project 05: Metadata-Filtered / Self-Query RAG** from [`RAG_Learning_Roadmap.md`](../RAG_Learning_Roadmap.md) on top of Memoar's shared core engine (`src/memoar/core/`), adding YAML frontmatter metadata indexing, schema-guided LLM self-query extraction, and pre-filtered hybrid retrieval across both **`memoar` CLI** and **`memoar-mcp`**.

**Core Concepts:**
- **Structured Metadata & Schema Inference ([`src/memoar/core/metadata.py`](../src/memoar/core/metadata.py)):** Parses Markdown YAML frontmatter (`dates`, `categories`, `authors`, `tags`, `numbers`, `booleans`) at ingest time, attaches metadata onto every `Chunk`, and persists an inferred `metadata_schema` in `chunks.json`.
- **Self-Query Extraction:** Uses local Ollama (`phi4-mini` with `json_mode=True`) to split a natural-language question into a `semantic_query` and a structured `FilterGroup` (`and` / `or` over `eq`, `ne`, `lt`, `lte`, `gt`, `gte`, `contains`, `in`), resolving relative dates (e.g., *"last month"*) against a reference date.
- **Pre-Filtered Hybrid + Rerank Retrieval ([`src/memoar/core/retrieval.py`](../src/memoar/core/retrieval.py)):** Restricts dense cosine, BM25, RRF fusion, and Cross-Encoder reranking to `allowed_indices` **before** top-k selection, preventing high-similarity constraint-violating chunks from crowding out valid matches.

---

## 2. Self-Query RAG Pipeline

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
    PreFilter -->|"0 matches"| Empty["Grounded Empty-Match Response"]
    PreFilter -->|"N matching chunks"| Retrieve["Pre-Filtered Hybrid + Rerank (composes with --transform)"]
    Unfiltered --> Retrieve

    Retrieve --> Prompt["build_grounded_prompt (Chunks + Metadata + Citations)"]
    Prompt --> Gen["Ollama Grounded Answer + Citations"]
```

---

## 3. Sample Corpora & Usage

- **Recipe Assistant (`recipes/` → `index_recipes/`):** 9 Markdown recipes (`16` chunks) with `title`, `category`, `cuisine`, `dietary`, `prep_minutes`, `calories`, `difficulty`, `author`, and `date`.
- **Expense Assistant (`expenses/` → `index_expenses/`):** 8 Markdown receipts (`8` chunks) with `merchant`, `category`, `amount`, `currency`, `date`, `payment_method`, `reimbursable`, and `employee`.

```bash
# Ingest recipes and expenses
uv run memoar ingest --data-dir recipes --index-dir index_recipes
uv run memoar ingest --data-dir expenses --index-dir index_expenses

# Natural-language self-query (LLM extracts filters + semantic query)
uv run memoar query "Show vegan pasta recipes under 30 minutes" --index-dir index_recipes --self-query
uv run memoar query "Travel receipts over \$50 from last month" --index-dir index_expenses --self-query --reference-date 2026-12-09

# Deterministic explicit metadata filter (works even with --llm none)
uv run memoar query "pasta" --index-dir index_recipes --filter "dietary~vegan AND prep_minutes<30" --llm none

# Side-by-side benchmark
uv run memoar compare_self_query --index-dir index_recipes
uv run memoar compare_self_query --index-dir index_expenses
```

---

## 4. Empirical Comparison (`memoar compare_self_query`)

Run with `strategy=hybrid-rerank`, `top_k=3`, `ref_date=2026-12-09`, and local Ollama `phi4-mini`:

### Expense Assistant (`index_expenses/`, 8 chunks)

| Query | Unfiltered (`FilterPrec@3` / `Recall@3` / `MRR@3`) | Self-Query (`FilterPrec@3` / `Recall@3` / `MRR@3`) |
| --- | --- | --- |
| 1. *Travel receipts over \$50 from last month* | `0.67` / `1.00` / `0.5000` (Dec 3 shuttle ranked #1) | **`1.00` / `1.00` / `1.0000`** |
| 2. *Non-reimbursable software expenses over \$100* | `0.33` / `1.00` / `1.0000` | **`1.00` / `1.00` / `1.0000`** |
| 3. *Reimbursable meals or lodging from November 2026* | `0.67` / `1.00` / `0.5000` (non-reimbursable SaaS #1) | **`1.00` / `1.00` / `1.0000`** |
| **Average** | `0.5556` / `1.0000` / `0.6667` | **`1.0000` / `1.0000` / `1.0000`** |

### Recipe Assistant (`index_recipes/`, 16 chunks)

| Query | Unfiltered (`FilterPrec@3` / `Recall@3` / `MRR@3`) | Self-Query (`FilterPrec@3` / `Recall@3` / `MRR@3`) |
| --- | --- | --- |
| 1. *Show vegan pasta recipes under 30 minutes* | `0.33` / `0.50` / `0.5000` (45-min cashew pasta #1) | **`1.00` / `1.00` / `1.0000`** |
| 2. *Quick gluten-free desserts under 350 calories* | `0.00` / `0.00` / `0.0000` | `0.00` / `0.00` / `0.0000` (`phi4-mini` returned `filter: null`) |
| 3. *Mediterranean dishes by Nadia Karim under 30 minutes* | `0.00` / `0.00` / `0.0000` | `0.00` / `0.00` / `0.0000` (`phi4-mini` returned `filter: null`) |
| **Average** | `0.1111` / `0.1667` / `0.1667` | **`0.3333` / `0.3333` / `0.3333`** |

### Key Takeaways
1. **Pre-filtering eliminates false-positive distractors:** Without filtering, December travel (`2026-12-03-city-shuttle.md`) and 45-minute vegan pasta (`creamy-cashew-mushroom-pasta.md`) outranked valid matches in `top_k=3`. Pre-filtering lifted `FilterPrec@3` to **1.0000** on all extracted queries.
2. **Small local LLMs (`phi4-mini`) need explicit schema + boolean/date rules:** Prompting `phi4-mini` in JSON mode with calendar-month bounds (`last month` → `2026-11-01`..`2026-11-30`), negative-boolean guidance (`eq false` instead of `ne false`), and `in` list rules pushed `index_expenses` to **1.0000** across all three queries, while `recipes` Queries 2–3 illustrate why deterministic `--filter` remains valuable when a small local model under-extracts filters.
