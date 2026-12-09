# 04 — Query-Transformation RAG Architecture (*Research Paper Explorer*)

## 1. Overview

**Goal:** Implement **Project 04: Query-Transformation RAG (*Research Paper Explorer*)** from [`RAG_Learning_Roadmap.md`](../RAG_Learning_Roadmap.md) on top of Memoar's shared core engine (`src/memoar/core/`), adding pre-retrieval query transformations and arXiv PDF ingestion across both **`memoar` CLI** and **`memoar-mcp`**. (See [`query-transformation-guide.md`](query-transformation-guide.md) for a conceptual deep-dive, examples, and research references.)

**Core Concepts:**
- **Multi-Query Expansion (RAG-Fusion):** Generates `N` diverse query formulations with local `phi4-mini`, retrieves candidate chunks for each, and fuses rankings via Reciprocal Rank Fusion (`reciprocal_rank_fusion()`).
- **HyDE (Hypothetical Document Embeddings):** Generates a concise hypothetical paper passage answering the prompt, embeds that passage for dense cosine retrieval (bridging query-to-paper vocabulary gaps), and reranks candidates against the original user question.
- **Query Decomposition:** Breaks complex or comparative multi-part questions into 2–4 self-contained sub-questions, retrieves per sub-question, and merges top results round-robin so every sub-topic is represented in `top_k`.
- **Auto Routing (`--transform auto`):** Skips transformation for exact-token lookups (`ERR_*`, `--flags`) and classifies vague/conceptual/multi-part questions into `none`, `multi-query`, `hyde`, or `decompose`.

---

## 2. Query-Transformation Pipeline

```mermaid
flowchart TD
    User["User (CLI / MCP / Eval)"] --> Input["Question (+ optional session history)"]
    Input --> Conv{"History present?"}
    Conv -->|"Yes"| ConvRewrite["rewrite_standalone_query()"]
    Conv -->|"No"| Base["Base Question"]
    ConvRewrite --> Base

    Base --> Mode{"transform mode"}
    Mode -->|"none"| Direct["Hybrid-Rerank Retrieval"]
    Mode -->|"multi-query"| MQ["generate_multi_queries() -> RRF Fusion -> Rerank"]
    Mode -->|"hyde"| HyDE["generate_hypothetical_document() -> Embed Passage -> Hybrid + Rerank (vs Base)"]
    Mode -->|"decompose"| Dec["decompose_question() -> Per-Subquery Retrieval -> Round-Robin Merge"]

    Direct --> Prompt["build_grounded_prompt (Chunks + Citations)"]
    MQ --> Prompt
    HyDE --> Prompt
    Dec --> Prompt
    Prompt --> Gen["Ollama Grounded Answer + [.md / .pdf] Citations"]
```

---

## 3. Components

### Research Paper Explorer Corpus (`papers/` & PDF Ingestion)
- **PDF Extraction ([`src/memoar/core/chunking.py`](../src/memoar/core/chunking.py)):** Uses `pymupdf` in `extract_pdf_text()` to extract cleaned per-page text (`[Page N]`), rejoining hyphenated line wraps, and exposes `load_documents()` for both `*.md` and `*.pdf`.
- **Curated arXiv Collection (`papers/`):**
  - `2005.11401_rag.pdf` — Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
  - `2212.10496_hyde.pdf` — Gao et al., *Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)*
  - `2305.14283_rewrite_retrieve_read.pdf` — Ma et al., *Query Rewriting for Retrieval-Augmented Large Language Models*
  - `2310.11511_self_rag.pdf` — Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*
- Indexing `papers/` into `index_papers/` (`uv run python scripts/download_papers.py && uv run memoar ingest --data-dir papers --index-dir index_papers`) produces `843` chunks across `4` PDFs (`size=400`, `overlap=80`).

### Query Transformation Core ([`src/memoar/core/query_transform.py`](../src/memoar/core/query_transform.py))
- **`QUERY_TRANSFORMS`**: `("none", "multi-query", "hyde", "decompose", "auto")`.
- **`TransformResult`**: Stores `mode_requested`, `mode_applied`, `original_query`, `queries`, `hypothetical_doc`, and `fallback_used`.
- **`generate_multi_queries()`**, **`generate_hypothetical_document()`**, **`decompose_question()`**, **`classify_query_transform()`**, and **`transform_query()`**: All clean prefixes/numbering/quotes and fall back cleanly to the original query if Ollama is unreachable.

### Retrieval, Service, CLI & MCP
- **[`retrieval.py`](../src/memoar/core/retrieval.py)**: `QueryService.retrieve_transformed(...)` and `QueryService.ask(..., transform=..., num_variations=...)` (composing cleanly after `rewrite_standalone_query()` in multi-turn sessions).
- **[`generation.py`](../src/memoar/core/generation.py)**: `QueryResult` transformation fields, `format_query_result()` display, `temperature` support on `call_ollama()`, and `_CITATION_RE` updated for both `.md` and `.pdf` inline citations.
- **[`service.py`](../src/memoar/core/service.py)**: `MemoarService.search(...)` and `MemoarService.ask(...)` accept `transform` and `num_variations`; `read_document()` extracts PDF text when reading `.pdf` sources.
- **[`cli.py`](../src/memoar/cli.py) & [`mcp_server.py`](../src/memoar/mcp_server.py)**: Exposes `--transform` / `--num-variations` on `memoar query`, `memoar eval`, `memoar mcp`, `memoar_search`, and `memoar_ask`, plus `memoar compare_transforms` (`compare-transforms`).

---

## 4. Empirical Comparison (`memoar compare_transforms --index-dir index_papers`)

Run against the 4-PDF Research Paper Explorer index (`843` chunks) with `strategy=hybrid-rerank`, `top_k=4`, and local Ollama `phi4-mini`:

| Query | Type | `none` | `multi-query` | `hyde` | `decompose` |
| --- | --- | --- | --- | --- | --- |
| 1. *how to fix bad search queries before looking up documents* | Vague | `1.00` (2/4 target) | `1.00` (2/4 target) | **`1.00` (4/4 target)** | `1.00` (3/4 target) |
| 2. *zero-shot dense retrieval by writing a fake answer passage...* | Conceptual | `1.00` | `1.00` | `1.00` | `1.00` |
| 3. *Compare how Lewis et al. parameterize memory in RAG versus how Self-RAG uses reflection tokens...* | Multi-part | `0.50` (`self_rag` only) | `0.50` (`self_rag` only) | `0.50` (`self_rag` only) | **`1.00` (`self_rag` + `rag`)** |
| 4. *How does Rewrite-Retrieve-Read train its query rewriter with RL and how does HyDE avoid task-specific training?* | Multi-part | `0.50` (`rrr` only) | `0.50` (`rrr` only) | `0.50` (`rrr` only) | **`1.00` (`rrr` + `hyde`)** |
| **Average (`Doc Recall@4` / `MRR@4`)** | All 4 | `0.7500` / `1.0000` | `0.7500` / `1.0000` | `0.7500` / `1.0000` | **`1.0000` / `1.0000`** |

### Key Takeaways
1. **Multi-part questions fail under single-query retrieval:** On Queries 3 and 4, `none`, `multi-query`, and `hyde` all filled all 4 slots with chunks from just one paper (`DocRecall@4 = 0.50`). `decompose` split each question into 2 focused sub-questions and retrieved relevant passages from **both** papers (`DocRecall@4 = 1.00`).
2. **HyDE sharpens vague-to-academic retrieval:** On Query 1 (*"how to fix bad search queries..."*), `none` and `multi-query` mixed 2 `rag.pdf` chunks into Top-4, whereas `hyde` filled **4/4** Top-4 slots with `2305.14283_rewrite_retrieve_read.pdf`.
3. **End-to-end grounded synthesis (`memoar query --transform decompose`):** On Query 4, `phi4-mini` produced an accurate comparative answer citing both `[2305.14283_rewrite_retrieve_read.pdf]` and `[2212.10496_hyde.pdf]`.
