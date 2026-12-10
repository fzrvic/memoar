# 06. Hierarchical / Contextual RAG (*Long Policy / Handbook Assistant*)

**Roadmap Project:** Tier 2 — Smarter Retrieval & Indexing (`06. Hierarchical / Contextual RAG`)  
**Trello Card:** [06. Hierarchical / Contextual RAG — Long Policy / Handbook Assistant](https://trello.com/c/COSbBB3B/8-06-hierarchical-contextual-rag-long-policy-handbook-assistant)

---

## Overview

Flat fixed-size chunking forces an uncomfortable trade-off on long manuals and policy handbooks:
- **Small chunks** match pinpoint queries accurately, but cut off exceptions, conditions, and surrounding rules.
- **Large chunks** preserve context for the LLM, but dilute vector embeddings and hurt retrieval precision.

Memoar solves this by decoupling **what is indexed** from **what is passed to the LLM**:
1. **Hierarchical Parent–Child Chunking (`src/memoar/core/hierarchical.py`)**:
   - Splits Markdown documents along `#`–`######` heading boundaries (ignoring fenced code blocks, with paragraph-aware fallback for oversized or heading-less sections) into coarse **`ParentSection`** blocks (`parent_size=1600`, `parent_overlap=160`).
   - Slices each parent into small **child `Chunk`s** (`child_size=280`, `child_overlap=50`) linked by `parent_id` and `section_title`.
2. **Contextual Retrieval (`context_prefix` → `chunk.index_text`)**:
   - Prepends document + heading breadcrumb + section lead summary (`--contextualize structural`, default, zero-LLM) or a 1–2 sentence `phi4-mini` situating context (`--contextualize llm`) to each child chunk before dense embedding, BM25 indexing, and Cross-Encoder reranking.
   - Raw `chunk.text` and global character offsets remain untouched.
3. **Small-to-Big Parent Expansion (`expand_to_parents`)**:
   - Retrieves and reranks at the child level, then maps winning child chunks to their deduplicated `ParentSection`s (preserving top child rank/score) before building the grounded prompt.
   - Automatically enabled when an index contains `parents`, and toggleable via `--no-expand-parents` (CLI) or `expand_parents=False` (MCP/service) for A/B inspection.

---

## Quickstart (*Long Policy / Handbook Assistant*)

```bash
# 1. Build hierarchical + contextual index over handbook/
uv run memoar ingest --data-dir handbook --index-dir index_handbook --hierarchical

# 2. Query with automatic small-to-big parent expansion
uv run memoar query "How many days in advance must parental leave requests be submitted in Workday?" --index-dir index_handbook

# 3. Compare child-only vs. small-to-big parent expansion
uv run memoar compare_hierarchical --index-dir index_handbook
```

---

## Benchmark Results (`memoar compare_hierarchical --index-dir index_handbook`)

Evaluated across 5 policy/handbook queries (`handbook/engineering-employee-handbook.md` and `handbook/security-compliance-manual.md`, `strategy=hybrid-rerank`, `top_k=3`):

| Mode | Clause Recall | Doc Recall@3 | Avg Context Chars |
| :--- | :---: | :---: | :---: |
| `child-only` (`expand_parents=False`) | `0.9000` | `1.0000` | `690` |
| `small-to-big` (`expand_parents=True`) | **`1.0000`** | **`1.0000`** | `1235` |

On *"How many days in advance must parental leave requests be submitted in Workday?"*, `context_prefix` enabled the child retriever to locate the exact Workday rule even though the 280-char child window only said *"requests under this tier"*, and parent expansion restored the full `### 3.2 Parental Leave` section (eligibility, 16-week duration, 10-business-day rule, and emergency exemption).
