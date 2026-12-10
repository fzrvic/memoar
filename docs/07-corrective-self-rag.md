# 07. Corrective RAG (CRAG) & Self-RAG (*Self-Checking Tech Assistant*)

**Roadmap Project:** Tier 3 — Adaptive, Reasoning & Multimodal RAG (`07. Corrective RAG (CRAG) & Self-RAG`)  
**Trello Card:** [07. Corrective RAG (CRAG) & Self-RAG — Self-Checking Tech Assistant](https://trello.com/c/0v3p1Zuj/9-07-corrective-rag-crag-self-rag-self-checking-tech-assistant)

---

## Overview

Standard RAG assumes retrieved chunks are always relevant and up-to-date, and assumes the generated answer is faithfully grounded. Project 07 adds **Corrective RAG (CRAG)** and **Self-RAG** self-checking loops inside Memoar's shared core engine:

1. **CRAG Retrieval Grader (`src/memoar/core/corrective.py` → `grade_chunks`)**:
   - Batches retrieved chunks into a single JSON-mode LLM grading call (`relevant` | `ambiguous` | `irrelevant`, confidence `score`, and `outdated` freshness flag against `last_updated` metadata).
   - Falls back deterministically to score-based heuristic grading when `--llm none` is used or if the LLM is unavailable.
2. **Corrective Action Routing (`decide_crag_action`, `run_corrective_rag`)**:
   - **`correct`**: Drops `irrelevant` / `outdated` chunks and generates from verified local evidence.
   - **`ambiguous`**: Rewrites the query (`rewrite_corrective_query(..., target="local")`) to resolve vocabulary mismatches and runs one bounded local re-retrieval pass (`max_rewrites=1`), falling back to web search if local evidence remains weak.
   - **`incorrect` / outdated**: Rewrites into a concise search-engine query and falls back to web search (`src/memoar/core/web_search.py`), supporting zero-key `duckduckgo`, optional `tavily` (`TAVILY_API_KEY`), or `none` (offline mode).
3. **Self-RAG Grounding & Hallucination Critique (`verify_answer_grounding`, `revise_ungrounded_answer`)**:
   - Evaluates the draft answer for `ISSUP` (`fully_supported` | `partially_supported` | `unsupported`) and `ISUSE` (`useful` | `incomplete`) against retained local chunks (`[source.md]`) and web snippets (`[web:N]`).
   - Runs one bounded revision pass (`max_self_rag_retries=1`) if unsupported claims are detected.

---

## Quickstart (*Self-Checking Tech Assistant*)

```bash
# 1. Ingest the tech_docs/ corpus into index_tech/
uv run memoar --config memoar.tech.json ingest

# 2. Query with CRAG + Self-RAG enabled
uv run memoar --config memoar.tech.json query "What does ERR_GATEWAY_4012 mean?" --crag
uv run memoar --config memoar.tech.json query "Why do migrations hang with prepared statements?" --crag
uv run memoar --config memoar.tech.json query "How does HTTP/3 QUIC 0-RTT work?" --crag

# 3. Compare baseline hybrid-rerank vs. CRAG + Self-RAG
uv run memoar --config memoar.tech.json compare_corrective

# 4. Run RAGBench TechQA eval with CRAG (closed-book, no web search)
uv run memoar eval --crag --no-web-search
```

---

## Configuration (`corrective` section in `memoar.json`)

```json
"corrective": {
  "enabled": false,
  "relevance_threshold": 0.5,
  "max_rewrites": 1,
  "web_search_enabled": true,
  "web_search_provider": "duckduckgo",
  "web_search_max_results": 3,
  "web_search_api_key": null,
  "web_search_api_key_env": "TAVILY_API_KEY",
  "self_rag_enabled": true,
  "max_self_rag_retries": 1
}
```
