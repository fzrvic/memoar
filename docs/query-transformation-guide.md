# Query Transformation Guide (Multi-Query, HyDE, Decomposition & Auto Routing)

A practical reference for **pre-retrieval query transformations** in Memoar—covering *when* to use each technique, *why* it works, concrete examples from the **Research Paper Explorer** (`papers/`), and the research behind them.

> **Core Invariant:** Query transformations rewrite or expand **only the retrieval step** ([`src/memoar/core/query_transform.py`](../src/memoar/core/query_transform.py) and [`src/memoar/core/retrieval.py`](../src/memoar/core/retrieval.py)). Both `CrossEncoderReranker` and `build_grounded_prompt()` continue to evaluate relevance and ground the final answer against the **original** (or conversationally resolved) user question.

---

## 1. The Four Transformation Modes

### 1.1 Multi-Query Expansion (`--transform multi-query`)

- **Problem it solves:** Short, vague, or colloquial prompts often miss relevant chunks because they lack the exact phrasing or terminology used in the source documents.
- **How it works:** `generate_multi_queries()` prompts local `phi4-mini` to generate `N` (default `3`) diverse search variations (synonyms, formal terminology, alternative phrasings) while always keeping the original query at index `0`. Each variation is searched independently, fused with **Reciprocal Rank Fusion** (`reciprocal_rank_fusion()`), and cross-encoder reranked against the original question.
- **When to use:** Ambiguous or broad single-topic questions where you want higher recall without committing to a single hypothetical answer.

**Example (`papers/`):**

```bash
uv run memoar query "how to fix bad search queries before looking up documents" \
  --index-dir index_papers --transform multi-query --top-k 4
```

Generated variations (`phi4-mini`):
1. `how to fix bad search queries before looking up documents` *(original)*
2. `Techniques for correcting ineffective search queries prior to document retrieval`
3. `Strategies for refining search queries to improve document search outcomes`
4. `Methods for optimizing search queries to enhance document search efficiency`

---

### 1.2 HyDE — Hypothetical Document Embeddings (`--transform hyde`)

- **Problem it solves:** **Query–document vocabulary and register mismatch**. A short user question looks very different in embedding space from a dense academic paragraph or runbook section, even when both discuss the same concept.
- **How it works:** `generate_hypothetical_document()` asks `phi4-mini` to write a short (~80–140 word) *hypothetical* paper excerpt that directly answers the question. Dense vector search embeds that hypothetical passage instead of the raw question, while BM25 and `CrossEncoderReranker` still score against the original question.
- **When to use:** Conceptual *"how/why"* questions where the user's wording differs from academic or technical prose.
- **Tradeoff:** If the LLM hallucinates wrong domain terms in the hypothetical passage, dense retrieval can drift off-topic.

**Example (`papers/`):**

```bash
uv run memoar query "zero-shot dense retrieval by writing a fake answer passage to embed instead of the user prompt" \
  --index-dir index_papers --transform hyde --top-k 4
```

Generated hypothetical passage (`phi4-mini`):
> *"Zero-shot dense retrieval involves embedding a fake answer passage to replace the user prompt, enabling the..."*

In `memoar compare_transforms`, `hyde` retrieved **4/4** Top-4 chunks from `2212.10496_hyde.pdf` here, and sharpened Top-4 on *"how to fix bad search queries..."* from `2/4` to `4/4` chunks from `2305.14283_rewrite_retrieve_read.pdf`.

---

### 1.3 Query Decomposition (`--transform decompose`)

- **Problem it solves:** **Multi-part or comparative questions** spanning multiple concepts or documents. A single ranked list is often dominated by whichever sub-topic has stronger keyword/semantic matches, crowding out the other sub-topic from `top_k`.
- **How it works:** `decompose_question()` splits a compound question into 2–4 focused, self-contained sub-questions. Each sub-question is retrieved independently, and top hits are interleaved via `_round_robin_merge()` so **every sub-question is guaranteed representation** in `top_k`.
- **When to use:** Comparative (*"Compare X vs. Y"*) or multi-part questions that require evidence from multiple sections or papers.
- **Tradeoff:** Splitting a simple single-topic question unnecessarily can fragment `top_k` slots across redundant sub-queries.

**Example (`papers/`):**

```bash
uv run memoar query "How does Rewrite-Retrieve-Read train its query rewriter with reinforcement learning and how does HyDE avoid task-specific training?" \
  --index-dir index_papers --transform decompose --top-k 4
```

Decomposed sub-questions (`phi4-mini`):
1. `How does reinforcement learning contribute to training a query rewriter in Rewrite-Retrieve-Read?`
2. `How does HyDE avoid task-specific training in its approach?`

Without decomposition (`none`, `multi-query`, `hyde`), all 4 Top-4 slots went to `2305.14283_rewrite_retrieve_read.pdf` (`DocRecall@4 = 0.50`). With `decompose`, round-robin merging retrieved **both** `2305.14283_rewrite_retrieve_read.pdf` and `2212.10496_hyde.pdf` (`DocRecall@4 = 1.00`), enabling a grounded comparative answer citing both papers.

---

### 1.4 Auto Routing (`--transform auto`)

- **Problem it solves:** No single transformation is optimal for every query—applying heavy LLM transforms to exact lookups wastes latency and risks semantic drift.
- **How it works:** `classify_query_transform()` routes each query through a two-stage decision:
  1. **Fast exact-token heuristic (`_EXACT_TOKEN_RE` → `none`):** Queries containing error codes (`ERR_*`) or CLI flags (`--flag`) skip the LLM classifier and go straight to hybrid-rerank retrieval with zero added latency.
  2. **LLM rubric (`phi4-mini`):** Classifies remaining queries into `none`, `multi-query`, `hyde`, or `decompose`, falling back safely to `none` if Ollama is unreachable.

**Example:**

```bash
uv run memoar query "Compare how Lewis et al. parameterize memory in RAG versus how Self-RAG uses reflection tokens" \
  --index-dir index_papers --transform auto --top-k 4
```

---

## 2. Classification & Selection Cheat Sheet

| Problem Type | Best Method | Why It Works Better Than the Alternatives |
| :--- | :--- | :--- |
| **Exact lookup** (`ERR_*`, `--flags`, config keys) | `none` | Hybrid BM25 + dense + cross-encoder already nails exact tokens; rewriting risks diluting them. |
| **Vague / underspecified prompt** | `multi-query` | Expands synonyms and phrasing via RRF without committing to a single guessed answer. |
| **Conceptual / vocabulary-gap question** | `hyde` | Bridges the **question → declarative passage** gap in embedding space. |
| **Multi-part / comparative question** | `decompose` | Prevents one sub-topic from starving the other of `top_k` slots via round-robin merging. |

### Classification Considerations (Especially for Local SLMs)
1. **Latency budget:** `auto` adds 1 classification call + 1 transform call (except on the `none` fast path).
2. **Drift vs. recall:** Prefer `none` for exact anchors, `multi-query` for safe recall expansion, `hyde` for conceptual gaps, and `decompose` only when multiple distinct information needs exist.
3. **Composition with Conversational RAG:** In multi-turn sessions (`session_id` / interactive `memoar query`), `rewrite_standalone_query()` resolves pronouns *first*, and then the selected query transform operates on that standalone query.

---

## 3. Research References

- **Rewrite-Retrieve-Read** — Ma et al. (2023), *Query Rewriting for Retrieval-Augmented Large Language Models* (`arXiv:2305.14283`, `papers/2305.14283_rewrite_retrieve_read.pdf`): Aligns raw user queries with frozen retrievers via LLM rewriting and RL.
- **HyDE** — Gao et al. (2022), *Precise Zero-Shot Dense Retrieval without Relevance Labels* (`arXiv:2212.10496`, `papers/2212.10496_hyde.pdf`): Generates hypothetical documents to bridge query–document embedding asymmetry without task-specific training.
- **RAG-Fusion** — Rackauckas (2024), *RAG-Fusion: A New Take on Retrieval-Augmented Generation* (`arXiv:2402.03367`): Combines multi-query generation with Reciprocal Rank Fusion.
- **Query Decomposition & Multi-Step Reasoning:**
  - Zhou et al. (2022), *Least-to-Most Prompting Enables Complex Reasoning in Large Language Models* (`arXiv:2205.10625`)
  - Press et al. (2022), *Measuring and Narrowing the Compositionality Gap in Language Models* (*Self-Ask*, `arXiv:2210.03350`)
- **Step-Back Prompting** — Zheng et al. (2023), *Take a Step Back: Evoking Reasoning via Abstraction in Large Language Models* (`arXiv:2310.06117`)
- **Self-RAG** — Asai et al. (2023), *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection* (`arXiv:2310.11511`, `papers/2310.11511_self_rag.pdf`): Adaptive retrieval and self-critique via reflection tokens.
