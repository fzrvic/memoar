# 02 — Hybrid Search + Reranking RAG Architecture

## 1. Overview

**Goal:** Build the *API & Error-Code Docs Assistant* from [`RAG_Learning_Roadmap.md`](../RAG_Learning_Roadmap.md), combining semantic dense search with exact-keyword sparse search and a cross-encoder reranker so exact error codes, CLI flags, and natural-language synonyms all retrieve accurately.

**What Builds on Project 01:**
- Reuses the exact same chunking (`size=400, overlap=80`), `index/chunks.json`, and `index/embeddings.npy` from [01 — Naive RAG](01-naive-rag.md).
- [`BM25Index`](../src/memoar/bm25.py#L68-L121) is built in memory from `chunks.json` inside `QueryService.__init__`, so switching between `naive`, `bm25`, `hybrid`, and `hybrid-rerank` requires **no re-ingestion**.

---

## 2. Architecture Diagram

```mermaid
flowchart TD
    Q["User Question"] --> D["Dense Retrieval: cosine_similarity() -> top candidate_k (default 20)"]
    Q --> B["Sparse Retrieval: BM25Index.score_all() -> top candidate_k (score > 0)"]
    D --> RRF["reciprocal_rank_fusion(k=60)"]
    B --> RRF

    RRF -->|"--strategy hybrid"| H["Top-k by RRF Score"]
    RRF -->|"--strategy hybrid-rerank (default)"| POOL["Top candidate_k Fused Chunks"]
    POOL --> CE["CrossEncoderReranker (cross-encoder/ms-marco-MiniLM-L-6-v2)"]
    CE --> TOP["Top-k by Rerank Logit"]

    H --> P["build_grounded_prompt()"]
    TOP --> P
    P --> O["call_ollama() (phi4-mini)"]
    O --> A["Grounded Answer + [source.md] Citations"]
```

---

## 3. Retrieval Strategy Matrix

Defined in `RETRIEVAL_STRATEGIES` ([`src/memoar/query.py`](../src/memoar/query.py#L21-L27)):

| Strategy | Signals Used | Score Label | Relative Cost | Best-Fit Queries |
| --- | --- | --- | --- | --- |
| `naive` | Dense embeddings (`all-MiniLM-L6-v2`) | `cosine` | Fast (single dot product) | Pure synonyms / conceptual phrasing |
| `bm25` | Sparse Okapi BM25 (`k1=1.5, b=0.75`) | `bm25` | Fast (in-memory inverted counts) | Exact error codes, flags, product IDs |
| `hybrid` | Dense + BM25 via RRF (`k=60`) | `rrf` | Fast (two ranked lists fused) | Mixed semantic + exact identifiers |
| `hybrid-rerank` *(default)* | RRF candidate pool (`candidate_k=20`) + Cross-Encoder | `rerank` | Slower (`candidate_k` forward passes) | High-precision top-$k$ ordering across mixed queries |

---

## 4. Components

### Sparse Okapi BM25 ([`src/memoar/bm25.py`](../src/memoar/bm25.py))
- **Technical-Identifier Tokenizer ([`tokenize_for_bm25()`](../src/memoar/bm25.py#L54-L65)):**
  - Lowercases text, strips English `_STOP_WORDS` (34 words such as `"a"`, `"is"`, `"the"`, `"what"`, `"how"`), and matches compound tokens via `[a-z0-9]+(?:[-_.][a-z0-9]+)*`.
  - Preserves the full compound token (e.g., `err_upstream_5024`, `--rollback-on-5xx` → `rollback-on-5xx`, `pg_basebackup`) **and** emits split alphanumeric sub-parts (`err`, `upstream`, `5024`, `rollback`, `5xx`), allowing both exact code matches and partial code queries (`"5024 gateway failure"`) to hit.
- **Okapi BM25 Scoring ([`BM25Index`](../src/memoar/bm25.py#L68-L121), `k1=1.5, b=0.75`):**
  - Uses Lucene-style non-negative IDF:
    $$\text{idf}(t) = \ln\!\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$$
  - Scores each chunk with length normalization against average document length $\text{avgdl}$:
    $$\text{score}(q, d) = \sum_{t \in q} \text{idf}(t) \cdot \frac{\text{tf}(t, d) \cdot (k_1 + 1)}{\text{tf}(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

### Reciprocal Rank Fusion & Cross-Encoder ([`src/memoar/rerank.py`](../src/memoar/rerank.py))
- **RRF ([`reciprocal_rank_fusion()`](../src/memoar/rerank.py#L12-L30), `k=60`):**
  - Accumulates rank-based scores across `dense_ranked` and `bm25_ranked` using 1-based positions:
    $$\text{RRF}(d) = \sum_{r \in \text{rankings}} \frac{1}{k + \text{rank}_r(d)}$$
  - Deterministic tie-breaking by descending score, first-seen order, and chunk index.
- **Cross-Encoder Reranker ([`CrossEncoderReranker`](../src/memoar/rerank.py#L33-L56)):**
  - Wraps `cross-encoder/ms-marco-MiniLM-L-6-v2` (lazy-imported from `sentence_transformers.CrossEncoder`).
  - Scores every `(query, chunk.text)` pair in the fused `candidate_k` pool jointly and sorts by raw relevance logit descending to select final top-$k$.

### Pipeline Integration & Reference Corpus
- **[`QueryService.retrieve()`](../src/memoar/query.py#L164-L205):** Dispatches across `RETRIEVAL_STRATEGIES`; in `hybrid` and `hybrid-rerank`, builds `pool = min(max(candidate_k, k), len(chunks))` and filters `bm25_scores > 0` before RRF fusion.
- **[`compare.py`](../src/memoar/compare.py#L172-L226):** Adds `HYBRID_CURATED_QUERIES`, [`run_hybrid_comparison()`](../src/memoar/compare.py#L189-L208), and `uv run memoar compare_hybrid` (`compare-hybrid`).
- **[`eval.py`](../src/memoar/eval.py#L370-L597):** Accepts `--strategy` and `--candidate-k` and saves both `eval/latest_results.json` and `eval/results_<strategy>.json`.
- **New Reference Docs:** [`data/api-error-codes.md`](../data/api-error-codes.md) (`ERR_AUTH_4019`, `ERR_QUOTA_4291`, `ERR_UPSTREAM_5024`, `ERR_WEBHOOK_5042`) and [`data/cli-flags-reference.md`](../data/cli-flags-reference.md) (`deployctl` flags), expanding the local corpus to `6 files -> 25 chunks`.

---

## 5. Bi-Encoder vs. Cross-Encoder

- **Bi-Encoder (`all-MiniLM-L6-v2`):** Encodes documents offline and the query once at query time, comparing independent vectors via dot product. Fast across thousands of chunks, but compresses a chunk into 384 numbers before seeing the query.
- **Cross-Encoder (`ms-marco-MiniLM-L-6-v2`):** Feeds `[CLS] query [SEP] chunk [SEP]` through full cross-attention so every query token interacts directly with every chunk token. Far sharper at fine-grained relevance ordering, but too slow to run over an entire corpus—so it runs only on the top `candidate_k=20` RRF pool.

---

## 6. Design Decisions

- **Filter zero-score BM25 hits before RRF:** `bm25_ranked` excludes chunks with `bm25_scores[i] == 0`, preventing non-matching chunks from getting arbitrary top ranks via `argsort` order and polluting RRF.
- **RRF over weighted score summation:** Dense cosine scores (`[-1, 1]`) and BM25 scores (`[0, \infty)`) live on incompatible scales; RRF uses ranks only and needs no score calibration.
- **Lazy Cross-Encoder loading:** `_get_reranker()` only loads `ms-marco-MiniLM-L-6-v2` when `strategy == "hybrid-rerank"`, keeping `--help`, `naive`, `bm25`, and `hybrid` fast.

---

## 7. Experiment Results

### Local API & CLI Comparison (`uv run memoar compare_hybrid`)
- **`"What does deployctl --rollback-on-5xx do?"`**: `naive` ranked the wrong flag section (`cli-flags-reference.md::chunk_3`, `--strict-schema-lock`, `0.5649`) #1 ahead of `chunk_1` (`0.5636`). `bm25` (`9.9525`), `hybrid` (`0.0325`), and `hybrid-rerank` (`5.8982`) all placed `chunk_1` (`--rollback-on-5xx`) at #1.
- **`"How do we prevent duplicate charges when retrying after a 5024 gateway failure?"`**: `naive` missed `api-error-codes.md::chunk_3` (`Idempotency-Key`) in Top-2 (`nginx-runbook.md::chunk_2` crept in at #2). `hybrid` fused both `chunk_2` + `chunk_3` into Top-2, and `hybrid-rerank` promoted `chunk_3` to #1 (`3.3308`).
- **End-to-end `phi4-mini` query (`"How do we prevent duplicate charges when retrying after ERR_UPSTREAM_5024?"`):** Returned the exact `Idempotency-Key` / `--idempotency-key <uuid>` answer citing `[api-error-codes.md] (chars 640-1040)`.

### Standardized RAGBench Ablation (`galileo-ai/ragbench` — `techqa / test`, 15 Qs)

*Corpus: 75 docs → 1,006 chunks (`size=400, overlap=80, top_k=3, candidate_k=20`)*

| Strategy | Doc Recall@3 | MRR@3 | Evidence Recall@3 | Faithfulness | Answer Relevance | Citation Rate | Neg. Rejection | CRAG (`+1/0/-1`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `naive` *(01 baseline)* | 50.0% | 0.4583 | 16.3% | 100.0% | 33.3% | 50.0% | 100.0% | +0.133 |
| `bm25` | **83.3%** | **0.7361** | **22.8%** | — | — | — | — | — |
| `hybrid` (RRF) | 66.7% | 0.6667 | 17.1% | — | — | — | — | — |
| `hybrid-rerank` | 75.0% | 0.6944 | 19.9% | 100.0% | 33.3% | 50.0% | 100.0% | +0.133 |

---

## 8. Analysis & Limitations

- **Why `bm25` outperformed `hybrid` on this `techqa` slice:** IBM TechQA questions are packed with exact product acronyms and error identifiers (`WTX`, `WESB`, `ORA-01000`, `COBOL`). Equal-weight RRF let noisy dense matches pull down strong BM25 ranks (`83.3%` → `66.7%`), and `hybrid-rerank` recovered part of that drop (`75.0%` Doc Recall@3, lifting `Q253` Evidence Recall to `100%`).
- **Domain mismatch of the reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` is trained on general MS MARCO web passages rather than enterprise IBM technotes, so it did not surpass pure BM25 on `techqa`.
- **Context truncation remains the generation bottleneck:** Even though `hybrid-rerank` found the right technote in **9 / 12** answerable questions (up from 6 / 12 in `naive`), `Evidence Recall@3` only moved from `16.3%` → `19.9%` (`0%`–`44%` on 7 of the 9 matched docs), leaving `Answer Relevance` at `33.3%`. Passing larger parent sections around matched small chunks (**#6 Hierarchical / Parent-Document RAG**) is the next logical fix for end-to-end answer coverage.

---

## 9. How to Run

```bash
uv run memoar compare_hybrid
uv run memoar query "How do we prevent duplicate charges when retrying after ERR_UPSTREAM_5024?" --strategy hybrid-rerank
uv run memoar eval --retrieval-only --strategy bm25
uv run memoar eval --retrieval-only --strategy hybrid
uv run memoar eval --strategy hybrid-rerank
```
