# Evaluation Metrics Guide

`memoar eval` ([`src/memoar/eval.py`](../src/memoar/eval.py)) benchmarks retrieval and generation on a standardized slice of **`galileo-ai/ragbench`** (`techqa / test`, default `15` questions: `12` answerable and `3` unanswerable across `75` deduplicated technotes → `1,006` chunks at `size=400, overlap=80`).

Results are saved to `eval/latest_results.json` and per-strategy snapshots `eval/results_<strategy>.json`.

See also: [01 — Naive RAG Architecture](01-naive-rag.md) | [02 — Hybrid Search + Reranking Architecture](02-hybrid-search-reranking.md)

---

## 1. Retrieval Metrics *(Answerable Questions Only)*

These metrics are deterministic (no LLM required) and are computed over the **12 answerable questions** (`expected_sources` is non-empty; the `3` `no-evidence` questions are excluded).

### `Doc Recall@k`
- **What it measures:** The fraction of expected ground-truth source documents (`doc_XXX.md`) that appeared anywhere in the top-$k$ retrieved chunks.
- **Formula (per question):**
  $$\text{Doc Recall@}k = \frac{|\text{Retrieved Sources} \cap \text{Expected Sources}|}{|\text{Expected Sources}|}$$
- **Why it matters:** Measures coarse document discovery. If the right document never enters top-$k$, the generator cannot answer from context.

### `MRR@k` *(Mean Reciprocal Rank)*
- **What it measures:** How high the **first** relevant source document ranks in the top-$k$ results.
- **Formula (per question):** $\frac{1}{\text{rank}}$ of the first chunk whose `source` is in `expected_sources` (`1.0` for rank 1, `0.5` for rank 2, `0.33` for rank 3, `0.0` if absent from top-$k$).
- **Why it matters:** LLMs attend more reliably to top-ranked context, and higher MRR leaves headroom if `top_k` is reduced.

### `Evidence Recall@k`
- **What it measures:** The fraction of RAGBench's gold evidence sentences (`all_relevant_sentence_keys`) contained within the retrieved text.
- **How spans are stitched (`_covered_text()`):** Overlapping `(start_char, end_char)` spans from the same source document are merged before checking normalized substring containment. Adjacent overlapping chunks stitch back together cleanly, while unretrieved sections remain excluded.
- **Why it matters:** Stricter than `Doc Recall@k`. A retriever can achieve `100%` `Doc Recall@k` on a document and still score `0%` `Evidence Recall@k` if fixed-size chunks captured the wrong section of a long technote.

---

## 2. Generation & Grounding Metrics *(All 15 Questions)*

These metrics evaluate end-to-end RAG behavior when Ollama generation (`phi4-mini`) is enabled. Refusal detection (`_is_refusal()`) checks normalized responses for phrases such as `"don't have enough information"`, `"do not have enough information"`, `"not enough information"`, or `"cannot answer"`.

### Decision Matrix

| Question Type | Model Behavior | `Faithfulness` | `Answer Relevance` | `CRAG Score` |
| --- | --- | --- | --- | --- |
| **Unanswerable** (`no-evidence`) | Refuses (`_is_refusal == True`) | `1.0` | `1.0` | `0` |
| **Unanswerable** (`no-evidence`) | Answers / guesses | `0.0` | `0.0` | `-1` |
| **Answerable** | Refuses / abstains | `1.0` | `0.0` | `0` |
| **Answerable** | Answers (`_judge_answer()` passes both) | `1.0` | `1.0` | `+1` |
| **Answerable** | Answers (`_judge_answer()` fails either) | `0.0` or `1.0` | `0.0` or `1.0` | `-1` |

When an answerable question receives a non-refusal answer, `_judge_answer()` prompts the local Ollama model in JSON mode (`"format": "json"`, `temperature=0.0`) to grade:
- `faithfulness` (`0` or `1`): `1` **only** if every factual claim in the answer is directly supported by the retrieved excerpts.
- `answer_relevance` (`0` or `1`): `1` **only** if the answer directly addresses the question and aligns with RAGBench's gold evidence sentences.

### Metric Definitions

- **`Faithfulness`:** Average faithfulness across all `15` questions. Measures hallucination control—abstaining when context is missing preserves `100%` faithfulness.
- **`Answer Relevance`:** Average relevance across all `15` questions. Unlike `Faithfulness`, abstaining on an answerable question scores `0.0`, exposing when missing/truncated context prevented an answer.
- **`Citation Rate`:** Computed over **answerable questions where the model did not refuse**, measuring the fraction of answers containing an inline bracketed filename matching `\[doc_\d+\.md\]`.
- **`Negative Rejection`:** Computed over the **`3` unanswerable (`no-evidence`) questions**, measuring how often the model correctly refused rather than hallucinating from pretrained weights.
- **`CRAG Score (+1 / 0 / -1)`:** Inspired by Meta's Comprehensive RAG Benchmark, averaged across all `15` questions:
  - `+1`: Accurate, faithful answer on an answerable question.
  - `0`: Safe abstention / refusal (no hallucination).
  - `-1`: Hallucinated or incorrect answer (penalized equally with `-1` to discourage guessing).

---

## 3. Reading Diagnostic Combinations

- **High `Doc Recall@3` + Low `Evidence Recall@3`:** The retriever finds the right file, but fixed-size chunks miss or truncate the needed paragraph (motivating larger parent sections / Hierarchical RAG).
- **High `Faithfulness` + Low `Answer Relevance` + `CRAG > 0`:** Safe abstention—the generator obeys grounding rules (`0` hallucinations) and is bottlenecked by retrieval coverage, not prompt compliance.
- **High `Answer Relevance` + Low `Faithfulness` / Negative `CRAG`:** Hallucination risk—the model is answering using pretrained memory or extrapolating beyond retrieved chunks.

---

## 4. Recorded Benchmark Scoreboard (`techqa / test`, 15 Questions)

*Config: `75` docs → `1,006` chunks (`size=400, overlap=80, top_k=3, candidate_k=20`), `all-MiniLM-L6-v2` + `phi4-mini`*

| Strategy | Doc Recall@3 | MRR@3 | Evidence Recall@3 | Faithfulness | Answer Relevance | Citation Rate | Neg. Rejection | CRAG (`+1/0/-1`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `naive` *(01 baseline)* | 50.0% | 0.4583 | 16.3% | 100.0% | 33.3% | 50.0% | 100.0% | +0.133 |
| `bm25` | **83.3%** | **0.7361** | **22.8%** | — | — | — | — | — |
| `hybrid` (RRF) | 66.7% | 0.6667 | 17.1% | — | — | — | — | — |
| `hybrid-rerank` | 75.0% | 0.6944 | 19.9% | 100.0% | 33.3% | 50.0% | 100.0% | +0.133 |

### Reproduce Locally

```bash
# Fast retrieval-only ablation
uv run memoar eval --retrieval-only --strategy naive
uv run memoar eval --retrieval-only --strategy bm25
uv run memoar eval --retrieval-only --strategy hybrid
uv run memoar eval --retrieval-only --strategy hybrid-rerank

# Full end-to-end generation + LLM-as-a-judge
uv run memoar eval --strategy hybrid-rerank
```
