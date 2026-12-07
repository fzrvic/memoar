# Memoar — Local Progressive RAG Lab

A minimal, framework-free progression through [`RAG_Learning_Roadmap.md`](RAG_Learning_Roadmap.md) (**#1 Naive RAG** + **#2 Hybrid Search & Reranking**), running **100% locally with zero API keys** and managed as a `uv` Python package.

## Concept Map

| Roadmap Concept | File | What It Does |
| --- | --- | --- |
| Document Loading & Chunking | [`src/memoar/chunking.py`](src/memoar/chunking.py) | Reads `*.md` files from `data/` and slices fixed-size overlapping character windows |
| Dense Embeddings & Cosine | [`src/memoar/embeddings.py`](src/memoar/embeddings.py) | Encodes chunks/queries with `sentence-transformers/all-MiniLM-L6-v2` and computes NumPy cosine similarity |
| Sparse BM25 Keyword Search | [`src/memoar/bm25.py`](src/memoar/bm25.py) | Okapi BM25 scorer preserving exact error codes (`ERR_UPSTREAM_5024`) and CLI flags (`--rollback-on-5xx`) |
| RRF & Cross-Encoder Reranker | [`src/memoar/rerank.py`](src/memoar/rerank.py) | Fuses dense + BM25 via Reciprocal Rank Fusion and reranks with `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Local Vector Index Persistence | [`src/memoar/store.py`](src/memoar/store.py) | Saves and loads `index/chunks.json` and `index/embeddings.npy` |
| Indexing Pipeline | [`src/memoar/ingest.py`](src/memoar/ingest.py) | Orchestrates document loading, chunking, embedding, and persistence |
| Retrieval & Grounded Prompting | [`src/memoar/query.py`](src/memoar/query.py) | Supports `--strategy naive \| bm25 \| hybrid \| hybrid-rerank` + `phi4-mini` via Ollama |
| Diagnostic Comparisons | [`src/memoar/compare.py`](src/memoar/compare.py) | `compare_tfidf` (boundaries + TF-IDF) and `compare_hybrid` (all 4 strategies side-by-side) |
| Standardized Benchmark Eval | [`src/memoar/eval.py`](src/memoar/eval.py) | Pulls a cached RAGBench slice and scores retrieval + `phi4-mini` LLM-as-a-judge |
| Thin CLI Dispatcher | [`src/memoar/cli.py`](src/memoar/cli.py) | Exposes `memoar ingest`, `memoar query`, `memoar compare_tfidf`, `memoar compare_hybrid`, and `memoar eval` |

## Setup (`uv` + Python 3.11)

```bash
uv sync
```

## Usage

### 1. Build the local vector index

```bash
uv run memoar ingest
```

This creates `index/chunks.json` and `index/embeddings.npy`.

### 2. Query your notes

Ask a single question (defaults to `--strategy hybrid-rerank`):

```bash
uv run memoar query "How do we prevent duplicate charges when retrying after ERR_UPSTREAM_5024?" --show-prompt
uv run memoar query "How do I bounce nginx without dropping traffic?" --strategy naive
```

Start an interactive Q&A loop:

```bash
uv run memoar query
```

Local LLM generation with [Ollama](https://ollama.com/) (`--llm auto` uses Ollama automatically once running):

```bash
brew services start ollama
ollama pull phi4-mini
uv run memoar query "When is a postmortem due?"
```

### 3. Compare Retrieval Strategies & Inspect Chunk Boundaries

```bash
uv run memoar compare_tfidf
uv run memoar compare_hybrid
```

*(Aliases `compare-tfidf` and `compare-hybrid` are also supported.)*

### 4. Run Standardized Benchmark Evaluation (RAGBench TechQA)

Pull a 15-question slice of `galileo-ai/ragbench` (`techqa` `test`), index the deduplicated technotes, and score retrieval only (fast, no LLM required):

```bash
uv run memoar eval --retrieval-only --strategy naive
uv run memoar eval --retrieval-only --strategy bm25
uv run memoar eval --retrieval-only --strategy hybrid
uv run memoar eval --retrieval-only --strategy hybrid-rerank
```

Run the full end-to-end evaluation (Retrieval + `phi4-mini` generation + LLM-as-a-judge):

```bash
uv run memoar eval --strategy hybrid-rerank
```

See [`docs/evaluation-metrics.md`](docs/evaluation-metrics.md) for metric formulas, the grounding decision matrix, and recorded benchmark scores.

## Hands-On Experiments

1. **See broken boundaries in action:** Re-ingest with smaller chunks and zero overlap, then re-run `compare_tfidf`:
   ```bash
   uv run memoar ingest --chunk-size 150 --overlap 0
   uv run memoar compare_tfidf
   ```
2. **See retrieval-only grounding:** Ask something absent from the notes (e.g., `"How do I configure Kubernetes HPA?"`) and inspect the prompt to verify the grounding rule forces `"I don't have enough information..."`.
3. **Restore default index:**
   ```bash
   uv run memoar ingest
   ```
