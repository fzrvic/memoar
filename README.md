# Memoar — Local Progressive RAG Lab

A minimal, framework-free progression through [`RAG_Learning_Roadmap.md`](RAG_Learning_Roadmap.md) (**#1 Naive RAG** + **#2 Hybrid Search & Reranking** + **#3 Conversational RAG** + **#4 Query-Transformation RAG** + **#5 Metadata-Filtered / Self-Query RAG** + **#6 Hierarchical / Contextual RAG** + **#7 Corrective RAG & Self-RAG** + **#8 Agentic RAG**), running **100% locally with zero API keys** (or optional OpenAI-compatible endpoints) and managed as a `uv` Python package.

## Concept Map

| Roadmap Concept | File | What It Does |
| --- | --- | --- |
| Portable JSON Config & Paths | [`src/memoar/config.py`](src/memoar/config.py) | Loads `memoar.json` (`--config` / `MEMOAR_CONFIG` / repo / `~/.config/memoar/config.json`) |
| Document Loading & Chunking | [`src/memoar/core/chunking.py`](src/memoar/core/chunking.py) | Reads `*.md` and `*.pdf` (PyMuPDF) files and slices fixed-size overlapping character windows |
| Dense Embeddings & Cosine | [`src/memoar/core/embeddings.py`](src/memoar/core/embeddings.py) | Encodes chunks/queries with `sentence-transformers/all-MiniLM-L6-v2` and computes NumPy cosine similarity |
| Sparse BM25 Keyword Search | [`src/memoar/core/bm25.py`](src/memoar/core/bm25.py) | Okapi BM25 scorer preserving exact error codes (`ERR_UPSTREAM_5024`) and CLI flags (`--rollback-on-5xx`) |
| RRF & Cross-Encoder Reranker | [`src/memoar/core/rerank.py`](src/memoar/core/rerank.py) | Fuses dense + BM25 via Reciprocal Rank Fusion and reranks with `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Local Vector Index Persistence | [`src/memoar/core/store.py`](src/memoar/core/store.py) | Saves and loads `index/chunks.json` and `index/embeddings.npy` |
| Indexing Pipeline | [`src/memoar/core/ingest.py`](src/memoar/core/ingest.py) | Orchestrates document loading, chunking, embedding, and persistence |
| Retrieval & Grounded Prompting | [`src/memoar/core/retrieval.py`](src/memoar/core/retrieval.py), [`src/memoar/core/generation.py`](src/memoar/core/generation.py) | Supports `--strategy naive \| bm25 \| hybrid \| hybrid-rerank` + `phi4-mini` via Ollama |
| Long-Lived Service Facade | [`src/memoar/core/service.py`](src/memoar/core/service.py) | Caches models/index with `chunks.json` `mtime` auto-reload, LRU sessions, and path-traversal guards |
| Conversation Memory & Rewriter | [`src/memoar/core/conversation.py`](src/memoar/core/conversation.py) | Dual-bounded sliding window (`max_turns`, `max_chars`), `SessionStore`, and `phi4-mini` standalone query rewriting |
| Query Transformations | [`src/memoar/core/query_transform.py`](src/memoar/core/query_transform.py) | Pre-retrieval Multi-Query expansion (RRF), **HyDE** (Hypothetical Document Embeddings), Decomposition, and `auto` routing |
| Metadata & Self-Query Filtering | [`src/memoar/core/metadata.py`](src/memoar/core/metadata.py) | YAML frontmatter parsing, schema inference, Filter AST (`--filter`), and `phi4-mini` JSON self-query (`--self-query`) |
| Hierarchical & Contextual RAG | [`src/memoar/core/hierarchical.py`](src/memoar/core/hierarchical.py) | Heading-aware parent–child chunking (`--hierarchical`), contextual prefixes (`--contextualize`), and small-to-big parent expansion |
| Corrective RAG & Self-RAG | [`src/memoar/core/corrective.py`](src/memoar/core/corrective.py), [`src/memoar/core/web_search.py`](src/memoar/core/web_search.py) | Pre-generation relevance/freshness grading, local query rewriting, web search fallback (`--crag`), and Self-RAG grounding critique |
| Agentic RAG (Multi-Source) | [`src/memoar/core/agent.py`](src/memoar/core/agent.py), [`src/memoar/core/agent_tools.py`](src/memoar/core/agent_tools.py) | Native tool-calling & ReAct JSON agent routing across vector docs, read-only SQLite, JSON issue logs, and web search (`--agent`) |
| Diagnostic Comparisons | [`src/memoar/core/compare.py`](src/memoar/core/compare.py) | `compare_tfidf`, `compare_hybrid`, `compare_conversational`, `compare_transforms`, `compare_self_query`, `compare_hierarchical`, `compare_corrective`, and `compare_agentic` |
| Standardized Benchmark Eval | [`src/memoar/core/eval.py`](src/memoar/core/eval.py) | Pulls a cached RAGBench slice and scores retrieval + `phi4-mini` LLM-as-a-judge |
| Thin CLI Dispatcher | [`src/memoar/cli.py`](src/memoar/cli.py) | Exposes `memoar ingest`, `memoar query`, `memoar compare_*`, `memoar eval`, and `memoar mcp` |
| Local MCP Stdio Server | [`src/memoar/mcp_server.py`](src/memoar/mcp_server.py) | Exposes `memoar-mcp` (`memoar_search`, `memoar_ask`, `memoar_session`, `memoar_ingest`, `memoar_list_sources`, `memoar_read_document`) |

## Architecture Docs

- [01 — Naive (Basic) RAG Architecture](docs/01-naive-rag.md)
- [02 — Hybrid Search + Reranking RAG Architecture](docs/02-hybrid-search-reranking.md)
- [03 — Conversational RAG Architecture](docs/03-conversational-rag.md)
- [04 — Query-Transformation RAG Architecture (*Research Paper Explorer*)](docs/04-query-transformation-rag.md)
- [05 — Metadata-Filtered / Self-Query RAG Architecture (*Recipe & Expense Assistants*)](docs/05-metadata-filtered-self-query-rag.md)
- [05 — Implementation Plan](docs/05-metadata-filtered-self-query-rag-plan.md)
- [06 — Hierarchical / Contextual RAG Architecture (*Long Policy / Handbook Assistant*)](docs/06-hierarchical-contextual-rag.md)
- [07 — Corrective RAG (CRAG) & Self-RAG Architecture (*Self-Checking Tech Assistant*)](docs/07-corrective-self-rag.md)
- [08 — Agentic RAG Architecture (*Multi-Source Project Assistant*)](docs/08-agentic-rag.md)
- [08 — Implementation Plan](docs/08-agentic-rag-plan.md)
- [Query Transformation Guide (Multi-Query, HyDE, Decomposition & Auto)](docs/query-transformation-guide.md)
- [Query Rewriting & Structured Prompting Guide](docs/query-rewriting-prompt-guide.md)
- [Evaluation Metrics Guide](docs/evaluation-metrics.md)
- [Local MCP Rearchitecture & Packaging Plan](docs/mcp-architecture-plan.md)
- [Local MCP Integration Guide (`mcp_config.json`)](docs/mcp-integration.md)

## Setup (`uv` + Python 3.11)

```bash
uv sync
cp memoar.example.json memoar.json   # or: uv run memoar config init
```

Inspect the resolved configuration or manage profiles at any time with:

```bash
uv run memoar config show
uv run memoar config profiles
uv run memoar config use tech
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

**Research Paper Explorer (arXiv PDFs + Query Transformations):**

Use the `papers` profile in `memoar.json` (with `"data_dir": "./papers"` and `"index_dir": "./index_papers"`):

```bash
uv run python scripts/download_papers.py
uv run memoar --profile papers ingest
uv run memoar --profile papers query "how to fix bad search queries before looking up documents" --transform hyde
uv run memoar --profile papers query "Compare how Lewis et al. parameterize memory in RAG versus how Self-RAG uses reflection tokens" --transform decompose --top-k 4
```

Start an interactive multi-turn Q&A loop (supports `/history`, `/clear`, `/help`):

```bash
uv run memoar query
```

Local LLM generation with [Ollama](https://ollama.com/) (`--llm auto` uses Ollama automatically once running):

```bash
brew services start ollama
ollama pull phi4-mini
uv run memoar query "When is a postmortem due?"
```

External OpenAI-compatible LLM generation (OpenAI, OpenRouter, Groq, vLLM, LM Studio, etc.):

Set `"llm_provider": "openai"` in `memoar.json` under `"models"` along with `"openai_model"` and `"openai_base_url"`. Provide your API key either in `.env` (auto-loaded if present, e.g. `OPENAI_API_KEY=sk-...` matching `"api_key_env"`) or directly in `memoar.json` via `"api_key"` (automatically redacted in `memoar config show` and MCP `memoar://config`). You can also override per query with `--llm openai` or `--llm ollama`.

### 3. Compare Retrieval Strategies & Inspect Chunk Boundaries

```bash
uv run memoar compare_tfidf
uv run memoar compare_hybrid
uv run memoar compare_conversational
uv run memoar compare_transforms
uv run memoar compare_self_query
uv run memoar compare_hierarchical
uv run memoar compare_corrective
uv run memoar compare_agentic
```

*(Aliases `compare-tfidf`, `compare-hybrid`, `compare-conversational`, `compare-transforms`, `compare-self-query`, `compare-hierarchical`, `compare-corrective`, and `compare-agentic` are also supported.)*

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

### 5. Run as a Local MCP Server (`stdio`)

Launch the MCP server directly or via the CLI subcommand:

```bash
uv run memoar-mcp
# or
uv run memoar mcp
```

See [`docs/mcp-integration.md`](docs/mcp-integration.md) for Antigravity (`~/.gemini/config/mcp_config.json`), Claude Desktop, and Cursor configuration snippets.

### 6. Run Tests

```bash
uv run pytest
```

## Hands-On Experiments

1. **See broken boundaries in action:** Set `"chunk_size": 150, "overlap": 0` in `memoar.json`, re-ingest, then re-run `compare_tfidf`:
   ```bash
   uv run memoar ingest
   uv run memoar compare_tfidf
   ```
2. **See retrieval-only grounding:** Ask something absent from the notes (e.g., `"How do I configure Kubernetes HPA?"`) and inspect the prompt to verify the grounding rule forces `"I don't have enough information..."`.
3. **Restore default index:**
   ```bash
   uv run memoar ingest
   ```
