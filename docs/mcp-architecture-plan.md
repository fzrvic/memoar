# Memoar Local MCP Rearchitecture & Packaging Plan

## 1. Goal & Constraints

Rearchitect and package **Memoar** (`src/memoar/`) so it can run as a **local Model Context Protocol (MCP) server over stdio** while keeping the existing **`memoar` CLI** as a first-class, backward-compatible interface. Both interfaces must share a single transport-agnostic core RAG engine so upcoming roadmap projects (`03. Conversational RAG` through `10. Multimodal RAG`) automatically benefit both the CLI and MCP clients.

### Non-Negotiable Constraints
- **Keep & maintain the CLI**: All existing subcommands (`ingest`, `query`, `compare_tfidf`, `compare_hybrid`, `eval`) and flags remain supported without regression.
- **Strict stdio safety**: Over MCP `stdio` transport, `stdout` is exclusively reserved for JSON-RPC 2.0 frames. Core modules must never write directly to `stdout` or call `sys.exit()`.
- **Portable packaging**: Must work both in editable repo checkouts (`uv run ...`) and when installed globally as a standalone tool (`uv tool install .`), regardless of the MCP host's working directory.
- **Local-first**: Embeddings (`all-MiniLM-L6-v2`), BM25, cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`), and generation (Ollama `phi4-mini`) remain local.

---

## 2. Target Architecture

```mermaid
flowchart TD
    UserCLI["User Terminal (memoar CLI)"] --> CLIAdapter["cli.py (argparse Adapter)"]
    MCPClient["MCP Host (Antigravity, Claude Desktop, Cursor)"] -->|"JSON-RPC 2.0 over stdio"| MCPAdapter["mcp_server.py (FastMCP Stdio Server)"]

    CLIAdapter --> Config["config.py (MemoarConfig)"]
    MCPAdapter --> Config
    CLIAdapter --> Service["core/service.py (MemoarService Facade)"]
    MCPAdapter --> Service
    CLIAdapter --> Bench["core/compare.py and core/eval.py"]

    Service --> Ingest["core/ingest.py and core/chunking.py"]
    Service --> Retrieval["core/retrieval.py (Dense, BM25, RRF, Rerank)"]
    Service --> Generation["core/generation.py (Ollama Client)"]

    Retrieval --> Embedder["core/embeddings.py (all-MiniLM-L6-v2)"]
    Retrieval --> BM25["core/bm25.py (BM25Okapi)"]
    Retrieval --> Reranker["core/rerank.py (CrossEncoder + RRF)"]
    Retrieval --> Store["core/store.py (mtime-cached Index)"]
    Ingest --> Store

    Store --> IndexDir[("Index Directory (chunks.json, embeddings.npy)")]
    Ingest --> DataDir[("Data Directory (Markdown Runbooks)")]
    Generation --> Ollama[("Local Ollama HTTP API")]
```

---

## 3. Proposed Package Layout

```text
src/memoar/
├── __init__.py
├── config.py              # MemoarConfig: portable paths, model names, env var overrides
├── core/                  # Transport-agnostic RAG engine (stdout-free, no sys.exit)
│   ├── __init__.py
│   ├── chunking.py        # Markdown loader + fixed-size chunker
│   ├── embeddings.py      # LocalEmbedder (lazy-loaded) + cosine_similarity
│   ├── bm25.py            # Tokenizer + BM25Index
│   ├── rerank.py          # Reciprocal Rank Fusion + CrossEncoderReranker
│   ├── store.py           # Index persistence (save_index, load_index, index metadata)
│   ├── ingest.py          # Ingestion pipeline returning structured IngestionResult
│   ├── retrieval.py       # Naive, BM25, Hybrid RRF, Hybrid+Rerank retrieval engine
│   ├── generation.py      # Grounded prompt assembly + Ollama HTTP client
│   ├── service.py         # MemoarService: cached models/index + mtime auto-reload
│   ├── compare.py         # TF-IDF and Hybrid comparison runners
│   └── eval.py            # RAGBench evaluation harness
├── cli.py                 # Thin argparse adapter (existing commands + "memoar mcp")
└── mcp_server.py          # FastMCP("memoar") stdio server (tools + resources)

tests/
├── test_config.py         # Path precedence and env var resolution tests
├── test_core_retrieval.py # Unit tests for chunking, BM25, RRF, path safety, caching
├── test_cli.py            # CLI argument parsing and subcommand smoke tests
└── test_mcp_stdio.py      # End-to-end stdio ClientSession protocol & stdout hygiene tests
```

---

## 4. Key Architectural Decisions

### 4.1 Portable Path & Configuration Resolution (`src/memoar/config.py`)
`src/memoar/store.py` currently anchors paths to `Path(__file__).resolve().parents[2]`, which breaks once packaged as a wheel or launched by an MCP host from an arbitrary working directory.

`MemoarConfig` resolves paths and runtime settings with deterministic precedence:
1. Explicit function/CLI argument (highest priority)
2. Environment variables:
   - `MEMOAR_DATA_DIR`
   - `MEMOAR_INDEX_DIR`
   - `MEMOAR_EVAL_DIR`
   - `MEMOAR_STRATEGY` (default: `hybrid-rerank`)
   - `MEMOAR_EMBEDDING_MODEL` (default: `sentence-transformers/all-MiniLM-L6-v2`)
   - `MEMOAR_RERANKER_MODEL` (default: `cross-encoder/ms-marco-MiniLM-L-6-v2`)
   - `OLLAMA_MODEL` (default: `phi4-mini`)
   - `OLLAMA_URL` (default: `http://localhost:11434`)
3. Editable repository checkout fallback (when `pyproject.toml` and `data/` exist at repo root)
4. XDG/user data fallback: `~/.local/share/memoar/data`, `~/.local/share/memoar/index`, `~/.local/share/memoar/eval`

### 4.2 Stdio Hygiene & Logging Discipline
- `src/memoar/core/*` uses Python's `logging` module (configured to write to `sys.stderr`) and raises typed domain exceptions instead of printing to `stdout` or calling `sys.exit()`.
- `src/memoar/mcp_server.py` wraps heavy model initialization (`sentence-transformers`, `torch`, `huggingface_hub`) inside `contextlib.redirect_stdout(sys.stderr)` and sets progress-bar suppression env vars (`HF_HUB_DISABLE_PROGRESS_BARS=1`, `TOKENIZERS_PARALLELISM=false`) so stray library output never corrupts JSON-RPC frames on `stdout`.

### 4.3 Long-Lived Server Caching & Index Reloading
- Unlike one-shot CLI commands, an MCP server runs as a long-lived process.
- `MemoarService` lazily initializes and caches `LocalEmbedder`, `CrossEncoderReranker`, `IndexData`, and `BM25Index`.
- On each query, `MemoarService` checks the `mtime` of `chunks.json` inside `index_dir`; if the index was rebuilt externally (e.g., via `memoar ingest` in a terminal) or by `memoar_ingest`, the cached index and BM25 structures automatically reload.

### 4.4 Dual Entrypoints (`pyproject.toml`)
Add `"mcp>=1.2.0"` to `[project.dependencies]` and expose two console scripts:
```toml
[project.scripts]
memoar = "memoar.cli:main"
memoar-mcp = "memoar.mcp_server:main"
```
Additionally, add `memoar mcp` as a subcommand in `cli.py` that delegates to `memoar.mcp_server:main` for users who prefer a single binary.

---

## 5. MCP Server Surface (`src/memoar/mcp_server.py`)

### Tools

| Tool Name | Purpose | Key Parameters | Return Shape |
| :--- | :--- | :--- | :--- |
| `memoar_search` | Retrieve ranked chunks from the local knowledge base (no LLM call) | `query`, `strategy="hybrid-rerank"`, `top_k=5`, `candidate_k=12` | Structured JSON: query, strategy, latency, ranked chunks with `source`, `chunk_id`, `score`, `text` |
| `memoar_ask` | Retrieve context and generate a grounded answer via local Ollama | `question`, `strategy="hybrid-rerank"`, `top_k=5`, `model=None` | Structured JSON: answer, citations, retrieved chunks, strategy, model |
| `memoar_ingest` | Re-index Markdown files from `data_dir` into `index_dir` and refresh cache | `chunk_size=400`, `overlap=80`, `data_dir=None` | Structured JSON: file count, chunk count, index path, duration |
| `memoar_list_sources` | List all indexed Markdown files and chunk counts | *(none)* | Structured JSON list of `{source, chunk_count}` plus totals |
| `memoar_read_document` | Read full contents of a Markdown file inside `data_dir` | `source` (filename/relative path) | Document metadata + Markdown content (strictly guarded against path traversal outside `data_dir`) |

### Resources

| Resource URI | Purpose |
| :--- | :--- |
| `memoar://index/status` | JSON summary of active `MemoarConfig`, index readiness, file/chunk counts, and `chunks.json` last-modified timestamp |
| `memoar://docs/{source}` | Raw Markdown content of a specific knowledge-base document inside `data_dir` (same path-traversal guard as `memoar_read_document`) |

---

## 6. Execution Breakdown (Trello Tasks)

Tracked on the **memoar** Trello board (`todo` list, labeled `blue`, ordered ahead of `03. Conversational RAG`):

| Task ID | Trello Card Title | Scope & Acceptance Criteria |
| :--- | :--- | :--- |
| **MCP-1** | `[MCP-1] Add Config & Portable Path Resolution` | Create `src/memoar/config.py` (`MemoarConfig`) with arg → `MEMOAR_*`/`OLLAMA_*` env vars → repo root → `~/.local/share/memoar` precedence. Remove hardcoded `parents[2]` assumptions from `store.py`. |
| **MCP-2** | `[MCP-2] Rearchitect Core Engine Layer (src/memoar/core/) & Keep CLI Thin` | Move RAG engine modules into `src/memoar/core/`, split `retrieval.py`/`generation.py`, add `MemoarService` with lazy model caching and `chunks.json` `mtime` auto-reload. Remove `stdout` prints and `sys.exit()` from core; keep all CLI subcommands working identically. |
| **MCP-3** | `[MCP-3] Implement Local FastMCP Stdio Server (src/memoar/mcp_server.py)` | Add `mcp>=1.2.0`, build `FastMCP("memoar")` stdio server exposing the 5 tools (`memoar_search`, `memoar_ask`, `memoar_ingest`, `memoar_list_sources`, `memoar_read_document` with path-traversal guard) and 2 resources (`memoar://index/status`, `memoar://docs/{source}`), redirecting model/library stdout to `sys.stderr`. |
| **MCP-4** | `[MCP-4] Package Dual Entrypoints (memoar CLI + memoar-mcp) & CLI Subcommand` | Update `pyproject.toml` with `memoar` and `memoar-mcp` scripts, add `memoar mcp` CLI subcommand, and verify wheel build (`uv build`) plus isolated tool installation (`uv tool install`). |
| **MCP-5** | `[MCP-5] Add Automated Tests & Stdio MCP Protocol Verification` | Add `pytest` dev dependency group and tests for config resolution, core retrieval/path-safety, CLI compatibility, and an end-to-end stdio MCP client test verifying tool/resource discovery, invocation, and zero non-JSON-RPC `stdout` pollution. |
| **MCP-6** | `[MCP-6] Client Integration Configs (mcp_config.json) & Documentation` | Write `docs/mcp-integration.md` with copy-paste setup snippets for Antigravity (`~/.gemini/config/mcp_config.json`), Claude Desktop, and Cursor, plus troubleshooting and env var reference; update `README.md`. |
