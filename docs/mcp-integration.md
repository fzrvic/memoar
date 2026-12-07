# Memoar Local MCP Integration Guide

Memoar exposes its local hybrid RAG engine (`naive`, `bm25`, `hybrid`, `hybrid-rerank`) as a **Model Context Protocol (MCP)** server over **stdio** via `memoar-mcp` (or `memoar mcp`).

---

## 1. Installation Options

### Option A: Run directly from this repository (`uv`)
No global install needed — ideal during active development:
```bash
uv --directory /Users/vinasa/Documents/development/stairrag run memoar-mcp
```

### Option B: Install globally as a `uv` tool
Makes `memoar` and `memoar-mcp` available anywhere on your `PATH`:
```bash
uv tool install /Users/vinasa/Documents/development/stairrag
```

---

## 2. Client Configuration Snippets

### Antigravity (`~/.gemini/config/mcp_config.json`)

Add `"memoar"` under `"mcpServers"`:

```json
{
  "mcpServers": {
    "memoar": {
      "command": "uv",
      "args": [
        "--directory",
        "/Users/vinasa/Documents/development/stairrag",
        "run",
        "memoar-mcp"
      ],
      "env": {
        "MEMOAR_DATA_DIR": "/Users/vinasa/Documents/development/stairrag/data",
        "MEMOAR_INDEX_DIR": "/Users/vinasa/Documents/development/stairrag/index",
        "MEMOAR_STRATEGY": "hybrid-rerank",
        "OLLAMA_MODEL": "phi4-mini",
        "OLLAMA_URL": "http://localhost:11434/api/generate",
        "HF_HUB_OFFLINE": "1"
      }
    }
  }
}
```

### Claude Desktop (`~/Library/Application Support/Claude/claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "memoar": {
      "command": "memoar-mcp",
      "env": {
        "MEMOAR_DATA_DIR": "/Users/vinasa/Documents/development/stairrag/data",
        "MEMOAR_INDEX_DIR": "/Users/vinasa/Documents/development/stairrag/index",
        "MEMOAR_STRATEGY": "hybrid-rerank",
        "OLLAMA_MODEL": "phi4-mini",
        "HF_HUB_OFFLINE": "1"
      }
    }
  }
}
```

### Cursor (`.cursor/mcp.json` or `~/.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "memoar": {
      "command": "uv",
      "args": [
        "--directory",
        "/Users/vinasa/Documents/development/stairrag",
        "run",
        "memoar-mcp"
      ],
      "env": {
        "MEMOAR_DATA_DIR": "/Users/vinasa/Documents/development/stairrag/data",
        "MEMOAR_INDEX_DIR": "/Users/vinasa/Documents/development/stairrag/index",
        "HF_HUB_OFFLINE": "1"
      }
    }
  }
}
```

---

## 3. Environment Variable Reference

Resolution precedence: **explicit function/CLI arg → environment variable → editable repo root → `~/.local/share/memoar/*`**.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `MEMOAR_DATA_DIR` | `./data` (repo) or `~/.local/share/memoar/data` | Directory containing source `*.md` files |
| `MEMOAR_INDEX_DIR` | `./index` (repo) or `~/.local/share/memoar/index` | Directory storing `chunks.json` and `embeddings.npy` |
| `MEMOAR_EVAL_DIR` | `./eval` (repo) or `~/.local/share/memoar/eval` | Directory for cached RAGBench datasets and results |
| `MEMOAR_STRATEGY` | `hybrid-rerank` | Default retrieval strategy (`naive`, `bm25`, `hybrid`, `hybrid-rerank`) |
| `MEMOAR_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local SentenceTransformer embedding model |
| `MEMOAR_RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local CrossEncoder reranking model |
| `OLLAMA_MODEL` | `phi4-mini` | Local Ollama model used by `memoar_ask` / `memoar query` |
| `OLLAMA_URL` | `http://localhost:11434/api/generate` | Ollama HTTP generate endpoint (base URLs are normalized automatically) |
| `HF_HUB_OFFLINE` | *(unset)* | Set to `"1"` to skip HuggingFace Hub network checks when models are cached locally |

---

## 4. Exposed MCP Tools & Resources

### Tools
- **`memoar_search(query, strategy="hybrid-rerank", top_k=5, candidate_k=12)`**: Returns top-k ranked chunks with scores and character offsets (no LLM call).
- **`memoar_ask(question, strategy="hybrid-rerank", top_k=5, model=None)`**: Retrieves chunks and generates a grounded answer with inline `[source.md]` citations via local Ollama.
- **`memoar_ingest(chunk_size=400, overlap=80, data_dir=None)`**: Re-indexes Markdown files and refreshes the server's in-memory index and BM25 caches.
- **`memoar_list_sources()`**: Lists all indexed Markdown sources and chunk counts.
- **`memoar_read_document(source)`**: Reads a Markdown file inside `MEMOAR_DATA_DIR` (strictly guarded against path traversal and symlink escapes).

### Resources
- **`memoar://index/status`**: JSON summary of active `MemoarConfig`, index readiness, file/chunk counts, and `chunks.json` last-modified timestamp.
- **`memoar://docs/{source}`**: Raw Markdown content of a document inside `MEMOAR_DATA_DIR`.

---

## 5. Troubleshooting

- **Ollama connection error in `memoar_ask`**: Ensure Ollama is running (`brew services start ollama`) and the model is pulled (`ollama pull phi4-mini`). `memoar_search` works even without Ollama.
- **Slow startup or offline errors**: Set `"HF_HUB_OFFLINE": "1"` in the MCP server's `"env"` block once `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` are cached locally.
- **Index updated from CLI while MCP server is running**: No restart needed — `MemoarService` checks `chunks.json` `mtime` on each query and reloads automatically.
