# Memoar Local MCP Integration Guide

Memoar exposes its local hybrid RAG engine (`naive`, `bm25`, `hybrid`, `hybrid-rerank`) as a **Model Context Protocol (MCP)** server over **stdio** via `memoar-mcp` (or `memoar mcp`).

---

## 1. Installation & Configuration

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

### Create your local JSON config (`memoar.json`)
Copy [`memoar.example.json`](../memoar.example.json) (or run `memoar config init`) to create an untracked `memoar.json`:
```bash
cp memoar.example.json memoar.json
# or
uv run memoar config init
```

Resolution precedence:
1. Explicit CLI `--config <path>` (or `MemoarConfig.resolve(config_path=...)`)
2. `MEMOAR_CONFIG` environment variable pointing to a JSON file
3. `<repo_root>/memoar.json` (when running inside an editable checkout)
4. `$XDG_CONFIG_HOME/memoar/config.json` (default `~/.config/memoar/config.json`)
5. Built-in defaults

Relative paths in `paths` (`data_dir`, `index_dir`, `eval_dir`) are resolved relative to the directory containing the loaded JSON file.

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
        "MEMOAR_CONFIG": "/Users/vinasa/Documents/development/stairrag/memoar.json",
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
        "MEMOAR_CONFIG": "/Users/vinasa/Documents/development/stairrag/memoar.json",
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
        "MEMOAR_CONFIG": "/Users/vinasa/Documents/development/stairrag/memoar.json",
        "HF_HUB_OFFLINE": "1"
      }
    }
  }
}
```

---

## 3. Environment Variable Reference

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `MEMOAR_CONFIG` | *(auto-discovered)* | Path to a Memoar JSON config file (`memoar.json`) |
| `MEMOAR_PROFILE` | *(active_profile in JSON)* | Named profile from `memoar.json` to activate at startup |
| `HF_HUB_OFFLINE` | *(unset)* | Set to `"1"` to skip HuggingFace Hub network checks when models are cached locally |

---

## 4. Exposed MCP Tools & Resources

Static settings (paths, models, chunking, `candidate_k`, `num_variations`, `expand_parents`, conversation limits) are read from `memoar.json`. Tools only expose per-call parameters plus `strategy` and `transform` for experimentation:

### Tools
- **`memoar_search(query, strategy=None, transform=None, top_k=None, self_query=None, metadata_filter=None, reference_date=None, profile=None)`**: Returns top-k ranked chunks with scores and character offsets (no LLM call).
- **`memoar_ask(question, session_id=None, strategy=None, transform=None, top_k=None, self_query=None, metadata_filter=None, reference_date=None, crag=None, web_search=None, self_rag=None, agent=None, max_steps=None, profile=None)`**: Retrieves chunks and generates a grounded answer with inline citations via the configured LLM.
- **`memoar_session(action, session_id=None, profile=None)`**: Lists, inspects (`history`), or clears in-memory multi-turn conversation sessions.
- **`memoar_ingest(profile=None)`**: Re-indexes Markdown and PDF files from configured `paths.data_dir` into `paths.index_dir` using `ingest.*` settings and refreshes in-memory caches.
- **`memoar_list_sources(profile=None)`**: Lists all indexed Markdown/PDF sources and chunk counts.
- **`memoar_read_document(source, profile=None)`**: Reads a Markdown or PDF document inside `paths.data_dir` (strictly guarded against path traversal and symlink escapes).
- **`memoar_profiles(action="list", profile=None)`**: Lists all configured profiles or switches the server's active in-memory profile (`action="use"`).

### Resources
- **`memoar://index/status`**: JSON summary of active `config_path`, `active_profile`, index readiness, file/chunk counts, and `chunks.json` last-modified timestamp.
- **`memoar://config`**: Full resolved JSON configuration currently active for the server.
- **`memoar://profiles`**: JSON summary of all configured profiles and active profile status.
- **`memoar://docs/{source}`**: Raw text content of a document inside `paths.data_dir`.

---

## 5. Troubleshooting

- **Ollama connection error in `memoar_ask`**: Ensure Ollama is running (`brew services start ollama`) and the model is pulled (`ollama pull phi4-mini`). `memoar_search` works even without Ollama.
- **Slow startup or offline errors**: Set `"HF_HUB_OFFLINE": "1"` in the MCP server's `"env"` block once `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` are cached locally.
- **Index updated from CLI while MCP server is running**: No restart needed — `MemoarService` checks `chunks.json` `mtime` on each query and reloads automatically.
