# Agent Instructions

## Mandatory Unit Testing Rule

Always write, update, and run unit tests for every code change in this repository:

1. **Test every necessary class and behavior**:
   - Whenever you add a new class, method, or module, or modify existing behavior or fix a bug, add or update corresponding unit tests under `tests/`.
   - Cover both happy paths and edge/error cases (e.g., validation errors, empty inputs, missing files/indices, path-traversal guards, fallback paths).

2. **Keep unit tests fast, deterministic, and offline**:
   - Never rely on live Ollama, HuggingFace downloads, or real `SentenceTransformer` / `CrossEncoder` network weights in unit tests.
   - Mock or monkeypatch `call_ollama`, embedding/reranker models, and HTTP requests, and use pytest's `tmp_path` fixture for filesystem and index I/O.

3. **Preserve core module purity**:
   - Keep `src/memoar/core/` free of `print()` calls and `sys.exit()` calls (enforced by `tests/test_cli.py`).

4. **Always run the test suite after changes**:
   - Run `uv run pytest` (or `.venv/bin/pytest`) after making edits and before finishing a task.
   - Do not consider a change complete until all tests pass; report only directly observed test results.
