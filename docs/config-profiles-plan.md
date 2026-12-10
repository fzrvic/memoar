# Unified Single Config with Activatable Agent Profiles (Implementation Plan)

**Trello Card:** [[Config] Unified Single Config with Activatable Agent Profiles](https://trello.com/c/iFZrXtit/22-config-unified-single-config-with-activatable-agent-profiles)  
**Board:** [memoar](https://trello.com/b/mn34Z6gN/memoar) (`todo`)

---

## 1. Goal & Problem Statement

Currently, running multiple Memoar RAG mini-projects / assistants (default runbooks, Research Paper Explorer, Recipe/Expense Assistants, Handbook Assistant, Self-Checking Tech Assistant, Multi-Source Project Assistant) requires maintaining separate config files (`memoar.json`, `memoar.tech.json`, `memoar.project.json`, etc.) and passing `--config memoar.<name>.json` everywhere. This duplicates shared `models`, `ingest`, `retrieval`, `conversation`, and `eval` blocks across files and makes switching assistants in CLI and MCP hosts cumbersome.

This plan consolidates all assistant configurations into a **single `memoar.json`** with named, activatable **profiles**, while preserving full backward compatibility with existing flat single-profile config files.

---

## 2. Target JSON Schema (`memoar.json` & `memoar.example.json`)

Add two optional top-level keys to `_TOP_LEVEL_KEYS` in [`src/memoar/config.py`](file:///Users/vinasa/Documents/development/stairrag/src/memoar/config.py):

- `"active_profile"`: `string | null` (optional, default `null`) — name of the profile selected by default when neither `--profile` nor `MEMOAR_PROFILE` is specified.
- `"profiles"`: `object` (optional, default `{}`) — mapping of `<profile_name>` → profile override object.

### Allowed Keys Inside `profiles.<name>`

Each profile object supports:
- `"description"`: `string | null` (optional) — human-readable summary displayed by `memoar config profiles` and MCP profile listings.
- Any subset of the 8 config sections (`"paths"`, `"models"`, `"ingest"`, `"retrieval"`, `"conversation"`, `"eval"`, `"corrective"`, `"agent"`).
- `"active_profile"` and `"profiles"` are **disallowed** inside `profiles.<name>` (no nested profiles or inheritance chains, keeping resolution deterministic).

### Profile Name Rules

- Must be a non-empty string matching `^[A-Za-z0-9][A-Za-z0-9_-]*$` (e.g., `runbooks`, `papers`, `recipes`, `expenses`, `handbook`, `tech`, `project`).
- Reject empty names, whitespace, dots, or `"none"`/`"default"` ambiguity if not defined (keep profile names explicit).

### Example Multi-Profile `memoar.json`

```json
{
  "active_profile": "runbooks",
  "paths": {
    "data_dir": "./data",
    "index_dir": "./index",
    "eval_dir": "./eval"
  },
  "models": {
    "embedding": "sentence-transformers/all-MiniLM-L6-v2",
    "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "llm_provider": "openai",
    "ollama_model": "phi4-mini",
    "ollama_url": "http://localhost:11434/api/generate",
    "openai_model": "qwen4-35b-a3b-compact",
    "openai_base_url": "http://100.96.0.6:8080/v1",
    "api_key": null,
    "api_key_env": "OPENAI_API_KEY"
  },
  "profiles": {
    "runbooks": {
      "description": "Personal Notes & Runbook Q&A Bot",
      "paths": { "data_dir": "./data", "index_dir": "./index" }
    },
    "papers": {
      "description": "Research Paper Explorer (Query Transformation RAG)",
      "paths": { "data_dir": "./papers", "index_dir": "./index_papers" },
      "retrieval": { "transform": "auto" }
    },
    "tech": {
      "description": "Self-Checking Tech Assistant (CRAG + Self-RAG)",
      "paths": { "data_dir": "./tech_docs", "index_dir": "./index_tech" },
      "corrective": {
        "enabled": true,
        "relevance_threshold": 0.5,
        "max_rewrites": 1,
        "web_search_enabled": true,
        "web_search_provider": "tavily",
        "web_search_max_results": 3,
        "web_search_api_key_env": "TAVILY_API_KEY",
        "self_rag_enabled": true,
        "max_self_rag_retries": 1
      }
    },
    "project": {
      "description": "Multi-Source Project Assistant (Agentic RAG)",
      "paths": { "data_dir": "./project_data/docs", "index_dir": "./index_project" },
      "corrective": {
        "web_search_provider": "tavily",
        "web_search_max_results": 3,
        "web_search_api_key_env": "TAVILY_API_KEY"
      },
      "agent": {
        "enabled": true,
        "max_steps": 5,
        "sqlite_path": "./project_data/project.db",
        "issues_path": "./project_data/issues.json",
        "max_sql_rows": 25,
        "max_issue_results": 10,
        "web_search_enabled": true,
        "native_tool_calling": true
      }
    }
  }
}
```

---

## 3. Resolution Precedence & Merge Semantics (`src/memoar/config.py`)

```mermaid
flowchart LR
    Defaults["Built-in Defaults"] --> TopLevel["Top-Level JSON Sections"]
    TopLevel --> Profile["Active Profile Section Overrides"]
    Profile --> Explicit["Explicit CLI / API / MCP Args"]
    Explicit --> Resolved["Resolved MemoarConfig"]
```

### 3.1 Profile Selection Precedence

In `MemoarConfig.resolve(..., profile: str | None = None)`:
1. Explicit `profile` argument (from CLI `--profile` or Python/MCP caller)
2. `MEMOAR_PROFILE` environment variable (when non-empty after `.strip()`; note: `.env` is loaded via `_load_dotenv_if_present(loaded_path)` before reading env vars so `MEMOAR_PROFILE` in `.env` also works cleanly)
3. Top-level `"active_profile"` in the loaded JSON file
4. `None` (no profile applied; uses top-level JSON sections + defaults)

### 3.2 Error Handling for Missing / Unknown Profiles

- If a profile name is requested via `profile=...`, `MEMOAR_PROFILE`, or JSON `"active_profile"`, and it does not exist in `"profiles"`:
  - Raise `ValueError` with a clear message listing available profiles (e.g., `"Unknown profile 'foo'. Available profiles: papers, project, runbooks, tech."`, or `"No profiles are defined in <path>."`).
  - Never silently fall back to the base config when an explicit or configured profile is missing.
- Empty/whitespace-only `profile` argument or `active_profile` string (as opposed to `None` / `null`) should raise `ValueError`.

### 3.3 Deep-Merge & Validation Rules

1. **Structural validation of all profiles on load:**
   - Validate `"profiles"` is a `dict` (if present).
   - Validate every `<profile_name>` against the profile name pattern and ensure its value is a `dict`.
   - Validate `_check_unknown_keys(f"profiles.{name}", entry, _PROFILE_KEYS)` and validate each present section's allowed keys (`_PATHS_KEYS`, `_MODELS_KEYS`, etc.) and `"description"` type across **all** profiles in the file, so typos in inactive profiles fail fast.
2. **Section-level key merge:**
   - For each of the 8 config sections (`paths`, `models`, `ingest`, `retrieval`, `conversation`, `eval`, `corrective`, `agent`), build `merged_section = {**base_section, **profile_section}` so a profile only overrides the specific keys it specifies while inheriting sibling keys (e.g., `models.openai_base_url`, `models.embedding`, `eval.*`).
   - Run cross-field and value validations (`overlap < chunk_size`, `parent_overlap < parent_size`, `child_overlap < child_size`, `VALID_STRATEGIES`, `VALID_LLM_PROVIDERS`, etc.) on the **merged** section dictionaries (since e.g. `overlap` may come from top-level and `chunk_size` from the profile).
3. **Path resolution:**
   - Resolve `paths.data_dir`, `paths.index_dir`, `paths.eval_dir`, `agent.sqlite_path`, and `agent.issues_path` relative to `base_dir` (`loaded_path.parent` if loaded from file, else `repo_root or user_root`), identical to current behavior.
4. **Backward compatibility:**
   - Existing flat `memoar.json` files without `"active_profile"` or `"profiles"` continue to work unchanged with `active_profile=None` and `available_profiles=()`.
   - `default_config_dict()` includes `"active_profile": None` and `"profiles": {}` (preserving compatibility with `test_default_config_dict_is_valid_when_written`).

### 3.4 `MemoarConfig` & Helper API Additions

- Add fields on `MemoarConfig`:
  - `active_profile: str | None = None`
  - `available_profiles: tuple[str, ...] = ()`
  - `profile_description: str | None = None`
- Update `MemoarConfig.to_dict()` to include:
  - `"active_profile": self.active_profile`
  - `"available_profiles": list(self.available_profiles)`
- Add pure config-file helpers in `src/memoar/config.py` (no `print()` or `sys.exit()`):
  - `list_profiles(config_path: Path | str | None = None) -> list[ProfileSummary]` (or structured dicts with `name`, `active`, `description`, `data_dir`, `index_dir`, `features` such as `hierarchical`, `self_query`, `corrective`, `agent`, `transform`).
  - `set_active_profile(profile: str | None, *, config_path: Path | str | None = None) -> Path`: discovers target config file, validates `profile` exists in `"profiles"` (unless `None` to clear), updates `"active_profile"` in the JSON file atomically/cleanly, and returns the updated config path.

---

## 4. CLI Changes (`src/memoar/cli.py`)

1. **Global `--profile` flag:**
   - Add `--profile` (`type=str`, `default=None`) on the top-level parser alongside `--config`:
     - `memoar --profile tech query "Why do migrations hang?"`
     - `memoar --profile project compare_agentic --no-web-search`
     - `memoar --config custom.json --profile papers ingest`
   - Update `main()` to pass `profile=args.profile` into `MemoarConfig.resolve(config_path=args.config, profile=args.profile)`.
2. **New `memoar config` subcommands:**
   - `memoar config profiles [--json]`: lists all profiles in the discovered/specified config file, highlighting the currently effective profile (`*` marker; noting if overridden by `MEMOAR_PROFILE` or `--profile`) along with description, `data_dir`, `index_dir`, and active mode flags.
   - `memoar config use <profile>` (plus `--clear` or `none` option if desired to reset `active_profile` to `null`): calls `set_active_profile(...)` to persist `"active_profile"` in `memoar.json` and prints confirmation.
   - Keep `memoar config show` (now displaying `active_profile` and `available_profiles` in JSON output) and `memoar config init` working as before.

---

## 5. Service & MCP Server Changes (`src/memoar/core/service.py`, `src/memoar/mcp_server.py`)

### 5.1 `MemoarService` & Multi-Profile Service Resolution

- Update `MemoarService.index_status()` to include `"active_profile": self.config.active_profile` and `"available_profiles": list(self.config.available_profiles)`.
- Add a lightweight `MemoarProfilePool` (or profile registry helper in `src/memoar/core/service.py` / `mcp_server.py`) for long-lived MCP processes so a single MCP server can serve multiple profiles without reloading embedding/reranker weights unnecessarily:
  - Holds a default `MemoarService` (resolved at startup from `--config`/`MEMOAR_CONFIG` + `--profile`/`MEMOAR_PROFILE`/`active_profile`).
  - Resolves and caches a `MemoarService` per `(config_path, profile_name)` when a caller requests a specific `profile`, sharing `LocalEmbedder` / `CrossEncoderReranker` instances when `embedding_model` / `reranker_model` match while keeping each profile's `IndexData`, `BM25Index`, `SessionStore`, `data_dir`, and `agent` sources isolated.
  - Note: Preserve core module purity in `src/memoar/core/` (zero `print()` or `sys.exit()`, enforced by `tests/test_cli.py`).

### 5.2 MCP Tools & Resources (`src/memoar/mcp_server.py`)

1. **Startup activation:**
   - `memoar --profile <name> mcp` or `MEMOAR_PROFILE=<name>` in the MCP client's `env` block sets the server's default active profile.
2. **Per-call `profile` parameter on MCP tools:**
   - Add optional `profile: str | None = None` to:
     - `memoar_search(..., profile: str | None = None)`
     - `memoar_ask(..., profile: str | None = None)`
     - `memoar_ingest(profile: str | None = None)`
     - `memoar_list_sources(profile: str | None = None)`
     - `memoar_read_document(source: str, profile: str | None = None)`
     - `memoar_session(action: str, session_id: str | None = None, profile: str | None = None)`
   - Note: `tests/test_mcp_stdio.py` currently asserts `ingest_props == set()`; update that assertion to reflect the new optional `profile` parameter on `memoar_ingest`.
3. **Profile discovery/switching tool & resource:**
   - Add `memoar_profiles(action: str = "list", profile: str | None = None)` MCP tool (`action="list"` returns available profiles + current server active profile; `action="use"` switches the server's active default profile in memory for subsequent tool calls without mutating unrelated sessions, or clearly documents whether it's session-scoped vs persisted). Keeping MCP `use` in-memory on the server instance (or exposing `list` + `status` cleanly) avoids unexpected disk writes from an LLM tool call unless explicitly intended; `memoar config use` handles persisted file edits on CLI.
   - Add `memoar://profiles` MCP resource returning JSON profile summaries, while keeping `memoar://config` and `memoar://index/status` reflecting the server's default active profile.

---

## 6. Repo Config Consolidation & Documentation Updates

1. **Update [`memoar.example.json`](file:///Users/vinasa/Documents/development/stairrag/memoar.example.json):**
   - Include shared base defaults plus representative profiles (`runbooks`, `papers`, `recipes`, `expenses`, `handbook`, `tech`, `project`) so new users have a complete single-file template.
2. **Consolidate local config files:**
   - Merge [`memoar.tech.json`](file:///Users/vinasa/Documents/development/stairrag/memoar.tech.json) and [`memoar.project.json`](file:///Users/vinasa/Documents/development/stairrag/memoar.project.json) into [`memoar.json`](file:///Users/vinasa/Documents/development/stairrag/memoar.json) under `"profiles"` (`runbooks`, `papers`, `recipes`, `expenses`, `handbook`, `tech`, `project`) with `"active_profile": "runbooks"`.
   - Remove redundant `memoar.tech.json` and `memoar.project.json` once verified (note: `memoar.json` and `memoar.*.json` are gitignored in [`.gitignore`](file:///Users/vinasa/Documents/development/stairrag/.gitignore); keep `.gitignore` intact or simplify while keeping `!memoar.example.json`).
3. **Update Documentation:**
   - [`README.md`](file:///Users/vinasa/Documents/development/stairrag/README.md): replace `--config memoar.papers.json` / separate config instructions with `--profile` / `MEMOAR_PROFILE` / `memoar config profiles` / `memoar config use <profile>`.
   - [`docs/07-corrective-self-rag.md`](file:///Users/vinasa/Documents/development/stairrag/docs/07-corrective-self-rag.md): update `memoar --config memoar.tech.json` commands to `memoar --profile tech`.
   - [`docs/08-agentic-rag.md`](file:///Users/vinasa/Documents/development/stairrag/docs/08-agentic-rag.md): update `memoar --config memoar.project.json` commands to `memoar --profile project`.
   - [`docs/mcp-integration.md`](file:///Users/vinasa/Documents/development/stairrag/docs/mcp-integration.md): document `MEMOAR_PROFILE`, `--profile`, `memoar_profiles`, `memoar://profiles`, and per-tool `profile` parameter.

---

## 7. Verification & Unit Testing Plan

All tests must remain fast, deterministic, and offline (using `tmp_path`, `monkeypatch`, and mocked LLM/embedder calls per [`AGENTS.md`](file:///Users/vinasa/Documents/development/stairrag/AGENTS.md)).

1. **[`tests/test_config.py`](file:///Users/vinasa/Documents/development/stairrag/tests/test_config.py):**
   - Profile deep-merging: profile overrides specific section keys (e.g., `paths`, `corrective`, `agent`) while inheriting top-level `models`, `eval`, and sibling keys.
   - Profile selection precedence: explicit `profile` arg > `MEMOAR_PROFILE` env var > JSON `active_profile` > `None` (base config).
   - `MEMOAR_PROFILE` loaded from `.env` alongside `MEMOAR_CONFIG`.
   - Relative path resolution (`paths.*`, `agent.sqlite_path`, `agent.issues_path`) inside profile overrides relative to config file directory.
   - Validation errors: unknown profile name (via arg, env, or `active_profile`), invalid profile name characters, unknown keys inside a profile (even an inactive one), nested `profiles`/`active_profile` inside a profile, invalid merged values (`overlap >= chunk_size` across base + profile).
   - Legacy flat config compatibility: config without `profiles` or `active_profile` resolves identically to before.
   - `list_profiles()` and `set_active_profile()` behavior and error cases.
2. **[`tests/test_cli.py`](file:///Users/vinasa/Documents/development/stairrag/tests/test_cli.py):**
   - Parser tests for `--profile <name>`, `config profiles`, `config profiles --json`, `config use <profile>`.
   - End-to-end `main()` tests with `tmp_path` multi-profile config: `config profiles`, `config use`, `config show` reflecting switched profile, `--profile` overriding `active_profile`, and non-zero exit on unknown profile.
   - Verify `test_core_modules_have_no_stdout_prints_or_sys_exit` still passes.
3. **[`tests/test_service.py`](file:///Users/vinasa/Documents/development/stairrag/tests/test_service.py) & [`tests/test_mcp_stdio.py`](file:///Users/vinasa/Documents/development/stairrag/tests/test_mcp_stdio.py):**
   - `MemoarService.index_status()` includes `active_profile` and `available_profiles`.
   - Stdio MCP integration test with a multi-profile `memoar.json`:
     - Verify `memoar_profiles` tool and `memoar://profiles` resource.
     - Verify `memoar_search`, `memoar_list_sources`, `memoar_read_document` work across both default active profile and an explicit `profile="<other>"` override (checking isolated `data_dir` / `index_dir`).
     - Verify unknown `profile` returns an MCP tool error cleanly.
     - Update `memoar_ingest` schema assertion for optional `profile` parameter.
4. **Full Test Suite & Smoke Checks:**
   - Run `MEMOAR_CONFIG=memoar.example.json uv run --no-sync pytest -v` and verify 100% pass rate.
   - Run CLI smoke checks against consolidated `memoar.json`:
     - `uv run memoar config profiles`
     - `uv run memoar --profile tech config show`
     - `uv run memoar --profile project compare_agentic --no-web-search` (or `query --llm none`)
