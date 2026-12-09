"""Portable runtime configuration and path resolution for Memoar."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_STRATEGY = "hybrid-rerank"
DEFAULT_TRANSFORM = "none"
DEFAULT_OLLAMA_MODEL = "phi4-mini"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"


def _is_repo_checkout(path: Path) -> bool:
    """Return True if path looks like an editable Memoar repository checkout."""
    return (path / "pyproject.toml").is_file() and (path / "data").is_dir()


def detect_repo_root() -> Path | None:
    """Return the editable repo root if running from a source checkout, else None."""
    package_root = Path(__file__).resolve().parents[2]
    if _is_repo_checkout(package_root):
        return package_root

    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if _is_repo_checkout(candidate):
            return candidate
    return None


def default_user_data_root() -> Path:
    """Return the XDG user data directory for Memoar (~/.local/share/memoar)."""
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data).expanduser() if xdg_data else Path.home() / ".local" / "share"
    return base / "memoar"


def normalize_ollama_url(url: str) -> str:
    """Ensure an Ollama URL points at the /api/generate endpoint."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return DEFAULT_OLLAMA_URL
    if cleaned.endswith("/api/generate"):
        return cleaned
    return f"{cleaned}/api/generate"


def _resolve_dir(
    explicit: Path | str | None,
    env_var: str,
    subdir: str,
    repo_root: Path | None,
    user_root: Path,
) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()

    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()

    if repo_root is not None:
        return (repo_root / subdir).resolve()

    return (user_root / subdir).resolve()


@dataclass(frozen=True)
class MemoarConfig:
    """Resolved paths and model settings for Memoar CLI and MCP interfaces."""

    data_dir: Path
    index_dir: Path
    eval_dir: Path
    strategy: str = DEFAULT_STRATEGY
    transform: str = DEFAULT_TRANSFORM
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_url: str = DEFAULT_OLLAMA_URL

    @classmethod
    def resolve(
        cls,
        *,
        data_dir: Path | str | None = None,
        index_dir: Path | str | None = None,
        eval_dir: Path | str | None = None,
        strategy: str | None = None,
        transform: str | None = None,
        embedding_model: str | None = None,
        reranker_model: str | None = None,
        ollama_model: str | None = None,
        ollama_url: str | None = None,
    ) -> MemoarConfig:
        """Resolve configuration with precedence: explicit arg -> env var -> repo root -> XDG."""
        repo_root = detect_repo_root()
        user_root = default_user_data_root()

        resolved_data = _resolve_dir(data_dir, "MEMOAR_DATA_DIR", "data", repo_root, user_root)
        resolved_index = _resolve_dir(index_dir, "MEMOAR_INDEX_DIR", "index", repo_root, user_root)
        resolved_eval = _resolve_dir(eval_dir, "MEMOAR_EVAL_DIR", "eval", repo_root, user_root)

        resolved_strategy = (
            strategy
            or os.environ.get("MEMOAR_STRATEGY", "").strip()
            or DEFAULT_STRATEGY
        )
        resolved_transform = (
            transform
            or os.environ.get("MEMOAR_TRANSFORM", "").strip()
            or DEFAULT_TRANSFORM
        )
        resolved_embedding = (
            embedding_model
            or os.environ.get("MEMOAR_EMBEDDING_MODEL", "").strip()
            or DEFAULT_EMBEDDING_MODEL
        )
        resolved_reranker = (
            reranker_model
            or os.environ.get("MEMOAR_RERANKER_MODEL", "").strip()
            or DEFAULT_RERANKER_MODEL
        )
        resolved_ollama_model = (
            ollama_model
            or os.environ.get("OLLAMA_MODEL", "").strip()
            or DEFAULT_OLLAMA_MODEL
        )
        raw_ollama_url = (
            ollama_url
            or os.environ.get("OLLAMA_URL", "").strip()
            or DEFAULT_OLLAMA_URL
        )

        return cls(
            data_dir=resolved_data,
            index_dir=resolved_index,
            eval_dir=resolved_eval,
            strategy=resolved_strategy,
            transform=resolved_transform,
            embedding_model=resolved_embedding,
            reranker_model=resolved_reranker,
            ollama_model=resolved_ollama_model,
            ollama_url=normalize_ollama_url(raw_ollama_url),
        )
