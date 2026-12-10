"""JSON-backed runtime configuration and portable path resolution for Memoar."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_STRATEGY = "hybrid-rerank"
DEFAULT_TRANSFORM = "none"
DEFAULT_OLLAMA_MODEL = "phi4-mini"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"

DEFAULT_CHUNK_SIZE = 400
DEFAULT_OVERLAP = 80
DEFAULT_PARENT_SIZE = 1600
DEFAULT_PARENT_OVERLAP = 160
DEFAULT_CHILD_SIZE = 280
DEFAULT_CHILD_OVERLAP = 50
DEFAULT_CONTEXTUALIZE = "structural"

DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_K = 20
DEFAULT_RRF_K = 60
DEFAULT_NUM_VARIATIONS = 3
DEFAULT_MAX_SUBQUESTIONS = 4

DEFAULT_MAX_TURNS = 6
DEFAULT_MAX_CHARS = 4000
DEFAULT_MAX_SESSIONS = 64

DEFAULT_EVAL_DATASET = "galileo-ai/ragbench"
DEFAULT_EVAL_SUBSET = "techqa"
DEFAULT_EVAL_SPLIT = "test"
DEFAULT_EVAL_NUM_QUESTIONS = 15

VALID_STRATEGIES = ("naive", "bm25", "hybrid", "hybrid-rerank")
VALID_TRANSFORMS = ("none", "multi-query", "hyde", "decompose", "auto")
VALID_CONTEXTUALIZE_MODES = ("none", "structural", "llm")

_TOP_LEVEL_KEYS = frozenset({"paths", "models", "ingest", "retrieval", "conversation", "eval"})
_PATHS_KEYS = frozenset({"data_dir", "index_dir", "eval_dir"})
_MODELS_KEYS = frozenset({"embedding", "reranker", "ollama_model", "ollama_url"})
_INGEST_KEYS = frozenset(
    {
        "chunk_size",
        "overlap",
        "hierarchical",
        "parent_size",
        "parent_overlap",
        "child_size",
        "child_overlap",
        "contextualize",
    }
)
_RETRIEVAL_KEYS = frozenset(
    {
        "strategy",
        "top_k",
        "candidate_k",
        "rrf_k",
        "transform",
        "num_variations",
        "max_subquestions",
        "expand_parents",
        "self_query",
    }
)
_CONVERSATION_KEYS = frozenset(
    {"max_turns", "max_chars", "max_sessions", "rewrite_query", "include_history_in_prompt"}
)
_EVAL_KEYS = frozenset({"dataset", "subset", "split", "num_questions"})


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


def default_user_config_path() -> Path:
    """Return the XDG user config file path for Memoar (~/.config/memoar/config.json)."""
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg_config).expanduser() if xdg_config else Path.home() / ".config"
    return base / "memoar" / "config.json"


def normalize_ollama_url(url: str) -> str:
    """Ensure an Ollama URL points at the /api/generate endpoint."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return DEFAULT_OLLAMA_URL
    if cleaned.endswith("/api/generate"):
        return cleaned
    return f"{cleaned}/api/generate"


def _resolve_path_value(raw: Path | str, base_dir: Path) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (base_dir / p).resolve()


def _check_unknown_keys(section: str, data: dict[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section}': {', '.join(unknown)}")


def _require_section(raw: dict[str, Any], key: str, allowed_keys: frozenset[str]) -> dict[str, Any]:
    section = raw.get(key)
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError(f"Config section '{key}' must be a JSON object.")
    _check_unknown_keys(key, section, allowed_keys)
    return section


def _require_str(section: str, data: dict[str, Any], key: str, default: str) -> str:
    if key not in data:
        return default
    val = data[key]
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Config '{section}.{key}' must be a non-empty string.")
    return val.strip()


def _require_int(
    section: str,
    data: dict[str, Any],
    key: str,
    default: int,
    *,
    minimum: int = 1,
) -> int:
    if key not in data:
        return default
    val = data[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Config '{section}.{key}' must be an integer.")
    if val < minimum:
        raise ValueError(f"Config '{section}.{key}' must be >= {minimum}, got {val}.")
    return val


def _require_bool(section: str, data: dict[str, Any], key: str, default: bool) -> bool:
    if key not in data:
        return default
    val = data[key]
    if not isinstance(val, bool):
        raise ValueError(f"Config '{section}.{key}' must be a boolean.")
    return val


def _require_optional_bool(
    section: str, data: dict[str, Any], key: str, default: bool | None
) -> bool | None:
    if key not in data or data[key] is None:
        return default if key not in data else None
    val = data[key]
    if not isinstance(val, bool):
        raise ValueError(f"Config '{section}.{key}' must be a boolean or null.")
    return val


def _require_choice(
    section: str,
    data: dict[str, Any],
    key: str,
    default: str,
    choices: tuple[str, ...],
) -> str:
    val = _require_str(section, data, key, default)
    if val not in choices:
        raise ValueError(f"Config '{section}.{key}' must be one of {choices}, got '{val}'.")
    return val


def _discover_config_file(config_path: Path | str | None) -> Path | None:
    if config_path is not None:
        explicit = Path(config_path).expanduser().resolve()
        if not explicit.is_file():
            raise FileNotFoundError(f"Config file not found: {explicit}")
        return explicit

    env_path = os.environ.get("MEMOAR_CONFIG", "").strip()
    if env_path:
        resolved = Path(env_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Config file not found (MEMOAR_CONFIG): {resolved}")
        return resolved

    repo_root = detect_repo_root()
    if repo_root is not None:
        repo_cfg = repo_root / "memoar.json"
        if repo_cfg.is_file():
            return repo_cfg.resolve()

    xdg_cfg = default_user_config_path()
    if xdg_cfg.is_file():
        return xdg_cfg.resolve()

    return None


@dataclass(frozen=True)
class IngestConfig:
    """Chunking and contextualization defaults for ingestion."""

    chunk_size: int = DEFAULT_CHUNK_SIZE
    overlap: int = DEFAULT_OVERLAP
    hierarchical: bool = False
    parent_size: int = DEFAULT_PARENT_SIZE
    parent_overlap: int = DEFAULT_PARENT_OVERLAP
    child_size: int = DEFAULT_CHILD_SIZE
    child_overlap: int = DEFAULT_CHILD_OVERLAP
    contextualize: str = DEFAULT_CONTEXTUALIZE


@dataclass(frozen=True)
class RetrievalConfig:
    """Retrieval, fusion, and query transformation defaults."""

    strategy: str = DEFAULT_STRATEGY
    top_k: int = DEFAULT_TOP_K
    candidate_k: int = DEFAULT_CANDIDATE_K
    rrf_k: int = DEFAULT_RRF_K
    transform: str = DEFAULT_TRANSFORM
    num_variations: int = DEFAULT_NUM_VARIATIONS
    max_subquestions: int = DEFAULT_MAX_SUBQUESTIONS
    expand_parents: bool | None = None
    self_query: bool = False


@dataclass(frozen=True)
class ConversationConfig:
    """Multi-turn conversation memory and query rewriting defaults."""

    max_turns: int = DEFAULT_MAX_TURNS
    max_chars: int = DEFAULT_MAX_CHARS
    max_sessions: int = DEFAULT_MAX_SESSIONS
    rewrite_query: bool = True
    include_history_in_prompt: bool = True


@dataclass(frozen=True)
class EvalConfig:
    """Benchmark evaluation dataset defaults."""

    dataset: str = DEFAULT_EVAL_DATASET
    subset: str = DEFAULT_EVAL_SUBSET
    split: str = DEFAULT_EVAL_SPLIT
    num_questions: int = DEFAULT_EVAL_NUM_QUESTIONS


def default_config_dict() -> dict[str, Any]:
    """Return a portable default JSON configuration dictionary."""
    return {
        "paths": {
            "data_dir": "./data",
            "index_dir": "./index",
            "eval_dir": "./eval",
        },
        "models": {
            "embedding": DEFAULT_EMBEDDING_MODEL,
            "reranker": DEFAULT_RERANKER_MODEL,
            "ollama_model": DEFAULT_OLLAMA_MODEL,
            "ollama_url": DEFAULT_OLLAMA_URL,
        },
        "ingest": asdict(IngestConfig()),
        "retrieval": asdict(RetrievalConfig()),
        "conversation": asdict(ConversationConfig()),
        "eval": asdict(EvalConfig()),
    }


@dataclass(frozen=True)
class MemoarConfig:
    """Resolved paths, models, and runtime settings for Memoar CLI and MCP interfaces."""

    data_dir: Path
    index_dir: Path
    eval_dir: Path
    strategy: str = DEFAULT_STRATEGY
    transform: str = DEFAULT_TRANSFORM
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_url: str = DEFAULT_OLLAMA_URL
    ingest: IngestConfig = field(default_factory=IngestConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    config_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize resolved configuration to a JSON-compatible dictionary."""
        return {
            "config_path": str(self.config_path) if self.config_path is not None else None,
            "paths": {
                "data_dir": str(self.data_dir),
                "index_dir": str(self.index_dir),
                "eval_dir": str(self.eval_dir),
            },
            "models": {
                "embedding": self.embedding_model,
                "reranker": self.reranker_model,
                "ollama_model": self.ollama_model,
                "ollama_url": self.ollama_url,
            },
            "ingest": asdict(self.ingest),
            "retrieval": asdict(self.retrieval),
            "conversation": asdict(self.conversation),
            "eval": asdict(self.eval),
        }

    @classmethod
    def resolve(
        cls,
        *,
        config_path: Path | str | None = None,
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
        """Resolve configuration with precedence: explicit arg -> JSON config -> defaults."""
        loaded_path = _discover_config_file(config_path)
        raw: dict[str, Any] = {}
        if loaded_path is not None:
            try:
                parsed = json.loads(loaded_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in config file {loaded_path}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"Config file {loaded_path} must contain a top-level JSON object.")
            _check_unknown_keys("root", parsed, _TOP_LEVEL_KEYS)
            raw = parsed

        paths_sec = _require_section(raw, "paths", _PATHS_KEYS)
        models_sec = _require_section(raw, "models", _MODELS_KEYS)
        ingest_sec = _require_section(raw, "ingest", _INGEST_KEYS)
        retrieval_sec = _require_section(raw, "retrieval", _RETRIEVAL_KEYS)
        conv_sec = _require_section(raw, "conversation", _CONVERSATION_KEYS)
        eval_sec = _require_section(raw, "eval", _EVAL_KEYS)

        repo_root = detect_repo_root()
        user_root = default_user_data_root()
        base_dir = loaded_path.parent if loaded_path is not None else (repo_root or user_root)

        resolved_data = (
            Path(data_dir).expanduser().resolve()
            if data_dir is not None
            else _resolve_path_value(
                _require_str("paths", paths_sec, "data_dir", "data"),
                base_dir,
            )
        )
        resolved_index = (
            Path(index_dir).expanduser().resolve()
            if index_dir is not None
            else _resolve_path_value(
                _require_str("paths", paths_sec, "index_dir", "index"),
                base_dir,
            )
        )
        resolved_eval = (
            Path(eval_dir).expanduser().resolve()
            if eval_dir is not None
            else _resolve_path_value(
                _require_str("paths", paths_sec, "eval_dir", "eval"),
                base_dir,
            )
        )

        chunk_size = _require_int("ingest", ingest_sec, "chunk_size", DEFAULT_CHUNK_SIZE, minimum=1)
        overlap = _require_int("ingest", ingest_sec, "overlap", DEFAULT_OVERLAP, minimum=0)
        if overlap >= chunk_size:
            raise ValueError(f"Config 'ingest.overlap' ({overlap}) must be < chunk_size ({chunk_size}).")

        parent_size = _require_int("ingest", ingest_sec, "parent_size", DEFAULT_PARENT_SIZE, minimum=1)
        parent_overlap = _require_int(
            "ingest", ingest_sec, "parent_overlap", DEFAULT_PARENT_OVERLAP, minimum=0
        )
        if parent_overlap >= parent_size:
            raise ValueError(
                f"Config 'ingest.parent_overlap' ({parent_overlap}) must be < parent_size ({parent_size})."
            )

        child_size = _require_int("ingest", ingest_sec, "child_size", DEFAULT_CHILD_SIZE, minimum=1)
        child_overlap = _require_int(
            "ingest", ingest_sec, "child_overlap", DEFAULT_CHILD_OVERLAP, minimum=0
        )
        if child_overlap >= child_size:
            raise ValueError(
                f"Config 'ingest.child_overlap' ({child_overlap}) must be < child_size ({child_size})."
            )

        ingest_cfg = IngestConfig(
            chunk_size=chunk_size,
            overlap=overlap,
            hierarchical=_require_bool("ingest", ingest_sec, "hierarchical", False),
            parent_size=parent_size,
            parent_overlap=parent_overlap,
            child_size=child_size,
            child_overlap=child_overlap,
            contextualize=_require_choice(
                "ingest",
                ingest_sec,
                "contextualize",
                DEFAULT_CONTEXTUALIZE,
                VALID_CONTEXTUALIZE_MODES,
            ),
        )

        resolved_strategy = (
            strategy
            if strategy is not None
            else _require_choice(
                "retrieval", retrieval_sec, "strategy", DEFAULT_STRATEGY, VALID_STRATEGIES
            )
        )
        if resolved_strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Invalid strategy '{resolved_strategy}'. Must be one of {VALID_STRATEGIES}."
            )

        resolved_transform = (
            transform
            if transform is not None
            else _require_choice(
                "retrieval", retrieval_sec, "transform", DEFAULT_TRANSFORM, VALID_TRANSFORMS
            )
        )
        if resolved_transform not in VALID_TRANSFORMS:
            raise ValueError(
                f"Invalid transform '{resolved_transform}'. Must be one of {VALID_TRANSFORMS}."
            )

        retrieval_cfg = RetrievalConfig(
            strategy=resolved_strategy,
            top_k=_require_int("retrieval", retrieval_sec, "top_k", DEFAULT_TOP_K, minimum=1),
            candidate_k=_require_int(
                "retrieval", retrieval_sec, "candidate_k", DEFAULT_CANDIDATE_K, minimum=1
            ),
            rrf_k=_require_int("retrieval", retrieval_sec, "rrf_k", DEFAULT_RRF_K, minimum=1),
            transform=resolved_transform,
            num_variations=_require_int(
                "retrieval", retrieval_sec, "num_variations", DEFAULT_NUM_VARIATIONS, minimum=1
            ),
            max_subquestions=_require_int(
                "retrieval", retrieval_sec, "max_subquestions", DEFAULT_MAX_SUBQUESTIONS, minimum=1
            ),
            expand_parents=_require_optional_bool(
                "retrieval", retrieval_sec, "expand_parents", None
            ),
            self_query=_require_bool("retrieval", retrieval_sec, "self_query", False),
        )

        conversation_cfg = ConversationConfig(
            max_turns=_require_int(
                "conversation", conv_sec, "max_turns", DEFAULT_MAX_TURNS, minimum=1
            ),
            max_chars=_require_int(
                "conversation", conv_sec, "max_chars", DEFAULT_MAX_CHARS, minimum=1
            ),
            max_sessions=_require_int(
                "conversation", conv_sec, "max_sessions", DEFAULT_MAX_SESSIONS, minimum=1
            ),
            rewrite_query=_require_bool("conversation", conv_sec, "rewrite_query", True),
            include_history_in_prompt=_require_bool(
                "conversation", conv_sec, "include_history_in_prompt", True
            ),
        )

        eval_cfg = EvalConfig(
            dataset=_require_str("eval", eval_sec, "dataset", DEFAULT_EVAL_DATASET),
            subset=_require_str("eval", eval_sec, "subset", DEFAULT_EVAL_SUBSET),
            split=_require_str("eval", eval_sec, "split", DEFAULT_EVAL_SPLIT),
            num_questions=_require_int(
                "eval", eval_sec, "num_questions", DEFAULT_EVAL_NUM_QUESTIONS, minimum=1
            ),
        )

        resolved_embedding = (
            embedding_model
            or _require_str("models", models_sec, "embedding", DEFAULT_EMBEDDING_MODEL)
        )
        resolved_reranker = (
            reranker_model
            or _require_str("models", models_sec, "reranker", DEFAULT_RERANKER_MODEL)
        )
        resolved_ollama_model = (
            ollama_model
            or _require_str("models", models_sec, "ollama_model", DEFAULT_OLLAMA_MODEL)
        )
        raw_ollama_url = (
            ollama_url
            or _require_str("models", models_sec, "ollama_url", DEFAULT_OLLAMA_URL)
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
            ingest=ingest_cfg,
            retrieval=retrieval_cfg,
            conversation=conversation_cfg,
            eval=eval_cfg,
            config_path=loaded_path,
        )
