"""JSON-backed runtime configuration and portable path resolution for Memoar."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv

if TYPE_CHECKING:
    from memoar.core.generation import LLMConfig

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_STRATEGY = "hybrid-rerank"
DEFAULT_TRANSFORM = "none"
DEFAULT_LLM_PROVIDER = "ollama"
DEFAULT_OLLAMA_MODEL = "phi4-mini"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"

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

DEFAULT_CRAG_RELEVANCE_THRESHOLD = 0.5
DEFAULT_CRAG_MAX_REWRITES = 1
DEFAULT_WEB_SEARCH_PROVIDER = "duckduckgo"
DEFAULT_WEB_SEARCH_MAX_RESULTS = 3
DEFAULT_WEB_SEARCH_API_KEY_ENV = "TAVILY_API_KEY"
DEFAULT_SELF_RAG_MAX_RETRIES = 1

DEFAULT_AGENT_MAX_STEPS = 5
DEFAULT_AGENT_MAX_SQL_ROWS = 25
DEFAULT_AGENT_MAX_ISSUE_RESULTS = 10

VALID_STRATEGIES = ("naive", "bm25", "hybrid", "hybrid-rerank")
VALID_TRANSFORMS = ("none", "multi-query", "hyde", "decompose", "auto")
VALID_CONTEXTUALIZE_MODES = ("none", "structural", "llm")
VALID_LLM_PROVIDERS = ("ollama", "openai")
VALID_WEB_SEARCH_PROVIDERS = ("duckduckgo", "tavily", "none")

_TOP_LEVEL_KEYS = frozenset(
    {
        "active_profile",
        "profiles",
        "paths",
        "models",
        "ingest",
        "retrieval",
        "conversation",
        "eval",
        "corrective",
        "agent",
    }
)
_PROFILE_KEYS = frozenset(
    {
        "description",
        "paths",
        "models",
        "ingest",
        "retrieval",
        "conversation",
        "eval",
        "corrective",
        "agent",
    }
)
_PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_PATHS_KEYS = frozenset({"data_dir", "index_dir", "eval_dir"})
_MODELS_KEYS = frozenset(
    {
        "embedding",
        "reranker",
        "llm_provider",
        "ollama_model",
        "ollama_url",
        "openai_model",
        "openai_base_url",
        "api_key",
        "api_key_env",
    }
)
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
_CORRECTIVE_KEYS = frozenset(
    {
        "enabled",
        "relevance_threshold",
        "max_rewrites",
        "web_search_enabled",
        "web_search_provider",
        "web_search_max_results",
        "web_search_api_key",
        "web_search_api_key_env",
        "self_rag_enabled",
        "max_self_rag_retries",
    }
)
_AGENT_KEYS = frozenset(
    {
        "enabled",
        "max_steps",
        "sqlite_path",
        "issues_path",
        "max_sql_rows",
        "max_issue_results",
        "web_search_enabled",
        "native_tool_calling",
    }
)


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


def normalize_openai_base_url(url: str) -> str:
    """Normalize an OpenAI-compatible base URL (without trailing /chat/completions)."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return DEFAULT_OPENAI_BASE_URL
    if cleaned.endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")].rstrip("/")
    return cleaned or DEFAULT_OPENAI_BASE_URL


def normalize_llm_provider(provider: str) -> str:
    """Normalize and validate an LLM provider name."""
    cleaned = provider.strip().lower()
    if cleaned in {"openai-compatible", "openai_compatible"}:
        cleaned = "openai"
    if cleaned not in VALID_LLM_PROVIDERS:
        raise ValueError(
            f"Config 'models.llm_provider' must be one of {VALID_LLM_PROVIDERS}, got '{provider}'."
        )
    return cleaned


def mask_api_key(api_key: str | None) -> str | None:
    """Return a redacted representation of an API key safe for logs and config output."""
    if api_key is None:
        return None
    cleaned = api_key.strip()
    if not cleaned:
        return None
    if len(cleaned) <= 8:
        return "***"
    return f"{cleaned[:3]}...{cleaned[-4:]}"


def _load_dotenv_if_present(config_path: Path | None) -> None:
    """Auto-load .env files without overriding existing process environment variables."""
    candidates: list[Path] = []
    if config_path is not None:
        candidates.append(config_path.parent / ".env")
    repo_root = detect_repo_root()
    if repo_root is not None:
        candidates.append(repo_root / ".env")
    candidates.append(Path.cwd().resolve() / ".env")

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            load_dotenv(dotenv_path=resolved, override=False)


def _resolve_path_value(raw: Path | str, base_dir: Path) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (base_dir / p).resolve()


def _check_unknown_keys(section: str, data: dict[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section}': {', '.join(unknown)}")


def _require_section(
    raw: dict[str, Any],
    key: str,
    allowed_keys: frozenset[str],
    *,
    prefix: str = "",
) -> dict[str, Any]:
    section = raw.get(key)
    if section is None:
        return {}
    label = f"{prefix}{key}"
    if not isinstance(section, dict):
        raise ValueError(f"Config section '{label}' must be a JSON object.")
    _check_unknown_keys(label, section, allowed_keys)
    return section


def _validate_profile_name(name: Any, *, context: str = "profile") -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Config '{context}' must be a non-empty string.")
    cleaned = name.strip()
    if not _PROFILE_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid {context} name '{name}'. Use alphanumeric characters, '-' or '_' starting with a letter or digit."
        )
    return cleaned


def _parse_profiles_raw(raw: dict[str, Any]) -> tuple[str | None, dict[str, dict[str, Any]]]:
    raw_active = raw.get("active_profile")
    active_profile = (
        _validate_profile_name(raw_active, context="active_profile")
        if raw_active is not None
        else None
    )

    raw_profiles = raw.get("profiles")
    if raw_profiles is None:
        return active_profile, {}
    if not isinstance(raw_profiles, dict):
        raise ValueError("Config section 'profiles' must be a JSON object.")

    section_schemas = (
        ("paths", _PATHS_KEYS),
        ("models", _MODELS_KEYS),
        ("ingest", _INGEST_KEYS),
        ("retrieval", _RETRIEVAL_KEYS),
        ("conversation", _CONVERSATION_KEYS),
        ("eval", _EVAL_KEYS),
        ("corrective", _CORRECTIVE_KEYS),
        ("agent", _AGENT_KEYS),
    )

    parsed_profiles: dict[str, dict[str, Any]] = {}
    for key, entry in raw_profiles.items():
        name = _validate_profile_name(key, context="profiles")
        if not isinstance(entry, dict):
            raise ValueError(f"Config section 'profiles.{name}' must be a JSON object.")
        _check_unknown_keys(f"profiles.{name}", entry, _PROFILE_KEYS)
        _require_optional_str(f"profiles.{name}", entry, "description", None)
        for sec_name, allowed in section_schemas:
            _require_section(entry, sec_name, allowed, prefix=f"profiles.{name}.")
        parsed_profiles[name] = entry

    return active_profile, parsed_profiles


def _read_config_json(path: Path) -> dict[str, Any]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in config file {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Config file {path} must contain a top-level JSON object.")
    _check_unknown_keys("root", parsed, _TOP_LEVEL_KEYS)
    return parsed


def _require_str(section: str, data: dict[str, Any], key: str, default: str) -> str:
    if key not in data:
        return default
    val = data[key]
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Config '{section}.{key}' must be a non-empty string.")
    return val.strip()


def _require_optional_str(
    section: str, data: dict[str, Any], key: str, default: str | None
) -> str | None:
    if key not in data:
        return default
    val = data[key]
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Config '{section}.{key}' must be a non-empty string or null.")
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


def _require_float(
    section: str,
    data: dict[str, Any],
    key: str,
    default: float,
    *,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    if key not in data:
        return default
    val = data[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Config '{section}.{key}' must be a number.")
    fval = float(val)
    if fval < minimum or fval > maximum:
        raise ValueError(
            f"Config '{section}.{key}' must be between {minimum} and {maximum}, got {val}."
        )
    return fval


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


@dataclass(frozen=True)
class CorrectiveConfig:
    """CRAG retrieval grading, web search fallback, and Self-RAG verification defaults."""

    enabled: bool = False
    relevance_threshold: float = DEFAULT_CRAG_RELEVANCE_THRESHOLD
    max_rewrites: int = DEFAULT_CRAG_MAX_REWRITES
    web_search_enabled: bool = True
    web_search_provider: str = DEFAULT_WEB_SEARCH_PROVIDER
    web_search_max_results: int = DEFAULT_WEB_SEARCH_MAX_RESULTS
    web_search_api_key: str | None = None
    web_search_api_key_env: str | None = DEFAULT_WEB_SEARCH_API_KEY_ENV
    self_rag_enabled: bool = True
    max_self_rag_retries: int = DEFAULT_SELF_RAG_MAX_RETRIES


@dataclass(frozen=True)
class AgentConfig:
    """Agentic RAG multi-source tool-calling and bounded loop defaults."""

    enabled: bool = False
    max_steps: int = DEFAULT_AGENT_MAX_STEPS
    sqlite_path: Path | None = None
    issues_path: Path | None = None
    max_sql_rows: int = DEFAULT_AGENT_MAX_SQL_ROWS
    max_issue_results: int = DEFAULT_AGENT_MAX_ISSUE_RESULTS
    web_search_enabled: bool = True
    native_tool_calling: bool = True


def default_config_dict() -> dict[str, Any]:
    """Return a portable default JSON configuration dictionary."""
    agent_dict = asdict(AgentConfig())
    agent_dict["sqlite_path"] = None
    agent_dict["issues_path"] = None
    return {
        "active_profile": None,
        "paths": {
            "data_dir": "./data",
            "index_dir": "./index",
            "eval_dir": "./eval",
        },
        "models": {
            "embedding": DEFAULT_EMBEDDING_MODEL,
            "reranker": DEFAULT_RERANKER_MODEL,
            "llm_provider": DEFAULT_LLM_PROVIDER,
            "ollama_model": DEFAULT_OLLAMA_MODEL,
            "ollama_url": DEFAULT_OLLAMA_URL,
            "openai_model": DEFAULT_OPENAI_MODEL,
            "openai_base_url": DEFAULT_OPENAI_BASE_URL,
            "api_key": None,
            "api_key_env": DEFAULT_API_KEY_ENV,
        },
        "ingest": asdict(IngestConfig()),
        "retrieval": asdict(RetrievalConfig()),
        "conversation": asdict(ConversationConfig()),
        "eval": asdict(EvalConfig()),
        "corrective": asdict(CorrectiveConfig()),
        "agent": agent_dict,
        "profiles": {},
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
    llm_provider: str = DEFAULT_LLM_PROVIDER
    openai_model: str = DEFAULT_OPENAI_MODEL
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL
    api_key: str | None = None
    api_key_env: str | None = DEFAULT_API_KEY_ENV
    ingest: IngestConfig = field(default_factory=IngestConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    corrective: CorrectiveConfig = field(default_factory=CorrectiveConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    config_path: Path | None = None
    active_profile: str | None = None
    available_profiles: tuple[str, ...] = ()
    profile_description: str | None = None

    @property
    def active_llm_model(self) -> str:
        """Return the active generation model name for the configured provider."""
        return self.openai_model if self.llm_provider == "openai" else self.ollama_model

    @property
    def active_llm_url(self) -> str:
        """Return the active generation endpoint/base URL for the configured provider."""
        return self.openai_base_url if self.llm_provider == "openai" else self.ollama_url

    def masked_api_key(self) -> str | None:
        """Return a redacted API key string safe for display or serialization."""
        return mask_api_key(self.api_key)

    def to_llm_config(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        timeout: int = 120,
    ) -> LLMConfig:
        """Build a runtime LLMConfig for the active or overridden provider."""
        from memoar.core.generation import LLMConfig

        active_provider = (
            normalize_llm_provider(provider) if provider is not None else self.llm_provider
        )
        if active_provider == "openai":
            return LLMConfig(
                provider="openai",
                model=model or self.openai_model,
                url=self.openai_base_url,
                api_key=self.api_key,
                timeout=timeout,
            )
        return LLMConfig(
            provider="ollama",
            model=model or self.ollama_model,
            url=self.ollama_url,
            api_key=None,
            timeout=timeout,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize resolved configuration to a JSON-compatible dictionary."""
        corrective_dict = asdict(self.corrective)
        corrective_dict["web_search_api_key"] = mask_api_key(self.corrective.web_search_api_key)
        agent_dict = asdict(self.agent)
        agent_dict["sqlite_path"] = (
            str(self.agent.sqlite_path) if self.agent.sqlite_path is not None else None
        )
        agent_dict["issues_path"] = (
            str(self.agent.issues_path) if self.agent.issues_path is not None else None
        )
        return {
            "config_path": str(self.config_path) if self.config_path is not None else None,
            "active_profile": self.active_profile,
            "available_profiles": list(self.available_profiles),
            "profile_description": self.profile_description,
            "paths": {
                "data_dir": str(self.data_dir),
                "index_dir": str(self.index_dir),
                "eval_dir": str(self.eval_dir),
            },
            "models": {
                "embedding": self.embedding_model,
                "reranker": self.reranker_model,
                "llm_provider": self.llm_provider,
                "ollama_model": self.ollama_model,
                "ollama_url": self.ollama_url,
                "openai_model": self.openai_model,
                "openai_base_url": self.openai_base_url,
                "api_key": self.masked_api_key(),
                "api_key_env": self.api_key_env,
            },
            "ingest": asdict(self.ingest),
            "retrieval": asdict(self.retrieval),
            "conversation": asdict(self.conversation),
            "eval": asdict(self.eval),
            "corrective": corrective_dict,
            "agent": agent_dict,
        }

    @classmethod
    def resolve(
        cls,
        *,
        config_path: Path | str | None = None,
        profile: str | None = None,
        data_dir: Path | str | None = None,
        index_dir: Path | str | None = None,
        eval_dir: Path | str | None = None,
        strategy: str | None = None,
        transform: str | None = None,
        embedding_model: str | None = None,
        reranker_model: str | None = None,
        ollama_model: str | None = None,
        ollama_url: str | None = None,
        llm_provider: str | None = None,
        openai_model: str | None = None,
        openai_base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
    ) -> MemoarConfig:
        """Resolve configuration with precedence: explicit arg -> active profile -> base JSON -> defaults."""
        loaded_path = _discover_config_file(config_path)
        _load_dotenv_if_present(loaded_path)
        raw: dict[str, Any] = {}
        if loaded_path is not None:
            raw = _read_config_json(loaded_path)

        config_active_profile, profiles_map = _parse_profiles_raw(raw)

        if profile is not None:
            requested_profile: str | None = _validate_profile_name(profile, context="profile")
        else:
            env_profile = os.environ.get("MEMOAR_PROFILE", "").strip()
            if env_profile:
                requested_profile = _validate_profile_name(
                    env_profile, context="MEMOAR_PROFILE"
                )
            else:
                requested_profile = config_active_profile

        if requested_profile is not None:
            if requested_profile not in profiles_map:
                if profiles_map:
                    available = ", ".join(profiles_map.keys())
                    raise ValueError(
                        f"Unknown profile '{requested_profile}'. Available profiles: {available}."
                    )
                source_label = str(loaded_path) if loaded_path is not None else "configuration"
                raise ValueError(
                    f"Unknown profile '{requested_profile}'. No profiles are defined in {source_label}."
                )
            profile_entry = profiles_map[requested_profile]
            profile_description = _require_optional_str(
                f"profiles.{requested_profile}", profile_entry, "description", None
            )
        else:
            profile_entry = {}
            profile_description = None

        def _merge_section(section_key: str, allowed_keys: frozenset[str]) -> dict[str, Any]:
            base_sec = _require_section(raw, section_key, allowed_keys)
            if not profile_entry:
                return base_sec
            override_sec = _require_section(
                profile_entry,
                section_key,
                allowed_keys,
                prefix=f"profiles.{requested_profile}.",
            )
            return {**base_sec, **override_sec}

        paths_sec = _merge_section("paths", _PATHS_KEYS)
        models_sec = _merge_section("models", _MODELS_KEYS)
        ingest_sec = _merge_section("ingest", _INGEST_KEYS)
        retrieval_sec = _merge_section("retrieval", _RETRIEVAL_KEYS)
        conv_sec = _merge_section("conversation", _CONVERSATION_KEYS)
        eval_sec = _merge_section("eval", _EVAL_KEYS)
        corrective_sec = _merge_section("corrective", _CORRECTIVE_KEYS)
        agent_sec = _merge_section("agent", _AGENT_KEYS)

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

        web_search_api_key_env = _require_optional_str(
            "corrective",
            corrective_sec,
            "web_search_api_key_env",
            DEFAULT_WEB_SEARCH_API_KEY_ENV,
        )
        web_search_api_key = _require_optional_str(
            "corrective", corrective_sec, "web_search_api_key", None
        )
        if web_search_api_key is None and web_search_api_key_env:
            env_ws_key = os.environ.get(web_search_api_key_env, "").strip()
            if env_ws_key:
                web_search_api_key = env_ws_key

        corrective_cfg = CorrectiveConfig(
            enabled=_require_bool("corrective", corrective_sec, "enabled", False),
            relevance_threshold=_require_float(
                "corrective",
                corrective_sec,
                "relevance_threshold",
                DEFAULT_CRAG_RELEVANCE_THRESHOLD,
                minimum=0.0,
                maximum=1.0,
            ),
            max_rewrites=_require_int(
                "corrective", corrective_sec, "max_rewrites", DEFAULT_CRAG_MAX_REWRITES, minimum=0
            ),
            web_search_enabled=_require_bool(
                "corrective", corrective_sec, "web_search_enabled", True
            ),
            web_search_provider=_require_choice(
                "corrective",
                corrective_sec,
                "web_search_provider",
                DEFAULT_WEB_SEARCH_PROVIDER,
                VALID_WEB_SEARCH_PROVIDERS,
            ),
            web_search_max_results=_require_int(
                "corrective",
                corrective_sec,
                "web_search_max_results",
                DEFAULT_WEB_SEARCH_MAX_RESULTS,
                minimum=1,
            ),
            web_search_api_key=web_search_api_key,
            web_search_api_key_env=web_search_api_key_env,
            self_rag_enabled=_require_bool(
                "corrective", corrective_sec, "self_rag_enabled", True
            ),
            max_self_rag_retries=_require_int(
                "corrective",
                corrective_sec,
                "max_self_rag_retries",
                DEFAULT_SELF_RAG_MAX_RETRIES,
                minimum=0,
            ),
        )

        raw_sqlite_path = _require_optional_str("agent", agent_sec, "sqlite_path", None)
        raw_issues_path = _require_optional_str("agent", agent_sec, "issues_path", None)
        agent_cfg = AgentConfig(
            enabled=_require_bool("agent", agent_sec, "enabled", False),
            max_steps=_require_int(
                "agent", agent_sec, "max_steps", DEFAULT_AGENT_MAX_STEPS, minimum=1
            ),
            sqlite_path=(
                _resolve_path_value(raw_sqlite_path, base_dir)
                if raw_sqlite_path is not None
                else None
            ),
            issues_path=(
                _resolve_path_value(raw_issues_path, base_dir)
                if raw_issues_path is not None
                else None
            ),
            max_sql_rows=_require_int(
                "agent", agent_sec, "max_sql_rows", DEFAULT_AGENT_MAX_SQL_ROWS, minimum=1
            ),
            max_issue_results=_require_int(
                "agent",
                agent_sec,
                "max_issue_results",
                DEFAULT_AGENT_MAX_ISSUE_RESULTS,
                minimum=1,
            ),
            web_search_enabled=_require_bool("agent", agent_sec, "web_search_enabled", True),
            native_tool_calling=_require_bool("agent", agent_sec, "native_tool_calling", True),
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
        raw_llm_provider = (
            llm_provider
            if llm_provider is not None
            else _require_str("models", models_sec, "llm_provider", DEFAULT_LLM_PROVIDER)
        )
        resolved_llm_provider = normalize_llm_provider(raw_llm_provider)
        resolved_openai_model = (
            openai_model
            or _require_str("models", models_sec, "openai_model", DEFAULT_OPENAI_MODEL)
        )
        raw_openai_base_url = (
            openai_base_url
            or _require_str("models", models_sec, "openai_base_url", DEFAULT_OPENAI_BASE_URL)
        )
        resolved_api_key_env = (
            api_key_env
            if api_key_env is not None
            else _require_optional_str("models", models_sec, "api_key_env", DEFAULT_API_KEY_ENV)
        )
        resolved_api_key = (
            api_key
            if api_key is not None
            else _require_optional_str("models", models_sec, "api_key", None)
        )
        if resolved_api_key is None and resolved_api_key_env:
            env_key = os.environ.get(resolved_api_key_env, "").strip()
            if env_key:
                resolved_api_key = env_key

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
            llm_provider=resolved_llm_provider,
            openai_model=resolved_openai_model,
            openai_base_url=normalize_openai_base_url(raw_openai_base_url),
            api_key=resolved_api_key,
            api_key_env=resolved_api_key_env,
            ingest=ingest_cfg,
            retrieval=retrieval_cfg,
            conversation=conversation_cfg,
            eval=eval_cfg,
            corrective=corrective_cfg,
            agent=agent_cfg,
            config_path=loaded_path,
            active_profile=requested_profile,
            available_profiles=tuple(profiles_map.keys()),
            profile_description=profile_description,
        )


def list_profiles(
    config_path: Path | str | None = None,
    *,
    profile: str | None = None,
) -> dict[str, Any]:
    """Return profile metadata and resolved paths/features for all profiles in config."""
    loaded_path = _discover_config_file(config_path)
    _load_dotenv_if_present(loaded_path)
    raw = _read_config_json(loaded_path) if loaded_path is not None else {}
    config_active_profile, profiles_map = _parse_profiles_raw(raw)

    effective_cfg = MemoarConfig.resolve(config_path=loaded_path, profile=profile)
    entries: list[dict[str, Any]] = []
    for name in profiles_map:
        resolved = MemoarConfig.resolve(config_path=loaded_path, profile=name)
        entries.append(
            {
                "name": name,
                "active": name == effective_cfg.active_profile,
                "default": name == config_active_profile,
                "description": resolved.profile_description,
                "data_dir": str(resolved.data_dir),
                "index_dir": str(resolved.index_dir),
                "strategy": resolved.strategy,
                "transform": resolved.transform,
                "llm_provider": resolved.llm_provider,
                "llm_model": resolved.active_llm_model,
                "features": {
                    "hierarchical": resolved.ingest.hierarchical,
                    "self_query": resolved.retrieval.self_query,
                    "corrective": resolved.corrective.enabled,
                    "agent": resolved.agent.enabled,
                },
            }
        )

    return {
        "config_path": str(loaded_path) if loaded_path is not None else None,
        "active_profile": effective_cfg.active_profile,
        "default_profile": config_active_profile,
        "profiles": entries,
    }


def set_active_profile(
    profile: str | None,
    *,
    config_path: Path | str | None = None,
) -> Path:
    """Persist active_profile in the discovered or specified Memoar JSON config file."""
    loaded_path = _discover_config_file(config_path)
    if loaded_path is None:
        raise FileNotFoundError(
            "No Memoar config file found to update. Run 'memoar config init' first."
        )
    raw = _read_config_json(loaded_path)
    _, profiles_map = _parse_profiles_raw(raw)

    if profile is not None:
        target = _validate_profile_name(profile, context="profile")
        if target not in profiles_map:
            if profiles_map:
                available = ", ".join(profiles_map.keys())
                raise ValueError(
                    f"Unknown profile '{target}'. Available profiles: {available}."
                )
            raise ValueError(
                f"Unknown profile '{target}'. No profiles are defined in {loaded_path}."
            )
    else:
        target = None

    updated: dict[str, Any] = {"active_profile": target}
    for key, value in raw.items():
        if key != "active_profile":
            updated[key] = value
    loaded_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    return loaded_path
