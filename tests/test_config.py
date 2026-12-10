"""Unit tests for JSON-backed MemoarConfig resolution, validation, and URL normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memoar.config import (
    MemoarConfig,
    default_config_dict,
    list_profiles,
    mask_api_key,
    normalize_llm_provider,
    normalize_ollama_url,
    normalize_openai_base_url,
    set_active_profile,
)


def test_normalize_ollama_url() -> None:
    assert normalize_ollama_url("http://localhost:11434") == "http://localhost:11434/api/generate"
    assert normalize_ollama_url("http://localhost:11434/") == "http://localhost:11434/api/generate"
    assert (
        normalize_ollama_url("http://localhost:11434/api/generate")
        == "http://localhost:11434/api/generate"
    )


def test_config_loads_json_and_resolves_relative_paths(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEMOAR_CONFIG", raising=False)
    cfg_dir = tmp_path / "workspace"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "memoar.json"
    cfg_file.write_text(
        json.dumps(
            {
                "paths": {
                    "data_dir": "./notes",
                    "index_dir": "./idx",
                    "eval_dir": "./ev",
                },
                "models": {
                    "embedding": "custom-embed",
                    "reranker": "custom-rerank",
                    "ollama_model": "llama3.2:latest",
                    "ollama_url": "http://127.0.0.1:11434",
                },
                "ingest": {
                    "chunk_size": 250,
                    "overlap": 25,
                    "hierarchical": True,
                    "contextualize": "llm",
                },
                "retrieval": {
                    "strategy": "bm25",
                    "top_k": 7,
                    "candidate_k": 30,
                    "transform": "hyde",
                    "self_query": True,
                },
                "conversation": {
                    "max_turns": 4,
                    "max_chars": 2000,
                    "max_sessions": 16,
                    "rewrite_query": False,
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = MemoarConfig.resolve(config_path=cfg_file)
    assert cfg.config_path == cfg_file.resolve()
    assert cfg.data_dir == (cfg_dir / "notes").resolve()
    assert cfg.index_dir == (cfg_dir / "idx").resolve()
    assert cfg.eval_dir == (cfg_dir / "ev").resolve()
    assert cfg.embedding_model == "custom-embed"
    assert cfg.reranker_model == "custom-rerank"
    assert cfg.ollama_model == "llama3.2:latest"
    assert cfg.ollama_url == "http://127.0.0.1:11434/api/generate"
    assert cfg.ingest.chunk_size == 250
    assert cfg.ingest.overlap == 25
    assert cfg.ingest.hierarchical is True
    assert cfg.ingest.contextualize == "llm"
    assert cfg.strategy == "bm25"
    assert cfg.retrieval.top_k == 7
    assert cfg.retrieval.candidate_k == 30
    assert cfg.transform == "hyde"
    assert cfg.retrieval.self_query is True
    assert cfg.conversation.max_turns == 4
    assert cfg.conversation.max_sessions == 16
    assert cfg.conversation.rewrite_query is False

    serialized = cfg.to_dict()
    assert serialized["config_path"] == str(cfg_file.resolve())
    assert serialized["retrieval"]["strategy"] == "bm25"


def test_config_precedence_and_legacy_env_vars_ignored(monkeypatch, tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "memoar.json").write_text(
        json.dumps({"retrieval": {"strategy": "naive"}}),
        encoding="utf-8",
    )
    env_cfg = tmp_path / "env_cfg.json"
    env_cfg.write_text(
        json.dumps({"retrieval": {"strategy": "bm25"}}),
        encoding="utf-8",
    )
    explicit_cfg = tmp_path / "explicit.json"
    explicit_cfg.write_text(
        json.dumps({"retrieval": {"strategy": "hybrid"}}),
        encoding="utf-8",
    )

    # Legacy env vars must not affect resolution
    monkeypatch.setenv("MEMOAR_DATA_DIR", str(tmp_path / "legacy_data"))
    monkeypatch.setenv("MEMOAR_STRATEGY", "bm25")
    monkeypatch.setenv("OLLAMA_MODEL", "legacy-model")
    monkeypatch.setattr("memoar.config.detect_repo_root", lambda: repo_dir)

    # 1. Repo memoar.json
    monkeypatch.delenv("MEMOAR_CONFIG", raising=False)
    repo_resolved = MemoarConfig.resolve()
    assert repo_resolved.strategy == "naive"
    assert repo_resolved.data_dir == (repo_dir / "data").resolve()
    assert repo_resolved.ollama_model == "phi4-mini"

    # 2. MEMOAR_CONFIG overrides repo memoar.json
    monkeypatch.setenv("MEMOAR_CONFIG", str(env_cfg))
    assert MemoarConfig.resolve().strategy == "bm25"

    # 3. Explicit config_path overrides MEMOAR_CONFIG
    assert MemoarConfig.resolve(config_path=explicit_cfg).strategy == "hybrid"

    # 4. Explicit keyword arg overrides JSON config
    assert MemoarConfig.resolve(config_path=explicit_cfg, strategy="bm25").strategy == "bm25"


def test_config_xdg_fallback_when_no_repo_detected(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEMOAR_CONFIG", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_config"))
    monkeypatch.setattr("memoar.config.detect_repo_root", lambda: None)

    cfg = MemoarConfig.resolve()
    assert cfg.config_path is None
    assert cfg.data_dir == (tmp_path / "xdg_data" / "memoar" / "data").resolve()
    assert cfg.index_dir == (tmp_path / "xdg_data" / "memoar" / "index").resolve()
    assert cfg.eval_dir == (tmp_path / "xdg_data" / "memoar" / "eval").resolve()

    xdg_cfg = tmp_path / "xdg_config" / "memoar" / "config.json"
    xdg_cfg.parent.mkdir(parents=True)
    xdg_cfg.write_text(json.dumps({"retrieval": {"strategy": "bm25"}}), encoding="utf-8")
    loaded = MemoarConfig.resolve()
    assert loaded.config_path == xdg_cfg.resolve()
    assert loaded.strategy == "bm25"


def test_config_validation_errors(monkeypatch, tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        MemoarConfig.resolve(config_path=missing)

    monkeypatch.setenv("MEMOAR_CONFIG", str(missing))
    with pytest.raises(FileNotFoundError, match="MEMOAR_CONFIG"):
        MemoarConfig.resolve()
    monkeypatch.delenv("MEMOAR_CONFIG", raising=False)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        MemoarConfig.resolve(config_path=bad_json)

    unknown_key = tmp_path / "unknown.json"
    unknown_key.write_text(json.dumps({"paths": {"nope": "x"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown key"):
        MemoarConfig.resolve(config_path=unknown_key)

    bad_strategy = tmp_path / "bad_strategy.json"
    bad_strategy.write_text(json.dumps({"retrieval": {"strategy": "magic"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="retrieval.strategy"):
        MemoarConfig.resolve(config_path=bad_strategy)

    bad_overlap = tmp_path / "bad_overlap.json"
    bad_overlap.write_text(
        json.dumps({"ingest": {"chunk_size": 100, "overlap": 100}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ingest.overlap"):
        MemoarConfig.resolve(config_path=bad_overlap)

    bad_bool_int = tmp_path / "bad_int.json"
    bad_bool_int.write_text(json.dumps({"retrieval": {"top_k": True}}), encoding="utf-8")
    with pytest.raises(ValueError, match="must be an integer"):
        MemoarConfig.resolve(config_path=bad_bool_int)


def test_default_config_dict_is_valid_when_written(tmp_path: Path) -> None:
    target = tmp_path / "memoar.json"
    target.write_text(json.dumps(default_config_dict()), encoding="utf-8")
    cfg = MemoarConfig.resolve(config_path=target)
    assert cfg.data_dir == (tmp_path / "data").resolve()
    assert cfg.index_dir == (tmp_path / "index").resolve()
    assert cfg.eval_dir == (tmp_path / "eval").resolve()


def test_normalize_openai_base_url_provider_and_mask_api_key() -> None:
    assert normalize_openai_base_url("https://api.openai.com/v1/") == "https://api.openai.com/v1"
    assert (
        normalize_openai_base_url("https://openrouter.ai/api/v1/chat/completions")
        == "https://openrouter.ai/api/v1"
    )
    assert normalize_openai_base_url("") == "https://api.openai.com/v1"
    assert normalize_llm_provider("openai-compatible") == "openai"
    assert normalize_llm_provider("Ollama") == "ollama"

    assert mask_api_key(None) is None
    assert mask_api_key("   ") is None
    assert mask_api_key("short") == "***"
    assert mask_api_key("sk-proj-1234567890abcd") == "sk-...abcd"


def test_config_openai_provider_api_key_dotenv_and_redaction(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("MEMOAR_CONFIG", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CUSTOM_EXT_KEY", raising=False)

    cfg_dir = tmp_path / "ext"
    cfg_dir.mkdir()
    (cfg_dir / ".env").write_text("CUSTOM_EXT_KEY=sk-dotenv-secret-9999\n", encoding="utf-8")
    cfg_file = cfg_dir / "memoar.json"
    cfg_file.write_text(
        json.dumps(
            {
                "models": {
                    "llm_provider": "openai-compatible",
                    "openai_model": "gpt-4o-mini",
                    "openai_base_url": "https://api.example.com/v1/chat/completions",
                    "api_key_env": "CUSTOM_EXT_KEY",
                }
            }
        ),
        encoding="utf-8",
    )

    cfg = MemoarConfig.resolve(config_path=cfg_file)
    assert cfg.llm_provider == "openai"
    assert cfg.openai_model == "gpt-4o-mini"
    assert cfg.openai_base_url == "https://api.example.com/v1"
    assert cfg.api_key == "sk-dotenv-secret-9999"
    assert cfg.active_llm_model == "gpt-4o-mini"

    # to_dict() must mask the secret; to_llm_config() retains the real key
    serialized = cfg.to_dict()
    assert serialized["models"]["api_key"] == "sk-...9999"
    assert "sk-dotenv-secret-9999" not in json.dumps(serialized)

    llm_cfg = cfg.to_llm_config()
    assert llm_cfg.provider == "openai"
    assert llm_cfg.model == "gpt-4o-mini"
    assert llm_cfg.url == "https://api.example.com/v1"
    assert llm_cfg.api_key == "sk-dotenv-secret-9999"

    # Inline api_key in JSON overrides env/.env
    cfg_file.write_text(
        json.dumps(
            {
                "models": {
                    "llm_provider": "openai",
                    "api_key": "sk-inline-override-1234",
                    "api_key_env": "CUSTOM_EXT_KEY",
                }
            }
        ),
        encoding="utf-8",
    )
    cfg_inline = MemoarConfig.resolve(config_path=cfg_file)
    assert cfg_inline.api_key == "sk-inline-override-1234"
    assert cfg_inline.masked_api_key() == "sk-...1234"


def test_config_openai_validation_errors(tmp_path: Path) -> None:
    bad_provider = tmp_path / "bad_provider.json"
    bad_provider.write_text(json.dumps({"models": {"llm_provider": "anthropic"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="llm_provider"):
        MemoarConfig.resolve(config_path=bad_provider)

    empty_key = tmp_path / "empty_key.json"
    empty_key.write_text(json.dumps({"models": {"api_key": "   "}}), encoding="utf-8")
    with pytest.raises(ValueError, match="models.api_key"):
        MemoarConfig.resolve(config_path=empty_key)


def test_config_corrective_section_and_key_masking(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CUSTOM_TAVILY_KEY", "tvly-secret-key-8888")
    cfg_file = tmp_path / "memoar.json"
    cfg_file.write_text(
        json.dumps(
            {
                "corrective": {
                    "enabled": True,
                    "relevance_threshold": 0.65,
                    "max_rewrites": 2,
                    "web_search_enabled": True,
                    "web_search_provider": "tavily",
                    "web_search_max_results": 4,
                    "web_search_api_key_env": "CUSTOM_TAVILY_KEY",
                    "self_rag_enabled": True,
                    "max_self_rag_retries": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = MemoarConfig.resolve(config_path=cfg_file)
    assert cfg.corrective.enabled is True
    assert cfg.corrective.relevance_threshold == 0.65
    assert cfg.corrective.web_search_provider == "tavily"
    assert cfg.corrective.web_search_api_key == "tvly-secret-key-8888"

    serialized = cfg.to_dict()
    assert serialized["corrective"]["web_search_api_key"] == "tvl...8888"
    assert "tvly-secret-key-8888" not in json.dumps(serialized)


def test_config_agent_section_and_validation(tmp_path: Path) -> None:
    cfg_file = tmp_path / "memoar.project.json"
    cfg_file.write_text(
        json.dumps(
            {
                "agent": {
                    "enabled": True,
                    "max_steps": 6,
                    "sqlite_path": "./project_data/project.db",
                    "issues_path": "./project_data/issues.json",
                    "max_sql_rows": 15,
                    "max_issue_results": 8,
                    "web_search_enabled": False,
                    "native_tool_calling": True,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = MemoarConfig.resolve(config_path=cfg_file)
    assert cfg.agent.enabled is True
    assert cfg.agent.max_steps == 6
    assert cfg.agent.sqlite_path == (tmp_path / "project_data" / "project.db").resolve()
    assert cfg.agent.issues_path == (tmp_path / "project_data" / "issues.json").resolve()
    assert cfg.agent.max_sql_rows == 15
    assert cfg.agent.max_issue_results == 8
    assert cfg.agent.web_search_enabled is False
    assert cfg.agent.native_tool_calling is True

    serialized = cfg.to_dict()
    assert serialized["agent"]["enabled"] is True
    assert serialized["agent"]["sqlite_path"] == str(cfg.agent.sqlite_path)

    bad_steps = tmp_path / "bad_agent.json"
    bad_steps.write_text(json.dumps({"agent": {"max_steps": 0}}), encoding="utf-8")
    with pytest.raises(ValueError, match="agent.max_steps"):
        MemoarConfig.resolve(config_path=bad_steps)


def test_config_profiles_merge_and_precedence(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEMOAR_CONFIG", raising=False)
    monkeypatch.delenv("MEMOAR_PROFILE", raising=False)

    cfg_dir = tmp_path / "ws"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "memoar.json"
    cfg_file.write_text(
        json.dumps(
            {
                "active_profile": "tech",
                "paths": {
                    "data_dir": "./data",
                    "index_dir": "./index",
                    "eval_dir": "./eval",
                },
                "models": {
                    "llm_provider": "openai",
                    "openai_model": "base-model",
                    "ollama_model": "phi4-mini",
                },
                "ingest": {
                    "chunk_size": 400,
                    "overlap": 80,
                },
                "retrieval": {
                    "strategy": "hybrid-rerank",
                    "top_k": 5,
                },
                "corrective": {
                    "enabled": False,
                    "web_search_provider": "tavily",
                },
                "profiles": {
                    "tech": {
                        "description": "Tech CRAG assistant",
                        "paths": {
                            "data_dir": "./tech_docs",
                            "index_dir": "./index_tech",
                        },
                        "corrective": {
                            "enabled": True,
                        },
                    },
                    "project": {
                        "description": "Project agentic assistant",
                        "paths": {
                            "data_dir": "./project_data/docs",
                            "index_dir": "./index_project",
                        },
                        "models": {
                            "openai_model": "project-model",
                        },
                        "retrieval": {
                            "strategy": "hybrid",
                        },
                        "agent": {
                            "enabled": True,
                            "sqlite_path": "./project_data/project.db",
                            "issues_path": "./project_data/issues.json",
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # 1. JSON active_profile ("tech") merges onto base sections
    cfg_tech = MemoarConfig.resolve(config_path=cfg_file)
    assert cfg_tech.active_profile == "tech"
    assert cfg_tech.available_profiles == ("tech", "project")
    assert cfg_tech.profile_description == "Tech CRAG assistant"
    assert cfg_tech.data_dir == (cfg_dir / "tech_docs").resolve()
    assert cfg_tech.index_dir == (cfg_dir / "index_tech").resolve()
    assert cfg_tech.eval_dir == (cfg_dir / "eval").resolve()
    assert cfg_tech.openai_model == "base-model"
    assert cfg_tech.corrective.enabled is True
    assert cfg_tech.corrective.web_search_provider == "tavily"

    serialized = cfg_tech.to_dict()
    assert serialized["active_profile"] == "tech"
    assert serialized["available_profiles"] == ["tech", "project"]

    # 2. MEMOAR_PROFILE overrides JSON active_profile
    monkeypatch.setenv("MEMOAR_PROFILE", "project")
    cfg_env = MemoarConfig.resolve(config_path=cfg_file)
    assert cfg_env.active_profile == "project"
    assert cfg_env.openai_model == "project-model"
    assert cfg_env.strategy == "hybrid"
    assert cfg_env.corrective.enabled is False
    assert cfg_env.agent.enabled is True
    assert cfg_env.agent.sqlite_path == (cfg_dir / "project_data" / "project.db").resolve()
    assert cfg_env.agent.issues_path == (cfg_dir / "project_data" / "issues.json").resolve()

    # 3. Explicit profile arg overrides MEMOAR_PROFILE, and explicit strategy overrides profile
    cfg_explicit = MemoarConfig.resolve(config_path=cfg_file, profile="tech", strategy="bm25")
    assert cfg_explicit.active_profile == "tech"
    assert cfg_explicit.strategy == "bm25"


def test_config_profiles_validation_errors(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEMOAR_PROFILE", raising=False)

    flat_cfg = tmp_path / "flat.json"
    flat_cfg.write_text(json.dumps({"retrieval": {"strategy": "bm25"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="No profiles are defined"):
        MemoarConfig.resolve(config_path=flat_cfg, profile="tech")

    multi_cfg = tmp_path / "multi.json"
    multi_cfg.write_text(
        json.dumps(
            {
                "active_profile": "missing",
                "profiles": {"tech": {"paths": {"data_dir": "./tech"}}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Available profiles: tech"):
        MemoarConfig.resolve(config_path=multi_cfg)

    bad_name = tmp_path / "bad_name.json"
    bad_name.write_text(
        json.dumps({"profiles": {"bad name": {"paths": {"data_dir": "./d"}}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid profiles name"):
        MemoarConfig.resolve(config_path=bad_name)

    inactive_unknown_key = tmp_path / "inactive_bad.json"
    inactive_unknown_key.write_text(
        json.dumps(
            {
                "active_profile": "ok",
                "profiles": {
                    "ok": {"paths": {"data_dir": "./ok"}},
                    "broken": {"paths": {"typo_key": "./x"}},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="profiles.broken.paths"):
        MemoarConfig.resolve(config_path=inactive_unknown_key)

    nested_profiles = tmp_path / "nested.json"
    nested_profiles.write_text(
        json.dumps({"profiles": {"a": {"profiles": {}}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown key\\(s\\) in 'profiles.a'"):
        MemoarConfig.resolve(config_path=nested_profiles)

    merged_overlap_err = tmp_path / "merged_overlap.json"
    merged_overlap_err.write_text(
        json.dumps(
            {
                "active_profile": "small",
                "ingest": {"chunk_size": 400, "overlap": 120},
                "profiles": {"small": {"ingest": {"chunk_size": 100}}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ingest.overlap"):
        MemoarConfig.resolve(config_path=merged_overlap_err)


def test_list_and_set_active_profile(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEMOAR_PROFILE", raising=False)
    cfg_file = tmp_path / "memoar.json"
    cfg_file.write_text(
        json.dumps(
            {
                "active_profile": "runbooks",
                "profiles": {
                    "runbooks": {"description": "Default notes", "paths": {"data_dir": "./data"}},
                    "tech": {
                        "description": "Tech CRAG",
                        "paths": {"data_dir": "./tech_docs"},
                        "corrective": {"enabled": True},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    listed = list_profiles(config_path=cfg_file)
    assert listed["active_profile"] == "runbooks"
    assert [p["name"] for p in listed["profiles"]] == ["runbooks", "tech"]
    assert listed["profiles"][0]["active"] is True
    assert listed["profiles"][1]["features"]["corrective"] is True

    updated_path = set_active_profile("tech", config_path=cfg_file)
    assert updated_path == cfg_file.resolve()
    assert MemoarConfig.resolve(config_path=cfg_file).active_profile == "tech"

    with pytest.raises(ValueError, match="Unknown profile 'nope'"):
        set_active_profile("nope", config_path=cfg_file)

    set_active_profile(None, config_path=cfg_file)
    assert MemoarConfig.resolve(config_path=cfg_file).active_profile is None


