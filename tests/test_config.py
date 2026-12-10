"""Unit tests for JSON-backed MemoarConfig resolution, validation, and URL normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memoar.config import MemoarConfig, default_config_dict, normalize_ollama_url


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
