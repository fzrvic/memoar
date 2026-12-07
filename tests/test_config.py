"""Unit tests for portable MemoarConfig resolution and URL normalization."""

from __future__ import annotations

from pathlib import Path

from memoar.config import MemoarConfig, normalize_ollama_url


def test_normalize_ollama_url() -> None:
    assert normalize_ollama_url("http://localhost:11434") == "http://localhost:11434/api/generate"
    assert normalize_ollama_url("http://localhost:11434/") == "http://localhost:11434/api/generate"
    assert (
        normalize_ollama_url("http://localhost:11434/api/generate")
        == "http://localhost:11434/api/generate"
    )


def test_config_explicit_overrides_env_vars(monkeypatch, tmp_path: Path) -> None:
    env_data = tmp_path / "env_data"
    explicit_data = tmp_path / "explicit_data"
    monkeypatch.setenv("MEMOAR_DATA_DIR", str(env_data))
    monkeypatch.setenv("MEMOAR_STRATEGY", "bm25")

    cfg = MemoarConfig.resolve(data_dir=explicit_data, strategy="naive")
    assert cfg.data_dir == explicit_data.resolve()
    assert cfg.strategy == "naive"


def test_config_env_vars_override_repo_and_xdg(monkeypatch, tmp_path: Path) -> None:
    data_dir = tmp_path / "notes"
    index_dir = tmp_path / "idx"
    eval_dir = tmp_path / "ev"
    monkeypatch.setenv("MEMOAR_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MEMOAR_INDEX_DIR", str(index_dir))
    monkeypatch.setenv("MEMOAR_EVAL_DIR", str(eval_dir))
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:latest")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")

    cfg = MemoarConfig.resolve()
    assert cfg.data_dir == data_dir.resolve()
    assert cfg.index_dir == index_dir.resolve()
    assert cfg.eval_dir == eval_dir.resolve()
    assert cfg.ollama_model == "llama3.2:latest"
    assert cfg.ollama_url == "http://127.0.0.1:11434/api/generate"


def test_config_xdg_fallback_when_no_repo_detected(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEMOAR_DATA_DIR", raising=False)
    monkeypatch.delenv("MEMOAR_INDEX_DIR", raising=False)
    monkeypatch.delenv("MEMOAR_EVAL_DIR", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr("memoar.config.detect_repo_root", lambda: None)

    cfg = MemoarConfig.resolve()
    assert cfg.data_dir == (tmp_path / "xdg" / "memoar" / "data").resolve()
    assert cfg.index_dir == (tmp_path / "xdg" / "memoar" / "index").resolve()
    assert cfg.eval_dir == (tmp_path / "xdg" / "memoar" / "eval").resolve()
