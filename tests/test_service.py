"""Unit tests for MemoarService lifecycle, validation, caching, and unindexed fallbacks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from memoar.config import MemoarConfig
from memoar.core.chunking import Chunk
from memoar.core.service import MemoarProfilePool, MemoarService
from memoar.core.store import save_index


def test_memoar_service_unindexed_list_sources_and_index_status(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    index_dir = tmp_path / "index"
    cfg = MemoarConfig.resolve(
        data_dir=data_dir,
        index_dir=index_dir,
        eval_dir=tmp_path / "eval",
        embedding_model="fake-embed",
    )
    service = MemoarService(cfg)

    # Missing data_dir -> empty sources list
    unindexed_missing = service.list_sources()
    assert unindexed_missing["indexed"] is False
    assert unindexed_missing["total_files"] == 0
    assert unindexed_missing["sources"] == []

    # Existing data_dir with .md and ignored .txt file
    data_dir.mkdir()
    (data_dir / "note.md").write_text("# Note\nHello", encoding="utf-8")
    (data_dir / "ignore.txt").write_text("ignored", encoding="utf-8")

    unindexed = service.list_sources()
    assert unindexed["indexed"] is False
    assert unindexed["total_files"] == 1
    assert unindexed["total_chunks"] == 0
    assert unindexed["sources"] == [{"source": "note.md", "chunk_count": 0}]

    status = service.index_status()
    assert status["indexed"] is False
    assert status["last_modified"] is None
    assert status["num_files"] == 0
    assert status["embedding_model"] == "fake-embed"


def test_memoar_service_search_validation_bm25_and_zero_filter_match(
    monkeypatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    index_dir = tmp_path / "index"
    data_dir.mkdir()

    chunks = [
        Chunk(
            "runbook.md::0",
            "runbook.md",
            "ERR_UPSTREAM_5024 idempotency key retry",
            0,
            40,
            metadata={"category": "ops", "date": "2026-11-10"},
        )
    ]
    save_index(
        index_dir,
        model="fake-embed",
        chunk_size=400,
        overlap=80,
        chunks=chunks,
        embeddings=np.ones((1, 4), dtype=np.float32),
        metadata_schema={"category": {"type": "string", "values": ["ops"]}},
    )

    cfg = MemoarConfig.resolve(
        data_dir=data_dir,
        index_dir=index_dir,
        eval_dir=tmp_path / "eval",
        strategy="bm25",
    )
    service = MemoarService(cfg)

    # Ensure bm25 never initializes LocalEmbedder
    monkeypatch.setattr(
        "memoar.core.service.LocalEmbedder",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("LocalEmbedder should not load for bm25")),
    )

    with pytest.raises(ValueError, match="Query must not be empty"):
        service.search("   ")
    with pytest.raises(ValueError, match="top_k must be > 0"):
        service.search("ERR_UPSTREAM_5024", top_k=0)
    with pytest.raises(ValueError, match="Question must not be empty"):
        service.ask("  ")
    with pytest.raises(ValueError, match="top_k must be > 0"):
        service.ask("What is 5024?", top_k=-1)
    with pytest.raises(ValueError):
        service.search("retry", reference_date="not-a-date")

    hit = service.search("ERR_UPSTREAM_5024", reference_date="2026-11-15")
    assert hit["strategy"] == "bm25"
    assert hit["top_k"] == 1
    assert hit["results"][0]["source"] == "runbook.md"

    miss = service.search("ERR_UPSTREAM_5024", metadata_filter="category=recipes")
    assert miss["top_k"] == 0
    assert miss["matched_chunk_count"] == 0
    assert miss["results"] == []


def test_memoar_service_ingest_refreshes_cache_and_model_caching(monkeypatch, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    index_dir = tmp_path / "index"
    data_dir.mkdir()
    (data_dir / "ops.md").write_text("---\nteam: infra\n---\n# Ops\nGraceful reload.", encoding="utf-8")

    created_embedders: list[str] = []
    created_rerankers: list[str] = []

    class _FakeEmbedder:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name
            created_embedders.append(model_name)

        def embed_texts(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 4), dtype=np.float32)

    class _FakeReranker:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name
            created_rerankers.append(model_name)

    monkeypatch.setattr("memoar.core.service.LocalEmbedder", _FakeEmbedder)
    monkeypatch.setattr("memoar.core.service.CrossEncoderReranker", _FakeReranker)

    cfg = MemoarConfig.resolve(
        data_dir=data_dir,
        index_dir=index_dir,
        eval_dir=tmp_path / "eval",
        embedding_model="embed-v1",
        reranker_model="rerank-v1",
    )
    service = MemoarService(cfg)

    # Caching & invalidation on model name change
    e1 = service._get_embedder()
    e2 = service._get_embedder("embed-v1")
    e3 = service._get_embedder("embed-v2")
    assert e1 is e2
    assert e3 is not e1
    assert created_embedders == ["embed-v1", "embed-v2"]

    r1 = service._get_reranker()
    r2 = service._get_reranker()
    assert r1 is r2
    service.config = MemoarConfig.resolve(
        data_dir=data_dir,
        index_dir=index_dir,
        eval_dir=tmp_path / "eval",
        embedding_model="embed-v1",
        reranker_model="rerank-v2",
    )
    r3 = service._get_reranker()
    assert r3 is not r1
    assert created_rerankers == ["rerank-v1", "rerank-v2"]

    ingest_res = service.ingest(chunk_size=200, overlap=20)
    assert ingest_res["num_files"] == 1
    assert ingest_res["num_chunks"] >= 1
    assert ingest_res["index_mode"] == "flat"
    assert service._index is not None
    assert service._bm25 is not None

    status = service.index_status()
    assert status["indexed"] is True
    assert status["num_files"] == 1
    assert status["last_modified"] is not None
    assert "team" in status["metadata_schema"]

    # Session helpers
    assert service.list_sessions()["total_sessions"] == 0
    assert service.get_session_history("  s1  ") == {"session_id": "s1", "turn_count": 0, "turns": []}
    assert service.clear_session("s1") == {"session_id": "s1", "cleared_count": 0}


def test_memoar_service_uses_json_config_defaults(monkeypatch, tmp_path: Path) -> None:
    import json

    data_dir = tmp_path / "notes"
    data_dir.mkdir()
    (data_dir / "guide.md").write_text("# Guide\nAlpha beta gamma.", encoding="utf-8")

    cfg_path = tmp_path / "memoar.json"
    cfg_path.write_text(
        json.dumps(
            {
                "paths": {"data_dir": "./notes", "index_dir": "./idx", "eval_dir": "./ev"},
                "models": {"embedding": "embed-json"},
                "ingest": {"chunk_size": 120, "overlap": 10},
                "retrieval": {"strategy": "bm25", "top_k": 2},
                "conversation": {"max_turns": 2, "max_sessions": 4},
            }
        ),
        encoding="utf-8",
    )

    class _FakeEmbedder:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def embed_texts(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setattr("memoar.core.service.LocalEmbedder", _FakeEmbedder)
    service = MemoarService(MemoarConfig.resolve(config_path=cfg_path))
    assert service._sessions.max_turns == 2
    assert service._sessions.max_sessions == 4

    ing = service.ingest()
    assert ing["chunk_size"] == 120
    assert ing["overlap"] == 10
    assert ing["model"] == "embed-json"

    res = service.search("Alpha")
    assert res["strategy"] == "bm25"
    assert res["top_k"] == 1
    assert service.index_status()["config_path"] == str(cfg_path.resolve())


def test_memoar_service_openai_provider_and_redacted_status(monkeypatch, tmp_path: Path) -> None:
    import json

    data_dir = tmp_path / "data"
    index_dir = tmp_path / "index"
    data_dir.mkdir()
    (data_dir / "ops.md").write_text("# Ops\nUse `systemctl reload nginx`.", encoding="utf-8")

    save_index(
        index_dir,
        model="sentence-transformers/all-MiniLM-L6-v2",
        chunk_size=400,
        overlap=80,
        chunks=[Chunk("ops.md::0", "ops.md", "Use `systemctl reload nginx`.", 0, 34)],
        embeddings=np.ones((1, 4), dtype=np.float32),
    )

    cfg = MemoarConfig.resolve(
        data_dir=data_dir,
        index_dir=index_dir,
        eval_dir=tmp_path / "eval",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_base_url="https://api.openai.com/v1",
        api_key="sk-secret-value-9876",
    )
    service = MemoarService(cfg)

    status = service.index_status()
    assert status["llm_provider"] == "openai"
    assert status["llm_model"] == "gpt-4o-mini"
    assert status["openai_base_url"] == "https://api.openai.com/v1"
    assert status["api_key_configured"] is True
    assert "sk-secret-value-9876" not in json.dumps(status)

    monkeypatch.setattr(
        "memoar.core.retrieval.call_llm",
        lambda prompt, llm_cfg, **kw: (f"Reload via {llm_cfg.model} [ops.md].", None),
    )
    ask_res = service.ask("How to reload?", strategy="bm25")
    assert ask_res["llm_provider"] == "openai"
    assert ask_res["model"] == "gpt-4o-mini"
    assert ask_res["answer"] == "Reload via gpt-4o-mini [ops.md]."
    assert ask_res["llm_error"] is None


def test_memoar_profile_pool_isolates_indexes_and_switches_profiles(tmp_path: Path) -> None:
    import json

    (tmp_path / "data_a").mkdir()
    (tmp_path / "data_b").mkdir()
    save_index(
        tmp_path / "index_a",
        model="sentence-transformers/all-MiniLM-L6-v2",
        chunk_size=400,
        overlap=80,
        chunks=[Chunk("a.md::0", "a.md", "alpha content", 0, 13)],
        embeddings=np.ones((1, 4), dtype=np.float32),
    )
    save_index(
        tmp_path / "index_b",
        model="sentence-transformers/all-MiniLM-L6-v2",
        chunk_size=400,
        overlap=80,
        chunks=[Chunk("b.md::0", "b.md", "beta content", 0, 12)],
        embeddings=np.ones((1, 4), dtype=np.float32),
    )

    cfg_path = tmp_path / "memoar.json"
    cfg_path.write_text(
        json.dumps(
            {
                "active_profile": "alpha",
                "profiles": {
                    "alpha": {"paths": {"data_dir": "./data_a", "index_dir": "./index_a"}},
                    "beta": {"paths": {"data_dir": "./data_b", "index_dir": "./index_b"}},
                },
            }
        ),
        encoding="utf-8",
    )

    pool = MemoarProfilePool(MemoarConfig.resolve(config_path=cfg_path))
    assert pool.active_profile == "alpha"
    assert pool.active_service.list_sources()["sources"][0]["source"] == "a.md"
    assert pool.get_service("beta").list_sources()["sources"][0]["source"] == "b.md"

    pool.use_profile("beta")
    assert pool.active_profile == "beta"
    assert pool.active_service.list_sources()["sources"][0]["source"] == "b.md"
    assert pool.active_service.index_status()["active_profile"] == "beta"
