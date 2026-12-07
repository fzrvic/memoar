"""Unit tests for core chunking, BM25, RRF, mtime caching, and path safety."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from memoar.config import MemoarConfig
from memoar.core.bm25 import BM25Index, tokenize_for_bm25
from memoar.core.chunking import Chunk, fixed_size_chunk
from memoar.core.rerank import reciprocal_rank_fusion
from memoar.core.service import MemoarService
from memoar.core.store import save_index


def test_fixed_size_chunk_overlap() -> None:
    text = "A" * 500
    chunks = fixed_size_chunk(text, "sample.md", chunk_size=200, overlap=50)
    assert len(chunks) == 3
    assert chunks[0].chunk_id == "sample.md::chunk_0"
    assert chunks[0].start_char == 0 and chunks[0].end_char == 200
    assert chunks[1].start_char == 150 and chunks[1].end_char == 350


def test_tokenize_for_bm25_preserves_compound_ids() -> None:
    tokens = tokenize_for_bm25("Fix ERR_WEBHOOK_5042 with --rollback-on-5xx")
    assert "err_webhook_5042" in tokens
    assert "5042" in tokens
    assert "rollback-on-5xx" in tokens
    assert "5xx" in tokens


def test_reciprocal_rank_fusion_combines_lists() -> None:
    fused = reciprocal_rank_fusion([[2, 0, 1], [1, 2, 0]], k=60)
    ranked_ids = [doc_id for doc_id, _score in fused]
    assert ranked_ids[0] == 2


def test_service_read_document_blocks_path_traversal(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    index_dir = tmp_path / "index"
    data_dir.mkdir()
    (data_dir / "note.md").write_text("# Note\nhello", encoding="utf-8")
    secret = tmp_path / "secret.md"
    secret.write_text("top secret", encoding="utf-8")

    cfg = MemoarConfig.resolve(data_dir=data_dir, index_dir=index_dir, eval_dir=tmp_path / "eval")
    service = MemoarService(cfg)

    ok = service.read_document("note.md")
    assert ok["content"] == "# Note\nhello"

    with pytest.raises(ValueError, match="outside data directory"):
        service.read_document("../secret.md")

    with pytest.raises(ValueError, match="Absolute paths"):
        service.read_document(str(secret))

    symlink_escape = data_dir / "escape.md"
    symlink_escape.symlink_to(secret)
    with pytest.raises(ValueError, match="outside data directory"):
        service.read_document("escape.md")


def test_service_reloads_index_when_chunks_mtime_changes(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    index_dir = tmp_path / "index"
    data_dir.mkdir()

    chunk1 = [Chunk("a.md::chunk_0", "a.md", "alpha nginx reload", 0, 18)]
    save_index(
        index_dir,
        model="fake-model",
        chunk_size=400,
        overlap=80,
        chunks=chunk1,
        embeddings=np.ones((1, 4), dtype=np.float32),
    )

    cfg = MemoarConfig.resolve(data_dir=data_dir, index_dir=index_dir, eval_dir=tmp_path / "eval")
    service = MemoarService(cfg)

    first = service.list_sources()
    assert first["total_chunks"] == 1
    assert first["sources"] == [{"source": "a.md", "chunk_count": 1}]

    # Update index on disk with a distinct mtime
    chunk2 = [
        Chunk("a.md::chunk_0", "a.md", "alpha nginx reload", 0, 18),
        Chunk("b.md::chunk_0", "b.md", "beta pg_basebackup", 0, 18),
    ]
    chunks_path, _ = save_index(
        index_dir,
        model="fake-model",
        chunk_size=400,
        overlap=80,
        chunks=chunk2,
        embeddings=np.ones((2, 4), dtype=np.float32),
    )
    stat = chunks_path.stat()
    os.utime(chunks_path, (stat.st_atime + 5, stat.st_mtime + 5))

    second = service.list_sources()
    assert second["total_chunks"] == 2
    assert [s["source"] for s in second["sources"]] == ["a.md", "b.md"]


def test_bm25_index_ranks_matching_chunk_first() -> None:
    chunks = [
        Chunk("a.md::chunk_0", "a.md", "postgres backup command pg_basebackup", 0, 35),
        Chunk("b.md::chunk_0", "b.md", "nginx graceful reload worker", 0, 28),
    ]
    bm25 = BM25Index.from_chunks(chunks)
    scores = bm25.score_all("pg_basebackup")
    assert scores[0] > scores[1]
