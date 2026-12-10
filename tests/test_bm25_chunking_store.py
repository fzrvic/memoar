"""Unit tests for BM25Index, Chunk, document loading, and IndexData store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from memoar.core.bm25 import BM25Index
from memoar.core.chunking import Chunk, fixed_size_chunk, load_documents_with_metadata
from memoar.core.store import get_index_mtime, load_index, save_index


def test_bm25_index_empty_corpus_stop_words_and_context_prefix() -> None:
    empty_index = BM25Index([])
    empty_scores = empty_index.score_all("nginx")
    assert empty_scores.shape == (0,)
    assert empty_scores.dtype == np.float32

    chunks = [
        Chunk("a.md::0", "a.md", "the and or", 0, 10),  # only stop words -> doc_len == 0
        Chunk("b.md::0", "b.md", "restart service", 0, 15, context_prefix="nginx reload"),
    ]
    bm25 = BM25Index.from_chunks(chunks)

    stop_only = bm25.score_all("the and of")
    assert np.allclose(stop_only, 0.0)

    scores = bm25.score_all("nginx")
    assert scores[0] == 0.0
    assert scores[1] > 0.0


def test_chunk_index_text_and_roundtrip() -> None:
    plain = Chunk("a.md::0", "a.md", "hello", 0, 5)
    assert plain.index_text == "hello"

    contextual = Chunk(
        "b.md::0",
        "b.md",
        "hello",
        0,
        5,
        metadata={"category": "notes"},
        parent_id="b.md::p0",
        section_title="Intro",
        context_prefix="Document: b | Section: Intro",
    )
    assert contextual.index_text == "Document: b | Section: Intro\n\nhello"

    restored = Chunk.from_dict(contextual.to_dict())
    assert restored == contextual


def test_fixed_size_chunk_validation_and_empty_text() -> None:
    assert fixed_size_chunk("   \n\t ", "empty.md") == []

    with pytest.raises(ValueError, match="chunk_size must be > 0"):
        fixed_size_chunk("hello", "a.md", chunk_size=0, overlap=0)

    with pytest.raises(ValueError, match="overlap must satisfy"):
        fixed_size_chunk("hello", "a.md", chunk_size=100, overlap=-1)

    with pytest.raises(ValueError, match="overlap must satisfy"):
        fixed_size_chunk("hello", "a.md", chunk_size=100, overlap=100)


def test_load_documents_with_metadata_errors(tmp_path: Path) -> None:
    missing_dir = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="Data directory not found"):
        load_documents_with_metadata(missing_dir)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="No Markdown"):
        load_documents_with_metadata(empty_dir)

    blank_dir = tmp_path / "blank"
    blank_dir.mkdir()
    (blank_dir / "blank.md").write_text("---\ntitle: Empty\n---\n   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="No non-empty text"):
        load_documents_with_metadata(blank_dir)


def test_store_missing_index_errors_and_mtime(tmp_path: Path) -> None:
    index_dir = tmp_path / "idx"
    assert get_index_mtime(index_dir) is None

    with pytest.raises(FileNotFoundError, match="Index not found"):
        load_index(index_dir)

    chunk = Chunk("a.md::0", "a.md", "hello", 0, 5)
    chunks_path, embeddings_path = save_index(
        index_dir,
        model="fake",
        chunk_size=100,
        overlap=20,
        chunks=[chunk],
        embeddings=np.ones((1, 4), dtype=np.float32),
    )
    assert get_index_mtime(index_dir) is not None
    assert chunks_path.is_file() and embeddings_path.is_file()

    embeddings_path.unlink()
    with pytest.raises(FileNotFoundError, match="Index not found"):
        load_index(index_dir)
