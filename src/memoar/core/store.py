"""Persistence helpers for the local vector index."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from memoar.config import DEFAULT_EMBEDDING_MODEL
from memoar.core.chunking import Chunk
from memoar.core.hierarchical import ParentSection


@dataclass
class IndexData:
    """Loaded vector index metadata, chunks, embedding matrix, and metadata schema."""

    model: str
    chunk_size: int
    overlap: int
    chunks: list[Chunk]
    embeddings: np.ndarray
    metadata_schema: dict[str, Any] = field(default_factory=dict)
    index_mode: str = "flat"
    parents: dict[str, ParentSection] = field(default_factory=dict)


def get_index_mtime(index_dir: Path) -> float | None:
    """Return the modification timestamp of chunks.json, or None if missing."""
    chunks_path = index_dir / "chunks.json"
    if not chunks_path.is_file():
        return None
    return chunks_path.stat().st_mtime


def save_index(
    index_dir: Path,
    *,
    model: str,
    chunk_size: int,
    overlap: int,
    chunks: list[Chunk],
    embeddings: np.ndarray,
    metadata_schema: dict[str, Any] | None = None,
    index_mode: str = "flat",
    parents: dict[str, ParentSection] | None = None,
) -> tuple[Path, Path]:
    """Persist chunks.json and embeddings.npy into index_dir."""
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = index_dir / "chunks.json"
    embeddings_path = index_dir / "embeddings.npy"

    payload = {
        "model": model,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "index_mode": index_mode,
        "metadata_schema": metadata_schema or {},
        "parents": {pid: parent.to_dict() for pid, parent in (parents or {}).items()},
        "chunks": [chunk.to_dict() for chunk in chunks],
    }
    chunks_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.save(embeddings_path, embeddings)
    return chunks_path, embeddings_path


def load_index(index_dir: Path) -> IndexData:
    """Load chunks metadata and embedding matrix from index_dir."""
    chunks_path = index_dir / "chunks.json"
    embeddings_path = index_dir / "embeddings.npy"

    if not chunks_path.is_file() or not embeddings_path.is_file():
        raise FileNotFoundError(
            f"Index not found in {index_dir}. Run `memoar ingest` (or `memoar_ingest`) first."
        )

    payload: dict[str, Any] = json.loads(chunks_path.read_text(encoding="utf-8"))
    raw_schema = payload.get("metadata_schema")
    raw_parents = payload.get("parents")
    parents: dict[str, ParentSection] = {}
    if isinstance(raw_parents, dict):
        for pid, item in raw_parents.items():
            if isinstance(item, dict):
                parents[str(pid)] = ParentSection.from_dict(item)

    return IndexData(
        model=str(payload.get("model", DEFAULT_EMBEDDING_MODEL)),
        chunk_size=int(payload.get("chunk_size", 400)),
        overlap=int(payload.get("overlap", 80)),
        chunks=[Chunk.from_dict(item) for item in payload["chunks"]],
        embeddings=np.load(embeddings_path),
        metadata_schema=dict(raw_schema) if isinstance(raw_schema, dict) else {},
        index_mode=str(payload.get("index_mode", "flat")),
        parents=parents,
    )
