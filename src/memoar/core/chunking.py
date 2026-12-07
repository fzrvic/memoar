"""Document loading and fixed-size overlapping character chunking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class Chunk:
    """A single fixed-size text slice from a source Markdown document."""

    chunk_id: str
    source: str
    text: str
    start_char: int
    end_char: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize the chunk to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        """Deserialize a chunk from a dictionary loaded from JSON."""
        return cls(
            chunk_id=str(data["chunk_id"]),
            source=str(data["source"]),
            text=str(data["text"]),
            start_char=int(data["start_char"]),
            end_char=int(data["end_char"]),
        )


def load_markdown_files(data_dir: Path) -> list[tuple[str, str]]:
    """Read all *.md files in data_dir sorted by filename."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    md_paths = sorted(data_dir.glob("*.md"))
    if not md_paths:
        raise FileNotFoundError(f"No Markdown (*.md) files found in: {data_dir}")

    documents: list[tuple[str, str]] = []
    for path in md_paths:
        documents.append((path.name, path.read_text(encoding="utf-8")))
    return documents


def fixed_size_chunk(
    text: str,
    source: str,
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[Chunk]:
    """Split text into overlapping fixed-size character windows."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size ({chunk_size}), got {overlap}"
        )

    if not text.strip():
        return []

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    text_len = len(text)
    start = 0
    chunk_idx = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)
        window = text[start:end]
        if window.strip():
            chunks.append(
                Chunk(
                    chunk_id=f"{source}::chunk_{chunk_idx}",
                    source=source,
                    text=window,
                    start_char=start,
                    end_char=end,
                )
            )
            chunk_idx += 1

        if end >= text_len:
            break
        start += step

    return chunks
