"""Document loading (Markdown & PDF) and fixed-size overlapping character chunking."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_DOC_EXTENSIONS = {".md", ".pdf"}


@dataclass
class Chunk:
    """A single fixed-size text slice from a source Markdown or PDF document."""

    chunk_id: str
    source: str
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)
    parent_id: str | None = None
    section_title: str | None = None
    context_prefix: str | None = None

    @property
    def index_text(self) -> str:
        """Return contextualized text for embedding/BM25/reranking when context_prefix is set."""
        if self.context_prefix:
            return f"{self.context_prefix}\n\n{self.text}"
        return self.text

    def to_dict(self) -> dict[str, Any]:
        """Serialize the chunk to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        """Deserialize a chunk from a dictionary loaded from JSON."""
        raw_meta = data.get("metadata")
        raw_parent_id = data.get("parent_id")
        raw_section = data.get("section_title")
        raw_prefix = data.get("context_prefix")
        return cls(
            chunk_id=str(data["chunk_id"]),
            source=str(data["source"]),
            text=str(data["text"]),
            start_char=int(data["start_char"]),
            end_char=int(data["end_char"]),
            metadata=dict(raw_meta) if isinstance(raw_meta, dict) else {},
            parent_id=str(raw_parent_id) if raw_parent_id is not None else None,
            section_title=str(raw_section) if raw_section is not None else None,
            context_prefix=str(raw_prefix) if raw_prefix is not None else None,
        )


def extract_pdf_text(path: Path) -> str:
    """Extract cleaned page text from a PDF file using PyMuPDF."""
    import pymupdf

    pages: list[str] = []
    with pymupdf.open(path) as doc:
        for page_num, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            # Rejoin words hyphenated across PDF line wraps and collapse blank lines.
            cleaned = re.sub(r"-\n([a-z])", r"\1", raw_text)
            cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
            if cleaned:
                pages.append(f"[Page {page_num}]\n{cleaned}")
    return "\n\n".join(pages)


def load_documents_with_metadata(data_dir: Path) -> list[tuple[str, str, dict[str, Any]]]:
    """Read supported (*.md, *.pdf) files in data_dir with extracted frontmatter metadata."""
    from memoar.core.metadata import parse_frontmatter

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    doc_paths = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_DOC_EXTENSIONS
    )
    if not doc_paths:
        raise FileNotFoundError(f"No Markdown (*.md) or PDF (*.pdf) files found in: {data_dir}")

    documents: list[tuple[str, str, dict[str, Any]]] = []
    for path in doc_paths:
        if path.suffix.lower() == ".pdf":
            text = extract_pdf_text(path)
            meta: dict[str, Any] = {}
        else:
            raw = path.read_text(encoding="utf-8")
            meta, text = parse_frontmatter(raw)
        if text.strip():
            documents.append((path.name, text, meta))
    if not documents:
        raise ValueError(f"No non-empty text extracted from files in: {data_dir}")
    return documents


def load_documents(data_dir: Path) -> list[tuple[str, str]]:
    """Read all supported (*.md, *.pdf) files in data_dir sorted by filename."""
    return [(name, text) for name, text, _meta in load_documents_with_metadata(data_dir)]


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
    *,
    metadata: dict[str, Any] | None = None,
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
                    metadata=dict(metadata) if metadata else {},
                )
            )
            chunk_idx += 1

        if end >= text_len:
            break
        start += step

    return chunks
