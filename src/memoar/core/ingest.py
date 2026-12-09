"""Ingestion pipeline for loading Markdown notes, chunking, and building the local index."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from memoar.config import DEFAULT_EMBEDDING_MODEL, MemoarConfig
from memoar.core.chunking import Chunk, fixed_size_chunk, load_documents_with_metadata
from memoar.core.embeddings import LocalEmbedder
from memoar.core.metadata import infer_metadata_schema
from memoar.core.store import save_index


@dataclass
class IngestResult:
    """Summary of a completed ingestion run."""

    num_files: int
    num_chunks: int
    model: str
    chunk_size: int
    overlap: int
    embedding_shape: tuple[int, ...]
    embedding_dtype: str
    chunks_path: Path
    embeddings_path: Path
    metadata_fields: list[str] = field(default_factory=list)


def run_ingest(
    *,
    data_dir: Path | None = None,
    index_dir: Path | None = None,
    chunk_size: int = 400,
    overlap: int = 80,
    model: str = DEFAULT_EMBEDDING_MODEL,
    embedder: LocalEmbedder | None = None,
) -> IngestResult:
    """Load Markdown and PDF files, chunk them, embed them, and persist the vector index."""
    cfg = MemoarConfig.resolve(data_dir=data_dir, index_dir=index_dir, embedding_model=model)
    documents = load_documents_with_metadata(cfg.data_dir)

    all_chunks: list[Chunk] = []
    for source, content, meta in documents:
        all_chunks.extend(
            fixed_size_chunk(
                text=content,
                source=source,
                chunk_size=chunk_size,
                overlap=overlap,
                metadata=meta,
            )
        )

    if not all_chunks:
        raise ValueError("No non-empty chunks were produced from the Markdown files.")

    metadata_schema = infer_metadata_schema(all_chunks)
    active_embedder = (
        embedder
        if embedder is not None and embedder.model_name == cfg.embedding_model
        else LocalEmbedder(model_name=cfg.embedding_model)
    )
    matrix = active_embedder.embed_texts([chunk.text for chunk in all_chunks])
    chunks_path, embeddings_path = save_index(
        cfg.index_dir,
        model=cfg.embedding_model,
        chunk_size=chunk_size,
        overlap=overlap,
        chunks=all_chunks,
        embeddings=matrix,
        metadata_schema=metadata_schema,
    )

    return IngestResult(
        num_files=len(documents),
        num_chunks=len(all_chunks),
        model=cfg.embedding_model,
        chunk_size=chunk_size,
        overlap=overlap,
        embedding_shape=tuple(matrix.shape),
        embedding_dtype=str(matrix.dtype),
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        metadata_fields=sorted(metadata_schema.keys()),
    )


def format_ingest_result(result: IngestResult) -> str:
    """Format an IngestResult summary for terminal output."""
    lines = [
        f"Indexed {result.num_files} file(s) -> {result.num_chunks} chunk(s)",
        f"Embedding model : {result.model}",
        f"Chunk config    : size={result.chunk_size}, overlap={result.overlap}",
        f"Embedding shape : {result.embedding_shape} ({result.embedding_dtype})",
        f"Saved chunks    : {result.chunks_path}",
        f"Saved vectors   : {result.embeddings_path}",
    ]
    if result.metadata_fields:
        lines.append(f"Metadata fields : {', '.join(result.metadata_fields)}")
    return "\n".join(lines)
