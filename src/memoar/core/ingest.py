"""Ingestion pipeline for loading Markdown notes, chunking, and building the local index."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from memoar.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    MemoarConfig,
)
from memoar.core.chunking import Chunk, fixed_size_chunk, load_documents_with_metadata
from memoar.core.embeddings import LocalEmbedder
from memoar.core.generation import LLMConfig
from memoar.core.hierarchical import ParentSection, build_hierarchical_chunks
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
    index_mode: str = "flat"
    num_parents: int = 0


def run_ingest(
    *,
    data_dir: Path | None = None,
    index_dir: Path | None = None,
    chunk_size: int = 400,
    overlap: int = 80,
    model: str = DEFAULT_EMBEDDING_MODEL,
    embedder: LocalEmbedder | None = None,
    hierarchical: bool = False,
    parent_size: int = 1600,
    parent_overlap: int = 160,
    child_size: int = 280,
    child_overlap: int = 50,
    contextualize: str = "structural",
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> IngestResult:
    """Load Markdown and PDF files, chunk them, embed them, and persist the vector index."""
    cfg = MemoarConfig.resolve(
        data_dir=data_dir,
        index_dir=index_dir,
        embedding_model=model,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
        llm_provider=llm_config.provider if llm_config is not None else None,
        openai_model=(
            llm_config.model if llm_config is not None and llm_config.provider == "openai" else None
        ),
        openai_base_url=(
            llm_config.url if llm_config is not None and llm_config.provider == "openai" else None
        ),
        api_key=llm_config.api_key if llm_config is not None else None,
    )
    active_llm_config = llm_config or cfg.to_llm_config()
    documents = load_documents_with_metadata(cfg.data_dir)

    all_chunks: list[Chunk] = []
    parents_by_id: dict[str, ParentSection] = {}
    if hierarchical:
        effective_chunk_size = child_size
        effective_overlap = child_overlap
        index_mode = "hierarchical"
        for source, content, meta in documents:
            doc_parents, doc_children = build_hierarchical_chunks(
                text=content,
                source=source,
                parent_size=parent_size,
                parent_overlap=parent_overlap,
                child_size=child_size,
                child_overlap=child_overlap,
                contextualize=contextualize,
                metadata=meta,
                ollama_model=cfg.ollama_model,
                ollama_url=cfg.ollama_url,
                llm_config=active_llm_config,
            )
            for parent in doc_parents:
                parents_by_id[parent.parent_id] = parent
            all_chunks.extend(doc_children)
    else:
        effective_chunk_size = chunk_size
        effective_overlap = overlap
        index_mode = "flat"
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
    matrix = active_embedder.embed_texts([chunk.index_text for chunk in all_chunks])
    chunks_path, embeddings_path = save_index(
        cfg.index_dir,
        model=cfg.embedding_model,
        chunk_size=effective_chunk_size,
        overlap=effective_overlap,
        chunks=all_chunks,
        embeddings=matrix,
        metadata_schema=metadata_schema,
        index_mode=index_mode,
        parents=parents_by_id,
    )

    return IngestResult(
        num_files=len(documents),
        num_chunks=len(all_chunks),
        model=cfg.embedding_model,
        chunk_size=effective_chunk_size,
        overlap=effective_overlap,
        embedding_shape=tuple(matrix.shape),
        embedding_dtype=str(matrix.dtype),
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        metadata_fields=sorted(metadata_schema.keys()),
        index_mode=index_mode,
        num_parents=len(parents_by_id),
    )


def format_ingest_result(result: IngestResult) -> str:
    """Format an IngestResult summary for terminal output."""
    lines = [
        f"Indexed {result.num_files} file(s) -> {result.num_chunks} chunk(s)",
        f"Index mode      : {result.index_mode}",
    ]
    if result.num_parents > 0:
        lines.append(f"Parent sections : {result.num_parents}")
    lines.extend(
        [
            f"Embedding model : {result.model}",
            f"Chunk config    : size={result.chunk_size}, overlap={result.overlap}",
            f"Embedding shape : {result.embedding_shape} ({result.embedding_dtype})",
            f"Saved chunks    : {result.chunks_path}",
            f"Saved vectors   : {result.embeddings_path}",
        ]
    )
    if result.metadata_fields:
        lines.append(f"Metadata fields : {', '.join(result.metadata_fields)}")
    return "\n".join(lines)
