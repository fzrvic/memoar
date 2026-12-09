"""Transport-agnostic core RAG engine for Memoar."""

from memoar.core.chunking import Chunk, fixed_size_chunk, load_markdown_files
from memoar.core.conversation import (
    ConversationMemory,
    ConversationTurn,
    SessionStore,
    rewrite_standalone_query,
)
from memoar.core.embeddings import LocalEmbedder, cosine_similarity
from memoar.core.generation import QueryResult, build_grounded_prompt, call_ollama, format_query_result
from memoar.core.ingest import IngestResult, format_ingest_result, run_ingest
from memoar.core.retrieval import RETRIEVAL_STRATEGIES, QueryService, retrieve_top_k
from memoar.core.service import MemoarService
from memoar.core.store import IndexData, load_index, save_index

__all__ = [
    "Chunk",
    "ConversationMemory",
    "ConversationTurn",
    "IndexData",
    "IngestResult",
    "LocalEmbedder",
    "MemoarService",
    "QueryResult",
    "QueryService",
    "RETRIEVAL_STRATEGIES",
    "SessionStore",
    "build_grounded_prompt",
    "call_ollama",
    "cosine_similarity",
    "fixed_size_chunk",
    "format_ingest_result",
    "format_query_result",
    "load_index",
    "load_markdown_files",
    "retrieve_top_k",
    "rewrite_standalone_query",
    "run_ingest",
    "save_index",
]
