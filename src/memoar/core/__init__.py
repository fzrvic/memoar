"""Transport-agnostic core RAG engine for Memoar."""

from memoar.core.chunking import Chunk, extract_pdf_text, fixed_size_chunk, load_documents, load_markdown_files
from memoar.core.conversation import (
    ConversationMemory,
    ConversationTurn,
    SessionStore,
    rewrite_standalone_query,
)
from memoar.core.embeddings import LocalEmbedder, cosine_similarity
from memoar.core.generation import (
    LLMConfig,
    QueryResult,
    build_grounded_prompt,
    call_llm,
    call_ollama,
    call_openai_compatible,
    format_query_result,
)
from memoar.core.hierarchical import (
    CONTEXTUALIZE_MODES,
    ParentSection,
    build_hierarchical_chunks,
    expand_to_parents,
    split_parent_sections,
)
from memoar.core.ingest import IngestResult, format_ingest_result, run_ingest
from memoar.core.metadata import (
    FILTER_OPERATORS,
    FilterCondition,
    FilterGroup,
    SelfQueryPlan,
    extract_self_query,
    filter_chunk_indices,
    infer_metadata_schema,
    matches_filter,
    parse_filter_expression,
    parse_frontmatter,
)
from memoar.core.query_transform import (
    QUERY_TRANSFORMS,
    TransformResult,
    classify_query_transform,
    decompose_question,
    generate_hypothetical_document,
    generate_multi_queries,
    transform_query,
)
from memoar.core.retrieval import RETRIEVAL_STRATEGIES, QueryService, retrieve_top_k
from memoar.core.service import MemoarService
from memoar.core.store import IndexData, load_index, save_index

__all__ = [
    "CONTEXTUALIZE_MODES",
    "Chunk",
    "ConversationMemory",
    "ConversationTurn",
    "FILTER_OPERATORS",
    "FilterCondition",
    "FilterGroup",
    "IndexData",
    "IngestResult",
    "LLMConfig",
    "LocalEmbedder",
    "MemoarService",
    "ParentSection",
    "QUERY_TRANSFORMS",
    "QueryResult",
    "QueryService",
    "RETRIEVAL_STRATEGIES",
    "SelfQueryPlan",
    "SessionStore",
    "TransformResult",
    "build_grounded_prompt",
    "build_hierarchical_chunks",
    "call_llm",
    "call_ollama",
    "call_openai_compatible",
    "classify_query_transform",
    "cosine_similarity",
    "decompose_question",
    "expand_to_parents",
    "extract_pdf_text",
    "extract_self_query",
    "filter_chunk_indices",
    "fixed_size_chunk",
    "format_ingest_result",
    "format_query_result",
    "generate_hypothetical_document",
    "generate_multi_queries",
    "infer_metadata_schema",
    "load_documents",
    "load_index",
    "load_markdown_files",
    "matches_filter",
    "parse_filter_expression",
    "parse_frontmatter",
    "retrieve_top_k",
    "rewrite_standalone_query",
    "run_ingest",
    "save_index",
    "split_parent_sections",
    "transform_query",
]
