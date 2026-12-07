"""Local sentence-transformer embeddings and NumPy cosine similarity."""

from __future__ import annotations

import numpy as np

from memoar.config import DEFAULT_EMBEDDING_MODEL

DEFAULT_MODEL = DEFAULT_EMBEDDING_MODEL


class LocalEmbedder:
    """Wrapper around a local SentenceTransformer embedding model."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        # Lazy import keeps CLI/MCP startup fast without loading PyTorch eagerly.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into a float32 matrix of shape (N, D)."""
        if not texts:
            dim = self.model.get_sentence_embedding_dimension() or 0
            return np.empty((0, dim), dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a float32 1D vector of shape (D,)."""
        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embedding, dtype=np.float32)


def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and every row in matrix."""
    if matrix.size == 0:
        return np.empty((0,), dtype=np.float32)

    query_norm = np.linalg.norm(query_vec)
    row_norms = np.linalg.norm(matrix, axis=1)
    denominator = np.maximum(query_norm * row_norms, 1e-12)
    return (matrix @ query_vec) / denominator
