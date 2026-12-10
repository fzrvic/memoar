"""Sparse Okapi BM25 indexing and technical-identifier-aware tokenization."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from memoar.core.chunking import Chunk

_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "to",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)
_COMPOUND_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_SPLIT_RE = re.compile(r"[-_.]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text preserving compound identifiers and emitting non-stop sub-parts."""
    tokens: list[str] = []
    for match in _COMPOUND_RE.findall(text.lower()):
        if match in _STOP_WORDS:
            continue
        tokens.append(match)
        if any(sep in match for sep in ("-", "_", ".")):
            for part in _SPLIT_RE.split(match):
                if part and part not in _STOP_WORDS:
                    tokens.append(part)
    return tokens


class BM25Index:
    """In-memory Okapi BM25 scorer over chunk texts."""

    def __init__(self, texts: list[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.num_docs = len(texts)
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []

        df: Counter[str] = Counter()
        for text in texts:
            toks = tokenize_for_bm25(text)
            counts = Counter(toks)
            self.doc_freqs.append(counts)
            self.doc_lens.append(len(toks))
            df.update(counts.keys())

        self.avgdl = (sum(self.doc_lens) / self.num_docs) if self.num_docs > 0 else 0.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    @classmethod
    def from_chunks(
        cls, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75
    ) -> BM25Index:
        """Build a BM25Index from Chunk objects."""
        return cls([chunk.index_text for chunk in chunks], k1=k1, b=b)

    def score_all(self, query: str) -> np.ndarray:
        """Compute Okapi BM25 scores for query against all indexed documents."""
        if self.num_docs == 0:
            return np.empty((0,), dtype=np.float32)

        q_tokens = tokenize_for_bm25(query)
        scores = np.zeros((self.num_docs,), dtype=np.float32)
        if not q_tokens or self.avgdl <= 0.0:
            return scores

        for idx, (tf_map, doc_len) in enumerate(zip(self.doc_freqs, self.doc_lens)):
            if doc_len == 0:
                continue
            norm = 1.0 - self.b + self.b * (doc_len / self.avgdl)
            total = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                total += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
            scores[idx] = total
        return scores
