from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np

from memoar.core.chunking import Chunk, fixed_size_chunk, load_documents_with_metadata
from memoar.core.metadata import (
    FilterCondition,
    FilterGroup,
    extract_self_query,
    filter_chunk_indices,
    infer_metadata_schema,
    matches_filter,
    parse_filter_expression,
    parse_frontmatter,
)
from memoar.core.retrieval import QueryService
from memoar.core.store import load_index, save_index


def test_parse_frontmatter_types_and_lists() -> None:
    raw = """---
title: Garlic Broccoli Vegan Pasta
category: pasta
dietary: [vegan, dairy-free]
prep_minutes: 20
calories: 460.5
reimbursable: true
date: 2026-11-12
tags:
  - quick
  - weeknight
---

# Garlic Broccoli Vegan Pasta
Body text here.
"""
    meta, body = parse_frontmatter(raw)
    assert meta["title"] == "Garlic Broccoli Vegan Pasta"
    assert meta["category"] == "pasta"
    assert meta["dietary"] == ["vegan", "dairy-free"]
    assert meta["prep_minutes"] == 20
    assert isinstance(meta["prep_minutes"], int)
    assert meta["calories"] == 460.5
    assert meta["reimbursable"] is True
    assert meta["date"] == "2026-11-12"
    assert meta["tags"] == ["quick", "weeknight"]
    assert body.startswith("# Garlic Broccoli Vegan Pasta")


def test_parse_frontmatter_missing_block() -> None:
    raw = "# Plain Markdown\nNo frontmatter here."
    meta, body = parse_frontmatter(raw)
    assert meta == {}
    assert body == raw


def test_load_documents_with_metadata_and_store_roundtrip(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    index_dir = tmp_path / "index"
    data_dir.mkdir()
    (data_dir / "recipe.md").write_text(
        "---\ncategory: pasta\nprep_minutes: 20\ndietary: [vegan]\n---\nQuick vegan pasta.",
        encoding="utf-8",
    )

    docs = load_documents_with_metadata(data_dir)
    assert len(docs) == 1
    source, body, meta = docs[0]
    assert source == "recipe.md"
    assert body == "Quick vegan pasta."
    assert meta["prep_minutes"] == 20

    chunks = fixed_size_chunk(body, source, chunk_size=200, overlap=20, metadata=meta)
    schema = infer_metadata_schema(chunks)
    assert schema["category"]["type"] == "string"
    assert schema["prep_minutes"]["type"] == "number"
    assert schema["prep_minutes"]["min"] == 20.0
    assert schema["dietary"]["type"] == "list"

    embeddings = np.ones((len(chunks), 4), dtype=np.float32)
    save_index(
        index_dir,
        model="fake",
        chunk_size=200,
        overlap=20,
        chunks=chunks,
        embeddings=embeddings,
        metadata_schema=schema,
    )
    loaded = load_index(index_dir)
    assert loaded.metadata_schema == schema
    assert loaded.chunks[0].metadata["prep_minutes"] == 20


def test_filter_expression_and_matches_filter() -> None:
    meta_match = {
        "category": "travel",
        "amount": 84.50,
        "date": "2026-11-14",
        "reimbursable": True,
        "dietary": ["vegan", "dairy-free"],
    }
    meta_old = {
        "category": "travel",
        "amount": 84.50,
        "date": "2026-10-09",
        "reimbursable": True,
    }
    expr = parse_filter_expression("category=travel AND amount>50 AND date>=2026-11-01")
    assert matches_filter(meta_match, expr) is True
    assert matches_filter(meta_old, expr) is False

    or_expr = parse_filter_expression("category=lodging OR dietary~vegan")
    assert matches_filter(meta_match, or_expr) is True
    assert matches_filter(meta_old, or_expr) is False


def test_pre_filtering_prevents_constraint_violating_chunk_from_winning() -> None:
    chunks = [
        Chunk(
            chunk_id="slow-pasta.md::chunk_0",
            source="slow-pasta.md",
            text="Vegan pasta with mushroom cream sauce.",
            start_char=0,
            end_char=38,
            metadata={"category": "pasta", "dietary": ["vegan"], "prep_minutes": 45},
        ),
        Chunk(
            chunk_id="quick-pasta.md::chunk_0",
            source="quick-pasta.md",
            text="Quick weeknight spaghetti with garlic and broccoli.",
            start_char=0,
            end_char=51,
            metadata={"category": "pasta", "dietary": ["vegan"], "prep_minutes": 20},
        ),
    ]
    # Deliberately give chunk 0 higher cosine similarity than chunk 1.
    embeddings = np.array([[1.0, 0.0], [0.5, 0.866]], dtype=np.float32)

    class _FakeEmbedder:
        model_name = "fake"

        def embed_query(self, _q: str) -> np.ndarray:
            return np.array([1.0, 0.0], dtype=np.float32)

    qs = QueryService(chunks=chunks, embeddings=embeddings, embedder=_FakeEmbedder())
    unfiltered = qs.retrieve("vegan pasta", top_k=1, strategy="naive")
    assert unfiltered[0][0].source == "slow-pasta.md"

    filt = FilterGroup(
        logic="and",
        conditions=[
            FilterCondition("dietary", "contains", "vegan"),
            FilterCondition("prep_minutes", "lt", 30),
        ],
    )
    allowed = filter_chunk_indices(chunks, filt)
    filtered = qs.retrieve("vegan pasta", top_k=1, strategy="naive", allowed_indices=allowed)
    assert len(filtered) == 1
    assert filtered[0][0].source == "quick-pasta.md"


def test_extract_self_query_relative_dates_and_fallback(monkeypatch) -> None:
    schema = {
        "category": {"type": "string", "values": ["travel", "meals"]},
        "amount": {"type": "number", "min": 28.0, "max": 312.4},
        "date": {"type": "date", "min": "2026-10-09", "max": "2026-12-03"},
    }

    def _fake_ollama(*_args, **_kwargs):
        return (
            '{"semantic_query": "receipts", "filter": {"logic": "and", "conditions": ['
            '{"field": "category", "op": "eq", "value": "travel"},'
            '{"field": "amount", "op": "gt", "value": 50},'
            '{"field": "date", "op": "gte", "value": "2026-11-01"},'
            '{"field": "date", "op": "lte", "value": "2026-11-30"},'
            '{"field": "nonexistent_field", "op": "eq", "value": "ignore"}'
            "]}}",
            None,
        )

    monkeypatch.setattr("memoar.core.metadata.call_ollama", _fake_ollama)
    plan = extract_self_query(
        "Travel receipts over $50 from last month",
        schema,
        reference_date=date(2026, 12, 9),
    )
    assert plan.fallback_used is False
    assert plan.semantic_query == "receipts"
    assert plan.filter is not None
    assert len(plan.filter.conditions) == 4  # nonexistent_field was pruned

    def _broken_ollama(*_args, **_kwargs):
        return None, "[!] Connection refused"

    monkeypatch.setattr("memoar.core.metadata.call_ollama", _broken_ollama)
    fallback_plan = extract_self_query("Travel receipts over $50", schema)
    assert fallback_plan.fallback_used is True
    assert fallback_plan.filter is None
    assert fallback_plan.semantic_query == "Travel receipts over $50"
