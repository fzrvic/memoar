"""Unit and integration tests for hierarchical parent-child and contextual RAG."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from memoar.core.chunking import Chunk
from memoar.core.hierarchical import (
    ParentSection,
    build_hierarchical_chunks,
    expand_to_parents,
    split_parent_sections,
)
from memoar.core.retrieval import QueryService
from memoar.core.store import load_index, save_index


def test_split_parent_sections_respects_headings_and_fences() -> None:
    doc = (
        "# Handbook\n\n"
        "## 1. Travel\n"
        "Book economy airfare.\n\n"
        "```bash\n"
        "# this comment is not a markdown heading\n"
        "echo ok\n"
        "```\n\n"
        "### 1.1 Meals\n"
        "Daily meal cap is $75.\n"
    )
    parents = split_parent_sections(doc, "handbook.md", parent_size=1600, parent_overlap=160)
    paths = [p.heading_path for p in parents]
    assert paths == [
        "Handbook",
        "Handbook > 1. Travel",
        "Handbook > 1. Travel > 1.1 Meals",
    ]
    assert "# this comment is not a markdown heading" in parents[1].text


def test_split_parent_sections_splits_oversized_and_headingless() -> None:
    long_body = ("Paragraph one with details.\n\n" * 40).strip()
    parents = split_parent_sections(
        long_body, "plain.md", parent_size=300, parent_overlap=40
    )
    assert len(parents) > 1
    assert all(p.heading_path == "plain" for p in parents)
    assert all(len(p.text) <= 300 for p in parents)


def test_build_hierarchical_chunks_offsets_and_context_prefix() -> None:
    doc = (
        "# Policy\n\n"
        "## 2. Parental Leave\n"
        "Employees receive 16 weeks of paid parental leave.\n\n"
        "Requests under this tier must be submitted in Workday 10 business days ahead.\n"
    )
    parents, children = build_hierarchical_chunks(
        doc,
        "policy.md",
        parent_size=1600,
        parent_overlap=160,
        child_size=80,
        child_overlap=15,
        contextualize="structural",
        metadata={"title": "Company Policy"},
    )
    assert len(parents) == 2
    assert len(children) >= 2
    parent_ids = {p.parent_id for p in parents}
    for child in children:
        assert child.parent_id in parent_ids
        assert child.section_title is not None
        assert child.context_prefix is not None
        assert "Company Policy" in child.index_text
        assert doc[child.start_char : child.end_char] == child.text


def test_build_hierarchical_chunks_llm_mode_with_fallback(monkeypatch) -> None:
    doc = "# Guide\n\nSection body explaining deployment rollback procedures.\n"

    monkeypatch.setattr(
        "memoar.core.hierarchical.call_ollama",
        lambda *args, **kwargs: ("Situates rollback steps in the Guide.", None),
    )
    _parents, children = build_hierarchical_chunks(
        doc, "guide.md", child_size=120, child_overlap=20, contextualize="llm"
    )
    assert children[0].context_prefix is not None
    assert "Situates rollback steps" in children[0].context_prefix

    # Offline fallback keeps structural prefix
    monkeypatch.setattr(
        "memoar.core.hierarchical.call_ollama",
        lambda *args, **kwargs: (None, "offline"),
    )
    _parents2, children2 = build_hierarchical_chunks(
        doc, "guide.md", child_size=120, child_overlap=20, contextualize="llm"
    )
    assert children2[0].context_prefix is not None
    assert "Document: guide" in children2[0].context_prefix


def test_store_roundtrip_and_legacy_backward_compat(tmp_path: Path) -> None:
    # Legacy index without index_mode or parents
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "chunks.json").write_text(
        json.dumps(
            {
                "model": "sentence-transformers/all-MiniLM-L6-v2",
                "chunk_size": 400,
                "overlap": 80,
                "chunks": [
                    {
                        "chunk_id": "a.md::chunk_0",
                        "source": "a.md",
                        "text": "hello",
                        "start_char": 0,
                        "end_char": 5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    np.save(legacy_dir / "embeddings.npy", np.ones((1, 4), dtype=np.float32))
    legacy = load_index(legacy_dir)
    assert legacy.index_mode == "flat"
    assert legacy.parents == {}
    assert legacy.chunks[0].parent_id is None

    # Hierarchical index roundtrip
    hier_dir = tmp_path / "hier"
    parent = ParentSection(
        parent_id="b.md::parent_0",
        source="b.md",
        heading_path="B > Section",
        level=2,
        text="Full parent text",
        start_char=0,
        end_char=16,
    )
    child = Chunk(
        chunk_id="b.md::chunk_0",
        source="b.md",
        text="Full parent",
        start_char=0,
        end_char=11,
        parent_id="b.md::parent_0",
        section_title="B > Section",
        context_prefix="Document: b | Section: B > Section",
    )
    save_index(
        hier_dir,
        model="sentence-transformers/all-MiniLM-L6-v2",
        chunk_size=280,
        overlap=50,
        chunks=[child],
        embeddings=np.ones((1, 4), dtype=np.float32),
        index_mode="hierarchical",
        parents={parent.parent_id: parent},
    )
    loaded = load_index(hier_dir)
    assert loaded.index_mode == "hierarchical"
    assert "b.md::parent_0" in loaded.parents
    assert loaded.chunks[0].parent_id == "b.md::parent_0"


def test_expand_to_parents_deduplicates_and_recovers_exception() -> None:
    doc = (
        "## 2.1 Home-Office Equipment Stipend\n"
        "Eligible employees receive a $1,500 USD home-office stipend upon joining. "
        "Qualifying items include chairs, monitors, and desks. "
        "EXCEPTION: Temporary contractors and seasonal interns are excluded from this stipend."
    )
    parents, children = build_hierarchical_chunks(
        doc,
        "handbook.md",
        parent_size=1600,
        parent_overlap=100,
        child_size=110,
        child_overlap=20,
        contextualize="structural",
    )
    parents_by_id = {p.parent_id: p for p in parents}
    assert len(children) >= 2

    # Two child hits from the same parent deduplicate to 1 parent hit with top score
    expanded = expand_to_parents(
        [(children[0], 0.91), (children[1], 0.72)],
        parents_by_id,
        top_k=2,
    )
    assert len(expanded) == 1
    assert expanded[0][1] == 0.91
    assert "contractors and seasonal interns are excluded" in expanded[0][0].text

    # QueryService BM25 retrieval with expand_parents=True vs False
    qs = QueryService(
        chunks=children,
        embeddings=np.ones((len(children), 4), dtype=np.float32),
        parents=parents_by_id,
    )
    child_hits = qs.retrieve("home-office stipend", top_k=1, strategy="bm25", expand_parents=False)
    assert "contractors and seasonal interns" not in child_hits[0][0].text

    ask_res = qs.ask("home-office stipend", top_k=1, strategy="bm25", llm="none", expand_parents=True)
    assert ask_res.parent_expanded is True
    assert "contractors and seasonal interns" in ask_res.retrieved[0][0].text
    assert "Section: 2.1 Home-Office Equipment Stipend" in ask_res.prompt
