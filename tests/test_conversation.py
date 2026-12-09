"""Tests for conversation memory, LRU session store, query rewriting, and multi-turn service."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from memoar.config import MemoarConfig
from memoar.core.chunking import Chunk
from memoar.core.conversation import (
    ConversationMemory,
    ConversationTurn,
    SessionStore,
    rewrite_standalone_query,
)
from memoar.core.generation import build_grounded_prompt
from memoar.core.service import MemoarService
from memoar.core.store import save_index


def test_conversation_memory_evicts_by_max_turns() -> None:
    memory = ConversationMemory(max_turns=2, max_chars=4000)
    memory.append("Q1", "A1")
    memory.append("Q2", "A2")
    memory.append("Q3", "A3")

    assert len(memory) == 2
    assert [t.question for t in memory.turns] == ["Q2", "Q3"]


def test_conversation_memory_evicts_by_max_chars() -> None:
    memory = ConversationMemory(max_turns=6, max_chars=70)
    memory.append("Short Q1", "Short answer one.")
    memory.append("Short Q2", "Short answer two.")
    memory.append("Short Q3", "Short answer three.")

    assert len(memory) == 1
    assert memory.turns[0].question == "Short Q3"
    assert len(memory.format_history()) <= 70


def test_conversation_memory_truncates_single_oversized_turn() -> None:
    memory = ConversationMemory(max_turns=6, max_chars=60)
    memory.append("Question", "X" * 200)

    assert len(memory) == 1
    assert len(memory.format_history()) <= 60
    assert memory.turns[0].answer.endswith("...")


def test_session_store_isolation_and_lru_eviction() -> None:
    store = SessionStore(max_sessions=2, max_turns=6, max_chars=4000)
    s1 = store.get_or_create("s1")
    s1.append("Q1", "A1")
    s2 = store.get_or_create("s2")
    s2.append("Q2", "A2")

    # Touch s1 so s2 becomes least-recently-used.
    assert len(store.get_history("s1")) == 1

    s3 = store.get_or_create("s3")
    s3.append("Q3", "A3")

    active_ids = {item["session_id"] for item in store.list_sessions()}
    assert active_ids == {"s1", "s3"}
    assert store.get_history("s2") == []

    assert store.clear("s1") == 1
    assert store.clear("missing") == 0
    assert store.clear() == 1
    assert store.list_sessions() == []


def test_rewrite_standalone_query_skips_when_history_empty() -> None:
    with patch("memoar.core.conversation.call_ollama") as mock_ollama:
        result = rewrite_standalone_query("What is Raft?", [])
        assert result == "What is Raft?"
        mock_ollama.assert_not_called()


def test_rewrite_standalone_query_cleans_prefix_and_quotes() -> None:
    history = [ConversationTurn(question="What is Raft?", answer="A consensus algorithm.")]
    with patch(
        "memoar.core.conversation.call_ollama",
        return_value=('Standalone query: "How does Raft handle election timeouts?"\nExtra line', None),
    ):
        result = rewrite_standalone_query("How does it handle timeouts?", history)
        assert result == "How does Raft handle election timeouts?"


def test_rewrite_standalone_query_falls_back_on_error_or_empty() -> None:
    history = [ConversationTurn(question="What is Raft?", answer="A consensus algorithm.")]
    with patch(
        "memoar.core.conversation.call_ollama",
        return_value=(None, "[!] Could not reach Ollama"),
    ):
        assert rewrite_standalone_query("How does it handle timeouts?", history) == (
            "How does it handle timeouts?"
        )

    with patch("memoar.core.conversation.call_ollama", return_value=("   ", None)):
        assert rewrite_standalone_query("How does it handle timeouts?", history) == (
            "How does it handle timeouts?"
        )


def test_build_grounded_prompt_includes_recent_conversation() -> None:
    chunk = Chunk(
        chunk_id="raft.md::chunk_0",
        source="raft.md",
        text="Raft uses randomized election timeouts.",
        start_char=0,
        end_char=39,
    )
    prompt = build_grounded_prompt(
        "How does it handle timeouts?",
        [(chunk, 0.9)],
        history="User: What is Raft?\nTutor: Raft is a consensus protocol.",
    )
    assert "Recent Conversation:" in prompt
    assert "User: What is Raft?" in prompt
    assert "Context Excerpts:\nSource: [raft.md]" in prompt
    assert "Question: How does it handle timeouts?" in prompt


def test_service_ask_multi_turn_rewrites_and_records_only_on_answer(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    index_dir = tmp_path / "index"
    data_dir.mkdir()

    raft_text = (
        "# Raft Consensus\n\n"
        "Raft uses randomized election timeouts between 150 ms and 300 ms to avoid split votes.\n"
    )
    api_text = (
        "# API Error Codes\n\n"
        "ERR_WEBHOOK_5042 occurs when webhook delivery times out after 5000 ms.\n"
    )
    (data_dir / "raft.md").write_text(raft_text, encoding="utf-8")
    (data_dir / "api.md").write_text(api_text, encoding="utf-8")

    chunks = [
        Chunk("raft.md::chunk_0", "raft.md", raft_text, 0, len(raft_text)),
        Chunk("api.md::chunk_0", "api.md", api_text, 0, len(api_text)),
    ]
    save_index(
        index_dir,
        model="sentence-transformers/all-MiniLM-L6-v2",
        chunk_size=400,
        overlap=80,
        chunks=chunks,
        embeddings=np.ones((2, 384), dtype=np.float32),
    )

    cfg = MemoarConfig.resolve(data_dir=data_dir, index_dir=index_dir, strategy="bm25")
    service = MemoarService(config=cfg)

    # Turn 1: no history -> no rewrite call, answer recorded.
    with patch(
        "memoar.core.retrieval.call_ollama",
        return_value=("Raft is a consensus protocol [raft.md].", None),
    ) as mock_gen:
        r1 = service.ask("What is Raft?", strategy="bm25", session_id="study-1")
        assert r1["rewritten_query"] is None
        assert r1["turn_count"] == 1
        assert r1["session_id"] == "study-1"
        assert mock_gen.call_count == 1

    # Turn 2: follow-up -> rewriter rewrites query to mention Raft election timeouts.
    with (
        patch(
            "memoar.core.conversation.call_ollama",
            return_value=("How does Raft handle election timeouts?", None),
        ) as mock_rewrite,
        patch(
            "memoar.core.retrieval.call_ollama",
            return_value=("Raft uses randomized election timeouts [raft.md].", None),
        ),
    ):
        r2 = service.ask("How does it handle timeouts?", strategy="bm25", session_id="study-1")
        assert mock_rewrite.call_count == 1
        assert r2["rewritten_query"] == "How does Raft handle election timeouts?"
        assert r2["turn_count"] == 2
        assert r2["retrieved"][0]["source"] == "raft.md"

    # Turn 3: Ollama fails -> turn is NOT recorded in memory.
    with (
        patch(
            "memoar.core.conversation.call_ollama",
            return_value=("Raft split votes", None),
        ),
        patch(
            "memoar.core.retrieval.call_ollama",
            return_value=(None, "[!] Could not reach Ollama"),
        ),
    ):
        r3 = service.ask("What about split votes?", strategy="bm25", session_id="study-1")
        assert r3["answer"] is None
        assert r3["turn_count"] == 2

    hist = service.get_session_history("study-1")
    assert hist["turn_count"] == 2
    assert service.list_sessions()["total_sessions"] == 1
    assert service.clear_session("study-1")["cleared_count"] == 1
    assert service.list_sessions()["total_sessions"] == 0
