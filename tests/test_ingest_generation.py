"""Unit tests for IngestResult, run_ingest, QueryResult, call_ollama, and formatters."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import numpy as np
import pytest

import openai

from memoar.core.chunking import Chunk
from memoar.core.generation import (
    LLMConfig,
    QueryResult,
    call_llm,
    call_ollama,
    call_openai_compatible,
    format_query_result,
)
from memoar.core.ingest import format_ingest_result, run_ingest
from memoar.core.store import load_index


class _FakeEmbedder:
    def __init__(self, model_name: str = "fake-embed") -> None:
        self.model_name = model_name

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 4), dtype=np.float32)


def test_run_ingest_flat_and_hierarchical_and_format(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    flat_index = tmp_path / "index_flat"
    hier_index = tmp_path / "index_hier"
    data_dir.mkdir()
    (data_dir / "guide.md").write_text(
        "---\ncategory: ops\n---\n\n# Guide\n\n## Deploy\nRun deployctl safely.\n",
        encoding="utf-8",
    )

    embedder = _FakeEmbedder()
    flat_res = run_ingest(
        data_dir=data_dir,
        index_dir=flat_index,
        chunk_size=100,
        overlap=20,
        model="fake-embed",
        embedder=embedder,  # type: ignore[arg-type]
        hierarchical=False,
    )
    assert flat_res.index_mode == "flat"
    assert flat_res.num_files == 1
    assert flat_res.num_chunks >= 1
    assert flat_res.num_parents == 0
    assert flat_res.metadata_fields == ["category"]
    assert flat_res.embedding_dtype == "float32"

    flat_text = format_ingest_result(flat_res)
    assert "Index mode      : flat" in flat_text
    assert "Parent sections" not in flat_text
    assert "Metadata fields : category" in flat_text

    hier_res = run_ingest(
        data_dir=data_dir,
        index_dir=hier_index,
        model="fake-embed",
        embedder=embedder,  # type: ignore[arg-type]
        hierarchical=True,
        parent_size=200,
        parent_overlap=20,
        child_size=80,
        child_overlap=10,
        contextualize="structural",
    )
    assert hier_res.index_mode == "hierarchical"
    assert hier_res.num_parents >= 1
    loaded = load_index(hier_index)
    assert loaded.index_mode == "hierarchical"
    assert len(loaded.parents) == hier_res.num_parents

    hier_text = format_ingest_result(hier_res)
    assert f"Parent sections : {hier_res.num_parents}" in hier_text


def test_run_ingest_raises_when_no_chunks_produced(monkeypatch, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(
        "memoar.core.ingest.load_documents_with_metadata",
        lambda _dir: [("doc.md", "   ", {})],
    )
    with pytest.raises(ValueError, match="No non-empty chunks"):
        run_ingest(data_dir=data_dir, index_dir=tmp_path / "idx", model="fake-embed")


def test_call_ollama_success_json_mode_and_errors(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def _ok_urlopen(req, timeout=120):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp(json.dumps({"response": "  ok answer  "}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _ok_urlopen)
    ans, err = call_ollama("hi", "phi4-mini", "http://localhost:11434/api/generate", json_mode=True)
    assert ans == "ok answer"
    assert err is None
    assert captured["payload"]["format"] == "json"

    def _http_err_json(req, timeout=120):
        raise urllib.error.HTTPError(
            req.full_url,
            404,
            "Not Found",
            None,  # type: ignore[arg-type]
            io.BytesIO(json.dumps({"error": "model not found"}).encode("utf-8")),
        )

    monkeypatch.setattr("urllib.request.urlopen", _http_err_json)
    ans, err = call_ollama("hi", "missing", "http://localhost:11434/api/generate")
    assert ans is None
    assert err is not None and "HTTP 404" in err and "model not found" in err

    def _http_err_plain(req, timeout=120):
        raise urllib.error.HTTPError(
            req.full_url,
            500,
            "Server Error",
            None,  # type: ignore[arg-type]
            io.BytesIO(b"upstream crash"),
        )

    monkeypatch.setattr("urllib.request.urlopen", _http_err_plain)
    ans, err = call_ollama("hi", "phi4-mini", "http://localhost:11434/api/generate")
    assert ans is None
    assert err is not None and "HTTP 500" in err and "upstream crash" in err

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **kw: (_ for _ in ()).throw(urllib.error.URLError("refused")),
    )
    ans, err = call_ollama("hi", "phi4-mini", "http://localhost:11434/api/generate")
    assert ans is None
    assert err is not None and "Could not reach Ollama" in err


def test_format_query_result_variants() -> None:
    chunk = Chunk(
        "runbook.md::0",
        "runbook.md",
        "Restart nginx with reload.",
        0,
        24,
        metadata={"category": "ops"},
        section_title="Reload",
    )
    res_answered = QueryResult(
        question="How to reload?",
        retrieved=[(chunk, 0.875)],
        prompt="PROMPT_BODY",
        llm_answer="Use reload [runbook.md].",
        ollama_error=None,
        strategy="hybrid-rerank",
        rewritten_query="How to reload nginx?",
        semantic_query="reload nginx",
        applied_filter={"logic": "and", "conditions": []},
        matched_chunk_count=1,
        parent_expanded=True,
        transform_mode="hyde",
        hypothetical_doc="X " * 120,
    )
    rendered = format_query_result(res_answered, llm="auto", ollama_model="phi4-mini", show_prompt=True)
    assert "Rewritten Query: How to reload nginx?" in rendered
    assert "Semantic Query: reload nginx" in rendered
    assert "Applied Filter:" in rendered
    assert "Parent Expansion: enabled (1 section(s))" in rendered
    assert "HyDE Passage:" in rendered and "..." in rendered
    assert "rerank=0.8750" in rendered
    assert "Grounded Answer (Ollama: phi4-mini):" in rendered
    assert "Grounded Prompt:" in rendered

    res_none = QueryResult(
        question="Q",
        retrieved=[(chunk, 1.0)],
        prompt="PROMPT_BODY",
        llm_answer=None,
        ollama_error=None,
        strategy="bm25",
        transform_mode="multi-query",
        transformed_queries=["v1", "v2"],
    )
    rendered_none = format_query_result(res_none, llm="none", ollama_model="phi4-mini", show_prompt=False)
    assert "[1] v1" in rendered_none
    assert "LLM generation disabled (--llm none)." in rendered_none

    res_openai = QueryResult(
        question="How to reload?",
        retrieved=[(chunk, 0.9)],
        prompt="PROMPT",
        llm_answer="Use reload [runbook.md].",
        ollama_error=None,
        llm_provider="openai",
        llm_model="gpt-4o-mini",
    )
    rendered_openai = format_query_result(
        res_openai, llm="auto", ollama_model="phi4-mini", show_prompt=False
    )
    assert "Grounded Answer (OpenAI-compatible: gpt-4o-mini):" in rendered_openai


def test_call_openai_compatible_and_call_llm(monkeypatch) -> None:
    # Remote endpoint without API key fails fast without network call
    ans, err = call_openai_compatible(
        "hi", "gpt-4o-mini", "https://api.openai.com/v1", api_key=None
    )
    assert ans is None
    assert err is not None and "Missing API key" in err

    captured: dict[str, object] = {}

    class _FakeCompletions:
        def create(self, **kwargs):
            captured["create_kwargs"] = kwargs
            msg = type("Msg", (), {"content": "  {\"ok\": true}  "})()
            choice = type("Choice", (), {"message": msg})()
            return type("Resp", (), {"choices": [choice]})()

    class _FakeClient:
        def __init__(self, *, api_key, base_url, timeout) -> None:
            captured["init"] = {"api_key": api_key, "base_url": base_url, "timeout": timeout}
            self.chat = type("Chat", (), {"completions": _FakeCompletions()})()

    monkeypatch.setattr("memoar.core.generation.openai.OpenAI", _FakeClient)

    ans, err = call_openai_compatible(
        "Return JSON",
        "gpt-4o-mini",
        "https://api.openai.com/v1",
        api_key="sk-test-1234",
        temperature=0.2,
        json_mode=True,
    )
    assert err is None
    assert ans == '{"ok": true}'
    assert captured["init"] == {
        "api_key": "sk-test-1234",
        "base_url": "https://api.openai.com/v1",
        "timeout": 120.0,
    }
    assert captured["create_kwargs"] == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Return JSON"}],
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }

    # Local OpenAI-compatible server allows missing API key
    ans_local, err_local = call_openai_compatible(
        "hi", "local-model", "http://127.0.0.1:8000/v1", api_key=None
    )
    assert err_local is None and ans_local == '{"ok": true}'
    assert captured["init"]["api_key"] == "not-needed"

    # APIStatusError handling
    class _FakeStatusError(openai.APIStatusError):
        def __init__(self, status_code: int, message: str, body: dict) -> None:
            Exception.__init__(self, message)
            self.status_code = status_code
            self.body = body

    class _StatusErrCompletions:
        def create(self, **_kwargs):
            raise _FakeStatusError(
                401,
                "Unauthorized",
                {"error": {"message": "Invalid API key"}},
            )

    monkeypatch.setattr(
        "memoar.core.generation.openai.OpenAI",
        lambda **_kw: type(
            "C", (), {"chat": type("Chat", (), {"completions": _StatusErrCompletions()})()}
        )(),
    )
    ans, err = call_openai_compatible(
        "hi", "gpt-4o-mini", "https://api.openai.com/v1", api_key="sk-bad"
    )
    assert ans is None
    assert err is not None and "HTTP 401" in err and "Invalid API key" in err

    # call_llm dispatch
    monkeypatch.setattr(
        "memoar.core.generation.call_ollama",
        lambda prompt, model, url, **kw: (f"ollama:{model}:{prompt}", None),
    )
    monkeypatch.setattr(
        "memoar.core.generation.call_openai_compatible",
        lambda prompt, model, url, **kw: (f"openai:{model}:{prompt}", None),
    )
    assert call_llm("hello", LLMConfig(provider="ollama", model="phi4-mini")) == (
        "ollama:phi4-mini:hello",
        None,
    )
    assert call_llm(
        "hello",
        LLMConfig(
            provider="openai",
            model="gpt-4o-mini",
            url="https://api.openai.com/v1",
            api_key="sk-1",
        ),
    ) == ("openai:gpt-4o-mini:hello", None)
