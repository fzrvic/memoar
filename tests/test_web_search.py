"""Offline unit tests for Memoar's zero-dependency web search client."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest

from memoar.core.web_search import parse_duckduckgo_html, search_web


def test_parse_duckduckgo_html_extracts_title_url_and_snippet() -> None:
    sample_html = """
    <html><body>
      <div class="result">
        <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.astral.sh%2Fuv%2F&amp;rut=1">
          uv — An extremely fast Python package manager
        </a>
        <a class="result__snippet" href="#">
          A single tool to replace pip, pip-tools, pipx, poetry, pyenv, and virtualenv.
        </a>
      </div>
      <div class="result">
        <a class="result__a" href="https://packaging.python.org/en/latest/">
          Python Packaging User Guide
        </a>
        <div class="result__snippet">Official guide to pyproject.toml and wheels.</div>
      </div>
    </body></html>
    """
    results = parse_duckduckgo_html(sample_html, max_results=2)
    assert len(results) == 2
    assert results[0].title == "uv — An extremely fast Python package manager"
    assert results[0].url == "https://docs.astral.sh/uv/"
    assert "replace pip" in results[0].snippet
    assert results[0].provider == "duckduckgo"
    assert results[1].url == "https://packaging.python.org/en/latest/"


def test_search_web_none_and_empty_query() -> None:
    results, err = search_web("http/3 quic", provider="none")
    assert results == []
    assert err is None

    results_empty, err_empty = search_web("   ", provider="duckduckgo")
    assert results_empty == []
    assert err_empty is not None

    with pytest.raises(ValueError):
        search_web("test", provider="unknown-provider")


def test_search_web_duckduckgo_handles_challenge_and_http_error(monkeypatch) -> None:
    class _FakeResponse:
        def __init__(self, body: str) -> None:
            self._body = body.encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _FakeResponse("<html>anomaly-modal please complete</html>"),
    )
    results, err = search_web("test query", provider="duckduckgo")
    assert results == []
    assert err is not None and "rate-limited" in err

    def _raise_http(*_args: object, **_kwargs: object) -> object:
        raise urllib.error.HTTPError("https://example.com", 503, "Unavailable", {}, io.BytesIO(b""))

    monkeypatch.setattr(urllib.request, "urlopen", _raise_http)
    results_err, err_http = search_web("test query", provider="duckduckgo")
    assert results_err == []
    assert err_http is not None and "HTTP 503" in err_http


def test_search_web_tavily_parses_json_and_requires_key(monkeypatch) -> None:
    results_no_key, err_no_key = search_web("pydantic v2", provider="tavily", api_key=None)
    assert results_no_key == []
    assert err_no_key is not None and "Missing Tavily API key" in err_no_key

    class _FakeTavilyResp:
        def read(self) -> bytes:
            return json.dumps(
                {
                    "results": [
                        {
                            "title": "Pydantic V2 Docs",
                            "url": "https://docs.pydantic.dev/latest/",
                            "content": "Use model_validate instead of parse_obj.",
                        }
                    ]
                }
            ).encode("utf-8")

        def __enter__(self) -> _FakeTavilyResp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_args, **_kwargs: _FakeTavilyResp())
    results, err = search_web("pydantic v2", provider="tavily", api_key="tvly-test")
    assert err is None
    assert len(results) == 1
    assert results[0].provider == "tavily"
    assert results[0].url == "https://docs.pydantic.dev/latest/"
