"""Zero-dependency web search providers for CRAG fallback."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from typing import Any

VALID_WEB_SEARCH_PROVIDERS = ("duckduckgo", "tavily", "none")

_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class WebSearchResult:
    """Normalized web search result returned for CRAG fallback."""

    title: str
    url: str
    snippet: str
    provider: str

    def to_dict(self) -> dict[str, str]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


class _DuckDuckGoHTMLParser(HTMLParser):
    """Minimal HTML parser for DuckDuckGo's non-JS HTML search results."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_title_link = False
        self._in_snippet = False
        self._current_title: list[str] = []
        self._current_url: str = ""
        self._current_snippet: list[str] = []

    @staticmethod
    def _has_class(attrs: list[tuple[str, str | None]], target: str) -> bool:
        for name, value in attrs:
            if name == "class" and value:
                if target in value.split():
                    return True
        return False

    @staticmethod
    def _get_attr(attrs: list[tuple[str, str | None]], key: str) -> str:
        for name, value in attrs:
            if name == key and value is not None:
                return value
        return ""

    @staticmethod
    def _clean_ddg_url(href: str) -> str:
        if href.startswith("//"):
            href = f"https:{href}"
        parsed = urllib.parse.urlparse(href)
        if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
            qs = urllib.parse.parse_qs(parsed.query)
            uddg = qs.get("uddg")
            if uddg:
                return uddg[0]
        return href

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a" and self._has_class(attrs, "result__a"):
            self._in_title_link = True
            self._current_title = []
            self._current_url = self._clean_ddg_url(self._get_attr(attrs, "href"))
        elif tag in {"a", "div", "span"} and self._has_class(attrs, "result__snippet"):
            self._in_snippet = True
            self._current_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title_link:
            self._in_title_link = False
        elif self._in_snippet and tag in {"a", "div", "span"}:
            self._in_snippet = False
            title = " ".join("".join(self._current_title).split())
            snippet = " ".join("".join(self._current_snippet).split())
            url = self._current_url.strip()
            if title and url:
                self.results.append({"title": title, "url": url, "snippet": snippet})
            self._current_title = []
            self._current_url = ""
            self._current_snippet = []

    def handle_data(self, data: str) -> None:
        if self._in_title_link:
            self._current_title.append(data)
        elif self._in_snippet:
            self._current_snippet.append(data)


def parse_duckduckgo_html(html: str, *, max_results: int = 3) -> list[WebSearchResult]:
    """Parse DuckDuckGo HTML search page into WebSearchResult items."""
    parser = _DuckDuckGoHTMLParser()
    parser.feed(html)
    parser.close()
    items: list[WebSearchResult] = []
    for row in parser.results[: max(1, max_results)]:
        items.append(
            WebSearchResult(
                title=row["title"],
                url=row["url"],
                snippet=row["snippet"] or row["title"],
                provider="duckduckgo",
            )
        )
    return items


def _search_duckduckgo(
    query: str,
    *,
    max_results: int = 3,
    timeout: int = 15,
) -> tuple[list[WebSearchResult], str | None]:
    encoded = urllib.parse.urlencode({"q": query})
    url = f"https://html.duckduckgo.com/html/?{encoded}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return [], f"[!] DuckDuckGo web search returned HTTP {exc.code}."
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return [], f"[!] DuckDuckGo web search failed ({exc})."

    lowered = html.lower()
    if "anomaly-modal" in lowered or "please complete the following challenge" in lowered:
        return [], "[!] DuckDuckGo web search was rate-limited / challenged."

    return parse_duckduckgo_html(html, max_results=max_results), None


def _search_tavily(
    query: str,
    *,
    api_key: str | None,
    max_results: int = 3,
    timeout: int = 15,
) -> tuple[list[WebSearchResult], str | None]:
    cleaned_key = api_key.strip() if isinstance(api_key, str) else ""
    if not cleaned_key:
        return (
            [],
            "[!] Missing Tavily API key. Set 'corrective.web_search_api_key' or TAVILY_API_KEY.",
        )

    payload: dict[str, Any] = {
        "api_key": cleaned_key,
        "query": query,
        "max_results": max(1, max_results),
        "search_depth": "basic",
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw_body = exc.read().decode("utf-8", errors="replace").strip()
        return [], f"[!] Tavily web search returned HTTP {exc.code}: {raw_body or exc.reason}"
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return [], f"[!] Tavily web search failed ({exc})."

    results: list[WebSearchResult] = []
    for item in (data.get("results") or [])[: max(1, max_results)]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        url = str(item.get("url", "")).strip()
        snippet = str(item.get("content", "")).strip()
        if title and url:
            results.append(
                WebSearchResult(
                    title=title,
                    url=url,
                    snippet=snippet or title,
                    provider="tavily",
                )
            )
    return results, None


def search_web(
    query: str,
    *,
    provider: str = "duckduckgo",
    max_results: int = 3,
    api_key: str | None = None,
    timeout: int = 15,
) -> tuple[list[WebSearchResult], str | None]:
    """Run a web search query using the configured provider; never raises on HTTP errors."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return [], "Web search query must not be empty."

    normalized = provider.strip().lower()
    if normalized not in VALID_WEB_SEARCH_PROVIDERS:
        raise ValueError(
            f"Unsupported web search provider '{provider}'. "
            f"Choose from {VALID_WEB_SEARCH_PROVIDERS}."
        )
    if normalized == "none":
        return [], None
    if normalized == "tavily":
        return _search_tavily(
            cleaned_query,
            api_key=api_key,
            max_results=max_results,
            timeout=timeout,
        )
    return _search_duckduckgo(
        cleaned_query,
        max_results=max_results,
        timeout=timeout,
    )
