"""
web_search tool
---------------
Uses DuckDuckGo (duckduckgo-search library) to return the top 5 web results
for a given query string.  Each result includes Title, URL, and Snippet.
"""

import logging
from typing import Optional

logger = logging.getLogger("mcp-server.tools.web_search")

# Maximum number of results to return
_MAX_RESULTS = 5
# Request timeout in seconds
_TIMEOUT = 10


def web_search(query: str, max_results: Optional[int] = None) -> str:
    """
    Search the web with DuckDuckGo and return the top results.

    Args:
        query:       The search string.
        max_results: Override for the number of results (capped at 5).

    Returns:
        A formatted string with up to 5 results, each containing:
            Title:   ...
            URL:     ...
            Snippet: ...
        Results are separated by a blank line.

    Raises:
        ValueError: If the query is empty.
        RuntimeError: If the DuckDuckGo search fails.
    """
    if not query or not query.strip():
        raise ValueError("The 'query' argument must be a non-empty string.")

    n = min(int(max_results or _MAX_RESULTS), _MAX_RESULTS)
    query = query.strip()

    logger.info("Performing web search: query=%r max_results=%d", query, n)

    try:
        from duckduckgo_search import DDGS  # local import keeps startup fast
    except ImportError as exc:
        raise RuntimeError(
            "duckduckgo-search is not installed. Run: pip install duckduckgo-search"
        ) from exc

    try:
        with DDGS() as ddgs:
            raw_results = list(
                ddgs.text(
                    query,
                    max_results=n,
                    safesearch="on",
                )
            )
    except Exception as exc:  # noqa: BLE001
        logger.error("DuckDuckGo search failed: %s", exc)
        raise RuntimeError(f"Web search failed: {exc}") from exc

    if not raw_results:
        logger.info("No results found for query: %r", query)
        return f"No results found for query: {query!r}"

    formatted_parts: list[str] = []
    for i, item in enumerate(raw_results[:n], start=1):
        title = item.get("title", "No title").strip()
        url = item.get("href", item.get("url", "No URL")).strip()
        snippet = item.get("body", item.get("snippet", "No description available.")).strip()

        formatted_parts.append(
            f"Result {i}:\n"
            f"Title:   {title}\n"
            f"URL:     {url}\n"
            f"Snippet: {snippet}"
        )

    result_text = "\n\n".join(formatted_parts)
    logger.info("Web search returned %d results for query: %r", len(formatted_parts), query)
    return result_text
