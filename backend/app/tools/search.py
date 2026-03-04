from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from tavily import TavilyClient

from app.config import settings
from app.utils.logger import logger


async def _tavily_search_once(
    client: TavilyClient, query: str, max_results: int
) -> List[Dict[str, Any]]:
    """
    Execute a single Tavily search call in a thread to avoid blocking the event loop.
    """

    def _run() -> List[Dict[str, Any]]:
        return client.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
            include_raw_content=True,
        )

    return await asyncio.to_thread(_run)


async def search_web(query: str, max_results: int | None = None) -> List[Dict[str, Any]]:
    """
    Search the web using Tavily and return a normalized list of results.

    Each result has the shape:
    {
        "url": str,
        "title": str,
        "content": str,
        "score": float | None,
        "published_date": str | None,
    }

    On error, the call is retried once. If it fails again, an empty
    list is returned and a warning is logged.
    """
    api_key = settings.search.TAVILY_API_KEY
    default_max = settings.search.MAX_SEARCH_RESULTS
    limit = max_results or default_max

    client = TavilyClient(api_key=api_key)

    for attempt in range(2):  # initial try + one retry
        try:
            raw_results = await _tavily_search_once(client, query=query, max_results=limit)
        except Exception as exc:
            logger.warning(
                "tavily_search_error",
                query=query,
                attempt=attempt + 1,
                error=str(exc),
            )
            if attempt == 1:
                # Give up after retry, return empty list.
                return []
        else:
            normalized: List[Dict[str, Any]] = []
            for item in raw_results or []:
                normalized.append(
                    {
                        "url": item.get("url"),
                        "title": item.get("title"),
                        "content": item.get("content") or item.get("raw_content"),
                        "score": item.get("score"),
                        "published_date": item.get("published_date"),
                    }
                )
            return normalized

    # Fallback — should not normally reach here due to the early returns above.
    return []