from __future__ import annotations

from typing import Optional

import httpx
from bs4 import BeautifulSoup

from app.utils.logger import logger


async def scrape_url(url: str) -> str:
    """
    Fetch the given URL and return the first 2000 characters of cleaned text content.

    - Uses httpx with a 10 second timeout.
    - Parses HTML with BeautifulSoup, removing script and style tags.
    - Returns an empty string on any error without raising.
    """
    if not url:
        return ""

    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        logger.warning("scrape_url_http_error", url=url, error=str(exc))
        return ""

    content_type: Optional[str] = response.headers.get("content-type", "")
    if "text/html" not in content_type:
        # For non-HTML responses, just return a truncated text body if available.
        text = response.text.strip()
        return text[:2000]

    try:
        soup = BeautifulSoup(response.text, "html.parser")

        # Remove non-content tags.
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        # Get visible text, normalize whitespace.
        text = soup.get_text(separator=" ", strip=True)
        cleaned = " ".join(text.split())
        return cleaned[:2000]
    except Exception as exc:  # noqa: BLE001
        logger.warning("scrape_url_parse_error", url=url, error=str(exc))
        return ""

