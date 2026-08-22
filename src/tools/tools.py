"""Web search and article extraction utilities."""

import re

import requests
import trafilatura
from bs4 import BeautifulSoup
from ddgs import DDGS
from readability import Document

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"
)
MAX_CONTENT_CHARS = 8_000


def search_web(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Return normalized web search results with title, URL, and snippet."""
    if not query.strip():
        raise ValueError("Search query cannot be empty")

    raw_results = DDGS().text(query, max_results=max_results)
    results: list[dict[str, str]] = []
    for item in raw_results:
        url = str(item.get("href") or item.get("url") or "").strip()
        if not url:
            continue
        results.append(
            {
                "title": str(item.get("title") or "Untitled").strip(),
                "url": url,
                "snippet": str(item.get("body") or item.get("snippet") or "").strip(),
            }
        )
    return results


def scrape_url(url: str) -> str:
    """Fetch a web page and extract its main readable text."""
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"Unsupported URL: {url}")

    response = requests.get(
        url,
        headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
        timeout=15,
    )
    response.raise_for_status()
    html = response.text

    extracted = trafilatura.extract(html, include_comments=False, include_tables=False)
    if not extracted or len(extracted.strip()) < 200:
        extracted = _soup_text(Document(html).summary())
    if not extracted or len(extracted.strip()) < 200:
        extracted = _soup_text(html)

    cleaned = re.sub(r"\s+", " ", extracted or "").strip()
    if not cleaned:
        raise ValueError("No meaningful text could be extracted")
    return cleaned[:MAX_CONTENT_CHARS]


def _soup_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)
