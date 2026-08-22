"""Orchestration for search, reading, writing, and review."""

from collections.abc import Callable
from typing import TypedDict

from src.agents.agents import build_critic_chain, build_writer_chain
from src.tools.tools import scrape_url, search_web

MAX_RESEARCH_CHARS = 12_000


class ResearchSource(TypedDict):
    title: str
    url: str
    snippet: str
    content: str
    error: str | None


class ResearchState(TypedDict):
    topic: str
    sources: list[ResearchSource]
    report: str
    feedback: str


def collect_sources(
    topic: str,
    max_sources: int = 3,
    *,
    search: Callable[[str, int], list[dict[str, str]]] = search_web,
    scrape: Callable[[str], str] = scrape_url,
) -> list[ResearchSource]:
    """Search for a topic and read up to ``max_sources`` results."""
    if not topic.strip():
        raise ValueError("Topic cannot be empty")
    if max_sources < 1:
        raise ValueError("max_sources must be at least 1")

    sources: list[ResearchSource] = []
    for result in search(topic, max_sources):
        source: ResearchSource = {
            "title": result["title"],
            "url": result["url"],
            "snippet": result["snippet"],
            "content": "",
            "error": None,
        }
        try:
            source["content"] = scrape(source["url"])
        # A bad page or extractor must not discard the remaining search results.
        except Exception as exc:  # noqa: BLE001
            source["error"] = str(exc)
        sources.append(source)
    return sources


def format_research(sources: list[ResearchSource]) -> str:
    """Format structured sources into evidence for the writer chain."""
    sections = []
    per_source_limit = max(1, MAX_RESEARCH_CHARS // max(1, len(sources)))
    for index, source in enumerate(sources, start=1):
        content = (source["content"] or source["snippet"])[:per_source_limit]
        status = f"Extraction error: {source['error']}\n" if source["error"] else ""
        sections.append(
            f"SOURCE {index}\nTitle: {source['title']}\nURL: {source['url']}\n"
            f"{status}Evidence: {content}"
        )
    return "\n\n".join(sections)


def run_research_pipeline(topic: str, max_sources: int = 3) -> ResearchState:
    """Run the complete pipeline and return every stage's structured state."""
    print("[1/3] Searching for and reading sources...")
    sources = collect_sources(topic, max_sources)
    if not sources:
        raise RuntimeError("The search returned no usable results")

    print(f"[2/3] Writing report from {len(sources)} source(s)...")
    research = format_research(sources)
    report = build_writer_chain().invoke({"topic": topic, "research": research})

    print("[3/3] Reviewing report...")
    feedback = build_critic_chain().invoke({"report": report, "research": research})

    print("\nREPORT\n")
    print(report)
    print("\nEDITORIAL REVIEW\n")
    print(feedback)
    return {"topic": topic, "sources": sources, "report": report, "feedback": feedback}
