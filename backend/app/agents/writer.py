from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List

from groq import RateLimitError
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import settings
from app.graph.state import ResearchState
from app.utils.logger import logger


llm = ChatGroq(
    model=settings.groq.GROQ_WRITER_MODEL,
    groq_api_key=settings.groq.GROQ_API_KEY,
    temperature=0.6,
    max_tokens=settings.groq.GROQ_MAX_TOKENS,
)

fallback_llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=settings.gemini.GOOGLE_API_KEY,
    convert_system_message_to_human=True,
)


def _build_sources_block(search_results: List[Dict[str, Any]]) -> str:
    """
    Build a textual block describing sources as [Source N] to guide citation usage.
    """
    if not search_results:
        return "No sources available."

    lines: List[str] = []
    for idx, item in enumerate(search_results, start=1):
        url = item.get("url") or ""
        title = item.get("title") or ""
        snippet = (item.get("content") or "")[:400]
        lines.append(
            f"[Source {idx}] TITLE: {title}\n"
            f"URL: {url}\n"
            f"SNIPPET: {snippet}\n"
        )
    return "\n".join(lines)


def _build_writer_prompt(state: ResearchState) -> str:
    query = state.get("query", "")
    analysis: Dict[str, Any] = state.get("analysis") or {}
    search_results: List[Dict[str, Any]] = state.get("search_results") or []
    research_id = state.get("research_id", "")
    created_at = state.get("created_at") or datetime.now(timezone.utc).isoformat()
    confidence_score = float(state.get("confidence_score") or 0.0)
    confidence_percent = max(0.0, min(confidence_score * 100.0, 100.0))

    research_title = query.strip() or "Research Report"
    sources_block = _build_sources_block(search_results)

    return (
        "You are the Writer Agent in an autonomous research system.\n"
        "Using the provided analysis and sources, write a professional, "
        "well-structured Markdown research report.\n\n"
        "Requirements:\n"
        "- Length: target 800–1500 words.\n"
        "- Tone: professional, concise, and evidence-based.\n"
        "- Every important factual statement must reference one or more [Source N] "
        "markers inline, where N corresponds to the numbered source list.\n"
        "- Follow EXACTLY this Markdown structure:\n\n"
        "# [Research Title]\n"
        "**Research ID:** {id} | **Generated:** {timestamp} | **Confidence:** {score}%\n"
        "## Executive Summary\n"
        "## Key Findings\n"
        "## Detailed Analysis\n"
        "## Data & Statistics\n"
        "## Contradictions & Uncertainties\n"
        "## Recommendations\n"
        "## Methodology\n"
        "## Sources & Citations\n\n"
        "Fill in each section with rich, well-organized content. "
        "Use bullet points and subheadings where helpful, but do not invent data "
        "that is not supported by the sources.\n\n"
        "USER QUERY:\n"
        f"{query}\n\n"
        "STRUCTURED ANALYSIS (for your reference):\n"
        f"{analysis}\n\n"
        "SOURCES (use [Source N] markers when citing):\n"
        f"{sources_block}\n\n"
        "Now write the full Markdown report. Start immediately with the '# ' title line, "
        "replacing placeholders as follows:\n"
        f"- [Research Title] -> {research_title}\n"
        f"- {{id}} -> {research_id}\n"
        f"- {{timestamp}} -> {created_at}\n"
        f"- {{score}} -> {confidence_percent:.1f}\n"
    )


async def run_writer(state: ResearchState) -> ResearchState:
    """
    Writer Agent:
    - Consumes analysis, search_results, and query from the state.
    - Produces a professional Markdown report with a fixed section structure.
    - Attempts to use Groq Mixtral first, with Gemini 2.0 Flash as a fallback.
    - Records which model was actually used in agent_logs and stores the report
      in state['draft_report'].
    """
    prompt = _build_writer_prompt(state)
    start_ms = int(time.monotonic() * 1000)

    draft_report = ""
    model_used = settings.groq.GROQ_WRITER_MODEL
    status = "success"

    try:
        try:
            response = await llm.ainvoke(prompt)
            draft_report = (
                response.content if hasattr(response, "content") else str(response)
            )
        except RateLimitError as exc:
            logger.warning(
                "writer_groq_rate_limited",
                model=settings.groq.GROQ_WRITER_MODEL,
                error=str(exc),
            )
            # Fallback to Gemini 2.0 Flash.
            model_used = "gemini-2.0-flash"
            response = await fallback_llm.ainvoke(prompt)
            draft_report = (
                response.content if hasattr(response, "content") else str(response)
            )
    except Exception as exc:  # noqa: BLE001
        logger.error("writer_unexpected_error", error=str(exc))
        status = "failed"
        state["error"] = "Unexpected error in writer agent."

    if draft_report:
        state["draft_report"] = draft_report

    duration_ms = int(time.monotonic() * 1000) - start_ms
    agent_logs = state.get("agent_logs") or []
    agent_logs.append(
        {
            "agent_name": "writer",
            "model_used": model_used,
            "action": "generate_report",
            "timestamp": "",
            "duration_ms": duration_ms,
            "status": status,
        }
    )
    state["agent_logs"] = agent_logs

    return state

