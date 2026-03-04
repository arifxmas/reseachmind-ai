from __future__ import annotations

import asyncio
import time
from typing import Dict, List

from google.api_core.exceptions import ResourceExhausted
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from app.config import settings
from app.graph.state import ResearchState
from app.utils.logger import logger


class AnalysisOutput(BaseModel):
    key_findings: List[str]
    themes: List[str]
    contradictions: List[str]
    data_points: List[str]
    confidence_per_finding: Dict[str, float]


llm = ChatGoogleGenerativeAI(
    model=settings.gemini.GEMINI_ANALYST_MODEL,
    google_api_key=settings.gemini.GOOGLE_API_KEY,
    temperature=settings.gemini.GEMINI_TEMPERATURE,
    convert_system_message_to_human=True,
)


SYSTEM_PROMPT = (
    "You are the Analyst Agent in an autonomous research system.\n"
    "Your task is to carefully read the provided sources and produce a structured "
    "analysis.\n\n"
    "Do not fabricate statistics. Only report what is directly in the provided "
    "sources. Mark uncertain findings with low confidence.\n\n"
    "Return your analysis using the exact schema you have been given."
)


def _build_sources_text(state: ResearchState) -> str:
    """
    Flatten search_results from the state into a single textual context block.
    """
    search_results = state.get("search_results") or []
    if not search_results:
        return "No search results were provided."

    chunks: List[str] = []
    for idx, item in enumerate(search_results, start=1):
        url = item.get("url", "")
        title = item.get("title", "")
        content = item.get("content", "")
        relevance = item.get("relevance_score", "")
        chunks.append(
            f"[SOURCE {idx}]\n"
            f"URL: {url}\n"
            f"TITLE: {title}\n"
            f"RELEVANCE: {relevance}\n"
            f"CONTENT:\n{content}\n"
        )
    return "\n\n".join(chunks)


async def run_analyst(state: ResearchState) -> ResearchState:
    """
    Analyst Agent:
    - Consumes all search_results in the state as context.
    - Uses Gemini 1.5 Flash with structured output to produce an AnalysisOutput.
    - Stores the result in state['analysis'] and logs execution metadata.
    """
    start_ms = int(time.monotonic() * 1000)
    status = "success"

    sources_text = _build_sources_text(state)

    structured_llm = llm.with_structured_output(AnalysisOutput)

    for attempt in range(2):  # initial + one retry on ResourceExhausted
        try:
            result: AnalysisOutput = await structured_llm.ainvoke(
                {
                    "system": SYSTEM_PROMPT,
                    "input": sources_text,
                }
            )
            state["analysis"] = result.model_dump()
            break
        except ResourceExhausted as exc:
            logger.warning(
                "analyst_resource_exhausted",
                attempt=attempt + 1,
                error=str(exc),
            )
            if attempt == 0:
                await asyncio.sleep(60)
                continue
            status = "failed"
            state["error"] = "Analyst API quota exhausted."
            break
        except Exception as exc:  # noqa: BLE001
            logger.error("analyst_unexpected_error", error=str(exc))
            status = "failed"
            state["error"] = "Unexpected error in analyst agent."
            break

    duration_ms = int(time.monotonic() * 1000) - start_ms
    agent_logs = state.get("agent_logs") or []
    agent_logs.append(
        {
            "agent_name": "analyst",
            "model_used": settings.gemini.GEMINI_ANALYST_MODEL,
            "action": "synthesize_findings",
            "timestamp": "",
            "duration_ms": duration_ms,
            "status": status,
        }
    )
    state["agent_logs"] = agent_logs

    return state

