from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict

from google.api_core.exceptions import ResourceExhausted
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable

from app.config import settings
from app.graph.state import ResearchState
from app.utils.logger import logger


llm = ChatGoogleGenerativeAI(
    model=settings.gemini.GEMINI_ORCHESTRATOR_MODEL,
    google_api_key=settings.gemini.GOOGLE_API_KEY,
    temperature=settings.gemini.GEMINI_TEMPERATURE,
    convert_system_message_to_human=True,
)


ORCHESTRATOR_SYSTEM_PROMPT = (
    "You are the Orchestrator Agent in an autonomous research system called "
    "ResearchMind AI. Your job is to decompose a user's research query into a "
    "small set of focused, web-searchable sub-tasks and to outline a concise "
    "research strategy.\n\n"
    "Respond ONLY as a compact JSON object with this exact schema:\n"
    '{\n'
    '  "sub_tasks": [\n'
    '    "string - a specific, searchable sub-task",\n'
    '    "... 3 to 5 items total ..."\n'
    "  ],\n"
    '  "research_strategy": "string - 2-4 sentences describing how to approach the research",\n'
    '  "estimated_complexity": "low|medium|high"\n'
    "}\n\n"
    "- Do NOT include any explanation outside of the JSON.\n"
    "- Sub-tasks should be non-overlapping, concrete, and oriented around web search."
)


def _build_orchestrator_prompt(query: str) -> str:
    return (
        f"{ORCHESTRATOR_SYSTEM_PROMPT}\n\n"
        f"USER_QUERY:\n{query}\n\n"
        "Produce your JSON response now."
    )


def _parse_orchestrator_response(raw_text: str) -> Dict[str, Any]:
    """
    Parse the LLM response into a dict with keys:
    - sub_tasks: list[str]
    - research_strategy: str
    - estimated_complexity: str
    """
    raw_text = raw_text.strip()

    # Some models may wrap JSON in code fences; strip them if present.
    if raw_text.startswith("```"):
        # Remove first fence line and any trailing fence.
        lines = raw_text.splitlines()
        # Drop the first line (``` or ```json) and any trailing ``` line.
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw_text = "\n".join(lines).strip()

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        # Fallback: return a minimal structure so the workflow can continue.
        return {
            "sub_tasks": [],
            "research_strategy": "",
            "estimated_complexity": "medium",
        }

    sub_tasks = data.get("sub_tasks") or []
    if not isinstance(sub_tasks, list):
        sub_tasks = []

    research_strategy = data.get("research_strategy") or ""
    estimated_complexity = data.get("estimated_complexity") or "medium"

    return {
        "sub_tasks": [str(t).strip() for t in sub_tasks if str(t).strip()],
        "research_strategy": str(research_strategy),
        "estimated_complexity": str(estimated_complexity),
    }


@traceable(name="orchestrator.run")
async def run_orchestrator(state: ResearchState) -> ResearchState:
    """
    Use Gemini 2.0 Flash to decompose a research query into sub-tasks and
    enrich the shared ResearchState.
    """
    query = state.get("query", "").strip()
    if not query:
        logger.warning("orchestrator_missing_query")
        state["error"] = "Missing query for orchestrator."
        state["status"] = "failed"
        return state

    state["status"] = "running"

    prompt = _build_orchestrator_prompt(query)
    start_ms = int(time.monotonic() * 1000)

    def _duration_since(start: int) -> int:
        return int(time.monotonic() * 1000) - start

    for attempt in range(2):  # initial try + one retry on ResourceExhausted
        try:
            response = await llm.ainvoke(prompt)
            text = response.content if hasattr(response, "content") else str(response)
            parsed = _parse_orchestrator_response(text)

            state["sub_tasks"] = parsed.get("sub_tasks", [])
            # We might store strategy/complexity later as part of analysis metadata.
            duration_ms = _duration_since(start_ms)

            agent_logs = state.get("agent_logs") or []
            agent_logs.append(
                {
                    "agent_name": "orchestrator",
                    "model_used": settings.gemini.GEMINI_ORCHESTRATOR_MODEL,
                    "action": "decompose_query",
                    "timestamp": "",  # to be filled by higher-level workflow if needed
                    "duration_ms": duration_ms,
                    "status": "success",
                }
            )
            state["agent_logs"] = agent_logs

            return state

        except ResourceExhausted as exc:
            logger.warning(
                "orchestrator_resource_exhausted",
                error=str(exc),
                attempt=attempt + 1,
            )
            if attempt == 0:
                # Wait 60 seconds before a single retry.
                await asyncio.sleep(60)  # type: ignore[name-defined]
                continue
            state["error"] = "Orchestrator API quota exhausted."
            break
        except Exception as exc:  # noqa: BLE001
            logger.error("orchestrator_unexpected_error", error=str(exc))
            state["error"] = "Unexpected error in orchestrator."
            break

    # If we reach here, orchestrator failed.
    duration_ms = int(time.monotonic() * 1000) - start_ms
    agent_logs = state.get("agent_logs") or []
    agent_logs.append(
        {
            "agent_name": "orchestrator",
            "model_used": settings.gemini.GEMINI_ORCHESTRATOR_MODEL,
            "action": "decompose_query",
            "timestamp": "",
            "duration_ms": duration_ms,
            "status": "failed",
        }
    )
    state["agent_logs"] = agent_logs
    state["status"] = "failed"
    return state

