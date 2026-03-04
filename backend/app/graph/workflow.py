from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from app.config import settings
from app.graph.nodes import (
    analyst_node,
    fact_checker_node,
    orchestrator_node,
    researcher_node,
    writer_node,
)
from app.graph.state import ResearchState

import os

# Configure LangSmith environment variables from settings.
if settings.observability.LANGSMITH_API_KEY:
    os.environ["LANGSMITH_API_KEY"] = settings.observability.LANGSMITH_API_KEY
if settings.observability.LANGSMITH_PROJECT:
    os.environ["LANGSMITH_PROJECT"] = settings.observability.LANGSMITH_PROJECT
if settings.observability.LANGCHAIN_TRACING_V2 is not None:
    os.environ["LANGCHAIN_TRACING_V2"] = str(
        settings.observability.LANGCHAIN_TRACING_V2
    )


def _route_after_orchestrator(state: ResearchState) -> str:
    return "end" if state.get("error") else "continue"


def _route_after_researcher(state: ResearchState) -> str:
    results = state.get("search_results") or []
    if not results:
        state["error"] = "No sources found."
        return "end"
    return "continue"


def _route_after_fact_checker(state: ResearchState) -> str:
    """
    If confidence is low and we haven't retried yet, route back to researcher
    for a broader search. Otherwise, terminate.
    """
    confidence = float(state.get("confidence_score") or 0.0)
    retry_count = int(state.get("retry_count") or 0)
    if confidence < 0.4 and retry_count < 1:
        state["retry_count"] = retry_count + 1
        return "retry_research"
    return "end"


# Build the LangGraph state machine for the research workflow.
builder = StateGraph(ResearchState)

builder.add_node("orchestrator", orchestrator_node)
builder.add_node("researcher", researcher_node)
builder.add_node("analyst", analyst_node)
builder.add_node("writer", writer_node)
builder.add_node("fact_checker", fact_checker_node)

builder.set_entry_point("orchestrator")

# Main linear flow.
builder.add_edge("orchestrator", "researcher")
builder.add_edge("researcher", "analyst")
builder.add_edge("analyst", "writer")
builder.add_edge("writer", "fact_checker")
builder.add_edge("fact_checker", END)

# Conditional edges based on state.
builder.add_conditional_edges(
    "orchestrator",
    _route_after_orchestrator,
    {"continue": "researcher", "end": END},
)

builder.add_conditional_edges(
    "researcher",
    _route_after_researcher,
    {"continue": "analyst", "end": END},
)

builder.add_conditional_edges(
    "fact_checker",
    _route_after_fact_checker,
    {
        "retry_research": "researcher",
        "end": END,
    },
)

checkpointer = MemorySaver()

research_graph = builder.compile(checkpointer=checkpointer)


async def run_research_workflow(query: str, research_id: str) -> ResearchState:
    """
    Entry point for running the full research workflow for a single query.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    initial_state: ResearchState = {
        "query": query,
        "sub_tasks": [],
        "search_results": [],
        "analysis": {},
        "draft_report": "",
        "verified_report": "",
        "citations": [],
        "confidence_score": 0.0,
        "agent_logs": [],
        "error": None,
        "status": "pending",
        "created_at": now_iso,
        "research_id": research_id,
        "retry_count": 0,
    }

    result: Dict[str, Any] = await research_graph.ainvoke(
        initial_state,
        config={"configurable": {"thread_id": research_id}},
    )
    # LangGraph returns a mapping that is compatible with ResearchState.
    return result  # type: ignore[return-value]

