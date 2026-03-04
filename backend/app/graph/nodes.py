from __future__ import annotations

from typing import Awaitable, Callable

from app.agents.analyst import run_analyst
from app.agents.fact_checker import run_fact_checker
from app.agents.orchestrator import run_orchestrator
from app.agents.researcher import run_researcher
from app.agents.writer import run_writer
from app.graph.state import ResearchState
from app.utils.logger import logger


async def _run_agent_safely(
    name: str,
    func: Callable[[ResearchState], Awaitable[ResearchState]],
    state: ResearchState,
) -> ResearchState:
    """
    Helper to execute an agent, catching and recording unexpected errors
    directly on the shared ResearchState.
    """
    try:
        return await func(state)
    except Exception as exc:  # noqa: BLE001
        logger.error("agent_unhandled_exception", agent=name, error=str(exc))
        state["error"] = f"Unhandled error in {name} agent."
        state["status"] = "failed"
        return state


async def orchestrator_node(state: ResearchState) -> ResearchState:
    return await _run_agent_safely("orchestrator", run_orchestrator, state)


async def researcher_node(state: ResearchState) -> ResearchState:
    return await _run_agent_safely("researcher", run_researcher, state)


async def analyst_node(state: ResearchState) -> ResearchState:
    return await _run_agent_safely("analyst", run_analyst, state)


async def writer_node(state: ResearchState) -> ResearchState:
    return await _run_agent_safely("writer", run_writer, state)


async def fact_checker_node(state: ResearchState) -> ResearchState:
    return await _run_agent_safely("fact_checker", run_fact_checker, state)

