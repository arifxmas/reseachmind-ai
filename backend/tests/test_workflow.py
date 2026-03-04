from __future__ import annotations

from typing import Any, Dict

import pytest
from unittest.mock import AsyncMock, call, patch

from app.graph.workflow import run_research_workflow


pytestmark = pytest.mark.asyncio


async def test_full_workflow_runs() -> None:
    async def fake_orchestrator(state: Dict[str, Any]) -> Dict[str, Any]:
        state["sub_tasks"] = ["Task 1", "Task 2"]
        state["status"] = "running"
        return state

    async def fake_researcher(state: Dict[str, Any]) -> Dict[str, Any]:
        state["search_results"] = [
            {"url": "https://example.com", "title": "Example", "content": "Body", "relevance_score": 0.9, "sub_task_id": "Task 1"}
        ]
        return state

    async def fake_analyst(state: Dict[str, Any]) -> Dict[str, Any]:
        state["analysis"] = {"key_findings": ["Finding 1"]}
        return state

    async def fake_writer(state: Dict[str, Any]) -> Dict[str, Any]:
        state["draft_report"] = "# Title\n\nContent"
        return state

    async def fake_fact_checker(state: Dict[str, Any]) -> Dict[str, Any]:
        state["verified_report"] = "# Title\n\nVerified"
        state["confidence_score"] = 0.9
        state["status"] = "completed"
        return state

    with patch(
        "app.agents.orchestrator.run_orchestrator",
        new=fake_orchestrator,
    ), patch(
        "app.agents.researcher.run_researcher",
        new=fake_researcher,
    ), patch(
        "app.agents.analyst.run_analyst",
        new=fake_analyst,
    ), patch(
        "app.agents.writer.run_writer",
        new=fake_writer,
    ), patch(
        "app.agents.fact_checker.run_fact_checker",
        new=fake_fact_checker,
    ):
        state = await run_research_workflow("Test query", "workflow-test-1")

    assert state["status"] == "completed"
    assert state["verified_report"]
    assert state["confidence_score"] == 0.9


async def test_empty_search_results_ends_graph() -> None:
    async def fake_orchestrator(state: Dict[str, Any]) -> Dict[str, Any]:
        state["sub_tasks"] = ["Task 1"]
        return state

    async def fake_researcher(state: Dict[str, Any]) -> Dict[str, Any]:
        state["search_results"] = []
        return state

    with patch(
        "app.agents.orchestrator.run_orchestrator",
        new=fake_orchestrator,
    ), patch(
        "app.agents.researcher.run_researcher",
        new=fake_researcher,
    ):
        state = await run_research_workflow("Test query", "workflow-test-2")

    assert state.get("error") == "No sources found."


async def test_low_confidence_triggers_retry() -> None:
    async def fake_orchestrator(state: Dict[str, Any]) -> Dict[str, Any]:
        state["sub_tasks"] = ["Task 1"]
        return state

    researcher_mock = AsyncMock()

    async def researcher_side_effect(state: Dict[str, Any]) -> Dict[str, Any]:
        # Ensure there is at least one search result so flow proceeds to fact_checker.
        state.setdefault("search_results", []).append(
            {"url": "https://example.com", "title": "Example", "content": "Body", "relevance_score": 0.9, "sub_task_id": "Task 1"}
        )
        return state

    researcher_mock.side_effect = researcher_side_effect

    async def fake_analyst(state: Dict[str, Any]) -> Dict[str, Any]:
        state["analysis"] = {"key_findings": ["Finding 1"]}
        return state

    calls = {"count": 0}

    async def fact_checker_side_effect(state: Dict[str, Any]) -> Dict[str, Any]:
        # First call: low confidence, second call: high confidence
        if calls["count"] == 0:
            state["confidence_score"] = 0.3
        else:
            state["confidence_score"] = 0.9
            state["status"] = "completed"
        calls["count"] += 1
        return state

    fact_checker_mock = AsyncMock(side_effect=fact_checker_side_effect)

    with patch(
        "app.agents.orchestrator.run_orchestrator",
        new=fake_orchestrator,
    ), patch(
        "app.agents.researcher.run_researcher",
        new=researcher_mock,
    ), patch(
        "app.agents.analyst.run_analyst",
        new=fake_analyst,
    ), patch(
        "app.agents.fact_checker.run_fact_checker",
        new=fact_checker_mock,
    ):
        state = await run_research_workflow("Test query", "workflow-test-3")

    # Researcher should have been invoked twice: initial + retry.
    assert researcher_mock.await_count >= 2
    # Fact checker should also have been invoked twice.
    assert calls["count"] == 2
    assert state["confidence_score"] == 0.9
    assert state["status"] == "completed"

