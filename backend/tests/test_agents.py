from __future__ import annotations

from typing import Any, Dict, List

import pytest
from unittest.mock import AsyncMock, patch

from app.agents.analyst import run_analyst
from app.agents.fact_checker import run_fact_checker
from app.agents.orchestrator import run_orchestrator
from app.agents.researcher import run_researcher
from app.agents.writer import run_writer
from app.graph.state import ResearchState


pytestmark = pytest.mark.asyncio


def _base_state() -> ResearchState:
  return {
      "query": "Test research query about AI agents and workflows.",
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
      "created_at": "2026-01-01T00:00:00Z",
      "research_id": "test-id",
  }


async def test_orchestrator_returns_subtasks() -> None:
  fake_response = AsyncMock()
  fake_response.content = """
  {
    "sub_tasks": [
      "Task 1",
      "Task 2",
      "Task 3"
    ],
    "research_strategy": "Test strategy",
    "estimated_complexity": "medium"
  }
  """

  with patch("app.agents.orchestrator.llm", new=AsyncMock()) as mock_llm:
    mock_llm.ainvoke.return_value = fake_response

    state = _base_state()
    updated = await run_orchestrator(state)

  assert "sub_tasks" in updated
  assert 3 <= len(updated["sub_tasks"]) <= 5


async def test_researcher_calls_tavily() -> None:
  mock_results: List[Dict[str, Any]] = [
      {
          "url": "https://example.com/1",
          "title": "Example 1",
          "content": "Example content 1",
          "score": 0.9,
          "published_date": "2026-01-01",
      },
      {
          "url": "https://example.com/2",
          "title": "Example 2",
          "content": "Example content 2",
          "score": 0.8,
          "published_date": "2026-01-02",
      },
  ]

  with patch("app.agents.researcher.search_web", new=AsyncMock(return_value=mock_results)):
    fake_llm_resp = AsyncMock()
    fake_llm_resp.content = '{"selected_indices": [0, 1]}'
    with patch("app.agents.researcher.llm", new=AsyncMock()) as mock_llm:
      mock_llm.ainvoke.return_value = fake_llm_resp

      state = _base_state()
      state["sub_tasks"] = ["Task A", "Task B"]
      updated = await run_researcher(state)

  assert updated["search_results"]
  assert all("url" in r for r in updated["search_results"])


async def test_analyst_extracts_findings() -> None:
  fake_output = {
      "key_findings": ["Finding 1"],
      "themes": ["Theme"],
      "contradictions": [],
      "data_points": ["Data point"],
      "confidence_per_finding": {"Finding 1": 0.9},
  }

  with patch("app.agents.analyst.llm.with_structured_output") as mock_structured:
    mock_instance = AsyncMock()
    mock_instance.ainvoke.return_value = AsyncMock(
        model_dump=AsyncMock(return_value=fake_output)
    )
    mock_structured.return_value = mock_instance

    state = _base_state()
    state["search_results"] = [
        {"url": "https://example.com", "title": "Example", "content": "Some content"}
    ]
    updated = await run_analyst(state)

  assert updated["analysis"]["key_findings"]


async def test_writer_produces_markdown() -> None:
  markdown = """# Title
**Research ID:** id | **Generated:** now | **Confidence:** 90%
## Executive Summary
## Key Findings
## Detailed Analysis
## Data & Statistics
## Contradictions & Uncertainties
## Recommendations
## Methodology
## Sources & Citations
"""

  fake_resp = AsyncMock()
  fake_resp.content = markdown

  with patch("app.agents.writer.llm", new=AsyncMock()) as mock_llm:
    mock_llm.ainvoke.return_value = fake_resp

    state = _base_state()
    state["analysis"] = {"key_findings": ["Finding 1"]}
    updated = await run_writer(state)

  draft = updated.get("draft_report", "")
  for header in [
      "# ",
      "## Executive Summary",
      "## Key Findings",
      "## Detailed Analysis",
      "## Data & Statistics",
      "## Contradictions & Uncertainties",
      "## Recommendations",
      "## Methodology",
      "## Sources & Citations",
  ]:
    assert header in draft


async def test_fact_checker_scores_between_0_and_1() -> None:
  fake_json = """
  {
    "claims": [
      {"text": "Claim 1", "label": "VERIFIED", "confidence": 0.9},
      {"text": "Claim 2", "label": "UNVERIFIED", "confidence": 0.3}
    ]
  }
  """
  fake_resp = AsyncMock()
  fake_resp.content = fake_json

  with patch("app.agents.fact_checker.llm", new=AsyncMock()) as mock_llm:
    mock_llm.ainvoke.return_value = fake_resp

    state = _base_state()
    state["draft_report"] = "Claim 1 is true. Claim 2 might be true."
    updated = await run_fact_checker(state)

  score = updated["confidence_score"]
  assert 0.0 <= score <= 1.0

