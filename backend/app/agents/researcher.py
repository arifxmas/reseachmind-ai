from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import Any, Dict, List

from groq import RateLimitError
from langchain_groq import ChatGroq

from app.config import settings
from app.graph.state import ResearchState
from app.tools.scraper import scrape_url
from app.tools.search import search_web
from app.utils.logger import logger


llm = ChatGroq(
    model=settings.groq.GROQ_RESEARCHER_MODEL,
    groq_api_key=settings.groq.GROQ_API_KEY,
    temperature=settings.groq.GROQ_TEMPERATURE,
    max_tokens=settings.groq.GROQ_MAX_TOKENS,
)


async def _gather_search_results(sub_tasks: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Run Tavily search for all sub-tasks in parallel.
    """

    async def _search_single(sub_task: str) -> tuple[str, List[Dict[str, Any]]]:
        results = await search_web(sub_task, max_results=settings.search.MAX_SEARCH_RESULTS)
        return sub_task, results

    tasks = [_search_single(st) for st in sub_tasks]
    results: Dict[str, List[Dict[str, Any]]] = {}
    for sub_task, res in await asyncio.gather(*tasks):
        results[sub_task] = res
    return results


async def _enrich_with_content(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    For each result, fetch full page content (top 3 by score) using the scraper.
    """
    # Sort by score descending, defaulting to 0 if missing.
    sorted_results = sorted(
        results,
        key=lambda r: float(r.get("score") or 0.0),
        reverse=True,
    )
    top_for_scrape = sorted_results[:3]

    async def _scrape(result: Dict[str, Any]) -> None:
        url = result.get("url") or ""
        if not url:
            return
        full_content = await scrape_url(url)
        if full_content:
            result["content"] = full_content

    await asyncio.gather(*[_scrape(r) for r in top_for_scrape])
    return results


def _hash_url(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def _deduplicate_results(
    per_subtask_results: Dict[str, List[Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    """
    Deduplicate results across all sub-tasks by URL, keeping the highest score.
    """
    seen: Dict[str, Dict[str, Any]] = {}
    for sub_task_id, results in per_subtask_results.items():
        for r in results:
            url = r.get("url")
            if not url:
                continue
            url_key = _hash_url(url)
            score = float(r.get("score") or 0.0)
            existing = seen.get(url_key)
            if existing is None or score > float(existing.get("relevance_score") or 0.0):
                seen[url_key] = {
                    "url": url,
                    "title": r.get("title") or "",
                    "content": r.get("content") or "",
                    "relevance_score": score,
                    "sub_task_id": sub_task_id,
                }
    return list(seen.values())


async def _rank_results_with_llm(
    sub_task: str, results: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Use the Groq LLM to rank and select the most relevant results for a sub-task.
    """
    if not results:
        return []

    prompt = (
        "You are a research assistant. Given a research sub-task and a list of web "
        "results, rank and select the most relevant items.\n\n"
        "Return ONLY JSON in this format:\n"
        '{\n'
        '  "selected_indices": [0, 1, ...]\n'
        "}\n\n"
        f"SUB_TASK:\n{sub_task}\n\n"
        "RESULTS (index, title, snippet):\n"
    )

    for idx, r in enumerate(results):
        prompt += f"- [{idx}] {r.get('title')}: {str(r.get('content') or '')[:300]}\n"

    prompt += "\nRespond now with the JSON only."

    for attempt in range(2):  # initial + one retry on RateLimitError
        try:
            resp = await llm.ainvoke(prompt)
            text = resp.content if hasattr(resp, "content") else str(resp)
            text = text.strip()
            if text.startswith("```"):
                lines = text.splitlines()
                if lines:
                    lines = lines[1:]
                if lines and lines[-1].strip().startswith("```"):
                    lines = lines[:-1]
                text = "\n".join(lines).strip()

            data = json.loads(text)
            indices = data.get("selected_indices") or []
            if not isinstance(indices, list):
                indices = []
            selected: List[Dict[str, Any]] = []
            for i in indices:
                try:
                    idx = int(i)
                except (TypeError, ValueError):
                    continue
                if 0 <= idx < len(results):
                    selected.append(results[idx])
            # Fallback to original results if LLM gave nothing useful.
            return selected or results
        except RateLimitError as exc:
            logger.warning(
                "researcher_rate_limit",
                sub_task=sub_task,
                attempt=attempt + 1,
                error=str(exc),
            )
            if attempt == 0:
                await asyncio.sleep(60)
                continue
            break
        except Exception as exc:  # noqa: BLE001
            logger.error("researcher_llm_error", sub_task=sub_task, error=str(exc))
            break

    return results


async def run_researcher(state: ResearchState) -> ResearchState:
    """
    Researcher Agent:
    - For each sub-task, performs Tavily search.
    - Enriches top results with scraped content.
    - Filters out low-scoring results.
    - Uses Groq Llama 3.3 70B to rank/select most relevant results per sub-task.
    - Appends normalized results into state['search_results'].
    """
    sub_tasks: List[str] = state.get("sub_tasks") or []
    if not sub_tasks:
        logger.warning("researcher_no_subtasks")
        return state

    start_ms = int(time.monotonic() * 1000)

    try:
        # 1) Search all sub-tasks in parallel.
        per_subtask_results = await _gather_search_results(sub_tasks)

        # 2) For each sub-task, enrich and rank results.
        for sub_task_id, results in per_subtask_results.items():
            # Filter by score >= 0.5 first.
            filtered = [
                r for r in results if float(r.get("score") or 0.0) >= 0.5
            ]
            if not filtered:
                continue

            await _enrich_with_content(filtered)
            ranked = await _rank_results_with_llm(sub_task_id, filtered)
            per_subtask_results[sub_task_id] = ranked

        # 3) Deduplicate across sub-tasks and normalize.
        deduped = _deduplicate_results(per_subtask_results)

        search_results = state.get("search_results") or []
        search_results.extend(deduped)
        state["search_results"] = search_results

        status = "success"
    except Exception as exc:  # noqa: BLE001
        logger.error("researcher_unexpected_error", error=str(exc))
        state["error"] = "Unexpected error in researcher agent."
        status = "failed"

    duration_ms = int(time.monotonic() * 1000) - start_ms
    agent_logs = state.get("agent_logs") or []
    agent_logs.append(
        {
            "agent_name": "researcher",
            "model_used": settings.groq.GROQ_RESEARCHER_MODEL,
            "action": "web_research",
            "timestamp": "",
            "duration_ms": duration_ms,
            "status": status,
        }
    )
    state["agent_logs"] = agent_logs

    return state

