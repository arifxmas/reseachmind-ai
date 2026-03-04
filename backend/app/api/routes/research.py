from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException, status
from fastapi.responses import Response

from app.database.queries import (
    create_research_job,
    get_research_job,
    update_research_job,
)
from app.graph.workflow import run_research_workflow
from app.models.research import (
    ResearchRequest,
    ResearchResponse,
    ResearchStatusResponse,
)
from app.utils.logger import logger


router = APIRouter(prefix="/research", tags=["research"])


def _estimate_duration_seconds(depth: str) -> int:
    if depth == "quick":
        return 30
    if depth == "deep":
        return 180
    return 90


async def _run_workflow_and_persist(job_id: str, payload: ResearchRequest) -> None:
    """
    Background task:
    - run the research workflow
    - persist final results to the database
    """
    try:
        state = await run_research_workflow(query=payload.query, research_id=job_id)

        status_value = state.get("status", "completed")
        report_markdown = state.get("verified_report") or state.get("draft_report") or ""
        confidence_score = float(state.get("confidence_score") or 0.0)
        agent_logs = state.get("agent_logs") or []
        error_message = state.get("error")

        report_json: Dict[str, Any] = {
            "query": state.get("query"),
            "analysis": state.get("analysis"),
            "draft_report": state.get("draft_report"),
            "verified_report": state.get("verified_report"),
            "citations": state.get("citations"),
            "confidence_score": confidence_score,
            "agent_logs": agent_logs,
        }

        await update_research_job(
            job_id=job_id,
            status=status_value,
            report_markdown=report_markdown,
            report_json=report_json,
            confidence_score=confidence_score,
            agent_logs=agent_logs,
            error_message=error_message,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("workflow_background_failed", job_id=job_id, error=str(exc))
        # Best-effort attempt to mark job as failed.
        try:
            await update_research_job(
                job_id=job_id,
                status="failed",
                report_markdown=None,
                report_json=None,
                confidence_score=None,
                agent_logs=None,
                error_message="Background workflow failed.",
            )
        except Exception:  # noqa: BLE001
            # Avoid raising from background task.
            logger.error("workflow_background_update_failed", job_id=job_id)


def _background_runner(job_id: str, payload: ResearchRequest) -> None:
    """
    Synchronous entrypoint for BackgroundTasks which runs the async workflow in
    its own event loop.
    """
    asyncio.run(_run_workflow_and_persist(job_id, payload))


@router.post(
    "",
    response_model=ResearchResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_research(
    request: ResearchRequest,
    background_tasks: BackgroundTasks,
) -> ResearchResponse:
    """
    Submit a new research job. The workflow runs asynchronously in the background.
    """
    research_id = str(uuid4())
    await create_research_job(research_id, request.query, request.depth)

    background_tasks.add_task(_background_runner, research_id, request)

    estimated_seconds = _estimate_duration_seconds(request.depth)
    return ResearchResponse(
        research_id=research_id,
        status="queued",
        estimated_seconds=estimated_seconds,
    )


@router.get(
    "/{research_id}",
    response_model=ResearchStatusResponse,
)
async def get_research_status(research_id: str) -> ResearchStatusResponse:
    """
    Retrieve the current status and optional report for a research job.
    """
    job = await get_research_job(research_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research job not found.",
        )

    created_at = job.get("created_at")
    completed_at = job.get("completed_at")
    duration_seconds = job.get("duration_seconds")

    elapsed_seconds = None
    if duration_seconds is not None:
        elapsed_seconds = int(duration_seconds)
    elif created_at:
        # Fallback: compute elapsed based on current time.
        try:
            now = datetime.now(timezone.utc)
            # Let Postgres return aware timestamps; cast via ISO string parse if needed.
            created = (
                created_at
                if isinstance(created_at, datetime)
                else datetime.fromisoformat(str(created_at))
            )
            elapsed_seconds = int((now - created).total_seconds())
        except Exception:  # noqa: BLE001
            elapsed_seconds = None

    return ResearchStatusResponse(
        research_id=str(job.get("id")),
        status=job.get("status") or "unknown",
        agent_logs=job.get("agent_logs") or [],
        elapsed_seconds=elapsed_seconds,
        report=job.get("report_markdown"),
        confidence_score=job.get("confidence_score"),
        error=job.get("error_message"),
    )


@router.get("/{research_id}/download")
async def download_research_report(research_id: str) -> Response:
    """
    Download the final research report as a Markdown file.
    """
    job = await get_research_job(research_id)
    if job is None or not job.get("report_markdown"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found.",
        )

    report_markdown = job["report_markdown"]
    filename = f"research_report_{research_id}.md"
    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
    }
    return Response(
        content=report_markdown,
        media_type="text/markdown; charset=utf-8",
        headers=headers,
    )

