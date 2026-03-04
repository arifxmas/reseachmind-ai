from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.database.connection import AsyncSessionLocal
from app.utils.logger import logger


async def create_research_job(job_id: str, query: str, depth: str) -> None:
    """
    Insert a new research job record.
    """
    sql = text(
        """
        INSERT INTO research_jobs (id, query, depth)
        VALUES (:id, :query, :depth)
        """
    )

    async with AsyncSessionLocal() as session:
        try:
            await session.execute(
                sql,
                {"id": job_id, "query": query, "depth": depth},
            )
            await session.commit()
        except SQLAlchemyError as exc:
            await session.rollback()
            logger.error(
                "db_create_research_job_failed",
                job_id=job_id,
                error=str(exc),
            )
            raise


async def update_research_job(
    job_id: str,
    status: str,
    report_markdown: Optional[str],
    report_json: Optional[Dict[str, Any]],
    confidence_score: Optional[float],
    agent_logs: Optional[List[Dict[str, Any]]],
    error_message: Optional[str],
) -> None:
    """
    Update an existing research job with final or intermediate results.
    Also updates completed_at and duration_seconds when transitioning into
    a terminal state (completed/failed).
    """
    sql = text(
        """
        UPDATE research_jobs
        SET
            status = :status,
            report_markdown = :report_markdown,
            report_json = :report_json,
            confidence_score = :confidence_score,
            agent_logs = :agent_logs,
            error_message = :error_message,
            completed_at = CASE
                WHEN :status IN ('completed', 'failed') THEN NOW()
                ELSE completed_at
            END,
            duration_seconds = CASE
                WHEN :status IN ('completed', 'failed') THEN
                    EXTRACT(EPOCH FROM (NOW() - created_at))::INT
                ELSE duration_seconds
            END
        WHERE id = :id
        """
    )

    async with AsyncSessionLocal() as session:
        try:
            await session.execute(
                sql,
                {
                    "id": job_id,
                    "status": status,
                    "report_markdown": report_markdown,
                    "report_json": report_json,
                    "confidence_score": confidence_score,
                    "agent_logs": agent_logs,
                    "error_message": error_message,
                },
            )
            await session.commit()
        except SQLAlchemyError as exc:
            await session.rollback()
            logger.error(
                "db_update_research_job_failed",
                job_id=job_id,
                error=str(exc),
            )
            raise


async def get_research_job(job_id: str) -> Optional[Dict[str, Any]]:
    """
    Fetch a single research job by ID.
    """
    sql = text(
        """
        SELECT
            id,
            query,
            depth,
            status,
            report_markdown,
            report_json,
            confidence_score,
            citations,
            agent_logs,
            models_used,
            error_message,
            created_at,
            completed_at,
            duration_seconds
        FROM research_jobs
        WHERE id = :id
        """
    )

    async with AsyncSessionLocal() as session:
        try:
            result = await session.execute(sql, {"id": job_id})
            row = result.mappings().first()
            return dict(row) if row is not None else None
        except SQLAlchemyError as exc:
            logger.error(
                "db_get_research_job_failed",
                job_id=job_id,
                error=str(exc),
            )
            raise


async def get_research_history(limit: int = 20) -> List[Dict[str, Any]]:
    """
    Return the most recent research jobs for history listing.
    """
    sql = text(
        """
        SELECT
            id,
            query,
            depth,
            status,
            confidence_score,
            created_at,
            completed_at,
            duration_seconds
        FROM research_jobs
        ORDER BY created_at DESC
        LIMIT :limit
        """
    )

    async with AsyncSessionLocal() as session:
        try:
            result = await session.execute(sql, {"limit": limit})
            rows = result.mappings().all()
            return [dict(row) for row in rows]
        except SQLAlchemyError as exc:
            logger.error(
                "db_get_research_history_failed",
                error=str(exc),
            )
            raise

