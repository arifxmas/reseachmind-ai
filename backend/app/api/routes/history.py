from __future__ import annotations

from typing import List

from fastapi import APIRouter

from app.database.queries import get_research_history
from app.models.research import HistoryItem


router = APIRouter(prefix="/history", tags=["history"])


@router.get("", response_model=List[HistoryItem])
async def list_history() -> List[HistoryItem]:
    """
    Return the most recent research jobs.
    """
    rows = await get_research_history(limit=20)
    return [
        HistoryItem(
            research_id=str(row.get("id")),
            query=row.get("query") or "",
            status=row.get("status") or "unknown",
            confidence_score=row.get("confidence_score"),
            created_at=str(row.get("created_at")),
            duration_seconds=row.get("duration_seconds"),
        )
        for row in rows
    ]

