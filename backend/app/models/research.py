from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=10, max_length=500)
    depth: Literal["quick", "standard", "deep"] = "standard"


class ResearchResponse(BaseModel):
    research_id: str
    status: str
    estimated_seconds: int


class ResearchStatusResponse(BaseModel):
    research_id: str
    status: str
    agent_logs: List[Dict]
    elapsed_seconds: Optional[int] = None
    report: Optional[str] = None
    confidence_score: Optional[float] = None
    error: Optional[str] = None


class HistoryItem(BaseModel):
    research_id: str
    query: str
    status: str
    confidence_score: Optional[float] = None
    created_at: str
    duration_seconds: Optional[int] = None

