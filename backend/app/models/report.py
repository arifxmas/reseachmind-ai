from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel


class ReportModel(BaseModel):
    research_id: str
    query: str
    report_markdown: str
    confidence_score: float
    citations: List[Dict]
    agent_logs: List[Dict]
    models_used: Dict
    created_at: str
    duration_seconds: int

