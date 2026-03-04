from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter
from sqlalchemy import text

from app.config import settings
from app.database.connection import engine
from app.utils.logger import logger
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq


router = APIRouter(prefix="/health", tags=["health"])


async def _check_gemini() -> Dict[str, Any]:
    try:
        client = ChatGoogleGenerativeAI(
            model=settings.gemini.GEMINI_ORCHESTRATOR_MODEL,
            google_api_key=settings.gemini.GOOGLE_API_KEY,
            convert_system_message_to_human=True,
        )
        resp = await client.ainvoke("ping")
        _ = resp.content if hasattr(resp, "content") else str(resp)
        return {"ok": True}
    except Exception as exc:  # noqa: BLE001
        logger.warning("health_gemini_failed", error=str(exc))
        return {"ok": False, "error": str(exc)}


async def _check_groq() -> Dict[str, Any]:
    try:
        client = ChatGroq(
            model=settings.groq.GROQ_RESEARCHER_MODEL,
            groq_api_key=settings.groq.GROQ_API_KEY,
            temperature=0.0,
            max_tokens=8,
        )
        resp = await client.ainvoke("ping")
        _ = resp.content if hasattr(resp, "content") else str(resp)
        return {"ok": True}
    except Exception as exc:  # noqa: BLE001
        logger.warning("health_groq_failed", error=str(exc))
        return {"ok": False, "error": str(exc)}


async def _check_db() -> Dict[str, Any]:
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return {"ok": True}
    except Exception as exc:  # noqa: BLE001
        logger.warning("health_db_failed", error=str(exc))
        return {"ok": False, "error": str(exc)}


@router.get("")
async def healthcheck() -> Dict[str, Any]:
    """
    Comprehensive health endpoint for core dependencies and models.
    """
    gemini_status, groq_status, db_status = await asyncio.gather(
        _check_gemini(),
        _check_groq(),
        _check_db(),
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "services": {
            "gemini": {
                "ok": gemini_status.get("ok", False),
                "models": {
                    "orchestrator": settings.gemini.GEMINI_ORCHESTRATOR_MODEL,
                    "analyst": settings.gemini.GEMINI_ANALYST_MODEL,
                    "fact_checker": settings.gemini.GEMINI_FACTCHECKER_MODEL,
                },
                **({"error": gemini_status.get("error")} if not gemini_status.get("ok") else {}),
            },
            "groq": {
                "ok": groq_status.get("ok", False),
                "models": {
                    "researcher": settings.groq.GROQ_RESEARCHER_MODEL,
                    "writer": settings.groq.GROQ_WRITER_MODEL,
                },
                **({"error": groq_status.get("error")} if not groq_status.get("ok") else {}),
            },
            "database": {
                "ok": db_status.get("ok", False),
                **({"error": db_status.get("error")} if not db_status.get("ok") else {}),
            },
        },
    }

