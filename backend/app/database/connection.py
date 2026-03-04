from __future__ import annotations

from typing import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.utils.logger import logger


DATABASE_URL = settings.database.DATABASE_URL

engine: AsyncEngine = create_async_engine(
    DATABASE_URL,
    pool_size=10,
    max_overflow=20,
    future=True,
)

AsyncSessionLocal = sessionmaker(
    bind=engine,
    expire_on_commit=False,
    class_=AsyncSession,
)


async def init_db() -> None:
    """
    Initialize database schema required by the application.

    Creates the `research_jobs` table if it does not already exist.
    """
    create_table_sql = text(
        """
        CREATE TABLE IF NOT EXISTS research_jobs (
            id UUID PRIMARY KEY,
            query TEXT NOT NULL,
            depth VARCHAR(10) DEFAULT 'standard',
            status VARCHAR(20) DEFAULT 'running',
            report_markdown TEXT,
            report_json JSONB,
            confidence_score FLOAT,
            citations JSONB,
            agent_logs JSONB,
            models_used JSONB,
            error_message TEXT,
            created_at TIMESTAMPTZ DEFAULT NOW(),
            completed_at TIMESTAMPTZ,
            duration_seconds INTEGER
        );
        """
    )

    try:
        async with engine.begin() as conn:
            await conn.execute(create_table_sql)
    except Exception as exc:  # noqa: BLE001
        logger.error("db_init_failed", error=str(exc))
        raise

