from __future__ import annotations

from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app.api.middleware import configure_middleware
from app.api.routes import health, history, research
from app.config import settings
from app.database.connection import engine, init_db
from app.utils.logger import logger


app = FastAPI(
    title="ResearchMind AI",
    description="Multi-Agent Research System",
    version="1.0.0",
)

configure_middleware(app)

API_PREFIX = "/api/v1"

app.include_router(research.router, prefix=API_PREFIX)
app.include_router(history.router, prefix=API_PREFIX)
app.include_router(health.router, prefix=API_PREFIX)


@app.on_event("startup")
async def on_startup() -> None:
    # 1. Initialize database schema.
    await init_db()
    logger.info("database_initialized")

    # 2. Verify Gemini API key — WARNING only, never crash startup.
    try:
        gemini_client = ChatGoogleGenerativeAI(
            model=settings.gemini.GEMINI_ORCHESTRATOR_MODEL,
            google_api_key=settings.gemini.GOOGLE_API_KEY,
            convert_system_message_to_human=True,
        )
        resp = await gemini_client.ainvoke("ping")
        _ = resp.content if hasattr(resp, "content") else str(resp)
        logger.info("startup_gemini_check_passed")
    except Exception as exc:  # noqa: BLE001
        # Log as warning — rate limits or quota issues should not kill the app
        logger.warning("startup_gemini_check_failed", error=str(exc))

    # 3. Verify Groq API key — WARNING only, never crash startup.
    try:
        groq_client = ChatGroq(
            model=settings.groq.GROQ_RESEARCHER_MODEL,
            groq_api_key=settings.groq.GROQ_API_KEY,
            temperature=0.0,
            max_tokens=8,
        )
        resp = await groq_client.ainvoke("ping")
        _ = resp.content if hasattr(resp, "content") else str(resp)
        logger.info("startup_groq_check_passed")
    except Exception as exc:  # noqa: BLE001
        # Log as warning — do not raise, app can still start
        logger.warning("startup_groq_check_failed", error=str(exc))

    # 4. Log successful startup with model configuration.
    logger.info(
        "app_started",
        message="ResearchMind AI started successfully",
        orchestrator_model=settings.gemini.GEMINI_ORCHESTRATOR_MODEL,
        analyst_model=settings.gemini.GEMINI_ANALYST_MODEL,
        fact_checker_model=settings.gemini.GEMINI_FACTCHECKER_MODEL,
        researcher_model=settings.groq.GROQ_RESEARCHER_MODEL,
        writer_model=settings.groq.GROQ_WRITER_MODEL,
    )


@app.on_event("shutdown")
async def on_shutdown() -> None:
    await engine.dispose()


@app.get("/")
async def root() -> dict:
    return {
        "name": "ResearchMind AI",
        "status": "running",
        "docs": "/docs",
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catch-all handler for unhandled exceptions. HTTPException and validation
    errors continue to use FastAPI's default handlers.
    """
    request_id = str(uuid4())
    logger.error(
        "unhandled_exception",
        request_id=request_id,
        path=str(request.url),
        method=request.method,
        error=str(exc),
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "request_id": request_id,
        },
    )