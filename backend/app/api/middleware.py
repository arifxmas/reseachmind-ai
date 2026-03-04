from __future__ import annotations

import time
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.responses import JSONResponse, Response

from app.config import settings
from app.utils.logger import logger


limiter = Limiter(key_func=get_remote_address)


async def rate_limit_middleware(request: Request, call_next: Callable) -> Response:
    """
    Manual rate limiting without SlowAPI decorators.
    - POST routes: 10 requests per minute per IP
    - GET routes: 60 requests per minute per IP
    Uses in-memory tracking via limiter's storage backend.
    """
    method = request.method.upper()
    limit_count = 10 if method == "POST" else 60
    client_ip = get_remote_address(request)
    key = f"ratelimit:{method}:{client_ip}"

    try:
        # Use SlowAPI's internal storage to track request counts
        storage = limiter._storage
        current = storage.get(key)
        if current is None:
            storage.set(key, 1, expire=60)
        elif int(current) >= limit_count:
            return JSONResponse(
                status_code=429,
                content={"error": "Too Many Requests", "detail": f"Limit: {limit_count} requests/minute"},
                headers={"Retry-After": "60"},
            )
        else:
            storage.incr(key)
    except Exception:
        # If storage fails for any reason, allow the request through
        pass

    return await call_next(request)


async def logging_middleware(request: Request, call_next: Callable) -> Response:
    """
    Log basic request/response information with duration in milliseconds.
    """
    start = time.monotonic()
    response = await call_next(request)
    duration_ms = int((time.monotonic() - start) * 1000)

    logger.info(
        "http_request",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=duration_ms,
    )
    return response


def configure_middleware(app: FastAPI) -> None:
    """
    Configure CORS, rate limiting, and logging middleware on the FastAPI app.
    """
    origins = [
        origin.strip()
        for origin in settings.app.ALLOWED_ORIGINS.split(",")
        if origin.strip()
    ]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Attach SlowAPI limiter to app state
    app.state.limiter = limiter

    # Add exception handler for RateLimitExceeded
    app.add_exception_handler(
        RateLimitExceeded,
        lambda req, exc: JSONResponse(
            status_code=429,
            content={"error": "Too Many Requests"},
            headers={"Retry-After": "60"},
        ),
    )

    # Order: rate limiting first, then logging
    app.middleware("http")(rate_limit_middleware)
    app.middleware("http")(logging_middleware)