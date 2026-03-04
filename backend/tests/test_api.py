from __future__ import annotations

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.main import app


# Disable real startup/shutdown side effects (DB + external LLM checks) for tests.
app.router.on_startup.clear()
app.router.on_shutdown.clear()


def _client() -> TestClient:
    return TestClient(app)


def test_post_research_returns_200() -> None:
    with patch(
        "app.database.queries.create_research_job",
        new=AsyncMock(),
    ), patch(
        "app.api.routes.research._background_runner",
    ) as mock_bg:
        mock_bg.return_value = None
        client = _client()
        response = client.post(
            "/api/v1/research",
            json={
                "query": "Analyze the impact of AI on software engineering careers.",
                "depth": "standard",
            },
        )

    assert response.status_code in (200, 202)
    body = response.json()
    assert "research_id" in body


def test_post_research_short_query_returns_422() -> None:
    client = _client()
    response = client.post(
        "/api/v1/research",
        json={"query": "short", "depth": "standard"},
    )
    assert response.status_code == 422


def test_get_unknown_research_returns_404() -> None:
    with patch(
        "app.database.queries.get_research_job",
        new=AsyncMock(return_value=None),
    ):
        client = _client()
        response = client.get("/api/v1/research/fake-uuid")

    assert response.status_code == 404


def test_health_returns_service_status() -> None:
    with patch(
        "app.api.routes.health._check_gemini",
        new=AsyncMock(return_value={"ok": True}),
    ), patch(
        "app.api.routes.health._check_groq",
        new=AsyncMock(return_value={"ok": True}),
    ), patch(
        "app.api.routes.health._check_db",
        new=AsyncMock(return_value={"ok": True}),
    ):
        client = _client()
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    data = response.json()
    assert "services" in data
    assert "gemini" in data["services"]
    assert "groq" in data["services"]

