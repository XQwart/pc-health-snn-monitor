"""Tests for static frontend serving, API 404 guards, and CORS headers."""

from __future__ import annotations

import httpx
import pytest

from .support import API_PREFIX


@pytest.mark.parametrize(
    ("path", "expected_mime", "expected_snippet"),
    [
        ("/", "text/html", "<html"),
        ("/js/main.js", "application/javascript", "import"),
        ("/styles/global.css", "text/css", ""),
        ("/assets/logo.svg", "image/svg+xml", "<svg"),
    ],
)
async def test_static_frontend_serves_expected_mime_types(
    async_client: httpx.AsyncClient,
    path: str,
    expected_mime: str,
    expected_snippet: str,
) -> None:
    response = await async_client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(expected_mime)
    if expected_snippet:
        assert expected_snippet in response.text.lower()


@pytest.mark.parametrize("method", ["GET", "POST", "PUT", "PATCH", "DELETE"])
async def test_unknown_api_route_returns_json_404_never_405(
    async_client: httpx.AsyncClient,
    method: str,
) -> None:
    response = await async_client.request(method, f"{API_PREFIX}/nonexistent")
    assert response.status_code == 404
    body = response.json()
    assert isinstance(body.get("detail"), str)
    assert body["detail"]


@pytest.mark.parametrize(
    "origin",
    ["http://localhost:5173", "http://127.0.0.1:8080"],
)
async def test_cors_exposes_content_disposition_for_localhost(
    async_client: httpx.AsyncClient,
    origin: str,
) -> None:
    response = await async_client.get(
        f"{API_PREFIX}/health",
        headers={"Origin": origin},
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == origin
    exposed = response.headers.get("access-control-expose-headers", "")
    assert "Content-Disposition" in exposed

    preflight = await async_client.options(
        f"{API_PREFIX}/reports/export",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == origin
