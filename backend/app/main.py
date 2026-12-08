from __future__ import annotations

import mimetypes
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from linux_sensors import Probe

from .core.config import Config, get_config
from .core.constants import APP_TITLE, APP_VERSION, LOCAL_CORS_ORIGIN_REGEX
from .core.lifespan import lifespan
from .exceptions import NotFoundError, init_exception_handlers
from .middlewares import LogRequestsMiddleware, UploadSizeLimitMiddleware
from .routes import api_router

_STATIC_MIME_TYPES: tuple[tuple[str, str], ...] = (
    ("application/javascript", ".js"),
    ("application/javascript", ".mjs"),
    ("text/css", ".css"),
    ("image/svg+xml", ".svg"),
)
_API_GUARD_METHODS: list[str] = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]


def _register_mime_types() -> None:
    for mime_type, extension in _STATIC_MIME_TYPES:
        mimetypes.add_type(mime_type, extension)


def create_app(
    *,
    config: Config | None = None,
    probe_factory: Callable[..., Any] | None = None,
    knp_http_client: httpx.AsyncClient | None = None,
    recordings_dir: Path | None = None,
    uploads_dir: Path | None = None,
) -> FastAPI:
    """Create and wire the FastAPI monitoring application with explicit mount order."""
    _register_mime_types()

    resolved_config = (config or get_config()).model_copy(deep=True)
    if recordings_dir is not None:
        resolved_config.recordings_dir = Path(recordings_dir)
    if uploads_dir is not None:
        resolved_config.uploads_dir = Path(uploads_dir)

    application = FastAPI(
        title=APP_TITLE,
        version=APP_VERSION,
        lifespan=lifespan,
    )
    application.state.config = resolved_config
    application.state.probe_factory = (
        probe_factory if probe_factory is not None else Probe
    )
    application.state.external_knp_http_client = knp_http_client

    init_exception_handlers(application)

    # Starlette executes middlewares LIFO; CORSMiddleware is added last to be outermost.
    application.add_middleware(
        UploadSizeLimitMiddleware,
        max_upload_bytes=resolved_config.max_upload_bytes,
    )
    application.add_middleware(LogRequestsMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_config.cors_origins,
        allow_origin_regex=LOCAL_CORS_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )

    application.include_router(api_router)

    @application.api_route(
        "/api/{path:path}",
        methods=_API_GUARD_METHODS,
        include_in_schema=False,
    )
    async def api_not_found(path: str) -> None:
        del path
        raise NotFoundError("Маршрут API не найден.")

    if resolved_config.serve_frontend and resolved_config.frontend_dir.is_dir():
        application.mount(
            "/",
            StaticFiles(directory=str(resolved_config.frontend_dir), html=True),
            name="frontend",
        )

    return application


app = create_app()
