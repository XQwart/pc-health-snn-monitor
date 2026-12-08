from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .base_exceptions import AppError

logger = logging.getLogger(__name__)

_INTERNAL_SERVER_ERROR_DETAIL: str = "Внутренняя ошибка сервера"
_VALIDATION_ERROR_DETAIL: str = "Ошибка валидации запроса"


def _format_validation_detail(errors: list[dict[str, Any]]) -> str:
    if not errors:
        return _VALIDATION_ERROR_DETAIL
    parts: list[str] = []
    for err in errors:
        loc = ".".join(str(part) for part in err["loc"] if part != "body")
        msg = str(err["msg"])
        parts.append(f"{loc}: {msg}" if loc else msg)
    return f"{_VALIDATION_ERROR_DETAIL}: {'; '.join(parts)}"


def _safe_server_detail(exc: AppError) -> str:
    if (
        exc.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        or exc.__cause__ is not None
        or exc.__context__ is not None
    ):
        return exc.default_detail
    return exc.detail


def init_exception_handlers(app: FastAPI) -> None:
    """Register centralized JSON exception handlers for domain and unexpected errors."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR:
            trace_id = uuid4().hex
            logger.error(
                "Server error %d | traceId=%s | %s %s | %s",
                exc.status_code,
                trace_id,
                request.method,
                request.url.path,
                exc.detail,
                exc_info=exc,
            )
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": _safe_server_detail(exc), "traceId": trace_id},
            )
        content: dict[str, Any] = {**(exc.extra or {}), "detail": exc.detail}
        return JSONResponse(status_code=exc.status_code, content=content)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        errors: list[dict[str, Any]] = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
            for err in exc.errors()
        ]
        is_device_id_error = any(
            err["loc"][-1:] == ["device_id"] for err in errors
        )
        status_code = (
            status.HTTP_400_BAD_REQUEST
            if is_device_id_error
            else status.HTTP_422_UNPROCESSABLE_CONTENT
        )
        return JSONResponse(
            status_code=status_code,
            content={
                "detail": _format_validation_detail(errors),
                "errors": errors,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        trace_id = uuid4().hex
        logger.error(
            "Unhandled exception | traceId=%s | %s %s",
            trace_id,
            request.method,
            request.url.path,
            exc_info=exc,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": _INTERNAL_SERVER_ERROR_DETAIL, "traceId": trace_id},
        )
