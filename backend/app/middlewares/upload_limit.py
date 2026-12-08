from __future__ import annotations

from fastapi import status
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..core.constants import MULTIPART_OVERHEAD_BYTES, UPLOAD_ENDPOINT_PATH
from ..exceptions.base_exceptions import PayloadTooLargeError


def _first_payload_error(exc: BaseException) -> PayloadTooLargeError | None:
    if isinstance(exc, PayloadTooLargeError):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        for sub in exc.exceptions:
            found = _first_payload_error(sub)
            if found is not None:
                return found
    return None


def _payload_too_large_response(
    detail: str = PayloadTooLargeError.default_detail,
) -> Response:
    return JSONResponse(
        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
        content={"detail": detail},
    )


class UploadSizeLimitMiddleware(BaseHTTPMiddleware):
    """Rejects oversized upload payloads before multipart spooling to disk."""

    _max_request_bytes: int

    def __init__(self, app: ASGIApp, max_upload_bytes: int) -> None:
        super().__init__(app)
        self._max_request_bytes = max_upload_bytes + MULTIPART_OVERHEAD_BYTES

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") != UPLOAD_ENDPOINT_PATH:
            await super().__call__(scope, receive, send)
            return

        received_bytes = 0

        async def limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            received_bytes += len(message.get("body", b""))
            if received_bytes > self._max_request_bytes:
                raise PayloadTooLargeError()
            return message

        await super().__call__(scope, limited_receive, send)

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        if request.url.path != UPLOAD_ENDPOINT_PATH:
            return await call_next(request)

        content_length = request.headers.get("content-length")
        if (
            content_length is not None
            and content_length.isdigit()
            and int(content_length) > self._max_request_bytes
        ):
            return _payload_too_large_response()

        overflow_detail: str | None = None
        try:
            return await call_next(request)
        except* PayloadTooLargeError as exc_group:
            found = _first_payload_error(exc_group)
            overflow_detail = found.detail if found is not None else None
        return _payload_too_large_response(
            overflow_detail or PayloadTooLargeError.default_detail
        )
