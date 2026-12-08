from fastapi import HTTPException
from starlette.responses import JSONResponse


class UploadLimitMiddleware:
    """Bound the multipart stream before the parser spools files to disk."""

    def __init__(self, app, limit):
        self.app = app
        self.limit = (
            limit + 64 * 1024
        )  # Multipart boundaries, filenames and form fields.

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/api/v1/session/upload":
            return await self.app(scope, receive, send)
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > self.limit:
            return await JSONResponse(
                {"detail": "Превышен лимит загрузки"}, status_code=413
            )(scope, receive, send)
        size = 0

        async def limited_receive():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > self.limit:
                raise HTTPException(413, "Превышен лимит загрузки")
            return message

        await self.app(scope, limited_receive, send)
