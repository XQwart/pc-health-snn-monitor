import logging
import time


class LogRequestsMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        start = time.monotonic()

        async def log_status(message):
            if message["type"] == "http.response.start":
                logging.getLogger("pc_health.http").info(
                    "%s %s %d %.1fms",
                    scope["method"],
                    scope["path"],
                    message["status"],
                    1000 * (time.monotonic() - start),
                )
            await send(message)

        await self.app(scope, receive, log_status)
