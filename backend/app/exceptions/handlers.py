import logging
from uuid import uuid4

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from telemetry_importer.pipeline import ConversionError

from .base_exceptions import AppError


def init_exception_handlers(app):
    @app.exception_handler(AppError)
    async def app_error(request, exc):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    @app.exception_handler(ConversionError)
    async def import_error(request, exc):
        issues = [i.to_dict() for i in exc.report.issues] if exc.report else []
        return JSONResponse({"detail": str(exc), "issues": issues}, status_code=422)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        detail = [
            {"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()
        ]
        status = (
            400 if any(e["loc"][-1:] == ("device_id",) for e in exc.errors()) else 422
        )
        return JSONResponse({"detail": detail}, status_code=status)

    @app.exception_handler(Exception)
    async def unexpected(request, exc):
        trace = uuid4().hex
        logging.getLogger("pc_health").exception("API error %s", trace)
        return JSONResponse(
            {"detail": "Внутренняя ошибка сервера", "traceId": trace}, status_code=500
        )
