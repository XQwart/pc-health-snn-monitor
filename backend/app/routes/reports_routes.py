from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, status
from fastapi.responses import Response, StreamingResponse

from ..dependencies import ReportServiceDep, SessionManagerDep
from ..schemas import ReportFormat

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("/export", status_code=status.HTTP_200_OK)
async def export_report(
    session_manager: SessionManagerDep,
    report_service: ReportServiceDep,
    report_format: Annotated[ReportFormat, Query(alias="format")] = "json",
    include_telemetry: bool = True,
) -> Response:
    payload = report_service.export(
        session_manager.snapshot(),
        report_format=report_format,
        include_telemetry=include_telemetry,
    )
    if payload.stream is not None:
        return StreamingResponse(
            payload.stream,
            media_type=payload.media_type,
            headers=payload.headers,
        )
    return Response(
        content=payload.content or b"",
        media_type=payload.media_type,
        headers=payload.headers,
    )
