from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Query, status

from ..core.constants import DEFAULT_HISTORY_LIMIT, MAX_HISTORY_LIMIT
from ..dependencies import SessionManagerDep, TelemetryRepoDep
from ..exceptions import UnprocessableEntityError
from ..schemas import TelemetryHistoryResponse, TelemetryResolution

router = APIRouter(prefix="/telemetry", tags=["telemetry"])


@router.get("/history", status_code=status.HTTP_200_OK)
async def get_telemetry_history(
    session_manager: SessionManagerDep,
    telemetry_repo: TelemetryRepoDep,
    resolution: TelemetryResolution = "minute",
    limit: Annotated[int, Query(ge=1, le=MAX_HISTORY_LIMIT)] = DEFAULT_HISTORY_LIMIT,
    since: datetime | None = None,
) -> TelemetryHistoryResponse:
    if since is not None and since.tzinfo is None:
        raise UnprocessableEntityError(
            "Параметр since должен содержать часовой пояс UTC."
        )
    items, total = telemetry_repo.get_history(
        resolution=resolution,
        limit=limit,
        since=since,
    )
    return TelemetryHistoryResponse(
        device_id=session_manager.device.device_id,
        resolution=resolution,
        items=items,
        forecast=telemetry_repo.latest_forecast,
        thresholds=session_manager.thresholds,
        calibration=session_manager.calibration(),
        total=total,
    )
