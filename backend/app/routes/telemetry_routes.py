from datetime import datetime
from datetime import timezone as utc
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from ..dependencies.services import SessionManagerDep
from ..schemas.telemetry_schemas import TelemetryHistoryResponse

router = APIRouter()


@router.get("/telemetry/history")
async def history(
    s: SessionManagerDep,
    resolution: Literal["minute", "second"] = "minute",
    limit: int = Query(60, ge=1, le=1440),
    since: datetime | None = None,
) -> TelemetryHistoryResponse:
    points = list(s.telemetry.ticks if resolution == "second" else s.telemetry.minutes)
    if since:
        if since.tzinfo is None:
            raise HTTPException(422, "since должен содержать часовой пояс")
        cutoff = since.astimezone(utc.utc)
        points = [
            p
            for p in points
            if datetime.fromisoformat(p["timestamp"].replace("Z", "+00:00")) > cutoff
        ]
    return {
        "device_id": s.device["device_id"],
        "resolution": resolution,
        "items": points[-limit:],
        "forecast": s.telemetry.forecast,
        "thresholds": s.thresholds,
        "calibration": s.calibration(),
        "total": len(points),
    }
