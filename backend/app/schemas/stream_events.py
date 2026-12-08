from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from ..core.time_utils import utc_now_iso
from .common_schemas import ProgressOut, ResponseModel
from .event_schemas import AlertEventOut, HealthAssessmentOut
from .session_schemas import SessionStateOut
from .telemetry_schemas import (
    CalibrationOut,
    ForecastOut,
    TelemetryMinuteOut,
    TelemetryTickOut,
)


class StreamEventType(StrEnum):
    SNAPSHOT = "snapshot"
    TICK = "tick"
    MINUTE = "minute"
    EVENT = "event"
    STATUS = "status"
    ERROR = "error"
    PONG = "pong"


class SnapshotPayload(ResponseModel):
    session: SessionStateOut
    history: list[TelemetryMinuteOut] = Field(default_factory=list)
    events: list[AlertEventOut] = Field(default_factory=list)


class TickPayload(ResponseModel):
    tick: TelemetryTickOut
    progress: ProgressOut | None = None


class MinutePayload(ResponseModel):
    point: TelemetryMinuteOut
    forecast: ForecastOut | None = None
    health: HealthAssessmentOut
    calibration: CalibrationOut


class ErrorStreamPayload(ResponseModel):
    code: str
    detail: str
    recoverable: bool = True


class StreamEnvelope(ResponseModel):
    type: StreamEventType
    timestamp: str = Field(default_factory=utc_now_iso)
    payload: Any = Field(default_factory=dict)

    @classmethod
    def create(
        cls,
        event_type: StreamEventType | str,
        payload: BaseModel | dict[str, Any] | None = None,
        *,
        timestamp: str | None = None,
    ) -> StreamEnvelope:
        resolved_type = (
            event_type
            if isinstance(event_type, StreamEventType)
            else StreamEventType(event_type)
        )
        serialized_payload: Any = (
            payload.model_dump(mode="json")
            if isinstance(payload, BaseModel)
            else ({} if payload is None else payload)
        )
        return cls(
            type=resolved_type,
            timestamp=timestamp or utc_now_iso(),
            payload=serialized_payload,
        )

    def to_sse_frame(self) -> str:
        return f"event: {self.type.value}\ndata: {self.model_dump_json()}\n\n"
