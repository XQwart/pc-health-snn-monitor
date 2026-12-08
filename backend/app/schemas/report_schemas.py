from __future__ import annotations

from pydantic import Field, FiniteFloat

from ..core.constants import SCHEMA_VERSION
from ..core.time_utils import utc_now_iso
from .common_schemas import ModelIdEnum, ResponseModel
from .event_schemas import AlertEventOut, HealthStatusEnum
from .health_schemas import DeviceInfoOut
from .session_schemas import SessionStateEnum, SourceModeEnum
from .telemetry_schemas import CalibrationOut, TelemetryMinuteOut
from .threshold_schemas import ThresholdsOut


class ReportSessionOut(ResponseModel):
    session_id: str | None = None
    state: SessionStateEnum = SessionStateEnum.IDLE
    mode: SourceModeEnum | None = None
    file_id: str | None = None
    filename: str | None = None
    active_model: ModelIdEnum = ModelIdEnum.PERSISTENCE
    model_version: str | None = None


class ReportSummaryOut(ResponseModel):
    minutes_total: int = Field(default=0, ge=0)
    events_total: int = Field(default=0, ge=0)
    warning_events: int = Field(default=0, ge=0)
    critical_events: int = Field(default=0, ge=0)
    assessment_status: HealthStatusEnum = HealthStatusEnum.UNKNOWN
    max_cpu_temp_c: FiniteFloat | None = None
    max_cpu_temp_max_c: FiniteFloat | None = None
    max_gpu_temp_c: FiniteFloat | None = None
    throttle_minutes_count: int = Field(default=0, ge=0)


class ReportOut(ResponseModel):
    report_version: str = SCHEMA_VERSION
    generated_at: str = Field(default_factory=utc_now_iso)
    session: ReportSessionOut
    device: DeviceInfoOut
    thresholds: ThresholdsOut
    calibration: CalibrationOut
    summary: ReportSummaryOut
    events: list[AlertEventOut] = Field(default_factory=list)
    telemetry_minutes: list[TelemetryMinuteOut] | None = None
