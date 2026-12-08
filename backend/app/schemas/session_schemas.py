from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field, FiniteFloat

from ..core.constants import (
    DEFAULT_DEVICE_ID,
    DEFAULT_REPLAY_SPEED,
    DEVICE_ID_PATTERN,
    MAX_REPLAY_SPEED,
    MIN_REPLAY_SPEED,
)
from .common_schemas import (
    GpuBackendRequest,
    IssueOut,
    ModelIdEnum,
    ModelSelection,
    ProgressOut,
    RequestModel,
    ResponseModel,
)
from .event_schemas import HealthAssessmentOut
from .health_schemas import DeviceInfoOut
from .telemetry_schemas import (
    CalibrationOut,
    ForecastOut,
    TelemetryMinuteOut,
    TelemetryTickOut,
)
from .threshold_schemas import ThresholdsOut


class SessionStateEnum(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ERROR = "error"


class SourceModeEnum(StrEnum):
    LIVE = "live"
    REPLAY = "replay"
    UPLOADED = "uploaded"


ReplaySpeed = Annotated[
    FiniteFloat,
    Field(ge=MIN_REPLAY_SPEED, le=MAX_REPLAY_SPEED),
]


class StartSessionOptions(RequestModel):
    model: ModelSelection = "auto"
    calibration_file_id: str | None = None
    t_base_cpu_c: FiniteFloat | None = None
    t_base_gpu_c: FiniteFloat | None = None


class StartLiveRequest(StartSessionOptions):
    device_id: str = Field(default=DEFAULT_DEVICE_ID, pattern=DEVICE_ID_PATTERN)
    gpu_backend: GpuBackendRequest = "auto"


class StartReplayRequest(StartSessionOptions):
    file_id: str = Field(min_length=1)
    speed: ReplaySpeed = DEFAULT_REPLAY_SPEED
    loop: bool = False


class SpeedUpdateRequest(RequestModel):
    speed: ReplaySpeed


class SessionStateOut(ResponseModel):
    session_id: str | None = None
    state: SessionStateEnum = SessionStateEnum.IDLE
    mode: SourceModeEnum | None = None
    file_id: str | None = None
    filename: str | None = None
    device: DeviceInfoOut
    speed: FiniteFloat = DEFAULT_REPLAY_SPEED
    progress: ProgressOut | None = None
    active_model: ModelIdEnum = ModelIdEnum.PERSISTENCE
    model_version: str | None = None
    knp_connected: bool = False
    calibration: CalibrationOut = Field(default_factory=CalibrationOut)
    health: HealthAssessmentOut = Field(default_factory=HealthAssessmentOut)
    thresholds: ThresholdsOut = Field(default_factory=ThresholdsOut)
    latest_tick: TelemetryTickOut | None = None
    latest_minute: TelemetryMinuteOut | None = None
    forecast: ForecastOut | None = None
    error_message: str | None = None


class UploadConversionResponse(ResponseModel):
    file_id: str
    filename: str
    adapter_name: str
    tool_name: str
    device_id: str
    step_s: int = Field(ge=1)
    rows_written: int = Field(ge=0)
    fields_available: list[str]
    has_gpu: bool
    issues: list[IssueOut] = Field(default_factory=list)
    session: SessionStateOut | None = None
