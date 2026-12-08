from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat

from .common_schemas import ProgressOut, RequestModel
from .event_schemas import HealthAssessmentOut
from .health_schemas import Device
from .telemetry_schemas import (
    CalibrationOut,
    ForecastOut,
    TelemetryMinuteOut,
    TelemetryTickOut,
)
from .threshold_schemas import ThresholdsOut


class SessionStateEnum(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ERROR = "error"


class SourceModeEnum(str, Enum):
    LIVE = "live"
    REPLAY = "replay"
    UPLOADED = "uploaded"


Speed = Annotated[float, Field(ge=0.5, le=120)]
Source = Literal["auto", "unified", "hwinfo", "aida64", "glances", "nvidia_smi"]


class StartOptions(RequestModel):
    model: Literal["auto", "persistence", "knp_snn"] = "auto"
    calibration_file_id: str | None = None
    t_base_cpu_c: FiniteFloat | None = None
    t_base_gpu_c: FiniteFloat | None = None


class Replay(StartOptions):
    file_id: str
    speed: Speed = 1
    loop: Literal[False] = False


class Live(StartOptions):
    device_id: str = Field(default="pc1", pattern=r"^pc\d+$")
    gpu_backend: Literal["auto", "none", "nvidia", "amd"] = "auto"


class SpeedChange(RequestModel):
    speed: Speed


class SessionStateOut(BaseModel):
    session_id: str | None
    state: SessionStateEnum
    mode: SourceModeEnum | None
    file_id: str | None
    filename: str | None
    device: Device
    speed: float
    progress: ProgressOut
    active_model: str
    model_version: str | None
    knp_connected: bool
    calibration: CalibrationOut
    health: HealthAssessmentOut
    thresholds: ThresholdsOut
    latest_tick: TelemetryTickOut | None
    latest_minute: TelemetryMinuteOut | None
    forecast: ForecastOut | None
    error_message: str | None


class UploadConversionResponse(BaseModel):
    file_id: str
    filename: str
    adapter_name: str
    tool_name: str
    device_id: str
    step_s: int
    rows_written: int
    fields_available: list[str]
    has_gpu: bool
    issues: list[dict]
    session: SessionStateOut | None
