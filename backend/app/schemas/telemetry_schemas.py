from typing import Literal

from pydantic import BaseModel, Field

from .event_schemas import HealthStatusEnum
from .threshold_schemas import ThresholdsOut


class CalibrationOut(BaseModel):
    status: Literal["not_started", "calibrating", "calibrated"] = "not_started"
    pairs_collected: int = 0
    min_pairs_required: int = 5
    t_base_cpu_c: float | None = None
    t_base_gpu_c: float | None = None
    mean_error_cpu_c: float | None = None
    sigma_cpu_c: float | None = None
    deviation_cpu_c: float | None = None


class TelemetryTickOut(BaseModel):
    timestamp: str
    device_id: str
    source: Literal["pc", "m100"] = "pc"
    stage: str = ""
    cpu_temp_c: float | None = None
    cpu_temp_max_c: float | None = None
    cpu_util_pct: float | None = None
    mem_used_pct: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    gpu_util_pct: float | None = None
    gpu_clock_mhz: int | None = None
    cpu_power_w: float | None = None
    cpu_freq_mhz: int | None = None
    cpu_throttle_cnt: int | None = None
    gpu_throttle_reasons: int | None = None


class TelemetryMinuteOut(TelemetryTickOut):
    cpu_temp_rel_c: float | None = None
    gpu_temp_rel_c: float | None = None
    cpu_temp_delta_1m: float | None = None
    cpu_temp_delta_5m: float | None = None
    cpu_util_delta_1m: float | None = None
    cpu_util_delta_5m: float | None = None
    mem_used_delta_1m: float | None = None
    mem_used_delta_5m: float | None = None
    gpu_temp_delta_1m: float | None = None
    gpu_temp_delta_5m: float | None = None
    gpu_util_delta_1m: float | None = None
    gpu_util_delta_5m: float | None = None
    sample_count: int
    is_filled: bool
    filled_fields: list[str]
    cpu_temp_base_c: float | None
    gpu_temp_base_c: float | None
    predicted_cpu_temp_c: float | None = None  # прогноз, сделанный на t-1 для минуты t
    predicted_gpu_temp_c: float | None = None
    residual_cpu_c: float | None = None  # cpu_temp_c - predicted_cpu_temp_c
    health_status: HealthStatusEnum = HealthStatusEnum.UNKNOWN
    reasons: list[str] = Field(default_factory=list)
    history_reset: bool = False
    reset_reason: str | None = None


class ForecastOut(BaseModel):
    timestamp: str  # минута t, на основе которой сделан прогноз
    target_timestamp: str  # целевая минута t+1
    pred_cpu_temp_c: float | None = None
    pred_gpu_temp_c: float | None = None
    lower_bound_c: float | None = None  # pred_cpu_temp_c - deviation_cpu_c
    upper_bound_c: float | None = None  # pred_cpu_temp_c + deviation_cpu_c
    model_name: str  # "knp_snn" | "persistence"
    model_version: str | None = None
    is_fallback: bool = False


class TelemetryHistoryResponse(BaseModel):
    device_id: str
    resolution: str
    items: list[TelemetryMinuteOut | TelemetryTickOut]
    forecast: ForecastOut | None
    thresholds: ThresholdsOut
    calibration: CalibrationOut
    total: int
