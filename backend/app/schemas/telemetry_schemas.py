from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, FiniteFloat, model_validator

from ..core.constants import CALIBRATION_MIN_PAIRS
from .common_schemas import ResponseModel, TelemetryResolution
from .event_schemas import HealthStatusEnum
from .threshold_schemas import ThresholdsOut


class CalibrationStatusEnum(StrEnum):
    NOT_STARTED = "not_started"
    CALIBRATING = "calibrating"
    CALIBRATED = "calibrated"


class CalibrationOut(ResponseModel):
    status: CalibrationStatusEnum = CalibrationStatusEnum.NOT_STARTED
    pairs_collected: int = Field(default=0, ge=0)
    min_pairs_required: int = Field(default=CALIBRATION_MIN_PAIRS, ge=1)
    t_base_cpu_c: FiniteFloat | None = None
    t_base_gpu_c: FiniteFloat | None = None
    mean_error_cpu_c: FiniteFloat | None = None
    sigma_cpu_c: FiniteFloat | None = None
    deviation_cpu_c: FiniteFloat | None = None


class TelemetryTickOut(ResponseModel):
    timestamp: str
    device_id: str
    source: Literal["pc", "m100"] = "pc"
    stage: str = ""
    cpu_temp_c: FiniteFloat | None = None
    cpu_temp_max_c: FiniteFloat | None = None
    cpu_util_pct: FiniteFloat | None = None
    mem_used_pct: FiniteFloat | None = None
    gpu_temp_c: FiniteFloat | None = None
    gpu_power_w: FiniteFloat | None = None
    gpu_util_pct: FiniteFloat | None = None
    gpu_clock_mhz: int | None = None
    cpu_power_w: FiniteFloat | None = None
    cpu_freq_mhz: int | None = None
    cpu_throttle_cnt: int | None = None
    gpu_throttle_reasons: int | None = None


class TelemetryMinuteOut(TelemetryTickOut):
    cpu_temp_rel_c: FiniteFloat | None = None
    gpu_temp_rel_c: FiniteFloat | None = None
    cpu_temp_delta_1m: FiniteFloat | None = None
    cpu_temp_delta_5m: FiniteFloat | None = None
    cpu_util_delta_1m: FiniteFloat | None = None
    cpu_util_delta_5m: FiniteFloat | None = None
    mem_used_delta_1m: FiniteFloat | None = None
    mem_used_delta_5m: FiniteFloat | None = None
    gpu_temp_delta_1m: FiniteFloat | None = None
    gpu_temp_delta_5m: FiniteFloat | None = None
    gpu_util_delta_1m: FiniteFloat | None = None
    gpu_util_delta_5m: FiniteFloat | None = None
    sample_count: int = Field(default=0, ge=0)
    is_filled: bool = False
    filled_fields: list[str] = Field(default_factory=list)
    cpu_temp_base_c: FiniteFloat | None = None
    gpu_temp_base_c: FiniteFloat | None = None
    predicted_cpu_temp_c: FiniteFloat | None = None
    predicted_gpu_temp_c: FiniteFloat | None = None
    residual_cpu_c: FiniteFloat | None = None
    health_status: HealthStatusEnum = HealthStatusEnum.UNKNOWN
    reasons: list[str] = Field(default_factory=list)
    history_reset: bool = False
    reset_reason: str | None = None
    active_model: str | None = None


class ForecastOut(ResponseModel):
    timestamp: str
    target_timestamp: str
    pred_cpu_temp_c: FiniteFloat | None = None
    pred_gpu_temp_c: FiniteFloat | None = None
    lower_bound_c: FiniteFloat | None = None
    upper_bound_c: FiniteFloat | None = None
    model_name: str
    model_version: str | None = None
    inference_ms: FiniteFloat | None = Field(default=None, ge=0.0)
    is_fallback: bool = False


class TelemetryHistoryResponse(ResponseModel):
    device_id: str
    resolution: TelemetryResolution
    items: list[TelemetryMinuteOut] | list[TelemetryTickOut]
    forecast: ForecastOut | None = None
    thresholds: ThresholdsOut
    calibration: CalibrationOut
    total: int = Field(ge=0)

    @model_validator(mode="before")
    @classmethod
    def _preserve_second_resolution_items(cls, data: Any) -> Any:
        if not isinstance(data, Mapping) or data.get("resolution") != "second":
            return data
        raw_items = data.get("items")
        if not isinstance(raw_items, list):
            return data
        coerced = [
            item
            if isinstance(item, TelemetryTickOut)
            else TelemetryTickOut.model_validate(item)
            for item in raw_items
        ]
        return {**data, "items": coerced}
