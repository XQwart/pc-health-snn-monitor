from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Final, Protocol

from ..core.constants import PERSISTENCE_MODEL_VERSION
from ..core.numeric import finite_float
from ..core.time_utils import format_utc_iso, parse_utc_iso
from ..schemas.common_schemas import ModelIdEnum
from ..schemas.telemetry_schemas import ForecastOut

if TYPE_CHECKING:
    from realtime_features import MinuteFeatureRecord

FORECAST_HORIZON: Final[timedelta] = timedelta(minutes=1)
_BOUNDS_PRECISION: Final[int] = 4


def compute_forecast_bounds(
    pred_cpu_temp_c: float | None,
    deviation_cpu_c: float | None,
) -> tuple[float | None, float | None]:
    pred = finite_float(pred_cpu_temp_c)
    dev = finite_float(deviation_cpu_c)
    if pred is None or dev is None or dev < 0:
        return None, None
    return (
        round(pred - dev, _BOUNDS_PRECISION),
        round(pred + dev, _BOUNDS_PRECISION),
    )


def with_forecast_bounds(
    forecast: ForecastOut,
    deviation_cpu_c: float | None,
) -> ForecastOut:
    lower_bound, upper_bound = compute_forecast_bounds(
        forecast.pred_cpu_temp_c,
        deviation_cpu_c,
    )
    if (
        forecast.lower_bound_c == lower_bound
        and forecast.upper_bound_c == upper_bound
    ):
        return forecast
    return forecast.model_copy(
        update={
            "lower_bound_c": lower_bound,
            "upper_bound_c": upper_bound,
        }
    )


def normalize_forecast_timestamps(raw_timestamp: str) -> tuple[datetime, str, str]:
    ts_dt = parse_utc_iso(raw_timestamp)
    target_dt = ts_dt + FORECAST_HORIZON
    return ts_dt, format_utc_iso(ts_dt), format_utc_iso(target_dt)


@dataclass(frozen=True)
class KnpHealthInfo:
    connected: bool = False
    model_name: str = ModelIdEnum.KNP_SNN.value
    model_version: str | None = None
    latency_ms: float | None = None
    detail: str | None = None


@dataclass(frozen=True)
class PredictOutcome:
    """Routed forecast paired with fallback transition signals for SessionManager."""

    forecast: ForecastOut
    fallback_entered: bool = False
    fallback_recovered: bool = False
    error_detail: str | None = None


class Predictor(Protocol):
    """Protocol implemented by remote and local +1 minute temperature predictors."""

    @property
    def model_name(self) -> str: ...

    async def predict(
        self,
        record: MinuteFeatureRecord,
        *,
        deviation_cpu_c: float | None = None,
        history_reset: bool | None = None,
    ) -> ForecastOut: ...

    async def reset(self, device_id: str) -> None: ...

    async def health(self, *, timeout_s: float | None = None) -> KnpHealthInfo: ...


class PersistencePredictor:
    """Local zero-dependency persistence baseline forecasting T(t+1) = T(t)."""

    @property
    def model_name(self) -> str:
        return ModelIdEnum.PERSISTENCE.value

    async def predict(
        self,
        record: MinuteFeatureRecord,
        *,
        deviation_cpu_c: float | None = None,
        history_reset: bool | None = None,
    ) -> ForecastOut:
        del history_reset
        _, ts_iso, target_iso = normalize_forecast_timestamps(record.timestamp)
        pred_cpu = (
            None
            if "cpu_temp_c" in record.filled_fields
            else finite_float(record.cpu_temp_c)
        )
        pred_gpu = (
            None
            if "gpu_temp_c" in record.filled_fields
            else finite_float(record.gpu_temp_c)
        )
        lower_bound, upper_bound = compute_forecast_bounds(pred_cpu, deviation_cpu_c)
        return ForecastOut(
            timestamp=ts_iso,
            target_timestamp=target_iso,
            pred_cpu_temp_c=pred_cpu,
            pred_gpu_temp_c=pred_gpu,
            lower_bound_c=lower_bound,
            upper_bound_c=upper_bound,
            model_name=self.model_name,
            model_version=PERSISTENCE_MODEL_VERSION,
            inference_ms=0.0,
            is_fallback=False,
        )

    async def reset(self, device_id: str) -> None:
        del device_id

    async def health(self, *, timeout_s: float | None = None) -> KnpHealthInfo:
        del timeout_s
        return KnpHealthInfo(
            connected=True,
            model_name=self.model_name,
            model_version=PERSISTENCE_MODEL_VERSION,
            latency_ms=0.0,
        )
