from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..core.constants import KNP_RETRY_COOLDOWN_S, PERSISTENCE_MODEL_VERSION
from ..core.numeric import finite_float
from ..exceptions.base_exceptions import ExternalServiceError
from ..schemas.common_schemas import ModelIdEnum, ModelSelection
from ..schemas.telemetry_schemas import ForecastOut
from .knp_client import KnpInferenceClient
from .predictors import (
    KnpHealthInfo,
    PersistencePredictor,
    Predictor,
    PredictOutcome,
    with_forecast_bounds,
)

if TYPE_CHECKING:
    from realtime_features import MinuteFeatureRecord


class PredictorRouter:
    """Routes forecasts between KNP hybrid-v2 and local persistence with cooldown."""

    _knp: Predictor
    _persistence: Predictor
    _retry_cooldown_s: float
    _monotonic: Callable[[], float]
    _knp_connected: bool
    _knp_model_version: str | None
    _knp_latency_ms: float | None
    _in_fallback: bool
    _retry_after_s: float
    _synced_devices: set[str]

    def __init__(
        self,
        knp_client: Predictor,
        *,
        persistence: Predictor | None = None,
        retry_cooldown_s: float = KNP_RETRY_COOLDOWN_S,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._knp = knp_client
        self._persistence = persistence or PersistencePredictor()
        self._retry_cooldown_s = max(0.0, float(retry_cooldown_s))
        self._monotonic = monotonic
        self._knp_connected = False
        self._knp_model_version = None
        self._knp_latency_ms = None
        self._in_fallback = False
        self._retry_after_s = 0.0
        self._synced_devices = set()

    async def check_health(self, *, timeout_s: float | None = None) -> KnpHealthInfo:
        """Probe KNP /health and update cached connectivity and model version."""
        info = await self._knp.health(timeout_s=timeout_s)
        self._knp_connected = info.connected
        self._knp_latency_ms = info.latency_ms
        if info.connected and info.model_version:
            self._knp_model_version = info.model_version
        return info

    def active_model_id(
        self,
        requested_model: ModelSelection = "auto",
    ) -> ModelIdEnum:
        if requested_model == ModelIdEnum.PERSISTENCE.value:
            return ModelIdEnum.PERSISTENCE
        if self._knp_connected and not self._in_fallback:
            return ModelIdEnum.KNP_SNN
        return ModelIdEnum.PERSISTENCE

    def active_model_version(
        self,
        requested_model: ModelSelection = "auto",
    ) -> str | None:
        if self.active_model_id(requested_model) is ModelIdEnum.KNP_SNN:
            return self._knp_model_version
        return PERSISTENCE_MODEL_VERSION

    def is_knp_connected(self) -> bool:
        return self._knp_connected

    def is_in_fallback(self) -> bool:
        return self._in_fallback

    def knp_model_version(self) -> str | None:
        return self._knp_model_version

    def knp_latency_ms(self) -> float | None:
        return self._knp_latency_ms

    async def reset_device(
        self,
        device_id: str,
        *,
        notify_remote: bool = True,
    ) -> None:
        self._synced_devices.discard(device_id)
        if notify_remote:
            await self._knp.reset(device_id)

    def reset_fallback_state(self) -> None:
        self._in_fallback = False
        self._retry_after_s = 0.0
        self._synced_devices.clear()

    async def predict(
        self,
        record: MinuteFeatureRecord,
        *,
        requested_model: ModelSelection = "auto",
        deviation_cpu_c: float | None = None,
    ) -> PredictOutcome:
        """Route a minute record to KNP or persistence with fallback signals."""
        if requested_model == ModelIdEnum.PERSISTENCE.value:
            forecast = await self._predict_persistence(
                record, deviation_cpu_c=deviation_cpu_c, is_fallback=False
            )
            return PredictOutcome(forecast=forecast)

        if finite_float(record.cpu_temp_c) is None:
            # Avoid KNP HTTP 422 on missing cpu_temp_c without poisoning KNP cooldown.
            forecast = await self._predict_persistence(
                record,
                deviation_cpu_c=deviation_cpu_c,
                is_fallback=self._in_fallback,
            )
            return PredictOutcome(forecast=forecast)

        if self._in_fallback and self._monotonic() < self._retry_after_s:
            forecast = await self._predict_persistence(
                record, deviation_cpu_c=deviation_cpu_c, is_fallback=True
            )
            return PredictOutcome(forecast=forecast)

        return await self._predict_via_knp_or_fallback(
            record,
            deviation_cpu_c=deviation_cpu_c,
        )

    async def _predict_persistence(
        self,
        record: MinuteFeatureRecord,
        *,
        deviation_cpu_c: float | None,
        is_fallback: bool,
    ) -> ForecastOut:
        forecast = await self._persistence.predict(
            record,
            deviation_cpu_c=deviation_cpu_c,
        )
        return (
            forecast.model_copy(update={"is_fallback": True})
            if is_fallback and not forecast.is_fallback
            else forecast
        )

    async def _predict_via_knp_or_fallback(
        self,
        record: MinuteFeatureRecord,
        *,
        deviation_cpu_c: float | None,
    ) -> PredictOutcome:
        if not self._knp_connected:
            health_info = await self.check_health()
            if not health_info.connected:
                return await self._fallback_outcome(
                    record,
                    deviation_cpu_c=deviation_cpu_c,
                    error_detail=health_info.detail or "KNP service unavailable",
                )

        need_reset = bool(record.history_reset) or (
            record.device_id not in self._synced_devices
        )
        try:
            forecast = await self._knp.predict(
                record,
                deviation_cpu_c=deviation_cpu_c,
                history_reset=need_reset,
            )
        except ExternalServiceError as exc:
            return await self._fallback_outcome(
                record,
                deviation_cpu_c=deviation_cpu_c,
                error_detail=exc.detail,
            )

        recovered = self._in_fallback
        self._in_fallback = False
        self._knp_connected = True
        self._retry_after_s = 0.0
        self._synced_devices.add(record.device_id)
        if forecast.model_version:
            self._knp_model_version = forecast.model_version
        if forecast.inference_ms is not None:
            self._knp_latency_ms = forecast.inference_ms
        return PredictOutcome(forecast=forecast, fallback_recovered=recovered)

    async def _fallback_outcome(
        self,
        record: MinuteFeatureRecord,
        *,
        deviation_cpu_c: float | None,
        error_detail: str,
    ) -> PredictOutcome:
        was_fallback = self._in_fallback
        self._knp_connected = False
        self._in_fallback = True
        self._retry_after_s = self._monotonic() + self._retry_cooldown_s
        self._synced_devices.discard(record.device_id)
        forecast = await self._predict_persistence(
            record,
            deviation_cpu_c=deviation_cpu_c,
            is_fallback=True,
        )
        return PredictOutcome(
            forecast=forecast,
            fallback_entered=not was_fallback,
            error_detail=error_detail,
        )


__all__ = [
    "KnpHealthInfo",
    "KnpInferenceClient",
    "PersistencePredictor",
    "PredictOutcome",
    "Predictor",
    "PredictorRouter",
    "with_forecast_bounds",
]
