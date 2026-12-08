from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Any

import httpx
from fastapi import status
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from ..core.constants import (
    KNP_HEALTH_PATH,
    KNP_PREDICT_PATH,
    KNP_RESET_PATH,
    LATENCY_PRECISION,
    MS_PER_SECOND,
)
from ..core.numeric import finite_float
from ..core.time_utils import parse_utc_iso
from ..exceptions.base_exceptions import ExternalServiceError
from ..schemas.common_schemas import ModelIdEnum
from ..schemas.telemetry_schemas import ForecastOut
from .predictors import (
    FORECAST_HORIZON,
    KnpHealthInfo,
    compute_forecast_bounds,
    normalize_forecast_timestamps,
)

if TYPE_CHECKING:
    from realtime_features import MinuteFeatureRecord

logger = logging.getLogger(__name__)


def _sanitize_features(
    raw_features: Mapping[str, Any],
) -> dict[str, float | int | None]:
    cleaned: dict[str, float | int | None] = {}
    for key, value in raw_features.items():
        if isinstance(value, bool):
            cleaned[key] = None
        elif isinstance(value, int):
            cleaned[key] = value
        else:
            cleaned[key] = finite_float(value)
    return cleaned


class _KnpHealthPayload(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore", allow_inf_nan=False)

    ready: bool
    status: str
    model_name: str = ModelIdEnum.KNP_SNN.value
    model_version: str | None = None


class _KnpPredictPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    device_id: str
    timestamp: str
    target_timestamp: str
    pred_cpu_temp_c: FiniteFloat | None = None
    pred_gpu_temp_c: FiniteFloat | None = None
    model_name: str = ModelIdEnum.KNP_SNN.value
    model_version: str | None = None
    inference_ms: Annotated[FiniteFloat, Field(ge=0.0)] | None = None


class KnpInferenceClient:
    """Async HTTP client aligned with the KNP hybrid-v2 inference microservice."""

    _http_client: httpx.AsyncClient
    _base_url: str

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        base_url: str | None = None,
    ) -> None:
        self._http_client = http_client
        self._base_url = (base_url or str(http_client.base_url)).rstrip("/")

    @property
    def model_name(self) -> str:
        return ModelIdEnum.KNP_SNN.value

    @property
    def base_url(self) -> str:
        return self._base_url

    async def health(self, *, timeout_s: float | None = None) -> KnpHealthInfo:
        """Query KNP /health with strict schema validation and optional timeout."""
        started = time.perf_counter()
        try:
            response = (
                await self._http_client.get(KNP_HEALTH_PATH, timeout=timeout_s)
                if timeout_s is not None
                else await self._http_client.get(KNP_HEALTH_PATH)
            )
            response.raise_for_status()
            payload = _KnpHealthPayload.model_validate(response.json())
        except (httpx.HTTPError, ValueError, ValidationError) as exc:
            return KnpHealthInfo(
                connected=False,
                model_name=self.model_name,
                detail=str(exc),
            )
        if not (payload.ready and payload.status == "ok"):
            return KnpHealthInfo(
                connected=False,
                model_name=payload.model_name,
                detail="KNP service is not ready",
            )
        elapsed_ms = round(
            max(0.0, (time.perf_counter() - started) * MS_PER_SECOND),
            LATENCY_PRECISION,
        )
        return KnpHealthInfo(
            connected=True,
            model_name=payload.model_name,
            model_version=payload.model_version,
            latency_ms=elapsed_ms,
        )

    async def reset(self, device_id: str) -> None:
        """Reset remote sliding window for `device_id`, ignoring non-fatal errors."""
        try:
            response = await self._http_client.post(
                KNP_RESET_PATH,
                json={"device_id": device_id},
            )
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict) or body.get("status") != "ok":
                logger.warning(
                    "Unexpected KNP reset payload for %s: %r", device_id, body
                )
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("KNP reset failed for device %s: %s", device_id, exc)

    async def predict(
        self,
        record: MinuteFeatureRecord,
        *,
        deviation_cpu_c: float | None = None,
        history_reset: bool | None = None,
    ) -> ForecastOut:
        """Call POST /predict with automatic one-shot retry on HTTP 409 Conflict."""
        ts_dt, ts_iso, target_iso = normalize_forecast_timestamps(record.timestamp)
        raw_features = record.to_model_dict(include_gpu=record.has_gpu())
        features = _sanitize_features(raw_features)
        reset_flag = bool(
            record.history_reset if history_reset is None else history_reset
        )
        started = time.perf_counter()

        try:
            response = await self._post_predict(
                record.device_id,
                ts_iso,
                features,
                history_reset=reset_flag,
            )
            if response.status_code == status.HTTP_409_CONFLICT and not reset_flag:
                logger.warning(
                    "KNP returned 409 Conflict for %s at %s; retrying with reset",
                    record.device_id,
                    ts_iso,
                )
                response = await self._post_predict(
                    record.device_id,
                    ts_iso,
                    features,
                    history_reset=True,
                )
            response.raise_for_status()
            payload = _KnpPredictPayload.model_validate(response.json())
            self._validate_response_identity(payload, record.device_id, ts_dt)
        except (httpx.HTTPError, ValueError, ValidationError) as exc:
            raise ExternalServiceError(f"Ошибка прогноза KNP: {exc}") from exc

        elapsed_ms = round(
            max(0.0, (time.perf_counter() - started) * MS_PER_SECOND),
            LATENCY_PRECISION,
        )
        lower_bound, upper_bound = compute_forecast_bounds(
            payload.pred_cpu_temp_c, deviation_cpu_c
        )
        return ForecastOut(
            timestamp=ts_iso,
            target_timestamp=target_iso,
            pred_cpu_temp_c=payload.pred_cpu_temp_c,
            pred_gpu_temp_c=payload.pred_gpu_temp_c,
            lower_bound_c=lower_bound,
            upper_bound_c=upper_bound,
            model_name=payload.model_name,
            model_version=payload.model_version,
            inference_ms=(
                payload.inference_ms if payload.inference_ms is not None else elapsed_ms
            ),
            is_fallback=False,
        )

    async def _post_predict(
        self,
        device_id: str,
        timestamp_iso: str,
        features: Mapping[str, float | int | None],
        *,
        history_reset: bool,
    ) -> httpx.Response:
        return await self._http_client.post(
            KNP_PREDICT_PATH,
            json={
                "device_id": device_id,
                "timestamp": timestamp_iso,
                "features": dict(features),
                "history_reset": history_reset,
            },
        )

    @staticmethod
    def _validate_response_identity(
        payload: _KnpPredictPayload,
        expected_device_id: str,
        expected_ts: datetime,
    ) -> None:
        if payload.device_id != expected_device_id:
            raise ValueError(
                f"KNP returned device_id={payload.device_id!r}, "
                f"expected {expected_device_id!r}"
            )
        actual_ts = parse_utc_iso(payload.timestamp)
        actual_target = parse_utc_iso(payload.target_timestamp)
        expected_target = expected_ts + FORECAST_HORIZON
        if actual_ts != expected_ts or actual_target != expected_target:
            raise ValueError(
                "KNP returned prediction timestamps for a different minute"
            )
