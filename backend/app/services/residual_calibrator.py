from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Final

from ..core.constants import (
    CALIBRATION_MIN_PAIRS,
    CALM_STAGES,
    DEFAULT_DEVIATION_SIGMA_K,
)
from ..core.numeric import finite_float
from ..core.time_utils import is_consecutive_minute
from ..schemas.telemetry_schemas import (
    CalibrationOut,
    CalibrationStatusEnum,
    ForecastOut,
    TelemetryMinuteOut,
)
from ..schemas.threshold_schemas import ThresholdsOut

ModelProfileKey = tuple[str, str]

_STAT_PRECISION: Final[int] = 4
_MIN_STDEV_SAMPLES: Final[int] = 2


class _Unset(Enum):
    TOKEN = auto()


@dataclass(slots=True)
class _ModelCalibrationProfile:
    residuals: list[float] = field(default_factory=list)
    pairs_collected: int = 0
    calibrated: bool = False
    mean_error_c: float | None = None
    sigma_c: float | None = None

    def add_residual(self, residual: float, min_pairs: int) -> bool:
        """Record one calm residual while uncalibrated; return True once frozen."""
        if self.calibrated:
            return False
        self.residuals.append(residual)
        self.pairs_collected = len(self.residuals)
        if self.pairs_collected < min_pairs:
            return False
        self.mean_error_c = float(statistics.fmean(self.residuals))
        self.sigma_c = (
            float(statistics.stdev(self.residuals))
            if self.pairs_collected >= _MIN_STDEV_SAMPLES
            else 0.0
        )
        self.calibrated = True
        return True

    def auto_deviation_c(self, sigma_k: float) -> float | None:
        if not self.calibrated or self.mean_error_c is None or self.sigma_c is None:
            return None
        return round(self.mean_error_c + sigma_k * self.sigma_c, _STAT_PRECISION)

    def copy(self) -> _ModelCalibrationProfile:
        return _ModelCalibrationProfile(
            residuals=list(self.residuals),
            pairs_collected=self.pairs_collected,
            calibrated=self.calibrated,
            mean_error_c=self.mean_error_c,
            sigma_c=self.sigma_c,
        )


def profile_key_from_forecast(forecast: ForecastOut | None) -> ModelProfileKey | None:
    """Return isolated (model_name, model_version) key or None for fallback."""
    if forecast is None or forecast.is_fallback:
        return None
    return (forecast.model_name, forecast.model_version or "")


def _measured_cpu_temp(minute: TelemetryMinuteOut) -> float | None:
    if minute.is_filled or "cpu_temp_c" in minute.filled_fields:
        return None
    return finite_float(minute.cpu_temp_c)


def _rounded_optional(value: float | None) -> float | None:
    return round(value, _STAT_PRECISION) if value is not None else None


class ResidualCalibrator:
    """Per-model (mu + k * s) residual calibrator over calm consecutive UTC pairs."""

    _min_pairs: int
    _require_baseline: bool
    _profiles: dict[ModelProfileKey, _ModelCalibrationProfile]
    _active_profile_key: ModelProfileKey | None
    _last_calibrated_profile_key: ModelProfileKey | None
    _manual_t_base_cpu_c: float | None
    _manual_t_base_gpu_c: float | None
    _observed_t_base_cpu_c: float | None
    _observed_t_base_gpu_c: float | None
    _last_sigma_k: float
    _last_manual_deviation_cpu_c: float | None
    _has_seen_minute: bool
    _last_calm_ts: str | None
    _last_minute_had_base: bool

    def __init__(
        self,
        min_pairs: int = CALIBRATION_MIN_PAIRS,
        *,
        require_baseline: bool = False,
    ) -> None:
        if min_pairs < 1:
            raise ValueError("min_pairs must be >= 1")
        self._min_pairs = min_pairs
        self._require_baseline = require_baseline
        self._profiles = {}
        self.reset()

    def reset(self) -> None:
        self._profiles.clear()
        self._active_profile_key = None
        self._last_calibrated_profile_key = None
        self._manual_t_base_cpu_c = None
        self._manual_t_base_gpu_c = None
        self._observed_t_base_cpu_c = None
        self._observed_t_base_gpu_c = None
        self._last_sigma_k = DEFAULT_DEVIATION_SIGMA_K
        self._last_manual_deviation_cpu_c = None
        self.reset_continuity()

    @property
    def last_calibrated_profile_key(self) -> ModelProfileKey | None:
        return self._last_calibrated_profile_key

    def reset_continuity(self) -> None:
        """Reset minute continuity without dropping calibrated per-model profiles."""
        self._has_seen_minute = False
        self._last_calm_ts = None
        self._last_minute_had_base = False

    def adopt_from(self, other: ResidualCalibrator) -> None:
        """Copy pre-calibrated per-model profiles while keeping continuity reset."""
        self._profiles = {
            key: profile.copy() for key, profile in other._profiles.items()
        }
        self._active_profile_key = other._active_profile_key
        self._observed_t_base_cpu_c = other._observed_t_base_cpu_c
        self._observed_t_base_gpu_c = other._observed_t_base_gpu_c
        self.reset_continuity()

    def deviation_for_profile(
        self,
        profile_key: ModelProfileKey | None,
        thresholds: ThresholdsOut,
    ) -> float | None:
        """Return manual override or calibrated (mu + k * s) for one model profile."""
        if profile_key is None:
            return None
        if thresholds.deviation_cpu_c is not None:
            return float(thresholds.deviation_cpu_c)
        profile = self._profiles.get(profile_key)
        if profile is None:
            return None
        return profile.auto_deviation_c(thresholds.deviation_sigma_k)

    def deviation_for_forecast(
        self,
        forecast: ForecastOut | None,
        thresholds: ThresholdsOut,
    ) -> float | None:
        """Return deviation bound for forecast's model, or None during fallback."""
        return self.deviation_for_profile(
            profile_key_from_forecast(forecast),
            thresholds,
        )

    def effective_deviation_cpu_c(
        self,
        thresholds: ThresholdsOut,
        *,
        forecast: ForecastOut | None = None,
    ) -> float | None:
        """Return active or forecast-specific effective CPU deviation corridor."""
        if forecast is not None:
            return self.deviation_for_forecast(forecast, thresholds)
        if thresholds.deviation_cpu_c is not None:
            return float(thresholds.deviation_cpu_c)
        profile = self._active_profile()
        if profile is None:
            return None
        return profile.auto_deviation_c(thresholds.deviation_sigma_k)

    def observe(
        self,
        minute: TelemetryMinuteOut,
        thresholds: ThresholdsOut,
        *,
        previous_forecast: ForecastOut | None = None,
        active_forecast: ForecastOut | None = None,
    ) -> bool:
        """Ingest one minute; return True on the transition to CALIBRATED."""
        self._last_calibrated_profile_key = None
        self._sync_context_from_minute(thresholds, minute)
        prev_key = self._resolve_previous_profile_key(minute, previous_forecast)
        self._sync_active_profile_key(prev_key, active_forecast)

        is_calm = minute.stage in CALM_STAGES
        cpu_measured = _measured_cpu_temp(minute)
        predicted = finite_float(minute.predicted_cpu_temp_c)
        has_base_now = minute.cpu_temp_base_c is not None

        just_calibrated = False
        if (
            prev_key is not None
            and cpu_measured is not None
            and predicted is not None
            and self._can_record_pair(
                minute,
                is_calm=is_calm,
                has_base_now=has_base_now,
            )
        ):
            profile = self._profiles.setdefault(prev_key, _ModelCalibrationProfile())
            just_calibrated = profile.add_residual(
                cpu_measured - predicted,
                self._min_pairs,
            )
            if just_calibrated:
                self._last_calibrated_profile_key = prev_key

        self._advance_continuity_state(
            minute.timestamp,
            is_calm=is_calm,
            cpu_measured=cpu_measured,
            has_base_now=has_base_now,
        )
        return just_calibrated

    def recalculate(
        self,
        thresholds: ThresholdsOut,
        *,
        fallback_t_base_cpu_c: float | None | _Unset = _Unset.TOKEN,
        fallback_t_base_gpu_c: float | None | _Unset = _Unset.TOKEN,
    ) -> CalibrationOut:
        """Recompute corridor and sync baselines immediately after threshold edits."""
        self._manual_t_base_cpu_c = thresholds.t_base_cpu_c
        self._manual_t_base_gpu_c = thresholds.t_base_gpu_c
        self._last_sigma_k = thresholds.deviation_sigma_k
        self._last_manual_deviation_cpu_c = thresholds.deviation_cpu_c
        if fallback_t_base_cpu_c is not _Unset.TOKEN:
            self._observed_t_base_cpu_c = fallback_t_base_cpu_c
        if fallback_t_base_gpu_c is not _Unset.TOKEN:
            self._observed_t_base_gpu_c = fallback_t_base_gpu_c
        return self.status(thresholds)

    def status(
        self,
        thresholds: ThresholdsOut | None = None,
        *,
        t_base_override: tuple[float | None, float | None] | None = None,
        profile_key: ModelProfileKey | None = None,
    ) -> CalibrationOut:
        profile = self._resolve_profile(profile_key)
        pairs = profile.pairs_collected if profile is not None else 0
        calibrated = profile.calibrated if profile is not None else False
        state = self._resolve_status_enum(pairs, calibrated)

        sigma_k = (
            thresholds.deviation_sigma_k
            if thresholds is not None
            else self._last_sigma_k
        )
        manual_dev = (
            thresholds.deviation_cpu_c
            if thresholds is not None
            else self._last_manual_deviation_cpu_c
        )
        deviation = (
            float(manual_dev)
            if manual_dev is not None
            else (profile.auto_deviation_c(sigma_k) if profile is not None else None)
        )
        t_base_cpu, t_base_gpu = self._resolve_baselines(
            thresholds, t_base_override=t_base_override
        )
        mean_error = (
            _rounded_optional(profile.mean_error_c)
            if calibrated and profile is not None
            else None
        )
        sigma = (
            _rounded_optional(profile.sigma_c)
            if calibrated and profile is not None
            else None
        )
        return CalibrationOut(
            status=state,
            pairs_collected=pairs,
            min_pairs_required=self._min_pairs,
            t_base_cpu_c=t_base_cpu,
            t_base_gpu_c=t_base_gpu,
            mean_error_cpu_c=mean_error,
            sigma_cpu_c=sigma,
            deviation_cpu_c=deviation,
        )

    def _resolve_profile(
        self,
        profile_key: ModelProfileKey | None,
    ) -> _ModelCalibrationProfile | None:
        key = self._active_profile_key if profile_key is None else profile_key
        if key is None:
            return None
        return self._profiles.get(key)

    def _active_profile(self) -> _ModelCalibrationProfile | None:
        return self._resolve_profile(None)

    @staticmethod
    def _resolve_status_enum(pairs: int, calibrated: bool) -> CalibrationStatusEnum:
        if calibrated:
            return CalibrationStatusEnum.CALIBRATED
        if pairs > 0:
            return CalibrationStatusEnum.CALIBRATING
        return CalibrationStatusEnum.NOT_STARTED

    def _resolve_baselines(
        self,
        thresholds: ThresholdsOut | None,
        *,
        t_base_override: tuple[float | None, float | None] | None,
    ) -> tuple[float | None, float | None]:
        if t_base_override is not None:
            return t_base_override
        manual_cpu = (
            thresholds.t_base_cpu_c
            if thresholds is not None
            else self._manual_t_base_cpu_c
        )
        manual_gpu = (
            thresholds.t_base_gpu_c
            if thresholds is not None
            else self._manual_t_base_gpu_c
        )
        t_base_cpu = (
            manual_cpu if manual_cpu is not None else self._observed_t_base_cpu_c
        )
        t_base_gpu = (
            manual_gpu if manual_gpu is not None else self._observed_t_base_gpu_c
        )
        return t_base_cpu, t_base_gpu

    @staticmethod
    def _resolve_previous_profile_key(
        minute: TelemetryMinuteOut,
        previous_forecast: ForecastOut | None,
    ) -> ModelProfileKey | None:
        if previous_forecast is not None:
            return profile_key_from_forecast(previous_forecast)
        if minute.predicted_cpu_temp_c is not None:
            return (minute.active_model or "", "")
        return None

    def _sync_active_profile_key(
        self,
        prev_key: ModelProfileKey | None,
        active_forecast: ForecastOut | None,
    ) -> None:
        active_key = profile_key_from_forecast(active_forecast)
        if active_key is not None:
            self._active_profile_key = active_key
        elif prev_key is not None and self._active_profile_key is None:
            self._active_profile_key = prev_key

    def _can_record_pair(
        self,
        minute: TelemetryMinuteOut,
        *,
        is_calm: bool,
        has_base_now: bool,
    ) -> bool:
        if minute.history_reset or not is_calm:
            return False
        if self._has_seen_minute and not is_consecutive_minute(
            self._last_calm_ts, minute.timestamp
        ):
            return False
        if not self._require_baseline:
            return True
        return has_base_now and (
            not self._has_seen_minute or self._last_minute_had_base
        )

    def _sync_context_from_minute(
        self,
        thresholds: ThresholdsOut,
        minute: TelemetryMinuteOut,
    ) -> None:
        self._manual_t_base_cpu_c = thresholds.t_base_cpu_c
        self._manual_t_base_gpu_c = thresholds.t_base_gpu_c
        self._last_sigma_k = thresholds.deviation_sigma_k
        self._last_manual_deviation_cpu_c = thresholds.deviation_cpu_c
        if thresholds.t_base_cpu_c is None and minute.cpu_temp_base_c is not None:
            self._observed_t_base_cpu_c = minute.cpu_temp_base_c
        if thresholds.t_base_gpu_c is None and minute.gpu_temp_base_c is not None:
            self._observed_t_base_gpu_c = minute.gpu_temp_base_c

    def _advance_continuity_state(
        self,
        timestamp: str,
        *,
        is_calm: bool,
        cpu_measured: float | None,
        has_base_now: bool,
    ) -> None:
        self._has_seen_minute = True
        if is_calm and cpu_measured is not None:
            self._last_calm_ts = timestamp
            self._last_minute_had_base = has_base_now
            return
        self._last_calm_ts = None
        self._last_minute_had_base = False
