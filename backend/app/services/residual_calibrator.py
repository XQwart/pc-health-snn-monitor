from __future__ import annotations

import statistics
from collections import deque
from enum import Enum, auto
from typing import Final

from ..core.constants import (
    CALIBRATION_MIN_PAIRS,
    CALM_STAGES,
    MINUTE_RING_BUFFER_SIZE,
)
from ..core.numeric import finite_float
from ..core.time_utils import is_consecutive_minute
from ..schemas.telemetry_schemas import (
    CalibrationOut,
    CalibrationStatusEnum,
    TelemetryMinuteOut,
)
from ..schemas.threshold_schemas import ThresholdsOut

_STAT_PRECISION: Final[int] = 4
_MIN_STDEV_SAMPLES: Final[int] = 2


class _Unset(Enum):
    TOKEN = auto()


def _measured_cpu_temp(minute: TelemetryMinuteOut) -> float | None:
    if "cpu_temp_c" in minute.filled_fields:
        return None
    return finite_float(minute.cpu_temp_c)


class ResidualCalibrator:
    """Online 3*sigma residual calibrator over calm consecutive UTC minute pairs."""

    _min_pairs: int
    _residuals: deque[float]
    _pairs_collected: int
    _sigma_cpu_c: float | None
    _auto_deviation_cpu_c: float | None
    _effective_deviation_cpu_c: float | None
    _manual_t_base_cpu_c: float | None
    _manual_t_base_gpu_c: float | None
    _observed_t_base_cpu_c: float | None
    _observed_t_base_gpu_c: float | None
    _has_seen_minute: bool
    _last_calm_ts: str | None
    _calibrated: bool

    def __init__(self, min_pairs: int = CALIBRATION_MIN_PAIRS) -> None:
        if min_pairs < 1:
            raise ValueError("min_pairs must be >= 1")
        self._min_pairs = min_pairs
        self._residuals = deque(maxlen=MINUTE_RING_BUFFER_SIZE)
        self.reset()

    def reset(self) -> None:
        self._residuals.clear()
        self._pairs_collected = 0
        self._sigma_cpu_c = None
        self._auto_deviation_cpu_c = None
        self._effective_deviation_cpu_c = None
        self._manual_t_base_cpu_c = None
        self._manual_t_base_gpu_c = None
        self._observed_t_base_cpu_c = None
        self._observed_t_base_gpu_c = None
        self._has_seen_minute = False
        self._last_calm_ts = None
        self._calibrated = False

    def effective_deviation_cpu_c(self, thresholds: ThresholdsOut) -> float | None:
        """Return manual override deviation or calibrated k * sigma corridor."""
        if thresholds.deviation_cpu_c is not None:
            return float(thresholds.deviation_cpu_c)
        if not self._calibrated:
            return None
        return round(thresholds.deviation_sigma_k * self._raw_sigma(), _STAT_PRECISION)

    def observe(
        self,
        minute: TelemetryMinuteOut,
        thresholds: ThresholdsOut,
    ) -> bool:
        """Ingest one minute; return True on the exact transition to CALIBRATED."""
        self._sync_baselines_from_minute(thresholds, minute)
        is_calm = minute.stage in CALM_STAGES
        cpu_measured = _measured_cpu_temp(minute)
        predicted = finite_float(minute.predicted_cpu_temp_c)
        is_continuous = (not self._has_seen_minute) or is_consecutive_minute(
            self._last_calm_ts, minute.timestamp
        )

        if (
            not minute.history_reset
            and is_calm
            and cpu_measured is not None
            and predicted is not None
            and is_continuous
        ):
            self._residuals.append(cpu_measured - predicted)
            self._pairs_collected += 1

        self._advance_continuity_state(
            minute.timestamp,
            is_calm=is_calm,
            cpu_measured=cpu_measured,
            history_reset=minute.history_reset,
        )
        was_calibrated = self._calibrated
        self._calibrated = self._pairs_collected >= self._min_pairs
        self._update_stats(thresholds)
        return not was_calibrated and self._calibrated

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
        if fallback_t_base_cpu_c is not _Unset.TOKEN:
            self._observed_t_base_cpu_c = fallback_t_base_cpu_c
        if fallback_t_base_gpu_c is not _Unset.TOKEN:
            self._observed_t_base_gpu_c = fallback_t_base_gpu_c
        self._update_stats(thresholds)
        return self.status(thresholds)

    def status(self, thresholds: ThresholdsOut | None = None) -> CalibrationOut:
        if self._pairs_collected == 0:
            state = CalibrationStatusEnum.NOT_STARTED
        elif not self._calibrated:
            state = CalibrationStatusEnum.CALIBRATING
        else:
            state = CalibrationStatusEnum.CALIBRATED

        if thresholds is not None:
            deviation = self.effective_deviation_cpu_c(thresholds)
            t_base_cpu = (
                thresholds.t_base_cpu_c
                if thresholds.t_base_cpu_c is not None
                else self._observed_t_base_cpu_c
            )
            t_base_gpu = (
                thresholds.t_base_gpu_c
                if thresholds.t_base_gpu_c is not None
                else self._observed_t_base_gpu_c
            )
        else:
            deviation = self._effective_deviation_cpu_c
            t_base_cpu = (
                self._manual_t_base_cpu_c
                if self._manual_t_base_cpu_c is not None
                else self._observed_t_base_cpu_c
            )
            t_base_gpu = (
                self._manual_t_base_gpu_c
                if self._manual_t_base_gpu_c is not None
                else self._observed_t_base_gpu_c
            )

        return CalibrationOut(
            status=state,
            pairs_collected=self._pairs_collected,
            min_pairs_required=self._min_pairs,
            t_base_cpu_c=t_base_cpu,
            t_base_gpu_c=t_base_gpu,
            sigma_cpu_c=self._sigma_cpu_c,
            deviation_cpu_c=deviation,
        )

    def _raw_sigma(self) -> float:
        if len(self._residuals) < _MIN_STDEV_SAMPLES:
            return 0.0
        return float(statistics.stdev(self._residuals))

    def _update_stats(self, thresholds: ThresholdsOut) -> None:
        if self._calibrated:
            raw_sigma = self._raw_sigma()
            self._sigma_cpu_c = round(raw_sigma, _STAT_PRECISION)
            self._auto_deviation_cpu_c = round(
                thresholds.deviation_sigma_k * raw_sigma,
                _STAT_PRECISION,
            )
        else:
            self._sigma_cpu_c = None
            self._auto_deviation_cpu_c = None
        self._effective_deviation_cpu_c = self.effective_deviation_cpu_c(thresholds)

    def _sync_baselines_from_minute(
        self,
        thresholds: ThresholdsOut,
        minute: TelemetryMinuteOut,
    ) -> None:
        self._manual_t_base_cpu_c = thresholds.t_base_cpu_c
        self._manual_t_base_gpu_c = thresholds.t_base_gpu_c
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
        history_reset: bool,
    ) -> None:
        self._has_seen_minute = True
        if is_calm and cpu_measured is not None:
            self._last_calm_ts = timestamp
        elif history_reset or not is_calm:
            self._last_calm_ts = None
