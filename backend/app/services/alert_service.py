from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from ..repositories.event_repository import EventRecordInput, EventRepository
from ..schemas.event_schemas import (
    AlertCode,
    AlertEventOut,
    EventSeverityEnum,
    HealthAssessmentOut,
)
from ..schemas.telemetry_schemas import (
    CalibrationOut,
    ForecastOut,
    TelemetryMinuteOut,
)
from ..schemas.threshold_schemas import ThresholdsOut
from .overheating_detector import (
    IncidentSpec,
    OverheatingDetector,
    base_metrics_snapshot,
    unknown_health,
)
from .residual_calibrator import ResidualCalibrator, _Unset

CODE_CRIT_CPU_TEMP: Final[str] = AlertCode.CRIT_CPU_TEMP.value
CODE_CRIT_CPU_THROTTLE: Final[str] = AlertCode.CRIT_CPU_THROTTLE.value
CODE_CRIT_GPU_TEMP: Final[str] = AlertCode.CRIT_GPU_TEMP.value
CODE_CRIT_GPU_THROTTLE: Final[str] = AlertCode.CRIT_GPU_THROTTLE.value
CODE_DEV_CPU: Final[str] = AlertCode.DEV_CPU.value
CODE_FC_CPU: Final[str] = AlertCode.FC_CPU.value
CODE_DEV_GPU: Final[str] = AlertCode.DEV_GPU.value
CODE_FC_GPU: Final[str] = AlertCode.FC_GPU.value
CODE_CALIBRATION_COMPLETED: Final[str] = AlertCode.CALIBRATION_COMPLETED.value

_DETECTOR_EVENT_CODES: Final[frozenset[str]] = frozenset(
    {
        CODE_CRIT_CPU_TEMP,
        CODE_CRIT_CPU_THROTTLE,
        CODE_CRIT_GPU_TEMP,
        CODE_CRIT_GPU_THROTTLE,
        CODE_DEV_CPU,
        CODE_FC_CPU,
        CODE_DEV_GPU,
        CODE_FC_GPU,
    }
)


@dataclass(frozen=True)
class EvaluationResult:
    health: HealthAssessmentOut
    emitted_events: list[AlertEventOut]
    calibration: CalibrationOut


class AlertService:
    """Coordinates residual calibration, overheating detection, and event lifecycle."""

    _event_repo: EventRepository
    _calibrator: ResidualCalibrator
    _detector: OverheatingDetector

    def __init__(
        self,
        event_repo: EventRepository,
        *,
        calibrator: ResidualCalibrator | None = None,
        detector: OverheatingDetector | None = None,
    ) -> None:
        self._event_repo = event_repo
        self._calibrator = calibrator or ResidualCalibrator()
        self._detector = detector or OverheatingDetector()

    def evaluate(
        self,
        minute: TelemetryMinuteOut,
        forecast: ForecastOut | None,
        thresholds: ThresholdsOut,
    ) -> EvaluationResult:
        """Evaluate a finalized minute, update incidents, and emit changed events."""
        just_calibrated = self._calibrator.observe(minute, thresholds)
        calibration = self._calibrator.status(thresholds)
        effective_dev = self._calibrator.effective_deviation_cpu_c(thresholds)

        health, incidents = self._detector.evaluate(
            minute,
            forecast,
            thresholds,
            calibration=calibration,
            effective_deviation_cpu_c=effective_dev,
        )
        emitted = self._sync_events(
            minute,
            incidents,
            just_calibrated=just_calibrated,
            calibration=calibration,
        )
        return EvaluationResult(
            health=health,
            emitted_events=emitted,
            calibration=calibration,
        )

    def calibration_status(
        self,
        thresholds: ThresholdsOut | None = None,
    ) -> CalibrationOut:
        return self._calibrator.status(thresholds)

    def effective_deviation_cpu_c(self, thresholds: ThresholdsOut) -> float | None:
        return self._calibrator.effective_deviation_cpu_c(thresholds)

    def on_thresholds_updated(
        self,
        thresholds: ThresholdsOut,
        *,
        fallback_t_base_cpu_c: float | None | _Unset = _Unset.TOKEN,
        fallback_t_base_gpu_c: float | None | _Unset = _Unset.TOKEN,
    ) -> CalibrationOut:
        """Recalculate residual corridor and baselines after PATCH /thresholds."""
        return self._calibrator.recalculate(
            thresholds,
            fallback_t_base_cpu_c=fallback_t_base_cpu_c,
            fallback_t_base_gpu_c=fallback_t_base_gpu_c,
        )

    def reset_run_counters(self) -> None:
        self._detector.reset_run_counters()

    def reset(self) -> None:
        self._calibrator.reset()
        self._detector.reset_run_counters()

    @staticmethod
    def unknown_health(timestamp: str | None = None) -> HealthAssessmentOut:
        return unknown_health(timestamp)

    def _sync_events(
        self,
        minute: TelemetryMinuteOut,
        incidents: Sequence[IncidentSpec],
        *,
        just_calibrated: bool,
        calibration: CalibrationOut,
    ) -> list[AlertEventOut]:
        emitted: list[AlertEventOut] = []

        if just_calibrated:
            sigma = calibration.sigma_cpu_c or 0.0
            dev = calibration.deviation_cpu_c or 0.0
            emitted.append(
                self._event_repo.record_oneshot(
                    EventRecordInput(
                        device_id=minute.device_id,
                        code=AlertCode.CALIBRATION_COMPLETED.value,
                        severity=EventSeverityEnum.INFO,
                        title="Калибровка отклонений завершена",
                        message=(
                            f"Собрано {calibration.pairs_collected} спокойных минут: "
                            f"σ = {sigma:.2f} °C, порог отклонения = {dev:.2f} °C."
                        ),
                        timestamp=minute.timestamp,
                        metrics_snapshot={
                            "pairs_collected": calibration.pairs_collected,
                            "sigma_cpu_c": calibration.sigma_cpu_c,
                            "deviation_cpu_c": calibration.deviation_cpu_c,
                            "t_base_cpu_c": calibration.t_base_cpu_c,
                        },
                    )
                )
            )

        triggered_codes: set[str] = set()
        for incident in incidents:
            triggered_codes.add(incident.code)
            event, changed = self._event_repo.upsert_active(
                EventRecordInput(
                    device_id=minute.device_id,
                    code=incident.code,
                    severity=incident.severity,
                    title=incident.title,
                    message=incident.message,
                    timestamp=minute.timestamp,
                    metrics_snapshot=incident.metrics_snapshot,
                )
            )
            if changed:
                emitted.append(event)

        active_detector_codes = (
            self._event_repo.active_codes(minute.device_id) & _DETECTOR_EVENT_CODES
        )
        resolved_snap = base_metrics_snapshot(minute)
        for cleared_code in sorted(active_detector_codes - triggered_codes):
            resolved = self._event_repo.resolve_active(
                device_id=minute.device_id,
                code=cleared_code,
                timestamp=minute.timestamp,
                metrics_snapshot=resolved_snap,
            )
            if resolved is not None:
                emitted.append(resolved)

        return emitted


__all__ = [
    "AlertCode",
    "AlertService",
    "CODE_CALIBRATION_COMPLETED",
    "CODE_CRIT_CPU_TEMP",
    "CODE_CRIT_CPU_THROTTLE",
    "CODE_CRIT_GPU_TEMP",
    "CODE_CRIT_GPU_THROTTLE",
    "CODE_DEV_CPU",
    "CODE_DEV_GPU",
    "CODE_FC_CPU",
    "CODE_FC_GPU",
    "EvaluationResult",
    "OverheatingDetector",
    "ResidualCalibrator",
    "unknown_health",
]
