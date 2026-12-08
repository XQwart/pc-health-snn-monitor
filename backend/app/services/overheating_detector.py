from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

from ..core.constants import (
    GPU_ANY_THERMAL_MASK,
    GPU_HW_THERMAL_BIT,
    GPU_SW_THERMAL_BIT,
)
from ..core.numeric import finite_float
from ..core.time_utils import is_consecutive_minute, utc_now_iso
from ..schemas.event_schemas import (
    AlertCode,
    EventSeverityEnum,
    HealthAssessmentOut,
    HealthStatusEnum,
)
from ..schemas.telemetry_schemas import (
    CalibrationOut,
    CalibrationStatusEnum,
    ForecastOut,
    TelemetryMinuteOut,
)
from ..schemas.threshold_schemas import GpuRuleEnum, ThresholdsOut

_TITLE_BY_STATUS: Final[dict[HealthStatusEnum, str]] = {
    HealthStatusEnum.NORMAL: "Всё в пределах нормы",
    HealthStatusEnum.WARNING: "Обнаружен нетипичный рост температуры",
    HealthStatusEnum.CRITICAL: "Критическое состояние оборудования",
    HealthStatusEnum.CALIBRATING: "Идёт калибровка базовой нормы",
    HealthStatusEnum.UNKNOWN: "Нет актуальных измерений",
}
_NORMAL_DESCRIPTION: Final[str] = (
    "Температура соответствует норме. Признаков перегрева не обнаружено."
)
_UNKNOWN_DESCRIPTION: Final[str] = (
    "Нет актуальных измерений температуры CPU. "
    "Проверьте датчики или запустите сессию мониторинга."
)
_FLOAT_BOUNDARY_EPS: Final[float] = 1e-12


@dataclass(frozen=True, slots=True)
class DeviationContext:
    cpu_deviation_c: float | None = None
    profile_key: tuple[str, str] | None = None
    use_threshold_fallback: bool = True


@dataclass(frozen=True, slots=True)
class IncidentSpec:
    code: str
    severity: EventSeverityEnum
    title: str
    message: str
    metrics_snapshot: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _ChannelResidual:
    label: str
    dev_code: AlertCode
    fc_code: AlertCode
    residual: float | None
    deviation_c: float | None
    run_len: int
    predicted_c: float | None
    warn_c: float | None
    include_residual_key: bool


def measured_float(minute: TelemetryMinuteOut, field: str) -> float | None:
    if field in minute.filled_fields:
        return None
    return finite_float(getattr(minute, field, None))


def _measured_cpu_peak(minute: TelemetryMinuteOut) -> float | None:
    peak = measured_float(minute, "cpu_temp_max_c")
    return peak if peak is not None else measured_float(minute, "cpu_temp_c")


def _measured_cpu_residual(minute: TelemetryMinuteOut) -> float | None:
    if minute.is_filled or "cpu_temp_c" in minute.filled_fields:
        return None
    residual = finite_float(minute.residual_cpu_c)
    if residual is not None:
        return residual
    measured = finite_float(minute.cpu_temp_c)
    predicted = finite_float(minute.predicted_cpu_temp_c)
    return None if measured is None or predicted is None else measured - predicted


def _measured_gpu_residual(minute: TelemetryMinuteOut) -> float | None:
    measured = measured_float(minute, "gpu_temp_c")
    predicted = finite_float(minute.predicted_gpu_temp_c)
    return None if measured is None or predicted is None else measured - predicted


def _is_gpu_thermal_throttling(
    minute: TelemetryMinuteOut,
    thresholds: ThresholdsOut,
) -> bool:
    if "gpu_throttle_reasons" in minute.filled_fields:
        return False
    mask = minute.gpu_throttle_reasons
    if mask is None or mask <= 0:
        return False
    if thresholds.gpu_rule is GpuRuleEnum.BASE:
        return (mask & GPU_ANY_THERMAL_MASK) != 0
    if (mask & GPU_HW_THERMAL_BIT) != 0:
        return True
    if (mask & GPU_SW_THERMAL_BIT) == 0:
        return False
    gpu_temp = measured_float(minute, "gpu_temp_c")
    return (
        gpu_temp is not None
        and thresholds.gpu_warn_c is not None
        and gpu_temp >= thresholds.gpu_warn_c
    )


def base_metrics_snapshot(minute: TelemetryMinuteOut) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "cpu_temp_c": minute.cpu_temp_c,
        "cpu_temp_max_c": minute.cpu_temp_max_c,
        "predicted_cpu_temp_c": minute.predicted_cpu_temp_c,
        "residual_cpu_c": minute.residual_cpu_c,
        "cpu_throttle_cnt": minute.cpu_throttle_cnt,
    }
    if minute.gpu_temp_c is not None or minute.gpu_throttle_reasons is not None:
        snapshot["gpu_temp_c"] = minute.gpu_temp_c
        snapshot["gpu_throttle_reasons"] = minute.gpu_throttle_reasons
    return snapshot


def unknown_health(timestamp: str | None = None) -> HealthAssessmentOut:
    return HealthAssessmentOut(
        status=HealthStatusEnum.UNKNOWN,
        reasons=[],
        title=_TITLE_BY_STATUS[HealthStatusEnum.UNKNOWN],
        description=_UNKNOWN_DESCRIPTION,
        updated_at=timestamp or utc_now_iso(),
    )


def _build_deviation_incident(
    channel: _ChannelResidual,
    base_snap: dict[str, Any],
) -> IncidentSpec:
    tag = channel.label.lower()
    snapshot: dict[str, Any] = {
        **base_snap,
        f"deviation_{tag}_c": channel.deviation_c,
        "consecutive_minutes": channel.run_len,
    }
    if channel.include_residual_key:
        snapshot[f"residual_{tag}_c"] = channel.residual
    return IncidentSpec(
        code=channel.dev_code.value,
        severity=EventSeverityEnum.WARNING,
        title=f"Аномальный нагрев {channel.label}",
        message=(
            f"Температура {channel.label} на {channel.residual:.1f} °C выше прогноза "
            f"{channel.run_len} мин подряд (порог {channel.deviation_c:.1f} °C)."
        ),
        metrics_snapshot=snapshot,
    )


def _build_forecast_incident(
    channel: _ChannelResidual,
    base_snap: dict[str, Any],
) -> IncidentSpec:
    tag = channel.label.lower()
    return IncidentSpec(
        code=channel.fc_code.value,
        severity=EventSeverityEnum.WARNING,
        title=f"Прогноз превышения порога {channel.label}",
        message=(
            f"Прогноз температуры {channel.label} ({channel.predicted_c:.1f} °C) "
            f"превышает порог предупреждения {channel.warn_c:.1f} °C."
        ),
        metrics_snapshot={
            **base_snap,
            f"forecast_{tag}_temp_c": channel.predicted_c,
            f"{tag}_warn_c": channel.warn_c,
        },
    )


class _ConsecutiveRunCounter:
    """Tracks consecutive continuous UTC minutes where a threshold is exceeded."""

    count: int
    last_timestamp: str | None
    last_profile_key: tuple[str, str] | None

    def __init__(self) -> None:
        self.count = 0
        self.last_timestamp = None
        self.last_profile_key = None

    def update(
        self,
        timestamp: str,
        exceeded: bool,
        *,
        history_reset: bool,
        profile_key: tuple[str, str] | None = None,
    ) -> int:
        if history_reset or not exceeded:
            self.reset()
            return 0
        if (
            self.count > 0
            and self.last_profile_key == profile_key
            and is_consecutive_minute(self.last_timestamp, timestamp)
        ):
            self.count += 1
        else:
            self.count = 1
        self.last_timestamp = timestamp
        self.last_profile_key = profile_key
        return self.count

    def reset(self) -> None:
        self.count = 0
        self.last_timestamp = None
        self.last_profile_key = None


class OverheatingDetector:
    """Evaluates hardware critical and predictive warning rules per UTC minute."""

    _cpu_dev_counter: _ConsecutiveRunCounter
    _gpu_dev_counter: _ConsecutiveRunCounter

    def __init__(self) -> None:
        self._cpu_dev_counter = _ConsecutiveRunCounter()
        self._gpu_dev_counter = _ConsecutiveRunCounter()

    def reset_run_counters(self) -> None:
        self._cpu_dev_counter.reset()
        self._gpu_dev_counter.reset()

    def evaluate(
        self,
        minute: TelemetryMinuteOut,
        forecast: ForecastOut | None,
        thresholds: ThresholdsOut,
        *,
        calibration: CalibrationOut | None = None,
        deviation: DeviationContext | None = None,
    ) -> tuple[HealthAssessmentOut, list[IncidentSpec]]:
        """Evaluate critical and warning rules with priority critical > warning."""
        channels = self._build_channel_residuals(
            minute, forecast, thresholds, deviation
        )
        critical = self._collect_critical_incidents(minute, thresholds)
        if critical:
            return self._build_health(
                HealthStatusEnum.CRITICAL, critical, minute.timestamp
            ), critical

        warnings = self._collect_warning_incidents(minute, thresholds, channels)
        if warnings:
            return self._build_health(
                HealthStatusEnum.WARNING, warnings, minute.timestamp
            ), warnings

        return self._build_non_alert_health(minute, calibration), []

    def _build_channel_residuals(
        self,
        minute: TelemetryMinuteOut,
        forecast: ForecastOut | None,
        thresholds: ThresholdsOut,
        deviation: DeviationContext | None,
    ) -> tuple[_ChannelResidual, _ChannelResidual]:
        cpu_res = _measured_cpu_residual(minute)
        ctx = deviation or DeviationContext()
        eff_cpu = (
            ctx.cpu_deviation_c
            if ctx.cpu_deviation_c is not None or not ctx.use_threshold_fallback
            else thresholds.deviation_cpu_c
        )
        cpu_exceeded = (
            cpu_res is not None
            and eff_cpu is not None
            and cpu_res > eff_cpu + _FLOAT_BOUNDARY_EPS
        )
        cpu_run = self._cpu_dev_counter.update(
            minute.timestamp,
            cpu_exceeded,
            history_reset=minute.history_reset,
            profile_key=ctx.profile_key,
        )
        gpu_res = _measured_gpu_residual(minute)
        eff_gpu = thresholds.deviation_gpu_c
        gpu_exceeded = (
            gpu_res is not None
            and eff_gpu is not None
            and gpu_res > eff_gpu + _FLOAT_BOUNDARY_EPS
        )
        gpu_run = self._gpu_dev_counter.update(
            minute.timestamp,
            gpu_exceeded,
            history_reset=minute.history_reset,
            profile_key=ctx.profile_key,
        )
        return (
            _ChannelResidual(
                label="CPU",
                dev_code=AlertCode.DEV_CPU,
                fc_code=AlertCode.FC_CPU,
                residual=cpu_res,
                deviation_c=eff_cpu,
                run_len=cpu_run,
                predicted_c=forecast.pred_cpu_temp_c if forecast is not None else None,
                warn_c=thresholds.cpu_warn_c,
                include_residual_key=False,
            ),
            _ChannelResidual(
                label="GPU",
                dev_code=AlertCode.DEV_GPU,
                fc_code=AlertCode.FC_GPU,
                residual=gpu_res,
                deviation_c=eff_gpu,
                run_len=gpu_run,
                predicted_c=forecast.pred_gpu_temp_c if forecast is not None else None,
                warn_c=thresholds.gpu_warn_c,
                include_residual_key=True,
            ),
        )

    def _collect_critical_incidents(
        self,
        minute: TelemetryMinuteOut,
        thresholds: ThresholdsOut,
    ) -> list[IncidentSpec]:
        incidents: list[IncidentSpec] = []
        base_snap = base_metrics_snapshot(minute)
        cpu_peak = _measured_cpu_peak(minute)
        if (
            cpu_peak is not None
            and thresholds.cpu_crit_c is not None
            and cpu_peak >= thresholds.cpu_crit_c
        ):
            incidents.append(
                IncidentSpec(
                    code=AlertCode.CRIT_CPU_TEMP.value,
                    severity=EventSeverityEnum.CRITICAL,
                    title="Критическая температура CPU",
                    message=(
                        f"Пиковая температура CPU ({cpu_peak:.1f} °C) достигла "
                        f"критического порога {thresholds.cpu_crit_c:.1f} °C."
                    ),
                    metrics_snapshot={
                        **base_snap,
                        "cpu_peak_c": cpu_peak,
                        "cpu_crit_c": thresholds.cpu_crit_c,
                    },
                )
            )
        if (
            "cpu_throttle_cnt" not in minute.filled_fields
            and (minute.cpu_throttle_cnt or 0) > 0
        ):
            incidents.append(
                IncidentSpec(
                    code=AlertCode.CRIT_CPU_THROTTLE.value,
                    severity=EventSeverityEnum.CRITICAL,
                    title="Тепловой троттлинг CPU",
                    message=(
                        "Зафиксирован тепловой троттлинг CPU "
                        f"(событий за минуту: {minute.cpu_throttle_cnt})."
                    ),
                    metrics_snapshot=base_snap,
                )
            )
        gpu_temp = measured_float(minute, "gpu_temp_c")
        if (
            gpu_temp is not None
            and thresholds.gpu_crit_c is not None
            and gpu_temp >= thresholds.gpu_crit_c
        ):
            incidents.append(
                IncidentSpec(
                    code=AlertCode.CRIT_GPU_TEMP.value,
                    severity=EventSeverityEnum.CRITICAL,
                    title="Критическая температура GPU",
                    message=(
                        f"Температура GPU ({gpu_temp:.1f} °C) достигла "
                        f"критического порога {thresholds.gpu_crit_c:.1f} °C."
                    ),
                    metrics_snapshot={**base_snap, "gpu_crit_c": thresholds.gpu_crit_c},
                )
            )
        if _is_gpu_thermal_throttling(minute, thresholds):
            mask = minute.gpu_throttle_reasons or 0
            note = f", температура: {gpu_temp:.1f} °C" if gpu_temp is not None else ""
            incidents.append(
                IncidentSpec(
                    code=AlertCode.CRIT_GPU_THROTTLE.value,
                    severity=EventSeverityEnum.CRITICAL,
                    title="Тепловой троттлинг GPU",
                    message=(
                        "Зафиксирован тепловой троттлинг GPU "
                        f"(маска NVML: 0x{mask:x}{note})."
                    ),
                    metrics_snapshot={
                        **base_snap,
                        "gpu_rule": thresholds.gpu_rule.value,
                    },
                )
            )
        return incidents

    @staticmethod
    def _collect_warning_incidents(
        minute: TelemetryMinuteOut,
        thresholds: ThresholdsOut,
        channels: Sequence[_ChannelResidual],
    ) -> list[IncidentSpec]:
        incidents: list[IncidentSpec] = []
        base_snap = base_metrics_snapshot(minute)
        for ch in channels:
            if (
                ch.run_len >= thresholds.consecutive_minutes
                and ch.residual is not None
                and ch.deviation_c is not None
            ):
                incidents.append(_build_deviation_incident(ch, base_snap))
            if (
                ch.predicted_c is not None
                and ch.warn_c is not None
                and ch.predicted_c > ch.warn_c
            ):
                incidents.append(_build_forecast_incident(ch, base_snap))
        return incidents

    @staticmethod
    def _build_health(
        health_status: HealthStatusEnum,
        incidents: Sequence[IncidentSpec],
        timestamp: str,
    ) -> HealthAssessmentOut:
        return HealthAssessmentOut(
            status=health_status,
            reasons=[incident.code for incident in incidents],
            title=_TITLE_BY_STATUS[health_status],
            description=" ".join(incident.message for incident in incidents),
            updated_at=timestamp,
        )

    @staticmethod
    def _build_non_alert_health(
        minute: TelemetryMinuteOut,
        calibration: CalibrationOut | None,
    ) -> HealthAssessmentOut:
        if minute.cpu_temp_c is None:
            return unknown_health(minute.timestamp)
        if (
            calibration is not None
            and calibration.status is CalibrationStatusEnum.CALIBRATING
        ):
            return HealthAssessmentOut(
                status=HealthStatusEnum.CALIBRATING,
                reasons=[],
                title=_TITLE_BY_STATUS[HealthStatusEnum.CALIBRATING],
                description=(
                    f"Собрано {calibration.pairs_collected} из "
                    f"{calibration.min_pairs_required} спокойных минутных пар для "
                    "расчёта порога 3σ. Аппаратные пороги активны."
                ),
                updated_at=minute.timestamp,
            )
        return HealthAssessmentOut(
            status=HealthStatusEnum.NORMAL,
            reasons=[],
            title=_TITLE_BY_STATUS[HealthStatusEnum.NORMAL],
            description=_NORMAL_DESCRIPTION,
            updated_at=minute.timestamp,
        )
