from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Any, Final, Literal

from realtime_features import (
    DeviceBaseline,
    MinuteFeatureProcessor,
    MinuteFeatureRecord,
    ProcessorConfig,
)
from realtime_features import (
    fit_baseline_from_csv as fit_csv_baseline,
)

from ..core.constants import (
    MIN_SAMPLES_PER_MIN_1S,
    MIN_SAMPLES_PER_MIN_60S,
    MINUTE_STEP_SECONDS,
)
from ..core.numeric import finite_float
from ..exceptions.base_exceptions import BadRequestError, UnprocessableEntityError
from ..schemas.common_schemas import ModelIdEnum
from ..schemas.event_schemas import HealthStatusEnum
from ..schemas.session_schemas import StartSessionOptions
from ..schemas.telemetry_schemas import TelemetryMinuteOut
from ..schemas.threshold_schemas import ThresholdsOut, ThresholdsUpdateRequest

MinuteRecord = MinuteFeatureRecord

_DEFAULT_BASELINE_STAGES: Final[tuple[str, ...]] = ("idle", "normal")
_FALLBACK_CALM_STAGES: Final[tuple[str, ...]] = ("cooldown",)
_NO_CALM_STAGES_FRAGMENT: Final[str] = "No calm minute records matching stages"


class _Unset(Enum):
    TOKEN = auto()


@dataclass(frozen=True, slots=True)
class MinuteContext:
    active_model: ModelIdEnum | str | None = None
    predicted_cpu_temp_c: float | None = None
    predicted_gpu_temp_c: float | None = None
    health_status: HealthStatusEnum = HealthStatusEnum.UNKNOWN
    reasons: Sequence[str] = ()


def _validate_optional_temp(value: float | None, label: str) -> float | None:
    if value is None:
        return None
    numeric = finite_float(value)
    if numeric is None:
        raise BadRequestError(f"Параметр '{label}' должен быть конечным числом.")
    return numeric


def _compute_residual_cpu(
    record: MinuteFeatureRecord,
    predicted_cpu_temp_c: float | None,
) -> float | None:
    if "cpu_temp_c" in record.filled_fields:
        return None
    measured = finite_float(record.cpu_temp_c)
    predicted = finite_float(predicted_cpu_temp_c)
    if measured is None or predicted is None:
        return None
    return measured - predicted


def _resolve_source(raw_source: str) -> Literal["pc", "m100"]:
    return "m100" if raw_source == "m100" else "pc"


def _resolve_model_name(active_model: ModelIdEnum | str | None) -> str | None:
    if isinstance(active_model, ModelIdEnum):
        return active_model.value
    return active_model


class FeaturePipelineService:
    """Typed wrapper over `realtime_features.MinuteFeatureProcessor`."""

    _default_config: ProcessorConfig
    _processor: MinuteFeatureProcessor

    def __init__(self, config: ProcessorConfig | None = None) -> None:
        self._default_config = config or ProcessorConfig(
            min_samples_per_min=MIN_SAMPLES_PER_MIN_1S,
            enable_online_baseline_fallback=True,
        )
        self._processor = MinuteFeatureProcessor(config=self._default_config)

    @property
    def config(self) -> ProcessorConfig:
        return self._processor.config

    @property
    def device_ids(self) -> tuple[str, ...]:
        return self._processor.device_ids

    def configure_for_step(self, step_s: int) -> None:
        """Align `min_samples_per_min` to 1s (30) or 60s (1) while keeping baselines."""
        min_samples = (
            MIN_SAMPLES_PER_MIN_60S
            if step_s >= MINUTE_STEP_SECONDS
            else MIN_SAMPLES_PER_MIN_1S
        )
        if self._processor.config.min_samples_per_min == min_samples:
            return
        updated_config = replace(
            self._processor.config,
            min_samples_per_min=min_samples,
        )
        self._processor = MinuteFeatureProcessor(
            config=updated_config,
            baselines=dict(self._processor._baselines),
        )

    def fit_baseline_from_csv(
        self,
        path: str | Path,
        device_id: str | None = None,
        *,
        method: Literal["median", "mean"] = "median",
        stages: tuple[str, ...] = _DEFAULT_BASELINE_STAGES,
    ) -> DeviceBaseline:
        """Fit and register T_base from a Unified Format calibration CSV."""
        try:
            baseline = fit_csv_baseline(
                path,
                device_id=device_id,
                method=method,
                stages=stages,
                config=self._default_config,
            )
            self._processor.set_baseline(baseline.device_id, baseline)
            return baseline
        except ValueError as exc:
            if (
                stages == _DEFAULT_BASELINE_STAGES
                and _NO_CALM_STAGES_FRAGMENT in str(exc)
            ):
                return self._fit_with_fallback_stages(
                    path, device_id=device_id, method=method
                )
            raise UnprocessableEntityError(
                f"Не удалось выполнить калибровку по файлу: {exc}"
            ) from exc
        except OSError as exc:
            raise UnprocessableEntityError(
                f"Ошибка чтения калибровочного файла: {exc}"
            ) from exc

    def _fit_with_fallback_stages(
        self,
        path: str | Path,
        *,
        device_id: str | None,
        method: Literal["median", "mean"],
    ) -> DeviceBaseline:
        try:
            baseline = fit_csv_baseline(
                path,
                device_id=device_id,
                method=method,
                stages=_FALLBACK_CALM_STAGES,
                config=self._default_config,
            )
            self._processor.set_baseline(baseline.device_id, baseline)
            return baseline
        except (OSError, ValueError) as exc:
            raise UnprocessableEntityError(
                f"Не удалось выполнить калибровку по файлу: {exc}"
            ) from exc

    def set_baseline(
        self,
        device_id: str,
        t_base_cpu_c: float | None,
        t_base_gpu_c: float | None | _Unset = _Unset.TOKEN,
    ) -> DeviceBaseline | None:
        """Set explicit baseline temperatures or clear manual override when null."""
        cleaned_id = device_id.strip()
        if not cleaned_id:
            raise BadRequestError("Идентификатор устройства не может быть пустым.")

        cpu_base = _validate_optional_temp(t_base_cpu_c, "t_base_cpu_c")
        if t_base_gpu_c is _Unset.TOKEN:
            existing = self._processor.get_baseline(cleaned_id)
            gpu_base = (
                finite_float(existing.gpu_temp_base_c)
                if existing is not None
                else None
            )
        else:
            gpu_base = _validate_optional_temp(t_base_gpu_c, "t_base_gpu_c")

        if cpu_base is None and gpu_base is None:
            self.clear_baseline(cleaned_id)
            return None

        baseline = DeviceBaseline(
            cpu_temp_base_c=cpu_base,
            gpu_temp_base_c=gpu_base,
            device_id=cleaned_id,
            method="manual",
        )
        self._processor.set_baseline(cleaned_id, baseline)
        return baseline

    def apply_initial_baselines(
        self,
        device_id: str,
        hardware_thresholds: ThresholdsOut,
        options: StartSessionOptions,
    ) -> ThresholdsOut:
        """Apply optional start-request baseline overrides and return thresholds."""
        if options.t_base_cpu_c is not None and options.t_base_gpu_c is not None:
            self.set_baseline(device_id, options.t_base_cpu_c, options.t_base_gpu_c)
        elif options.t_base_cpu_c is not None:
            self.set_baseline(device_id, options.t_base_cpu_c)
        elif options.t_base_gpu_c is not None:
            self.set_baseline(
                device_id,
                self.get_baseline(device_id),
                options.t_base_gpu_c,
            )
        return hardware_thresholds.model_copy(
            update={
                "t_base_cpu_c": self.get_baseline(device_id),
                "t_base_gpu_c": self.get_gpu_baseline(device_id),
            }
        )

    def sync_manual_baseline(
        self,
        device_id: str,
        patch: ThresholdsUpdateRequest,
        updated: ThresholdsOut,
    ) -> None:
        """Sync PATCH /thresholds baseline overrides into the active processor."""
        touched = patch.model_fields_set
        if "t_base_cpu_c" not in touched and "t_base_gpu_c" not in touched:
            return
        if updated.t_base_cpu_c is None and updated.t_base_gpu_c is None:
            self.clear_baseline(device_id)
            return
        self.set_baseline(device_id, updated.t_base_cpu_c, updated.t_base_gpu_c)

    def clear_baseline(
        self,
        device_id: str,
        *,
        clear_online: bool = False,
    ) -> None:
        """Remove manual baseline override without discarding rolling stream history."""
        self._processor._baselines.pop(device_id, None)
        if not clear_online:
            return
        state = self._processor._devices.get(device_id)
        if state is not None:
            state.online_cpu_samples.clear()
            state.online_gpu_samples.clear()
            state.online_baseline = None

    def get_baseline(self, device_id: str) -> float | None:
        baseline = self._processor.get_baseline(device_id)
        return finite_float(baseline.cpu_temp_base_c) if baseline is not None else None

    def get_gpu_baseline(self, device_id: str) -> float | None:
        baseline = self._processor.get_baseline(device_id)
        return finite_float(baseline.gpu_temp_base_c) if baseline is not None else None

    def push_sample(self, sample: Mapping[str, Any]) -> list[MinuteFeatureRecord]:
        return self._processor.push(sample)

    def flush(self, device_id: str | None = None) -> list[MinuteFeatureRecord]:
        return self._processor.flush(device_id=device_id)

    def advance_clock(
        self,
        now_ts: str | datetime | int | float,
        device_id: str | None = None,
    ) -> list[MinuteFeatureRecord]:
        """Advance UTC clock for one device or all tracked devices."""
        if device_id is not None:
            return self._processor.advance_clock(device_id, now_ts)
        emitted: list[MinuteFeatureRecord] = []
        for tracked_id in self._processor.device_ids:
            emitted.extend(self._processor.advance_clock(tracked_id, now_ts))
        return emitted

    def reset_device(
        self,
        device_id: str,
        keep_baseline: bool = True,
        *,
        reason: str = "restart",
    ) -> None:
        self._processor.reset_device(
            device_id,
            keep_baseline=keep_baseline,
            reason=reason,
        )

    def reset_all(
        self,
        keep_baselines: bool = True,
        *,
        reason: str = "restart",
    ) -> None:
        self._processor.reset_all(keep_baselines=keep_baselines, reason=reason)
        if not keep_baselines:
            # MinuteFeatureProcessor.reset_all only iterates active devices,
            # leaving pre-registered baselines for unseen devices behind.
            for dev_id in list(self._processor._baselines.keys()):
                self._processor.reset_device(
                    dev_id,
                    keep_baseline=False,
                    reason=reason,
                )
            self._processor = MinuteFeatureProcessor(config=self._default_config)

    @staticmethod
    def record_to_minute_out(
        record: MinuteFeatureRecord,
        ctx: MinuteContext | None = None,
    ) -> TelemetryMinuteOut:
        """Convert a `MinuteFeatureRecord` into a finite-safe `TelemetryMinuteOut`."""
        resolved = ctx or MinuteContext()
        pred_cpu = finite_float(resolved.predicted_cpu_temp_c)
        pred_gpu = finite_float(resolved.predicted_gpu_temp_c)
        return TelemetryMinuteOut(
            timestamp=record.timestamp,
            device_id=record.device_id,
            source=_resolve_source(record.source),
            stage=record.stage,
            cpu_temp_c=finite_float(record.cpu_temp_c),
            cpu_temp_max_c=finite_float(record.cpu_temp_max_c),
            cpu_util_pct=finite_float(record.cpu_util_pct),
            mem_used_pct=finite_float(record.mem_used_pct),
            gpu_temp_c=finite_float(record.gpu_temp_c),
            gpu_power_w=finite_float(record.gpu_power_w),
            gpu_util_pct=finite_float(record.gpu_util_pct),
            gpu_clock_mhz=record.gpu_clock_mhz,
            cpu_power_w=finite_float(record.cpu_power_w),
            cpu_freq_mhz=record.cpu_freq_mhz,
            cpu_throttle_cnt=record.cpu_throttle_cnt,
            gpu_throttle_reasons=record.gpu_throttle_reasons,
            cpu_temp_rel_c=finite_float(record.cpu_temp_rel_c),
            gpu_temp_rel_c=finite_float(record.gpu_temp_rel_c),
            cpu_temp_delta_1m=finite_float(record.cpu_temp_delta_1m),
            cpu_temp_delta_5m=finite_float(record.cpu_temp_delta_5m),
            cpu_util_delta_1m=finite_float(record.cpu_util_delta_1m),
            cpu_util_delta_5m=finite_float(record.cpu_util_delta_5m),
            mem_used_delta_1m=finite_float(record.mem_used_delta_1m),
            mem_used_delta_5m=finite_float(record.mem_used_delta_5m),
            gpu_temp_delta_1m=finite_float(record.gpu_temp_delta_1m),
            gpu_temp_delta_5m=finite_float(record.gpu_temp_delta_5m),
            gpu_util_delta_1m=finite_float(record.gpu_util_delta_1m),
            gpu_util_delta_5m=finite_float(record.gpu_util_delta_5m),
            sample_count=record.sample_count,
            is_filled=record.is_filled,
            filled_fields=list(record.filled_fields),
            cpu_temp_base_c=finite_float(record.cpu_temp_base_c),
            gpu_temp_base_c=finite_float(record.gpu_temp_base_c),
            predicted_cpu_temp_c=pred_cpu,
            predicted_gpu_temp_c=pred_gpu,
            residual_cpu_c=_compute_residual_cpu(record, pred_cpu),
            health_status=resolved.health_status,
            reasons=list(resolved.reasons),
            history_reset=record.history_reset,
            reset_reason=record.reset_reason,
            active_model=_resolve_model_name(resolved.active_model),
        )
