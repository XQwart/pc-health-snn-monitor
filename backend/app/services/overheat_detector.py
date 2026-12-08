"""Pure-Python overheating detection, 3-sigma forecast calibration, and event journal.

Implements the §4.5 state machine rules without FastAPI or HTTP dependencies so both
live acquisition and offline CSV replay evaluate identical logic on each minute record.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

try:
    from datetime import UTC  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - Python 3.10 compatibility
    UTC = timezone.utc  # noqa: UP017

GPU_SW_THERMAL_BIT = 0x20
GPU_HW_THERMAL_BIT = 0x40

DEFAULT_MIN_CALIBRATION_PAIRS = 5
DEFAULT_SIGMA_K = 3.0
DEFAULT_CONSECUTIVE_MINUTES = 3
FLOAT_BOUNDARY_EPS = 1e-12

CALM_STAGES = frozenset(("", "idle", "normal"))

CRITICAL_CODES: tuple[str, ...] = (
    "crit_cpu_temp",
    "crit_cpu_throttle",
    "crit_gpu_temp",
    "crit_gpu_throttle",
)
WARNING_CODES: tuple[str, ...] = (
    "fc_cpu",
    "fc_gpu",
    "dev_cpu",
    "dev_gpu",
)
ALL_CODES: tuple[str, ...] = CRITICAL_CODES + WARNING_CODES


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    normalized = f"{value[:-1]}+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _finite_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        return None
    return int(value)


def _fmt_c(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:.1f}".replace(".", ",")


def _model_key(forecast: Mapping[str, Any]) -> tuple[str, str]:
    return (
        str(forecast.get("model_name") or ""),
        str(forecast.get("model_version") or ""),
    )


def _is_calm_stage(stage: Any) -> bool:
    return str(stage or "").strip() in CALM_STAGES


@dataclass(frozen=True)
class _RuleOutcome:
    code: str
    severity: str
    active: bool
    confirmed_clear: bool
    title: str = ""
    message: str = ""
    metrics_snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass
class _DeviceState:
    evaluated_minutes: int = 0
    last_minute_ts: datetime | None = None
    last_minute_calm: bool = False
    last_minute_cpu_measured: bool = False
    last_minute_had_base: bool = False
    last_t_base_cpu_c: float | None = None
    last_t_base_gpu_c: float | None = None
    active_model_key: tuple[str, str] | None = None
    calibration_errors_by_model: dict[tuple[str, str], list[float]] = field(
        default_factory=dict
    )
    calibrated_stats_by_model: dict[tuple[str, str], tuple[int, float, float]] = field(
        default_factory=dict
    )
    dev_streaks: dict[str, int] = field(
        default_factory=lambda: {"cpu": 0, "gpu": 0}
    )
    active_incidents: dict[str, dict[str, Any]] = field(default_factory=dict)

    def reset_runtime(self) -> None:
        """Clear continuity and deviation streaks while keeping calibration and open incidents."""
        self.last_minute_ts = None
        self.last_minute_calm = False
        self.last_minute_cpu_measured = False
        self.last_minute_had_base = False
        self.dev_streaks["cpu"] = 0
        self.dev_streaks["gpu"] = 0


class OverheatingDetector:
    """Stateful minute-level overheating detector with 3-sigma calibration and deduplicated journal."""

    def __init__(
        self,
        *,
        min_pairs_required: int = DEFAULT_MIN_CALIBRATION_PAIRS,
        default_sigma_k: float = DEFAULT_SIGMA_K,
        default_consecutive_minutes: int = DEFAULT_CONSECUTIVE_MINUTES,
        require_baseline: bool = False,
    ) -> None:
        if min_pairs_required < 2:
            raise ValueError("min_pairs_required must be >= 2 for sample stdev")
        if default_sigma_k <= 0:
            raise ValueError("default_sigma_k must be > 0")
        if default_consecutive_minutes < 1:
            raise ValueError("default_consecutive_minutes must be >= 1")
        self.min_pairs_required = min_pairs_required
        self.default_sigma_k = default_sigma_k
        self.default_consecutive_minutes = default_consecutive_minutes
        self.require_baseline = require_baseline
        self._devices: dict[str, _DeviceState] = {}

    def _state(self, device_id: str) -> _DeviceState:
        state = self._devices.get(device_id)
        if state is None:
            state = _DeviceState()
            self._devices[device_id] = state
        return state

    def on_history_reset(self, device_id: str) -> None:
        """Reset transient continuity/streaks on history_reset without dropping open incidents or calibration."""
        state = self._devices.get(device_id)
        if state is not None:
            state.reset_runtime()

    def reset_runtime(self, device_id: str | None = None) -> None:
        """Reset minute continuity/streaks (e.g. after pre-session calibration file pass)."""
        if device_id is None:
            for st in self._devices.values():
                st.reset_runtime()
        else:
            self.on_history_reset(device_id)

    def calibration(
        self,
        device_id: str | None = None,
        *,
        thresholds: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return observable calibration state including n, mu, s, and the mu + k*s boundary."""
        thresholds = thresholds or {}
        if device_id is None:
            if not self._devices:
                return self._empty_calibration(thresholds)
            device_id = next(iter(self._devices))
        state = self._devices.get(device_id)
        if state is None:
            return self._empty_calibration(thresholds)

        sigma_k = _finite_float(thresholds.get("deviation_sigma_k")) or self.default_sigma_k
        t_base_cpu = _finite_float(thresholds.get("t_base_cpu_c"))
        if t_base_cpu is None:
            t_base_cpu = state.last_t_base_cpu_c
        t_base_gpu = _finite_float(thresholds.get("t_base_gpu_c"))
        if t_base_gpu is None:
            t_base_gpu = state.last_t_base_gpu_c

        key = state.active_model_key
        cal_stats = (
            state.calibrated_stats_by_model.get(key) if key is not None else None
        )
        if cal_stats is not None:
            n, mu, s = cal_stats
            return {
                "status": "calibrated",
                "pairs_collected": n,
                "min_pairs_required": self.min_pairs_required,
                "t_base_cpu_c": t_base_cpu,
                "t_base_gpu_c": t_base_gpu,
                "mean_error_cpu_c": mu,
                "sigma_cpu_c": s,
                "deviation_cpu_c": mu + sigma_k * s,
            }

        errors = (
            state.calibration_errors_by_model.get(key, []) if key is not None else []
        )
        n = len(errors)
        status = "calibrating" if (n > 0 or state.evaluated_minutes > 0) else "not_started"
        return {
            "status": status,
            "pairs_collected": n,
            "min_pairs_required": self.min_pairs_required,
            "t_base_cpu_c": t_base_cpu,
            "t_base_gpu_c": t_base_gpu,
            "mean_error_cpu_c": None,
            "sigma_cpu_c": None,
            "deviation_cpu_c": None,
        }

    def forecast_deviation(
        self,
        device_id: str,
        forecast: Mapping[str, Any] | None,
        *,
        thresholds: Mapping[str, Any] | None = None,
    ) -> float | None:
        """Return calibrated corridor bound strictly for the current forecast's model/version."""
        if forecast is None or forecast.get("is_fallback"):
            return None
        state = self._devices.get(device_id)
        if state is None:
            return None
        stats = state.calibrated_stats_by_model.get(_model_key(forecast))
        if stats is None:
            return None
        _, mu, s = stats
        sigma_k = (
            _finite_float((thresholds or {}).get("deviation_sigma_k"))
            or self.default_sigma_k
        )
        return mu + sigma_k * s

    def _empty_calibration(self, thresholds: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "status": "not_started",
            "pairs_collected": 0,
            "min_pairs_required": self.min_pairs_required,
            "t_base_cpu_c": _finite_float(thresholds.get("t_base_cpu_c")),
            "t_base_gpu_c": _finite_float(thresholds.get("t_base_gpu_c")),
            "mean_error_cpu_c": None,
            "sigma_cpu_c": None,
            "deviation_cpu_c": None,
        }

    def calibrate_step(
        self,
        minute: Mapping[str, Any],
        previous: Mapping[str, Any] | None,
        forecast: Mapping[str, Any] | None,
        thresholds: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Process one minute strictly for pre-session calibration without emitting incidents."""
        self._evaluate_core(
            minute, previous, forecast, thresholds or {}, emit_incidents=False
        )
        device_id = str(minute.get("device_id") or "pc1")
        return self.calibration(device_id, thresholds=thresholds)

    def evaluate(
        self,
        minute: Mapping[str, Any],
        previous: Mapping[str, Any] | None,
        forecast: Mapping[str, Any] | None,
        thresholds: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Evaluate a finalized UTC minute, returning (HealthAssessmentOut dict, event diffs)."""
        return self._evaluate_core(
            minute, previous, forecast, thresholds or {}, emit_incidents=True
        )

    def _evaluate_core(
        self,
        minute: Mapping[str, Any],
        previous: Mapping[str, Any] | None,
        forecast: Mapping[str, Any] | None,
        thresholds: Mapping[str, Any],
        *,
        emit_incidents: bool,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        device_id = str(minute.get("device_id") or "pc1")
        state = self._state(device_id)

        ts_str = str(minute["timestamp"])
        ts = _parse_ts(ts_str)
        stage = str(minute.get("stage") or "").strip()
        filled_fields = set(minute.get("filled_fields") or ())
        is_filled = bool(minute.get("is_filled"))
        history_reset = bool(minute.get("history_reset"))

        cpu_temp = _finite_float(minute.get("cpu_temp_c"))
        cpu_temp_max = _finite_float(minute.get("cpu_temp_max_c"))
        gpu_temp = _finite_float(minute.get("gpu_temp_c"))
        cpu_throttle_cnt = _finite_int(minute.get("cpu_throttle_cnt"))
        gpu_throttle_reasons = _finite_int(minute.get("gpu_throttle_reasons"))

        cpu_measured = (
            cpu_temp is not None
            and not is_filled
            and "cpu_temp_c" not in filled_fields
        )
        cpu_max_measured = (
            cpu_temp_max is not None
            and not is_filled
            and "cpu_temp_max_c" not in filled_fields
        )
        gpu_measured = gpu_temp is not None and "gpu_temp_c" not in filled_fields

        t_base_cpu = (
            _finite_float(minute.get("cpu_temp_base_c"))
            if "cpu_temp_base_c" in minute
            else _finite_float(thresholds.get("t_base_cpu_c"))
        )
        t_base_gpu = (
            _finite_float(minute.get("gpu_temp_base_c"))
            if "gpu_temp_base_c" in minute
            else _finite_float(thresholds.get("t_base_gpu_c"))
        )
        if t_base_cpu is not None:
            state.last_t_base_cpu_c = t_base_cpu
        if t_base_gpu is not None:
            state.last_t_base_gpu_c = t_base_gpu
        has_base_now = t_base_cpu is not None

        contiguous_with_last = (
            not history_reset
            and state.last_minute_ts is not None
            and ts is not None
            and ts - state.last_minute_ts == timedelta(minutes=1)
        )
        if history_reset or (
            state.last_minute_ts is not None and not contiguous_with_last
        ):
            state.dev_streaks["cpu"] = 0
            state.dev_streaks["gpu"] = 0

        prev_valid = self._is_valid_previous(
            previous,
            device_id=device_id,
            ts_str=ts_str,
            ts=ts,
            history_reset=history_reset,
            state=state,
            contiguous_with_last=contiguous_with_last,
        )
        forecast_valid = self._is_valid_forecast(
            forecast, device_id=device_id, ts_str=ts_str, ts=ts
        )

        if forecast_valid and forecast is not None and not forecast.get("is_fallback"):
            state.active_model_key = _model_key(forecast)
        elif (
            prev_valid
            and previous is not None
            and not previous.get("is_fallback")
            and state.active_model_key is None
        ):
            state.active_model_key = _model_key(previous)

        self._maybe_collect_calibration_pair(
            state=state,
            previous=previous if prev_valid else None,
            stage=stage,
            cpu_measured=cpu_measured,
            cpu_temp=cpu_temp,
            has_base_now=has_base_now,
        )

        cal_key = state.active_model_key
        if cal_key is None and prev_valid and previous is not None and not previous.get("is_fallback"):
            cal_key = _model_key(previous)
        cal_stats = (
            state.calibrated_stats_by_model.get(cal_key)
            if cal_key is not None
            else None
        )
        sigma_k = _finite_float(thresholds.get("deviation_sigma_k")) or self.default_sigma_k
        is_calibrated = cal_stats is not None
        manual_dev = _finite_float(thresholds.get("deviation_cpu_c"))

        # Select deviation profile strictly by the previous forecast's model and version.
        prev_stats = None
        if prev_valid and previous is not None and not previous.get("is_fallback"):
            prev_stats = state.calibrated_stats_by_model.get(_model_key(previous))
        if prev_stats is not None:
            _, prev_mu, prev_s = prev_stats
            prev_bound = prev_mu + sigma_k * prev_s
            effective_dev_cpu = manual_dev if manual_dev is not None else prev_bound
        else:
            effective_dev_cpu = None

        # Banner displays corridor of current forecast's model (if calibrated), else active model.
        display_dev_cpu = self.forecast_deviation(
            device_id, forecast if forecast_valid else None, thresholds=thresholds
        )
        if display_dev_cpu is not None and manual_dev is not None:
            display_dev_cpu = manual_dev
        elif display_dev_cpu is None and cal_stats is not None:
            _, cal_mu, cal_s = cal_stats
            display_dev_cpu = (
                manual_dev if manual_dev is not None else cal_mu + sigma_k * cal_s
            )

        cal_bucket = (
            state.calibration_errors_by_model.get(cal_key, [])
            if cal_key is not None
            else []
        )
        n_pairs = cal_stats[0] if cal_stats is not None else len(cal_bucket)

        if not emit_incidents:
            self._record_minute_cursor(
                state, ts, stage, cpu_measured, has_base_now
            )
            return {"status": "calibrating", "reasons": [], "updated_at": ts_str}, []

        outcomes = self._evaluate_rules(
            state=state,
            thresholds=thresholds,
            ts_str=ts_str,
            cpu_temp=cpu_temp,
            cpu_temp_max=cpu_temp_max,
            gpu_temp=gpu_temp,
            cpu_throttle_cnt=cpu_throttle_cnt,
            gpu_throttle_reasons=gpu_throttle_reasons,
            cpu_measured=cpu_measured,
            cpu_max_measured=cpu_max_measured,
            gpu_measured=gpu_measured,
            previous=previous if prev_valid else None,
            forecast=forecast if forecast_valid else None,
            prev_is_calibrated=prev_stats is not None,
            effective_dev_cpu=effective_dev_cpu,
        )

        outcomes_by_code = {o.code: o for o in outcomes}
        emitted_events = self._sync_incidents(
            state=state,
            device_id=device_id,
            ts_str=ts_str,
            outcomes_by_code=outcomes_by_code,
        )
        health = self._build_health_assessment(
            ts_str=ts_str,
            outcomes_by_code=outcomes_by_code,
            cpu_measured=cpu_measured,
            cpu_temp=cpu_temp,
            is_filled=is_filled,
            filled_fields=filled_fields,
            is_calibrated=is_calibrated,
            has_base_now=has_base_now,
            n_pairs=n_pairs,
            effective_dev_cpu=display_dev_cpu,
        )

        self._record_minute_cursor(state, ts, stage, cpu_measured, has_base_now)
        return health, emitted_events

    def _record_minute_cursor(
        self,
        state: _DeviceState,
        ts: datetime | None,
        stage: str,
        cpu_measured: bool,
        has_base_now: bool,
    ) -> None:
        state.evaluated_minutes += 1
        state.last_minute_ts = ts
        state.last_minute_calm = _is_calm_stage(stage)
        state.last_minute_cpu_measured = cpu_measured
        state.last_minute_had_base = has_base_now

    def _maybe_collect_calibration_pair(
        self,
        *,
        state: _DeviceState,
        previous: Mapping[str, Any] | None,
        stage: str,
        cpu_measured: bool,
        cpu_temp: float | None,
        has_base_now: bool,
    ) -> None:
        if (
            previous is None
            or previous.get("is_fallback")
            or not cpu_measured
            or cpu_temp is None
            or not _is_calm_stage(stage)
        ):
            return
        prev_pred_cpu = _finite_float(previous.get("pred_cpu_temp_c"))
        if prev_pred_cpu is None:
            return
        if state.last_minute_ts is not None and not (
            state.last_minute_calm
            and state.last_minute_cpu_measured
            and (not self.require_baseline or state.last_minute_had_base)
        ):
            return
        if self.require_baseline and not has_base_now:
            return

        prev_key = _model_key(previous)
        if prev_key not in state.calibrated_stats_by_model:
            bucket = state.calibration_errors_by_model.setdefault(prev_key, [])
            bucket.append(cpu_temp - prev_pred_cpu)
            if len(bucket) >= self.min_pairs_required:
                n = len(bucket)
                mu = statistics.fmean(bucket)
                s = statistics.stdev(bucket)
                state.calibrated_stats_by_model[prev_key] = (n, mu, s)
        if state.active_model_key is None:
            state.active_model_key = prev_key

    def _sync_incidents(
        self,
        *,
        state: _DeviceState,
        device_id: str,
        ts_str: str,
        outcomes_by_code: Mapping[str, _RuleOutcome],
    ) -> list[dict[str, Any]]:
        emitted: list[dict[str, Any]] = []
        for code in ALL_CODES:
            outcome = outcomes_by_code[code]
            existing = state.active_incidents.get(code)
            if outcome.active:
                if existing is not None:
                    updated = {
                        **existing,
                        "severity": outcome.severity,
                        "status": "active",
                        "title": outcome.title,
                        "message": outcome.message,
                        "updated_at": ts_str,
                        "ended_at": None,
                        "metrics_snapshot": outcome.metrics_snapshot,
                    }
                    state.active_incidents[code] = updated
                    emitted.append(updated)
                else:
                    created = {
                        "id": "evt_" + uuid4().hex,
                        "device_id": device_id,
                        "code": code,
                        "severity": outcome.severity,
                        "status": "active",
                        "title": outcome.title,
                        "message": outcome.message,
                        "started_at": ts_str,
                        "updated_at": ts_str,
                        "ended_at": None,
                        "metrics_snapshot": outcome.metrics_snapshot,
                    }
                    state.active_incidents[code] = created
                    emitted.append(created)
            elif outcome.confirmed_clear and existing is not None:
                state.active_incidents.pop(code)
                emitted.append(
                    {
                        **existing,
                        "status": "resolved",
                        "updated_at": ts_str,
                        "ended_at": ts_str,
                    }
                )
        return emitted

    def _is_valid_previous(
        self,
        previous: Mapping[str, Any] | None,
        *,
        device_id: str,
        ts_str: str,
        ts: datetime | None,
        history_reset: bool,
        state: _DeviceState,
        contiguous_with_last: bool,
    ) -> bool:
        if previous is None or history_reset:
            return False
        if previous.get("target_timestamp") != ts_str:
            return False
        prev_dev = previous.get("device_id")
        if prev_dev is not None and prev_dev != device_id:
            return False
        prev_origin_raw = previous.get("timestamp")
        if prev_origin_raw is not None:
            prev_origin = _parse_ts(prev_origin_raw)
            if (
                prev_origin is None
                or ts is None
                or ts - prev_origin != timedelta(minutes=1)
            ):
                return False
        return state.last_minute_ts is None or contiguous_with_last

    def _is_valid_forecast(
        self,
        forecast: Mapping[str, Any] | None,
        *,
        device_id: str,
        ts_str: str,
        ts: datetime | None,
    ) -> bool:
        if forecast is None:
            return False
        fc_dev = forecast.get("device_id")
        if fc_dev is not None and fc_dev != device_id:
            return False
        fc_origin = forecast.get("timestamp")
        if fc_origin is not None and fc_origin != ts_str:
            return False
        fc_target = _parse_ts(forecast.get("target_timestamp"))
        return fc_target is not None and ts is not None and fc_target > ts

    def _evaluate_rules(
        self,
        *,
        state: _DeviceState,
        thresholds: Mapping[str, Any],
        ts_str: str,
        cpu_temp: float | None,
        cpu_temp_max: float | None,
        gpu_temp: float | None,
        cpu_throttle_cnt: int | None,
        gpu_throttle_reasons: int | None,
        cpu_measured: bool,
        cpu_max_measured: bool,
        gpu_measured: bool,
        previous: Mapping[str, Any] | None,
        forecast: Mapping[str, Any] | None,
        prev_is_calibrated: bool,
        effective_dev_cpu: float | None,
    ) -> list[_RuleOutcome]:
        consecutive_req = max(
            1,
            _finite_int(thresholds.get("consecutive_minutes"))
            or self.default_consecutive_minutes,
        )
        return [
            self._eval_crit_cpu_temp(
                cpu_temp=cpu_temp,
                cpu_temp_max=cpu_temp_max,
                cpu_measured=cpu_measured,
                cpu_max_measured=cpu_max_measured,
                cpu_crit=_finite_float(thresholds.get("cpu_crit_c")),
            ),
            self._eval_crit_cpu_throttle(
                cpu_throttle_cnt=cpu_throttle_cnt,
                cpu_temp=cpu_temp,
                cpu_temp_max=cpu_temp_max,
            ),
            self._eval_crit_gpu_temp(
                gpu_temp=gpu_temp,
                gpu_measured=gpu_measured,
                gpu_crit=_finite_float(thresholds.get("gpu_crit_c")),
            ),
            self._eval_crit_gpu_throttle(
                gpu_throttle_reasons=gpu_throttle_reasons,
                gpu_temp=gpu_temp,
                gpu_measured=gpu_measured,
                gpu_warn=_finite_float(thresholds.get("gpu_warn_c")),
                gpu_rule="base" if thresholds.get("gpu_rule") == "base" else "refined",
            ),
            self._eval_forecast_rule(
                chip="cpu",
                code="fc_cpu",
                forecast=forecast,
                ts_str=ts_str,
                actual_temp=cpu_temp,
                warn_threshold=_finite_float(thresholds.get("cpu_warn_c")),
            ),
            self._eval_forecast_rule(
                chip="gpu",
                code="fc_gpu",
                forecast=forecast,
                ts_str=ts_str,
                actual_temp=gpu_temp,
                warn_threshold=_finite_float(thresholds.get("gpu_warn_c")),
            ),
            self._eval_deviation_rule(
                state=state,
                chip="cpu",
                code="dev_cpu",
                is_calibrated=prev_is_calibrated,
                bound=effective_dev_cpu,
                previous=previous,
                temp_measured=cpu_measured,
                actual_temp=cpu_temp,
                extra_snapshot={"cpu_temp_max_c": cpu_temp_max},
                consecutive_req=consecutive_req,
            ),
            self._eval_deviation_rule(
                state=state,
                chip="gpu",
                code="dev_gpu",
                is_calibrated=prev_is_calibrated,
                bound=_finite_float(thresholds.get("deviation_gpu_c")),
                previous=previous,
                temp_measured=gpu_measured,
                actual_temp=gpu_temp,
                extra_snapshot={},
                consecutive_req=consecutive_req,
            ),
        ]

    @staticmethod
    def _eval_crit_cpu_temp(
        *,
        cpu_temp: float | None,
        cpu_temp_max: float | None,
        cpu_measured: bool,
        cpu_max_measured: bool,
        cpu_crit: float | None,
    ) -> _RuleOutcome:
        if cpu_max_measured and cpu_temp_max is not None:
            cpu_peak, cpu_peak_field = cpu_temp_max, "cpu_temp_max_c"
        elif cpu_temp_max is None and cpu_measured and cpu_temp is not None:
            cpu_peak, cpu_peak_field = cpu_temp, "cpu_temp_c"
        else:
            return _RuleOutcome(
                code="crit_cpu_temp", severity="critical", active=False, confirmed_clear=False
            )
        if cpu_crit is None:
            return _RuleOutcome(
                code="crit_cpu_temp", severity="critical", active=False, confirmed_clear=False
            )
        active = cpu_peak >= cpu_crit
        return _RuleOutcome(
            code="crit_cpu_temp",
            severity="critical",
            active=active,
            confirmed_clear=not active,
            title="Критическая температура CPU",
            message=(
                f"Измеренная температура CPU ({cpu_peak_field} {_fmt_c(cpu_peak)} °C) "
                f"достигла критического порога {_fmt_c(cpu_crit)} °C "
                f"(превышение {_fmt_c(cpu_peak - cpu_crit)} °C)."
            ),
            metrics_snapshot={
                "cpu_temp_c": cpu_temp,
                "cpu_temp_max_c": cpu_temp_max,
                "measured_temp_c": cpu_peak,
                "cpu_crit_c": cpu_crit,
                "threshold_c": cpu_crit,
                "exceedance_c": cpu_peak - cpu_crit,
            },
        )

    @staticmethod
    def _eval_crit_cpu_throttle(
        *,
        cpu_throttle_cnt: int | None,
        cpu_temp: float | None,
        cpu_temp_max: float | None,
    ) -> _RuleOutcome:
        if cpu_throttle_cnt is None:
            return _RuleOutcome(
                code="crit_cpu_throttle",
                severity="critical",
                active=False,
                confirmed_clear=False,
            )
        active = cpu_throttle_cnt > 0
        return _RuleOutcome(
            code="crit_cpu_throttle",
            severity="critical",
            active=active,
            confirmed_clear=cpu_throttle_cnt == 0,
            title="Тепловой троттлинг CPU",
            message=(
                f"Зафиксирован тепловой троттлинг CPU: cpu_throttle_cnt={cpu_throttle_cnt} "
                f"(порог > 0, температура CPU {_fmt_c(cpu_temp)} °C)."
            ),
            metrics_snapshot={
                "cpu_throttle_cnt": cpu_throttle_cnt,
                "cpu_temp_c": cpu_temp,
                "cpu_temp_max_c": cpu_temp_max,
                "threshold_c": 0,
                "exceedance_c": cpu_throttle_cnt,
            },
        )

    @staticmethod
    def _eval_crit_gpu_temp(
        *,
        gpu_temp: float | None,
        gpu_measured: bool,
        gpu_crit: float | None,
    ) -> _RuleOutcome:
        if not gpu_measured or gpu_temp is None or gpu_crit is None:
            return _RuleOutcome(
                code="crit_gpu_temp", severity="critical", active=False, confirmed_clear=False
            )
        active = gpu_temp >= gpu_crit
        return _RuleOutcome(
            code="crit_gpu_temp",
            severity="critical",
            active=active,
            confirmed_clear=not active,
            title="Критическая температура GPU",
            message=(
                f"Измеренная температура GPU {_fmt_c(gpu_temp)} °C "
                f"достигла критического порога {_fmt_c(gpu_crit)} °C "
                f"(превышение {_fmt_c(gpu_temp - gpu_crit)} °C)."
            ),
            metrics_snapshot={
                "gpu_temp_c": gpu_temp,
                "gpu_crit_c": gpu_crit,
                "threshold_c": gpu_crit,
                "exceedance_c": gpu_temp - gpu_crit,
            },
        )

    @staticmethod
    def _eval_crit_gpu_throttle(
        *,
        gpu_throttle_reasons: int | None,
        gpu_temp: float | None,
        gpu_measured: bool,
        gpu_warn: float | None,
        gpu_rule: str,
    ) -> _RuleOutcome:
        if gpu_throttle_reasons is None:
            return _RuleOutcome(
                code="crit_gpu_throttle",
                severity="critical",
                active=False,
                confirmed_clear=False,
            )
        has_hw = (gpu_throttle_reasons & GPU_HW_THERMAL_BIT) != 0
        has_sw = (gpu_throttle_reasons & GPU_SW_THERMAL_BIT) != 0
        sw_temp_at_warn = (
            gpu_measured
            and gpu_temp is not None
            and gpu_warn is not None
            and gpu_temp >= gpu_warn
        )
        if gpu_rule == "base":
            active = has_hw or has_sw
            confirmed_clear = not active
        else:
            active = has_hw or (has_sw and sw_temp_at_warn)
            confirmed_clear = (not has_hw) and (
                not has_sw
                or (
                    gpu_measured
                    and gpu_temp is not None
                    and gpu_warn is not None
                    and gpu_temp < gpu_warn
                )
            )
        bit_names = []
        if has_hw:
            bit_names.append("0x40 (HwThermalSlowdown)")
        if has_sw and (gpu_rule == "base" or sw_temp_at_warn):
            bit_names.append("0x20 (SwThermalSlowdown)")
        detail_tail = (
            f"температура GPU {_fmt_c(gpu_temp)} °C при пороге {_fmt_c(gpu_warn)} °C"
            if gpu_warn is not None and gpu_temp is not None and not has_hw
            else f"температура GPU {_fmt_c(gpu_temp)} °C"
        )
        return _RuleOutcome(
            code="crit_gpu_throttle",
            severity="critical",
            active=active,
            confirmed_clear=confirmed_clear,
            title="Тепловой троттлинг GPU",
            message=(
                f"Зафиксирован тепловой троттлинг GPU: {', '.join(bit_names) or hex(gpu_throttle_reasons)} "
                f"(маска {hex(gpu_throttle_reasons)}, {detail_tail})."
            ),
            metrics_snapshot={
                "gpu_throttle_reasons": gpu_throttle_reasons,
                "gpu_throttle_mask_hex": hex(gpu_throttle_reasons),
                "gpu_temp_c": gpu_temp,
                "gpu_warn_c": gpu_warn,
                "threshold_c": gpu_warn,
                "gpu_rule": gpu_rule,
            },
        )

    @staticmethod
    def _eval_forecast_rule(
        *,
        chip: str,
        code: str,
        forecast: Mapping[str, Any] | None,
        ts_str: str,
        actual_temp: float | None,
        warn_threshold: float | None,
    ) -> _RuleOutcome:
        pred_key = f"pred_{chip}_temp_c"
        fc_val = _finite_float(forecast.get(pred_key)) if forecast is not None else None
        if forecast is None or fc_val is None or warn_threshold is None:
            return _RuleOutcome(
                code=code, severity="warning", active=False, confirmed_clear=False
            )
        active = fc_val > warn_threshold
        target_ts = str(forecast.get("target_timestamp") or "")
        label = chip.upper()
        return _RuleOutcome(
            code=code,
            severity="warning",
            active=active,
            confirmed_clear=not active,
            title=f"Прогноз перегрева {label}",
            message=(
                f"Прогноз температуры {label} на {target_ts} равен {_fmt_c(fc_val)} °C, "
                f"что выше порога предупреждения {_fmt_c(warn_threshold)} °C "
                f"(превышение {_fmt_c(fc_val - warn_threshold)} °C)."
            ),
            metrics_snapshot={
                f"{chip}_temp_c": actual_temp,
                f"predicted_{chip}_temp_c": fc_val,
                "forecast_timestamp": forecast.get("timestamp", ts_str),
                "target_timestamp": target_ts,
                f"{chip}_warn_c": warn_threshold,
                "threshold_c": warn_threshold,
                "exceedance_c": fc_val - warn_threshold,
                "model_name": forecast.get("model_name"),
                "model_version": forecast.get("model_version"),
            },
        )

    @staticmethod
    def _eval_deviation_rule(
        *,
        state: _DeviceState,
        chip: str,
        code: str,
        is_calibrated: bool,
        bound: float | None,
        previous: Mapping[str, Any] | None,
        temp_measured: bool,
        actual_temp: float | None,
        extra_snapshot: Mapping[str, Any],
        consecutive_req: int,
    ) -> _RuleOutcome:
        pred_key = f"pred_{chip}_temp_c"
        prev_pred = _finite_float(previous.get(pred_key)) if previous is not None else None
        if (
            not is_calibrated
            or bound is None
            or previous is None
            or not temp_measured
            or actual_temp is None
            or prev_pred is None
        ):
            state.dev_streaks[chip] = 0
            return _RuleOutcome(
                code=code, severity="warning", active=False, confirmed_clear=False
            )

        residual = actual_temp - prev_pred
        if residual <= bound + FLOAT_BOUNDARY_EPS:
            state.dev_streaks[chip] = 0
            return _RuleOutcome(
                code=code, severity="warning", active=False, confirmed_clear=True
            )

        state.dev_streaks[chip] += 1
        streak = state.dev_streaks[chip]
        streak_phrase = (
            "третью минуту подряд" if streak == 3 else f"{streak}-ю минуту подряд"
        )
        label = chip.upper()
        snapshot = {
            f"{chip}_temp_c": actual_temp,
            **extra_snapshot,
            f"predicted_{chip}_temp_c": prev_pred,
            "forecast_timestamp": previous.get("timestamp"),
            "target_timestamp": previous.get("target_timestamp"),
            f"residual_{chip}_c": residual,
            "exceedance_c": residual,
            f"deviation_{chip}_c": bound,
            "threshold_c": bound,
            "streak": streak,
            "consecutive_minutes": consecutive_req,
            "model_name": previous.get("model_name"),
            "model_version": previous.get("model_version"),
        }
        return _RuleOutcome(
            code=code,
            severity="warning",
            active=streak >= consecutive_req,
            confirmed_clear=False,
            title=f"Аномальный нагрев {label}",
            message=(
                f"Температура {label} выше прогноза {streak_phrase}. "
                f"Сейчас превышение {_fmt_c(residual)} °C, допустимое — {_fmt_c(bound)} °C "
                f"(факт {_fmt_c(actual_temp)} °C, прогноз {_fmt_c(prev_pred)} °C)."
            ),
            metrics_snapshot=snapshot,
        )

    def _build_health_assessment(
        self,
        *,
        ts_str: str,
        outcomes_by_code: Mapping[str, _RuleOutcome],
        cpu_measured: bool,
        cpu_temp: float | None,
        is_filled: bool,
        filled_fields: set[str],
        is_calibrated: bool,
        has_base_now: bool,
        n_pairs: int,
        effective_dev_cpu: float | None,
    ) -> dict[str, Any]:
        active_crit = [c for c in CRITICAL_CODES if outcomes_by_code[c].active]
        active_warn = [c for c in WARNING_CODES if outcomes_by_code[c].active]

        if active_crit:
            reasons = active_crit + active_warn
            return {
                "status": "critical",
                "reasons": reasons,
                "title": "Критическое состояние оборудования",
                "description": " ".join(outcomes_by_code[c].message for c in reasons),
                "updated_at": ts_str,
            }

        if active_warn:
            return {
                "status": "warning",
                "reasons": active_warn,
                "title": "Обнаружен нетипичный рост температуры",
                "description": " ".join(
                    outcomes_by_code[c].message for c in active_warn
                ),
                "updated_at": ts_str,
            }

        if not cpu_measured:
            if cpu_temp is None:
                missing_part = "Нет текущего измерения температуры CPU"
            elif is_filled or "cpu_temp_c" in filled_fields:
                missing_part = (
                    "Температура CPU за минуту заполнена по предыдущему значению "
                    "(нет свежего измерения)"
                )
            else:
                missing_part = "Нет текущего измерения температуры CPU"
            if not is_calibrated:
                detail = (
                    f"{missing_part}; калибровка отклонений не завершена "
                    f"(собрано {n_pairs} из {self.min_pairs_required} спокойных пар)."
                )
            else:
                detail = f"{missing_part}."
            return {
                "status": "unknown",
                "reasons": [],
                "title": "Оценка недоступна",
                "description": detail,
                "updated_at": ts_str,
            }

        if not is_calibrated:
            if self.require_baseline and not has_base_now:
                description = (
                    "Не хватает спокойных минут для расчёта базовой температуры T_base "
                    f"и калибровки отклонений (собрано {n_pairs} из {self.min_pairs_required} пар)."
                )
            else:
                description = (
                    "Не хватает спокойных пар (idle/normal) для калибровки коридора "
                    f"отклонений: собрано {n_pairs} из {self.min_pairs_required}."
                )
            return {
                "status": "calibrating",
                "reasons": [],
                "title": "Идёт калибровка",
                "description": description,
                "updated_at": ts_str,
            }

        return {
            "status": "normal",
            "reasons": [],
            "title": "Всё в пределах нормы",
            "description": (
                f"Температура CPU ({_fmt_c(cpu_temp)} °C) в пределах допустимого коридора "
                f"(±{_fmt_c(effective_dev_cpu)} °C). Признаков перегрева не обнаружено."
            ),
            "updated_at": ts_str,
        }


def default_detector_factory() -> OverheatingDetector:
    """Create the default server detector requiring fixed T_base before collecting residual pairs."""
    return OverheatingDetector(require_baseline=True)
