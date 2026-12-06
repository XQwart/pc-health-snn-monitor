"""Data models for real-time minute aggregation, features, baselines, and parity checks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .schema import (
    CORE_MODEL_FEATURES,
    FILL_LIMIT_MIN,
    FIELDS,
    GPU_MODEL_FEATURES,
    MIN_SAMPLES_PER_MIN,
    format_unified_value,
)


@dataclass(frozen=True)
class ProcessorConfig:
    """Configuration for `MinuteFeatureProcessor` and batch parity calculation."""

    min_samples_per_min: int = MIN_SAMPLES_PER_MIN
    fill_limit_min: int = FILL_LIMIT_MIN
    max_gap_min: int = FILL_LIMIT_MIN
    history_window_min: int = 10
    enable_online_baseline_fallback: bool = False
    online_baseline_min_minutes: int = 5
    online_baseline_method: Literal["median", "mean"] = "median"

    def __post_init__(self) -> None:
        if self.min_samples_per_min < 1:
            raise ValueError("min_samples_per_min must be >= 1")
        if self.fill_limit_min < 0:
            raise ValueError("fill_limit_min must be >= 0")
        if self.max_gap_min < self.fill_limit_min:
            raise ValueError("max_gap_min must be >= fill_limit_min")
        if self.history_window_min < 6:
            raise ValueError("history_window_min must be >= 6 to compute 5-minute deltas")
        if self.online_baseline_min_minutes < 1:
            raise ValueError("online_baseline_min_minutes must be >= 1")
        if self.online_baseline_method not in ("median", "mean"):
            raise ValueError("online_baseline_method must be 'median' or 'mean'")


@dataclass(frozen=True)
class DeviceBaseline:
    """Per-device baseline temperatures (T_base) measured in calm operation."""

    cpu_temp_base_c: float | None = None
    gpu_temp_base_c: float | None = None
    device_id: str = ""
    method: str = "median"
    stages_used: tuple[str, ...] = ("idle", "normal")
    minutes_used: int = 0
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "cpu_temp_base_c": self.cpu_temp_base_c,
            "gpu_temp_base_c": self.gpu_temp_base_c,
            "method": self.method,
            "stages_used": list(self.stages_used),
            "minutes_used": self.minutes_used,
            "source_path": self.source_path,
        }


@dataclass(frozen=True)
class MinuteFeatureRecord:
    """Single finalized UTC minute row with Unified Format v1.0 metrics and derived model features."""

    # Identity and streaming state
    timestamp: str
    device_id: str
    source: str
    stage: str
    sample_count: int
    is_filled: bool = False
    filled_fields: tuple[str, ...] = ()
    history_reset: bool = False
    reset_reason: str | None = None

    # Unified Format v1.0 aggregated sensor fields
    cpu_temp_c: float | None = None
    cpu_temp_max_c: float | None = None
    cpu_util_pct: float | None = None
    mem_used_pct: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    gpu_util_pct: float | None = None
    gpu_clock_mhz: int | None = None
    cpu_power_w: float | None = None
    cpu_freq_mhz: int | None = None
    cpu_throttle_cnt: int | None = None
    gpu_throttle_reasons: int | None = None

    # Device baseline temperatures applied at emission time
    cpu_temp_base_c: float | None = None
    gpu_temp_base_c: float | None = None

    # Derived features for SNN and baseline models
    cpu_temp_rel_c: float | None = None
    gpu_temp_rel_c: float | None = None
    cpu_temp_delta_1m: float | None = None
    cpu_temp_delta_5m: float | None = None
    cpu_util_delta_1m: float | None = None
    cpu_util_delta_5m: float | None = None
    mem_used_delta_1m: float | None = None
    mem_used_delta_5m: float | None = None
    gpu_temp_delta_1m: float | None = None
    gpu_temp_delta_5m: float | None = None
    gpu_util_delta_1m: float | None = None
    gpu_util_delta_5m: float | None = None

    def has_gpu(self) -> bool:
        """Return True if discrete/readable GPU temperature telemetry is present."""
        return self.gpu_temp_c is not None

    def to_unified_row(self) -> dict[str, str]:
        """Return the exact 16-column Unified Format v1.0 CSV dict compatible with `unified_format.py`."""
        row: dict[str, str] = {
            "timestamp": self.timestamp,
            "device_id": self.device_id,
            "source": self.source,
            "stage": self.stage,
        }
        for name in FIELDS[4:]:
            row[name] = format_unified_value(name, getattr(self, name))
        return row

    def to_model_dict(self, *, include_gpu: bool = False) -> dict[str, float | int | None]:
        """Return clean feature dictionary for inference (CPU+RAM core; optional GPU block)."""
        keys = CORE_MODEL_FEATURES + (GPU_MODEL_FEATURES if include_gpu else ())
        return {k: getattr(self, k) for k in keys}

    def to_dict(self) -> dict[str, Any]:
        """Return full JSON-serializable dictionary of the minute feature record."""
        return {
            "timestamp": self.timestamp,
            "device_id": self.device_id,
            "source": self.source,
            "stage": self.stage,
            "sample_count": self.sample_count,
            "is_filled": self.is_filled,
            "filled_fields": list(self.filled_fields),
            "history_reset": self.history_reset,
            "reset_reason": self.reset_reason,
            "cpu_temp_c": self.cpu_temp_c,
            "cpu_temp_max_c": self.cpu_temp_max_c,
            "cpu_util_pct": self.cpu_util_pct,
            "mem_used_pct": self.mem_used_pct,
            "gpu_temp_c": self.gpu_temp_c,
            "gpu_power_w": self.gpu_power_w,
            "gpu_util_pct": self.gpu_util_pct,
            "gpu_clock_mhz": self.gpu_clock_mhz,
            "cpu_power_w": self.cpu_power_w,
            "cpu_freq_mhz": self.cpu_freq_mhz,
            "cpu_throttle_cnt": self.cpu_throttle_cnt,
            "gpu_throttle_reasons": self.gpu_throttle_reasons,
            "cpu_temp_base_c": self.cpu_temp_base_c,
            "gpu_temp_base_c": self.gpu_temp_base_c,
            "cpu_temp_rel_c": self.cpu_temp_rel_c,
            "gpu_temp_rel_c": self.gpu_temp_rel_c,
            "cpu_temp_delta_1m": self.cpu_temp_delta_1m,
            "cpu_temp_delta_5m": self.cpu_temp_delta_5m,
            "cpu_util_delta_1m": self.cpu_util_delta_1m,
            "cpu_util_delta_5m": self.cpu_util_delta_5m,
            "mem_used_delta_1m": self.mem_used_delta_1m,
            "mem_used_delta_5m": self.mem_used_delta_5m,
            "gpu_temp_delta_1m": self.gpu_temp_delta_1m,
            "gpu_temp_delta_5m": self.gpu_temp_delta_5m,
            "gpu_util_delta_1m": self.gpu_util_delta_1m,
            "gpu_util_delta_5m": self.gpu_util_delta_5m,
        }


@dataclass(frozen=True)
class ParityReport:
    """Comparison summary between streaming push() execution and full batch aggregation."""

    passed: bool
    compared_records: int
    compared_cells: int
    tolerance: float
    max_abs_diff: float
    per_field_max_diff: dict[str, float] = field(default_factory=dict)
    mismatches: list[str] = field(default_factory=list)
    unified_format_exact_match: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "compared_records": self.compared_records,
            "compared_cells": self.compared_cells,
            "tolerance": self.tolerance,
            "max_abs_diff": self.max_abs_diff,
            "per_field_max_diff": dict(self.per_field_max_diff),
            "mismatches": list(self.mismatches),
            "unified_format_exact_match": self.unified_format_exact_match,
        }

    def format_text(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"Parity check: {status}",
            f"Records compared: {self.compared_records}",
            f"Cells compared: {self.compared_cells}",
            f"Tolerance: {self.tolerance:.1e}",
            f"Max abs diff: {self.max_abs_diff:.3e}",
        ]
        if self.unified_format_exact_match is not None:
            lines.append(f"Unified Format v1.0 exact match: {self.unified_format_exact_match}")
        if self.mismatches:
            lines.append(f"Mismatches ({len(self.mismatches)}):")
            for item in self.mismatches[:20]:
                lines.append(f"  - {item}")
        return "\n".join(lines)
