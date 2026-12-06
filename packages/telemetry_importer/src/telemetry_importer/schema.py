"""Unified telemetry format v1.0 schema and validation helpers.

Matches the project's canonical unified_format.py contract so every output file
passes ``unified_format.py check`` without modification.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass

FORMAT_VERSION = "1.0"
POWER_LIMIT_FACTOR = 1.5
VALID_STAGES = frozenset({"idle", "normal", "cpu_stress", "gpu_stress", "poor_cooling", "cooldown"})
VALID_SOURCES = {"m100": "m100-", "pc": "pc"}
TS_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


@dataclass(frozen=True, slots=True)
class FieldSpec:
    name: str
    kind: str  # "str" | "float" | "int"
    unit: str | None
    min_value: float | None
    max_value: float | None
    group: str
    minute_agg: str | None


SPECS: tuple[FieldSpec, ...] = (
    FieldSpec("timestamp", "str", None, None, None, "service", None),
    FieldSpec("device_id", "str", None, None, None, "service", None),
    FieldSpec("source", "str", None, None, None, "service", None),
    FieldSpec("stage", "str", None, None, None, "service", "mode"),
    FieldSpec("cpu_temp_c", "float", "°C", -20.0, 130.0, "mandatory", "mean"),
    FieldSpec("cpu_temp_max_c", "float", "°C", -20.0, 130.0, "state_rule", "mean"),
    FieldSpec("cpu_util_pct", "float", "%", 0.0, 100.0, "mandatory", "mean"),
    FieldSpec("mem_used_pct", "float", "%", 0.0, 100.0, "mandatory", "mean"),
    FieldSpec("gpu_temp_c", "float", "°C", -20.0, 130.0, "optional", "mean"),
    FieldSpec("gpu_power_w", "float", "Вт", 0.0, 1000.0, "optional", "mean"),
    FieldSpec("gpu_util_pct", "float", "%", 0.0, 100.0, "optional", "mean"),
    FieldSpec("gpu_clock_mhz", "int", "МГц", 0.0, 10000.0, "optional", "mean"),
    FieldSpec("cpu_power_w", "float", "Вт", 0.0, 1000.0, "optional", "mean"),
    FieldSpec("cpu_freq_mhz", "int", "МГц", 0.0, 10000.0, "diagnostic", "mean"),
    FieldSpec("cpu_throttle_cnt", "int", "шт.", 0.0, None, "state_rule", "sum"),
    FieldSpec("gpu_throttle_reasons", "int", "маска", 0.0, float(2**32 - 1), "state_rule", "or"),
)

SPEC_BY_NAME: dict[str, FieldSpec] = {s.name: s for s in SPECS}
FIELDS: tuple[str, ...] = tuple(s.name for s in SPECS)
FEATURE_FIELDS: tuple[str, ...] = FIELDS[4:]
MANDATORY_FIELDS: tuple[str, ...] = ("cpu_temp_c", "cpu_util_pct", "mem_used_pct")


def validate_device_id(device_id: str, source: str = "pc") -> str:
    """Validate device_id matches unified_format.py prefix rules."""
    cleaned = device_id.strip()
    if not cleaned:
        raise ValueError("device_id не может быть пустым")
    if source not in VALID_SOURCES:
        raise ValueError(f"source должен быть одним из {sorted(VALID_SOURCES)}, получено: {source!r}")
    prefix = VALID_SOURCES[source]
    if not cleaned.startswith(prefix):
        raise ValueError(f"device_id '{cleaned}' должен начинаться с '{prefix}' для source='{source}'")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", cleaned):
        raise ValueError(f"device_id '{cleaned}' содержит недопустимые символы")
    return cleaned


def validate_stage(stage: str) -> str:
    cleaned = stage.strip()
    if cleaned and cleaned not in VALID_STAGES:
        raise ValueError(f"stage '{cleaned}' не входит в допустимый список: {sorted(VALID_STAGES)}")
    return cleaned


def format_utc_timestamp(ts: dt.datetime) -> str:
    utc_ts = ts.astimezone(dt.timezone.utc)
    return utc_ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def format_feature_value(field_name: str, value: float | int | None) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return ""
    spec = SPEC_BY_NAME[field_name]
    if spec.kind == "int":
        return str(int(round(value)))
    return f"{float(value):.1f}"


def is_in_valid_range(field_name: str, value: float | int, gpu_power_limit_w: float | None = None) -> tuple[bool, str | None]:
    """Check whether a numeric value fits Unified Format v1.0 limits."""
    if not math.isfinite(float(value)):
        return False, "значение NaN или inf"
    spec = SPEC_BY_NAME[field_name]
    if spec.min_value is not None and value < spec.min_value:
        return False, f"значение {value} меньше минимума {spec.min_value}"
    if spec.max_value is not None and value > spec.max_value:
        return False, f"значение {value} больше максимума {spec.max_value}"
    if field_name == "gpu_power_w" and gpu_power_limit_w and value > POWER_LIMIT_FACTOR * gpu_power_limit_w:
        return False, (
            f"gpu_power_w={value:.2f} Вт превышает 1.5 x лимит {gpu_power_limit_w:.1f} Вт "
            f"(типичный сбой пробуждения видеокарты)"
        )
    return True, None
