"""Unified Format v1.0 specification and parsing/formatting helpers.

Implements the exact schema, ranges, aggregation rules, and formatting of
`unified_format.py` v1.0 using only the Python standard library.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any

FORMAT_VERSION = "1.0"

# field: (kind, unit, min_value, max_value, group, minute_agg_rule)
SPEC: dict[str, tuple[str, str | None, float | int | None, float | int | None, str, str | None]] = {
    "timestamp":            ("str",   None,  None, None,        "служебное", None),
    "device_id":            ("str",   None,  None, None,        "служебное", None),
    "source":               ("str",   None,  None, None,        "служебное", None),
    "stage":                ("str",   None,  None, None,        "служебное", "mode"),
    "cpu_temp_c":           ("float", "°C",  -20,  130,         "признак, обязательный", "mean"),
    "cpu_temp_max_c":       ("float", "°C",  -20,  130,         "правила состояний", "mean"),
    "cpu_util_pct":         ("float", "%",     0,  100,         "признак, обязательный", "mean"),
    "mem_used_pct":         ("float", "%",     0,  100,         "признак, обязательный", "mean"),
    "gpu_temp_c":           ("float", "°C",  -20,  130,         "признак, дополнительный", "mean"),
    "gpu_power_w":          ("float", "Вт",    0,  1000,        "признак, дополнительный", "mean"),
    "gpu_util_pct":         ("float", "%",     0,  100,         "признак, дополнительный", "mean"),
    "gpu_clock_mhz":        ("int",   "МГц",   0,  10000,       "признак, дополнительный", "mean"),
    "cpu_power_w":          ("float", "Вт",    0,  1000,        "признак, дополнительный", "mean"),
    "cpu_freq_mhz":         ("int",   "МГц",   0,  10000,       "диагностика", "mean"),
    "cpu_throttle_cnt":     ("int",   "шт.",   0,  None,        "правила состояний", "sum"),
    "gpu_throttle_reasons": ("int",   "маска", 0,  2**32 - 1,   "правила состояний", "or"),
}

FIELDS: tuple[str, ...] = tuple(SPEC.keys())
FEATURES: tuple[str, ...] = FIELDS[4:]
FILLED_FIELDS: tuple[str, ...] = tuple(f for f in FEATURES if SPEC[f][5] == "mean")
INT_FIELDS: frozenset[str] = frozenset(f for f in FEATURES if SPEC[f][0] == "int")
FLOAT_FIELDS: frozenset[str] = frozenset(f for f in FEATURES if SPEC[f][0] == "float")

CORE_MODEL_FEATURES: tuple[str, ...] = (
    "cpu_temp_c",
    "cpu_temp_rel_c",
    "cpu_temp_delta_1m",
    "cpu_temp_delta_5m",
    "cpu_util_pct",
    "cpu_util_delta_1m",
    "cpu_util_delta_5m",
    "mem_used_pct",
    "mem_used_delta_1m",
    "mem_used_delta_5m",
)

GPU_MODEL_FEATURES: tuple[str, ...] = (
    "gpu_temp_c",
    "gpu_temp_rel_c",
    "gpu_temp_delta_1m",
    "gpu_temp_delta_5m",
    "gpu_util_pct",
    "gpu_util_delta_1m",
    "gpu_util_delta_5m",
    "gpu_power_w",
    "gpu_clock_mhz",
)

DERIVED_FLOAT_FIELDS: tuple[str, ...] = (
    "cpu_temp_base_c",
    "gpu_temp_base_c",
    "cpu_temp_rel_c",
    "gpu_temp_rel_c",
    "cpu_temp_delta_1m",
    "cpu_temp_delta_5m",
    "cpu_util_delta_1m",
    "cpu_util_delta_5m",
    "mem_used_delta_1m",
    "mem_used_delta_5m",
    "gpu_temp_delta_1m",
    "gpu_temp_delta_5m",
    "gpu_util_delta_1m",
    "gpu_util_delta_5m",
)

STAGES: frozenset[str] = frozenset({
    "idle",
    "normal",
    "cpu_stress",
    "gpu_stress",
    "poor_cooling",
    "cooldown",
})

SOURCES: dict[str, str] = {"m100": "m100-", "pc": "pc"}
TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

MIN_SAMPLES_PER_MIN = 30
FILL_LIMIT_MIN = 3
GPU_THERMAL_BITS = 0x20 | 0x40
POWER_LIMIT_FACTOR = 1.5


def parse_num(value: Any) -> float | None:
    """Parse a numeric sensor value; empty/None -> None, reject NaN/inf/bool."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"Boolean value is not a valid numeric sensor reading: {value!r}")
    v = float(value)
    if math.isnan(v) or math.isinf(v):
        raise ValueError("NaN/inf instead of empty cell")
    return v


def parse_timestamp(value: str | dt.datetime | int | float) -> dt.datetime:
    """Normalize ISO-8601 UTC string, datetime, or Unix epoch seconds to UTC datetime."""
    if isinstance(value, dt.datetime):
        if value.tzinfo is None:
            return value.replace(microsecond=0, tzinfo=dt.timezone.utc)
        return value.astimezone(dt.timezone.utc).replace(microsecond=0)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isnan(float(value)) or math.isinf(float(value)):
            raise ValueError(f"Invalid numeric timestamp: {value!r}")
        return dt.datetime.fromtimestamp(int(value), tz=dt.timezone.utc)
    if isinstance(value, str):
        raw = value.strip()
        if TS_RE.match(raw):
            return dt.datetime.strptime(raw, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
        # Accept ISO-8601 strings with explicit timezone offset (e.g. +00:00)
        parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc).replace(microsecond=0)
    raise ValueError(f"Unsupported timestamp type: {type(value).__name__}")


def floor_minute(ts: dt.datetime) -> dt.datetime:
    """Align a UTC timestamp down to the start of its UTC minute (:00)."""
    return ts.replace(second=0, microsecond=0)


def format_timestamp(ts: dt.datetime) -> str:
    """Format a UTC datetime as YYYY-MM-DDTHH:MM:SSZ."""
    return ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def infer_source(device_id: str, explicit_source: str | None = None) -> str:
    """Resolve `source` field from explicit value or device_id prefix."""
    if explicit_source:
        src = explicit_source.strip()
        if src:
            return src
    if device_id.startswith("m100-"):
        return "m100"
    return "pc"


def format_unified_value(field: str, value: float | int | None) -> str:
    """Format a feature value identically to `unified_format.py` `fmt()`."""
    if value is None:
        return ""
    kind = SPEC[field][0]
    if kind == "int":
        return str(int(round(value)))
    return f"{float(value):.1f}"
