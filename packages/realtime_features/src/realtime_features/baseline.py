"""Baseline temperature (T_base) calibration helpers for devices."""
from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Iterable, Literal, Mapping, Any

from .models import DeviceBaseline, MinuteFeatureRecord, ProcessorConfig
from .schema import parse_num, parse_timestamp


def _aggregate_stat(values: list[float], method: Literal["median", "mean"]) -> float | None:
    if not values:
        return None
    if method == "mean":
        return float(statistics.fmean(values))
    if method == "median":
        return float(statistics.median(values))
    raise ValueError(f"Unsupported baseline method: {method!r}")


def _detect_step_seconds(rows: list[Mapping[str, Any]]) -> int:
    timestamps = sorted({parse_timestamp(r["timestamp"]) for r in rows[:200] if r.get("timestamp")})
    diffs = [(b - a).total_seconds() for a, b in zip(timestamps, timestamps[1:]) if b > a]
    return 60 if diffs and min(diffs) >= 60 else 1


def fit_baseline_from_records(
    records: Iterable[MinuteFeatureRecord],
    *,
    device_id: str | None = None,
    method: Literal["median", "mean"] = "median",
    stages: tuple[str, ...] = ("idle", "normal"),
    source_path: str | None = None,
) -> DeviceBaseline:
    """Compute per-device T_base from finalized minute records (excluding forward-filled minutes)."""
    all_records = [
        r for r in records
        if (device_id is None or r.device_id == device_id)
        and r.cpu_temp_c is not None
        and not r.is_filled
    ]
    if not all_records:
        raise ValueError("No valid non-filled minute records available to compute device baseline")

    resolved_device_id = device_id or all_records[0].device_id
    all_records = [r for r in all_records if r.device_id == resolved_device_id]

    stage_set = set(stages)
    if stage_set:
        selected = [r for r in all_records if r.stage in stage_set]
        if selected:
            used_stages = tuple(sorted({r.stage for r in selected if r.stage}))
        elif all(r.stage == "" for r in all_records):
            # Unlabeled dataset (e.g. M100 or raw PC run without stage labels)
            selected = all_records
            used_stages = ()
        else:
            raise ValueError(
                f"No calm minute records matching stages {sorted(stage_set)} for device {resolved_device_id!r}"
            )
    else:
        selected = all_records
        used_stages = tuple(sorted({r.stage for r in selected if r.stage}))

    cpu_vals = [r.cpu_temp_c for r in selected if r.cpu_temp_c is not None]
    gpu_vals = [
        r.gpu_temp_c for r in selected
        if r.gpu_temp_c is not None and "gpu_temp_c" not in r.filled_fields
    ]

    return DeviceBaseline(
        cpu_temp_base_c=_aggregate_stat(cpu_vals, method),
        gpu_temp_base_c=_aggregate_stat(gpu_vals, method),
        device_id=resolved_device_id,
        method=method,
        stages_used=used_stages,
        minutes_used=len(cpu_vals),
        source_path=source_path,
    )


def fit_baseline_from_csv(
    csv_path: str | Path,
    *,
    device_id: str | None = None,
    method: Literal["median", "mean"] = "median",
    stages: tuple[str, ...] = ("idle", "normal"),
    config: ProcessorConfig | None = None,
) -> DeviceBaseline:
    """Compute per-device T_base directly from a 1-second or 1-minute Unified Format CSV.

    For 1-second recordings, rows are aggregated through `MinuteFeatureProcessor` so
    baseline estimation uses the exact same minute aggregation rules (`min_samples_per_min=30`).
    """
    from .processor import MinuteFeatureProcessor

    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    if not rows:
        raise ValueError(f"Calibration CSV is empty: {path}")

    if device_id is not None:
        rows = [r for r in rows if r.get("device_id") == device_id]
        if not rows:
            raise ValueError(f"No rows for device_id={device_id!r} in {path}")

    step_s = _detect_step_seconds(rows)
    if step_s >= 60:
        # Already minute-level CSV: build lightweight records directly
        target_dev = device_id or rows[0]["device_id"]
        target_rows = [r for r in rows if r.get("device_id") == target_dev]
        stage_set = set(stages)
        if stage_set:
            selected = [r for r in target_rows if (r.get("stage") or "") in stage_set]
            if not selected and all((r.get("stage") or "") == "" for r in target_rows):
                selected = target_rows
        else:
            selected = target_rows

        cpu_vals = [
            v for v in (parse_num(r.get("cpu_temp_c")) for r in selected) if v is not None
        ]
        if not cpu_vals:
            raise ValueError(f"No valid cpu_temp_c rows for baseline in {path}")
        gpu_vals = [
            v for v in (parse_num(r.get("gpu_temp_c")) for r in selected) if v is not None
        ]
        used_stages = tuple(sorted({(r.get("stage") or "") for r in selected if r.get("stage")}))
        return DeviceBaseline(
            cpu_temp_base_c=_aggregate_stat(cpu_vals, method),
            gpu_temp_base_c=_aggregate_stat(gpu_vals, method),
            device_id=target_dev,
            method=method,
            stages_used=used_stages,
            minutes_used=len(cpu_vals),
            source_path=str(path),
        )

    proc_cfg = config or ProcessorConfig()
    processor = MinuteFeatureProcessor(config=proc_cfg)
    records: list[MinuteFeatureRecord] = []
    for row in rows:
        records.extend(processor.push(row))
    records.extend(processor.flush())

    return fit_baseline_from_records(
        records,
        device_id=device_id,
        method=method,
        stages=stages,
        source_path=str(path),
    )
