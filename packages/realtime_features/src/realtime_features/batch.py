"""Independent batch reference pipeline and streaming-vs-batch parity comparator.

Implements full batch aggregation directly following `unified_format.py` `to_minute()`
grid rules + batch feature engineering so streaming `MinuteFeatureProcessor.push()` can
be verified for exact numerical equivalence (`max_abs_diff <= 1e-9`).
"""
from __future__ import annotations

import csv
import datetime as dt
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from .models import DeviceBaseline, MinuteFeatureRecord, ParityReport, ProcessorConfig
from .schema import (
    DERIVED_FLOAT_FIELDS,
    FEATURES,
    FILLED_FIELDS,
    FLOAT_FIELDS,
    INT_FIELDS,
    SPEC,
    floor_minute,
    format_timestamp,
    infer_source,
    parse_num,
    parse_timestamp,
)

EXACT_COMPARE_FIELDS: tuple[str, ...] = (
    "source",
    "stage",
    "sample_count",
    "is_filled",
    "filled_fields",
    "history_reset",
    "reset_reason",
    "gpu_clock_mhz",
    "cpu_freq_mhz",
    "cpu_throttle_cnt",
    "gpu_throttle_reasons",
)

FLOAT_COMPARE_FIELDS: tuple[str, ...] = tuple(
    f for f in FEATURES if f in FLOAT_FIELDS
) + DERIVED_FLOAT_FIELDS


def _sub_or_none(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return a - b


def _split_device_sessions(
    rows: list[tuple[dt.datetime, Mapping[str, Any]]],
    max_gap_min: int,
) -> list[tuple[str | None, list[tuple[dt.datetime, Mapping[str, Any]]]]]:
    """Split a device's raw 1-second rows into continuous sessions separated by rollbacks or >3m gaps."""
    sessions: list[tuple[str | None, list[tuple[dt.datetime, Mapping[str, Any]]]]] = []
    current: list[tuple[dt.datetime, Mapping[str, Any]]] = []
    current_reason: str | None = None
    prev_ts: dt.datetime | None = None
    prev_min: dt.datetime | None = None

    for ts, row in rows:
        t_min = floor_minute(ts)
        if prev_ts is not None and ts <= prev_ts:
            # Drop the un-finalized minute currently open at rollback, matching streaming behavior
            trimmed = [(s_ts, s_row) for s_ts, s_row in current if floor_minute(s_ts) != prev_min]
            if trimmed:
                sessions.append((current_reason, trimmed))
            current = [(ts, row)]
            current_reason = "timestamp_rollback"
        elif prev_min is not None and int((t_min - prev_min).total_seconds() // 60) - 1 > max_gap_min:
            if current:
                sessions.append((current_reason, current))
            current = [(ts, row)]
            current_reason = "gap_exceeded"
        else:
            current.append((ts, row))
        prev_ts = ts
        prev_min = t_min

    if current:
        sessions.append((current_reason, current))
    return sessions


def process_batch(
    rows: Iterable[Mapping[str, Any]],
    *,
    baselines: Mapping[str, DeviceBaseline] | None = None,
    config: ProcessorConfig | None = None,
) -> list[MinuteFeatureRecord]:
    """Batch-aggregate raw 1-second rows following `unified_format.to_minute()` rules + derived features."""
    cfg = config or ProcessorConfig()
    by_device: dict[str, list[tuple[dt.datetime, Mapping[str, Any]]]] = {}
    for row in rows:
        dev_id = str(row.get("device_id") or "").strip()
        if not dev_id:
            raise ValueError("Row is missing required 'device_id' field")
        ts = parse_timestamp(row["timestamp"])
        by_device.setdefault(dev_id, []).append((ts, row))

    out: list[MinuteFeatureRecord] = []

    for dev_id, dev_rows in by_device.items():
        sessions = _split_device_sessions(dev_rows, cfg.max_gap_min)
        explicit_baseline = (baselines or {}).get(dev_id)

        # Online baseline accumulator persists across sessions for the same device
        online_cpu: list[float] = []
        online_gpu: list[float] = []
        online_bl: DeviceBaseline | None = None

        for session_reset_reason, sess_rows in sessions:
            source = infer_source(dev_id, sess_rows[-1][1].get("source"))
            minutes_map: dict[dt.datetime, list[Mapping[str, Any]]] = {}
            for ts, row in sess_rows:
                minutes_map.setdefault(floor_minute(ts), []).append(row)

            t_cur = min(minutes_map)
            t_end = max(minutes_map)

            # Build full minute grid identically to unified_format.to_minute()
            grid: list[dict[str, Any]] = []
            while t_cur <= t_end:
                group = minutes_map.get(t_cur, [])
                stages = [str(g.get("stage")).strip() for g in group if g.get("stage") and str(g.get("stage")).strip()]
                stage = Counter(stages).most_common(1)[0][0] if stages else ""
                item: dict[str, Any] = {
                    "minute_ts": t_cur,
                    "sample_count": len(group),
                    "stage": stage,
                    "filled_fields": [],
                    "history_reset": False,
                    "reset_reason": None,
                }
                for name in FEATURES:
                    vals = [v for v in (parse_num(g.get(name)) for g in group) if v is not None]
                    rule = SPEC[name][5]
                    if len(vals) < cfg.min_samples_per_min:
                        item[name] = None
                    elif rule == "mean":
                        item[name] = sum(vals) / len(vals)
                    elif rule == "sum":
                        item[name] = int(round(sum(vals)))
                    else:
                        acc = 0
                        for v in vals:
                            acc |= int(v)
                        item[name] = acc
                grid.append(item)
                t_cur += dt.timedelta(minutes=1)

            # Forward-fill ONLY FILLED_FIELDS (mean) up to cfg.fill_limit_min, tracking gap resets
            ffill_last: dict[str, float] = {}
            ffill_gap: dict[str, int] = {}
            for idx, item in enumerate(grid):
                cpu_gap_exceeded = False
                for name in FILLED_FIELDS:
                    val = item[name]
                    if val is not None:
                        fval = float(val)
                        item[name] = fval
                        ffill_last[name] = fval
                        ffill_gap[name] = 0
                    else:
                        last = ffill_last.get(name)
                        gap = ffill_gap.get(name, 0)
                        if last is not None and gap < cfg.fill_limit_min:
                            item[name] = last
                            ffill_gap[name] = gap + 1
                            item["filled_fields"].append(name)
                        else:
                            item[name] = None
                            if last is not None:
                                new_gap = gap + 1
                                ffill_gap[name] = new_gap
                                if name == "cpu_temp_c" and new_gap == cfg.max_gap_min + 1:
                                    cpu_gap_exceeded = True

                for name in INT_FIELDS:
                    if name in FILLED_FIELDS and item[name] is not None:
                        item[name] = int(round(float(item[name])))

                if idx == 0 and session_reset_reason is not None:
                    item["history_reset"] = True
                    item["reset_reason"] = session_reset_reason
                if cpu_gap_exceeded:
                    item["history_reset"] = True
                    item["reset_reason"] = "gap_exceeded"
                    item["_clear_history_here"] = True
                    ffill_last.clear()
                    ffill_gap.clear()

            # Compute baselines and 1m / 5m deltas across the minute grid
            history: dict[dt.datetime, dict[str, float | None]] = {}
            for item in grid:
                if item.get("_clear_history_here"):
                    history.clear()

                t_min: dt.datetime = item["minute_ts"]
                filled_set = set(item["filled_fields"])
                cpu_temp = item["cpu_temp_c"]
                gpu_temp = item["gpu_temp_c"]
                cpu_util = item["cpu_util_pct"]
                mem_used = item["mem_used_pct"]
                gpu_util = item["gpu_util_pct"]

                bl = explicit_baseline
                if bl is None and cfg.enable_online_baseline_fallback:
                    if (
                        online_bl is None
                        and cpu_temp is not None
                        and "cpu_temp_c" not in filled_set
                        and item["stage"] in ("", "idle", "normal")
                    ):
                        online_cpu.append(cpu_temp)
                        if gpu_temp is not None and "gpu_temp_c" not in filled_set:
                            online_gpu.append(gpu_temp)
                        if len(online_cpu) >= cfg.online_baseline_min_minutes:
                            agg = statistics.fmean if cfg.online_baseline_method == "mean" else statistics.median
                            online_bl = DeviceBaseline(
                                cpu_temp_base_c=float(agg(online_cpu)),
                                gpu_temp_base_c=float(agg(online_gpu)) if online_gpu else None,
                                device_id=dev_id,
                                method=f"online_{cfg.online_baseline_method}",
                                stages_used=("idle", "normal"),
                                minutes_used=len(online_cpu),
                            )
                    bl = online_bl

                cpu_base = bl.cpu_temp_base_c if bl is not None else None
                gpu_base = bl.gpu_temp_base_c if bl is not None else None

                prev_1 = history.get(t_min - dt.timedelta(minutes=1))
                prev_5 = history.get(t_min - dt.timedelta(minutes=5))

                rec = MinuteFeatureRecord(
                    timestamp=format_timestamp(t_min),
                    device_id=dev_id,
                    source=source,
                    stage=item["stage"],
                    sample_count=item["sample_count"],
                    is_filled="cpu_temp_c" in filled_set,
                    filled_fields=tuple(item["filled_fields"]),
                    history_reset=bool(item["history_reset"]),
                    reset_reason=item["reset_reason"],
                    cpu_temp_c=cpu_temp,
                    cpu_temp_max_c=item["cpu_temp_max_c"],
                    cpu_util_pct=cpu_util,
                    mem_used_pct=mem_used,
                    gpu_temp_c=gpu_temp,
                    gpu_power_w=item["gpu_power_w"],
                    gpu_util_pct=gpu_util,
                    gpu_clock_mhz=item["gpu_clock_mhz"],
                    cpu_power_w=item["cpu_power_w"],
                    cpu_freq_mhz=item["cpu_freq_mhz"],
                    cpu_throttle_cnt=item["cpu_throttle_cnt"],
                    gpu_throttle_reasons=item["gpu_throttle_reasons"],
                    cpu_temp_base_c=cpu_base,
                    gpu_temp_base_c=gpu_base,
                    cpu_temp_rel_c=_sub_or_none(cpu_temp, cpu_base),
                    gpu_temp_rel_c=_sub_or_none(gpu_temp, gpu_base),
                    cpu_temp_delta_1m=_sub_or_none(cpu_temp, prev_1["cpu_temp_c"] if prev_1 else None),
                    cpu_temp_delta_5m=_sub_or_none(cpu_temp, prev_5["cpu_temp_c"] if prev_5 else None),
                    cpu_util_delta_1m=_sub_or_none(cpu_util, prev_1["cpu_util_pct"] if prev_1 else None),
                    cpu_util_delta_5m=_sub_or_none(cpu_util, prev_5["cpu_util_pct"] if prev_5 else None),
                    mem_used_delta_1m=_sub_or_none(mem_used, prev_1["mem_used_pct"] if prev_1 else None),
                    mem_used_delta_5m=_sub_or_none(mem_used, prev_5["mem_used_pct"] if prev_5 else None),
                    gpu_temp_delta_1m=_sub_or_none(gpu_temp, prev_1["gpu_temp_c"] if prev_1 else None),
                    gpu_temp_delta_5m=_sub_or_none(gpu_temp, prev_5["gpu_temp_c"] if prev_5 else None),
                    gpu_util_delta_1m=_sub_or_none(gpu_util, prev_1["gpu_util_pct"] if prev_1 else None),
                    gpu_util_delta_5m=_sub_or_none(gpu_util, prev_5["gpu_util_pct"] if prev_5 else None),
                )
                out.append(rec)

                history[t_min] = {
                    "cpu_temp_c": cpu_temp,
                    "cpu_util_pct": cpu_util,
                    "mem_used_pct": mem_used,
                    "gpu_temp_c": gpu_temp,
                    "gpu_util_pct": gpu_util,
                }
                cutoff = t_min - dt.timedelta(minutes=cfg.history_window_min)
                for old_k in [k for k in history if k < cutoff]:
                    del history[old_k]

    return out


def process_csv_batch(
    csv_path: str | Path,
    *,
    baselines: Mapping[str, DeviceBaseline] | None = None,
    config: ProcessorConfig | None = None,
) -> list[MinuteFeatureRecord]:
    """Read a 1-second Unified Format CSV and run full batch aggregation + feature calculation."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return process_batch(rows, baselines=baselines, config=config)


def compare_streaming_vs_batch(
    stream_records: list[MinuteFeatureRecord],
    batch_records: list[MinuteFeatureRecord],
    *,
    tol: float = 1e-9,
    unified_reference_rows: list[dict[str, str]] | None = None,
) -> ParityReport:
    """Compare streaming and batch `MinuteFeatureRecord` outputs cell-by-cell."""
    mismatches: list[str] = []
    per_field_max: dict[str, float] = {f: 0.0 for f in FLOAT_COMPARE_FIELDS}
    max_diff = 0.0
    compared_cells = 0

    def _index(records: list[MinuteFeatureRecord]) -> dict[tuple[str, str, int], MinuteFeatureRecord]:
        # Occurrence index handles timestamp_rollback restarts where same (device_id, ts) reappears
        counts: Counter[tuple[str, str]] = Counter()
        indexed: dict[tuple[str, str, int], MinuteFeatureRecord] = {}
        for r in records:
            pair = (r.device_id, r.timestamp)
            occ = counts[pair]
            counts[pair] += 1
            indexed[(r.device_id, r.timestamp, occ)] = r
        return indexed

    s_map = _index(stream_records)
    b_map = _index(batch_records)

    s_keys = set(s_map.keys())
    b_keys = set(b_map.keys())

    if s_keys != b_keys:
        only_stream = sorted(s_keys - b_keys)
        only_batch = sorted(b_keys - s_keys)
        if only_stream:
            mismatches.append(f"Extra keys in stream ({len(only_stream)}): {only_stream[:5]}")
        if only_batch:
            mismatches.append(f"Missing keys in stream ({len(only_batch)}): {only_batch[:5]}")

    common_keys = sorted(s_keys & b_keys)
    for key in common_keys:
        sr = s_map[key]
        br = b_map[key]
        label = f"{key[0]}@{key[1]}"

        for field_name in EXACT_COMPARE_FIELDS:
            compared_cells += 1
            sv = getattr(sr, field_name)
            bv = getattr(br, field_name)
            if sv != bv:
                mismatches.append(f"{label}.{field_name}: stream={sv!r} != batch={bv!r}")

        for field_name in FLOAT_COMPARE_FIELDS:
            compared_cells += 1
            sv = getattr(sr, field_name)
            bv = getattr(br, field_name)
            if sv is None and bv is None:
                continue
            if sv is None or bv is None:
                mismatches.append(f"{label}.{field_name}: stream={sv!r} != batch={bv!r}")
                continue
            diff = abs(float(sv) - float(bv))
            if diff > per_field_max[field_name]:
                per_field_max[field_name] = diff
            if diff > max_diff:
                max_diff = diff
            if diff > tol:
                mismatches.append(
                    f"{label}.{field_name}: stream={sv:.12g} batch={bv:.12g} diff={diff:.3e} > {tol:.1e}"
                )

    unified_exact: bool | None = None
    if unified_reference_rows is not None:
        stream_unified = [r.to_unified_row() for r in stream_records]
        ref_by_key = {(r["device_id"], r["timestamp"]): r for r in unified_reference_rows}
        stream_by_key = {(r["device_id"], r["timestamp"]): r for r in stream_unified}
        if set(ref_by_key.keys()) != set(stream_by_key.keys()):
            unified_exact = False
            mismatches.append(
                f"unified_format.to_minute() key mismatch: stream={len(stream_by_key)} vs ref={len(ref_by_key)}"
            )
        else:
            unified_exact = True
            for k in sorted(ref_by_key):
                if stream_by_key[k] != ref_by_key[k]:
                    unified_exact = False
                    mismatches.append(
                        f"unified_format.to_minute() row mismatch at {k}: stream={stream_by_key[k]} vs ref={ref_by_key[k]}"
                    )

    passed = (
        len(mismatches) == 0
        and len(stream_records) == len(batch_records)
        and max_diff <= tol
        and (unified_exact is not False)
    )
    return ParityReport(
        passed=passed,
        compared_records=len(common_keys),
        compared_cells=compared_cells,
        tolerance=tol,
        max_abs_diff=max_diff,
        per_field_max_diff=per_field_max,
        mismatches=mismatches,
        unified_format_exact_match=unified_exact,
    )
