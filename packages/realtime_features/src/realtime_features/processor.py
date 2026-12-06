"""Streaming real-time 1-second -> 1-minute telemetry aggregator and feature processor.

Both live sensor streams (`push`) and CSV file replay (`iter_csv` / `process_csv`) execute
the exact same state machine so live inference and offline replay produce identical features.
"""
from __future__ import annotations

import csv
import datetime as dt
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from .baseline import fit_baseline_from_csv
from .models import DeviceBaseline, MinuteFeatureRecord, ProcessorConfig
from .schema import (
    FEATURES,
    FILLED_FIELDS,
    INT_FIELDS,
    SPEC,
    floor_minute,
    format_timestamp,
    infer_source,
    parse_num,
    parse_timestamp,
)


def _sub_or_none(cur: float | None, prev: float | None) -> float | None:
    if cur is None or prev is None:
        return None
    return cur - prev


@dataclass
class _MinuteBucket:
    """In-flight 1-second sample accumulator for a single UTC minute."""

    minute_ts: dt.datetime
    sample_count: int = 0
    stage_counts: Counter[str] = field(default_factory=Counter)
    values: dict[str, list[float]] = field(
        default_factory=lambda: {name: [] for name in FEATURES}
    )

    def add(self, sample: Mapping[str, Any]) -> None:
        self.sample_count += 1
        stage_raw = sample.get("stage")
        if stage_raw is not None:
            stage = str(stage_raw).strip()
            if stage:
                self.stage_counts[stage] += 1
        for name in FEATURES:
            val = parse_num(sample.get(name))
            if val is not None:
                self.values[name].append(val)


@dataclass(frozen=True)
class _HistoryPoint:
    """Minimal numeric snapshot retained per minute for 1m/5m delta calculation."""

    cpu_temp_c: float | None
    cpu_util_pct: float | None
    mem_used_pct: float | None
    gpu_temp_c: float | None
    gpu_util_pct: float | None


@dataclass
class _DeviceState:
    """Isolated streaming state for a single `device_id`."""

    device_id: str
    source: str
    last_sample_ts: dt.datetime | None = None
    current_minute: dt.datetime | None = None
    bucket: _MinuteBucket | None = None
    last_emitted_minute: dt.datetime | None = None
    ffill_values: dict[str, float] = field(default_factory=dict)
    ffill_gaps: dict[str, int] = field(default_factory=dict)
    history: dict[dt.datetime, _HistoryPoint] = field(default_factory=dict)
    pending_reset_reason: str | None = None
    online_cpu_samples: list[float] = field(default_factory=list)
    online_gpu_samples: list[float] = field(default_factory=list)
    online_baseline: DeviceBaseline | None = None

    def clear_stream_history(self, *, reason: str | None = None) -> None:
        """Reset transient streaming buffers and rolling deltas while keeping identity."""
        self.current_minute = None
        self.bucket = None
        self.last_emitted_minute = None
        self.ffill_values.clear()
        self.ffill_gaps.clear()
        self.history.clear()
        if reason is not None:
            self.pending_reset_reason = reason


class MinuteFeatureProcessor:
    """Stateful streaming processor converting 1-second samples into 1-minute feature vectors.

    Implements Unified Format v1.0 aggregation rules (`min_samples_per_min=30`, `mean`/`sum`/`or`/`mode`,
    bounded `fill_limit_min=3` forward-fill strictly for `mean` fields), per-device isolation,
    baseline temperature offsets (`T - T_base`), 1-minute and 5-minute deltas, and automatic
    history resets on gaps > 3 minutes or timestamp rollbacks/restarts.
    """

    def __init__(
        self,
        config: ProcessorConfig | None = None,
        baselines: Mapping[str, DeviceBaseline] | None = None,
    ) -> None:
        self.config = config or ProcessorConfig()
        self._devices: dict[str, _DeviceState] = {}
        self._baselines: dict[str, DeviceBaseline] = {}
        if baselines:
            for dev_id, bl in baselines.items():
                self.set_baseline(dev_id, bl)

    @property
    def device_ids(self) -> tuple[str, ...]:
        """Return currently tracked device IDs in first-seen order."""
        return tuple(self._devices.keys())

    def set_baseline(self, device_id: str, baseline: DeviceBaseline) -> None:
        """Register or replace baseline temperatures (T_base) for `device_id`."""
        if not device_id:
            raise ValueError("device_id must be non-empty")
        normalized = DeviceBaseline(
            cpu_temp_base_c=baseline.cpu_temp_base_c,
            gpu_temp_base_c=baseline.gpu_temp_base_c,
            device_id=device_id,
            method=baseline.method,
            stages_used=baseline.stages_used,
            minutes_used=baseline.minutes_used,
            source_path=baseline.source_path,
        )
        self._baselines[device_id] = normalized

    def get_baseline(self, device_id: str) -> DeviceBaseline | None:
        """Return configured or online-derived baseline for `device_id`, or None."""
        explicit = self._baselines.get(device_id)
        if explicit is not None:
            return explicit
        state = self._devices.get(device_id)
        return state.online_baseline if state is not None else None

    def fit_baseline_from_csv(
        self,
        csv_path: str | Path,
        *,
        device_id: str | None = None,
        method: str = "median",
        stages: tuple[str, ...] = ("idle", "normal"),
    ) -> DeviceBaseline:
        """Calibrate `T_base` from a calibration CSV and attach it to this processor."""
        if method not in ("median", "mean"):
            raise ValueError("method must be 'median' or 'mean'")
        baseline = fit_baseline_from_csv(
            csv_path,
            device_id=device_id,
            method=method,  # type: ignore[arg-type]
            stages=stages,
            config=self.config,
        )
        self.set_baseline(baseline.device_id, baseline)
        return baseline

    def reset_device(
        self,
        device_id: str,
        *,
        keep_baseline: bool = True,
        reason: str = "restart",
    ) -> None:
        """Explicitly reset buffered state and rolling history for a single device."""
        state = self._devices.get(device_id)
        if state is not None:
            state.clear_stream_history(reason=reason)
            state.last_sample_ts = None
            if not keep_baseline:
                state.online_cpu_samples.clear()
                state.online_gpu_samples.clear()
                state.online_baseline = None
        if not keep_baseline:
            self._baselines.pop(device_id, None)

    def reset_all(self, *, keep_baselines: bool = True, reason: str = "restart") -> None:
        """Reset streaming state for all tracked devices."""
        for dev_id in list(self._devices.keys()):
            self.reset_device(dev_id, keep_baseline=keep_baselines, reason=reason)

    def push(self, sample: Mapping[str, Any]) -> list[MinuteFeatureRecord]:
        """Ingest one 1-second sample dict and emit any newly finalized minute records."""
        if "timestamp" not in sample or sample["timestamp"] in (None, ""):
            raise ValueError("Sample is missing required 'timestamp' field")
        device_id = str(sample.get("device_id") or "").strip()
        if not device_id:
            raise ValueError("Sample is missing required 'device_id' field")

        ts = parse_timestamp(sample["timestamp"])
        ts_min = floor_minute(ts)
        source = infer_source(device_id, sample.get("source"))

        state = self._devices.get(device_id)
        if state is None:
            state = _DeviceState(device_id=device_id, source=source)
            self._devices[device_id] = state
        elif sample.get("source"):
            state.source = source

        emitted: list[MinuteFeatureRecord] = []

        # Case 1: Non-monotonic timestamp / restart / clock rollback -> reset device state
        if state.last_sample_ts is not None and ts <= state.last_sample_ts:
            state.clear_stream_history(reason="timestamp_rollback")
            state.current_minute = ts_min
            state.bucket = _MinuteBucket(minute_ts=ts_min)
            state.bucket.add(sample)
            state.last_sample_ts = ts
            return emitted

        # Case 2: Open minute bucket exists
        if state.current_minute is not None and state.bucket is not None:
            if ts_min == state.current_minute:
                state.bucket.add(sample)
                state.last_sample_ts = ts
                return emitted

            # Minute advanced: finalize current open bucket first
            prev_min = state.current_minute
            emitted.append(self._finalize_bucket(state, state.bucket))
            state.bucket = None
            state.current_minute = None

            missing_minutes = int((ts_min - prev_min).total_seconds() // 60) - 1
            if missing_minutes > self.config.max_gap_min:
                state.clear_stream_history(reason="gap_exceeded")
            elif missing_minutes > 0:
                for step in range(1, missing_minutes + 1):
                    gap_ts = prev_min + dt.timedelta(minutes=step)
                    emitted.append(self._finalize_bucket(state, _MinuteBucket(minute_ts=gap_ts)))

            state.current_minute = ts_min
            state.bucket = _MinuteBucket(minute_ts=ts_min)
            state.bucket.add(sample)
            state.last_sample_ts = ts
            return emitted

        # Case 3: No open bucket (initial sample, after flush(), or after reset_device())
        if state.last_emitted_minute is not None:
            missing_minutes = int((ts_min - state.last_emitted_minute).total_seconds() // 60) - 1
            if missing_minutes < 0:
                state.clear_stream_history(reason="timestamp_rollback")
            elif missing_minutes > self.config.max_gap_min:
                state.clear_stream_history(reason="gap_exceeded")
            elif missing_minutes > 0:
                anchor = state.last_emitted_minute
                for step in range(1, missing_minutes + 1):
                    gap_ts = anchor + dt.timedelta(minutes=step)
                    emitted.append(self._finalize_bucket(state, _MinuteBucket(minute_ts=gap_ts)))

        state.current_minute = ts_min
        state.bucket = _MinuteBucket(minute_ts=ts_min)
        state.bucket.add(sample)
        state.last_sample_ts = ts
        return emitted

    def push_many(self, samples: Iterable[Mapping[str, Any]]) -> list[MinuteFeatureRecord]:
        """Push an iterable of 1-second samples sequentially through `push()`."""
        emitted: list[MinuteFeatureRecord] = []
        for sample in samples:
            emitted.extend(self.push(sample))
        return emitted

    def advance_clock(
        self,
        device_id: str,
        now: str | dt.datetime | int | float,
    ) -> list[MinuteFeatureRecord]:
        """Advance wall-clock time for a device when no new samples arrived.

        Useful in live backend timers to close completed minutes promptly and detect
        outages (> 3 min) before the sensor comes back online.
        """
        state = self._devices.get(device_id)
        if state is None:
            return []

        now_min = floor_minute(parse_timestamp(now))
        emitted: list[MinuteFeatureRecord] = []

        if state.current_minute is not None and state.bucket is not None:
            if now_min <= state.current_minute:
                return emitted
            prev_min = state.current_minute
            emitted.append(self._finalize_bucket(state, state.bucket))
            state.bucket = None
            state.current_minute = None
            missing_minutes = int((now_min - prev_min).total_seconds() // 60) - 1
            if missing_minutes > self.config.max_gap_min:
                state.clear_stream_history(reason="gap_exceeded")
            elif missing_minutes > 0:
                for step in range(1, missing_minutes + 1):
                    gap_ts = prev_min + dt.timedelta(minutes=step)
                    emitted.append(self._finalize_bucket(state, _MinuteBucket(minute_ts=gap_ts)))
            return emitted

        if state.last_emitted_minute is not None and now_min > state.last_emitted_minute:
            missing_minutes = int((now_min - state.last_emitted_minute).total_seconds() // 60) - 1
            if missing_minutes > self.config.max_gap_min:
                state.clear_stream_history(reason="gap_exceeded")
            elif missing_minutes > 0:
                anchor = state.last_emitted_minute
                for step in range(1, missing_minutes + 1):
                    gap_ts = anchor + dt.timedelta(minutes=step)
                    emitted.append(self._finalize_bucket(state, _MinuteBucket(minute_ts=gap_ts)))
        return emitted

    def flush(self, device_id: str | None = None) -> list[MinuteFeatureRecord]:
        """Finalize and emit open minute bucket(s) at end of stream."""
        emitted: list[MinuteFeatureRecord] = []
        target_ids = [device_id] if device_id is not None else list(self._devices.keys())
        for dev_id in target_ids:
            state = self._devices.get(dev_id)
            if state is not None and state.bucket is not None:
                emitted.append(self._finalize_bucket(state, state.bucket))
                state.bucket = None
                state.current_minute = None
        return emitted

    def iter_csv(
        self,
        csv_path: str | Path,
        *,
        flush_at_end: bool = True,
    ) -> Iterator[MinuteFeatureRecord]:
        """Stream a Unified Format 1-second CSV row-by-row through `push()`."""
        path = Path(csv_path)
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            header = reader.fieldnames or []
            if "timestamp" not in header or "device_id" not in header:
                raise ValueError(
                    f"CSV header must include 'timestamp' and 'device_id': {path}"
                )
            for row in reader:
                yield from self.push(row)
        if flush_at_end:
            yield from self.flush()

    def process_csv(
        self,
        csv_path: str | Path,
        *,
        flush_at_end: bool = True,
    ) -> list[MinuteFeatureRecord]:
        """Process a 1-second CSV file through the exact same `push()` path as live mode."""
        return list(self.iter_csv(csv_path, flush_at_end=flush_at_end))

    def _update_online_baseline(
        self,
        state: _DeviceState,
        stage: str,
        cpu_temp: float | None,
        gpu_temp: float | None,
        filled_fields: set[str],
    ) -> DeviceBaseline | None:
        if not self.config.enable_online_baseline_fallback:
            return None
        if state.online_baseline is not None:
            return state.online_baseline
        if cpu_temp is None or "cpu_temp_c" in filled_fields:
            return None
        if stage not in ("", "idle", "normal"):
            return None

        state.online_cpu_samples.append(cpu_temp)
        if gpu_temp is not None and "gpu_temp_c" not in filled_fields:
            state.online_gpu_samples.append(gpu_temp)

        if len(state.online_cpu_samples) < self.config.online_baseline_min_minutes:
            return None

        method = self.config.online_baseline_method
        agg = statistics.fmean if method == "mean" else statistics.median
        cpu_base = float(agg(state.online_cpu_samples))
        gpu_base = float(agg(state.online_gpu_samples)) if state.online_gpu_samples else None
        state.online_baseline = DeviceBaseline(
            cpu_temp_base_c=cpu_base,
            gpu_temp_base_c=gpu_base,
            device_id=state.device_id,
            method=f"online_{method}",
            stages_used=("idle", "normal"),
            minutes_used=len(state.online_cpu_samples),
        )
        return state.online_baseline

    def _finalize_bucket(
        self,
        state: _DeviceState,
        bucket: _MinuteBucket,
    ) -> MinuteFeatureRecord:
        cfg = self.config

        # 1. Raw minute aggregation matching unified_format.py v1.0
        stage = bucket.stage_counts.most_common(1)[0][0] if bucket.stage_counts else ""
        raw: dict[str, float | int | None] = {}
        for name in FEATURES:
            vals = bucket.values[name]
            rule = SPEC[name][5]
            if len(vals) < cfg.min_samples_per_min:
                raw[name] = None
            elif rule == "mean":
                raw[name] = sum(vals) / len(vals)
            elif rule == "sum":
                raw[name] = int(round(sum(vals)))
            else:  # "or": bitwise OR of throttle bitmasks
                acc = 0
                for v in vals:
                    acc |= int(v)
                raw[name] = acc

        # 2. Bounded forward-fill ONLY for FILLED_FIELDS (mean); NEVER for sum/or fields
        resolved: dict[str, float | int | None] = {}
        filled_list: list[str] = []
        cpu_gap_exceeded = False

        for name in FILLED_FIELDS:
            val = raw[name]
            if val is not None:
                fval = float(val)
                resolved[name] = fval
                state.ffill_values[name] = fval
                state.ffill_gaps[name] = 0
            else:
                last = state.ffill_values.get(name)
                gap = state.ffill_gaps.get(name, 0)
                if last is not None and gap < cfg.fill_limit_min:
                    resolved[name] = last
                    state.ffill_gaps[name] = gap + 1
                    filled_list.append(name)
                else:
                    resolved[name] = None
                    if last is not None:
                        new_gap = gap + 1
                        state.ffill_gaps[name] = new_gap
                        if name == "cpu_temp_c" and new_gap == cfg.max_gap_min + 1:
                            cpu_gap_exceeded = True

        # Non-filled discrete/event fields
        resolved["cpu_throttle_cnt"] = raw["cpu_throttle_cnt"]
        resolved["gpu_throttle_reasons"] = raw["gpu_throttle_reasons"]

        # Convert int mean fields (gpu_clock_mhz, cpu_freq_mhz) using exact round()
        for name in INT_FIELDS:
            if name in FILLED_FIELDS and resolved[name] is not None:
                resolved[name] = int(round(float(resolved[name])))

        filled_set = set(filled_list)
        is_filled = "cpu_temp_c" in filled_set

        # 3. History reset handling (pending jump/restart reset OR consecutive missing > 3m)
        history_reset = False
        reset_reason: str | None = None
        if state.pending_reset_reason is not None:
            history_reset = True
            reset_reason = state.pending_reset_reason
            state.pending_reset_reason = None

        if cpu_gap_exceeded:
            state.history.clear()
            state.ffill_values.clear()
            state.ffill_gaps.clear()
            history_reset = True
            reset_reason = "gap_exceeded"

        # 4. Baseline (T_base) and relative temperature (T - T_base)
        cpu_temp = resolved["cpu_temp_c"] if isinstance(resolved["cpu_temp_c"], float) else None
        gpu_temp = resolved["gpu_temp_c"] if isinstance(resolved["gpu_temp_c"], float) else None
        cpu_util = resolved["cpu_util_pct"] if isinstance(resolved["cpu_util_pct"], float) else None
        mem_used = resolved["mem_used_pct"] if isinstance(resolved["mem_used_pct"], float) else None
        gpu_util = resolved["gpu_util_pct"] if isinstance(resolved["gpu_util_pct"], float) else None

        baseline = self._baselines.get(state.device_id)
        if baseline is None:
            baseline = self._update_online_baseline(state, stage, cpu_temp, gpu_temp, filled_set)

        cpu_base = baseline.cpu_temp_base_c if baseline is not None else None
        gpu_base = baseline.gpu_temp_base_c if baseline is not None else None

        cpu_temp_rel = _sub_or_none(cpu_temp, cpu_base)
        gpu_temp_rel = _sub_or_none(gpu_temp, gpu_base)

        # 5. Timestamp-indexed 1-minute and 5-minute deltas
        prev_1 = state.history.get(bucket.minute_ts - dt.timedelta(minutes=1))
        prev_5 = state.history.get(bucket.minute_ts - dt.timedelta(minutes=5))

        cpu_temp_d1 = _sub_or_none(cpu_temp, prev_1.cpu_temp_c if prev_1 else None)
        cpu_temp_d5 = _sub_or_none(cpu_temp, prev_5.cpu_temp_c if prev_5 else None)
        cpu_util_d1 = _sub_or_none(cpu_util, prev_1.cpu_util_pct if prev_1 else None)
        cpu_util_d5 = _sub_or_none(cpu_util, prev_5.cpu_util_pct if prev_5 else None)
        mem_used_d1 = _sub_or_none(mem_used, prev_1.mem_used_pct if prev_1 else None)
        mem_used_d5 = _sub_or_none(mem_used, prev_5.mem_used_pct if prev_5 else None)
        gpu_temp_d1 = _sub_or_none(gpu_temp, prev_1.gpu_temp_c if prev_1 else None)
        gpu_temp_d5 = _sub_or_none(gpu_temp, prev_5.gpu_temp_c if prev_5 else None)
        gpu_util_d1 = _sub_or_none(gpu_util, prev_1.gpu_util_pct if prev_1 else None)
        gpu_util_d5 = _sub_or_none(gpu_util, prev_5.gpu_util_pct if prev_5 else None)

        # Update rolling history buffer and prune stale entries
        state.history[bucket.minute_ts] = _HistoryPoint(
            cpu_temp_c=cpu_temp,
            cpu_util_pct=cpu_util,
            mem_used_pct=mem_used,
            gpu_temp_c=gpu_temp,
            gpu_util_pct=gpu_util,
        )
        cutoff = bucket.minute_ts - dt.timedelta(minutes=cfg.history_window_min)
        stale_keys = [k for k in state.history if k < cutoff]
        for k in stale_keys:
            del state.history[k]
        state.last_emitted_minute = bucket.minute_ts

        return MinuteFeatureRecord(
            timestamp=format_timestamp(bucket.minute_ts),
            device_id=state.device_id,
            source=state.source,
            stage=stage,
            sample_count=bucket.sample_count,
            is_filled=is_filled,
            filled_fields=tuple(filled_list),
            history_reset=history_reset,
            reset_reason=reset_reason,
            cpu_temp_c=cpu_temp,
            cpu_temp_max_c=resolved["cpu_temp_max_c"],  # type: ignore[arg-type]
            cpu_util_pct=cpu_util,
            mem_used_pct=mem_used,
            gpu_temp_c=gpu_temp,
            gpu_power_w=resolved["gpu_power_w"],  # type: ignore[arg-type]
            gpu_util_pct=gpu_util,
            gpu_clock_mhz=resolved["gpu_clock_mhz"],  # type: ignore[arg-type]
            cpu_power_w=resolved["cpu_power_w"],  # type: ignore[arg-type]
            cpu_freq_mhz=resolved["cpu_freq_mhz"],  # type: ignore[arg-type]
            cpu_throttle_cnt=resolved["cpu_throttle_cnt"],  # type: ignore[arg-type]
            gpu_throttle_reasons=resolved["gpu_throttle_reasons"],  # type: ignore[arg-type]
            cpu_temp_base_c=cpu_base,
            gpu_temp_base_c=gpu_base,
            cpu_temp_rel_c=cpu_temp_rel,
            gpu_temp_rel_c=gpu_temp_rel,
            cpu_temp_delta_1m=cpu_temp_d1,
            cpu_temp_delta_5m=cpu_temp_d5,
            cpu_util_delta_1m=cpu_util_d1,
            cpu_util_delta_5m=cpu_util_d5,
            mem_used_delta_1m=mem_used_d1,
            mem_used_delta_5m=mem_used_d5,
            gpu_temp_delta_1m=gpu_temp_d1,
            gpu_temp_delta_5m=gpu_temp_d5,
            gpu_util_delta_1m=gpu_util_d1,
            gpu_util_delta_5m=gpu_util_d5,
        )


# Convenient semantic alias for backend service wiring
RealtimeFeaturePipeline = MinuteFeatureProcessor
