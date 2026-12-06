"""Unit tests for core 1-second -> 1-minute aggregation and derived features."""
from __future__ import annotations

import datetime as dt
import unittest

from realtime_features import (
    CORE_MODEL_FEATURES,
    DeviceBaseline,
    FIELDS,
    GPU_MODEL_FEATURES,
    MinuteFeatureProcessor,
    ProcessorConfig,
    RealtimeFeaturePipeline,
)


def make_second_rows(
    start_iso: str,
    count: int,
    *,
    device_id: str = "pc2",
    source: str = "pc",
    stage: str = "idle",
    cpu_temp: float = 50.0,
    cpu_temp_max: float = 54.0,
    cpu_util: float = 20.0,
    mem_used: float = 60.0,
    gpu_temp: float | None = 45.0,
    gpu_power: float | None = 12.0,
    gpu_util: float | None = 5.0,
    gpu_clock: int | None = 210,
    cpu_power: float | None = None,
    cpu_freq: int | None = 1800,
    cpu_throttle: int | None = 0,
    gpu_throttle: int | None = 1,
) -> list[dict[str, object]]:
    start = dt.datetime.strptime(start_iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    rows: list[dict[str, object]] = []
    for i in range(count):
        ts = (start + dt.timedelta(seconds=i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows.append({
            "timestamp": ts,
            "device_id": device_id,
            "source": source,
            "stage": stage,
            "cpu_temp_c": cpu_temp,
            "cpu_temp_max_c": cpu_temp_max,
            "cpu_util_pct": cpu_util,
            "mem_used_pct": mem_used,
            "gpu_temp_c": gpu_temp,
            "gpu_power_w": gpu_power,
            "gpu_util_pct": gpu_util,
            "gpu_clock_mhz": gpu_clock,
            "cpu_power_w": cpu_power,
            "cpu_freq_mhz": cpu_freq,
            "cpu_throttle_cnt": cpu_throttle,
            "gpu_throttle_reasons": gpu_throttle,
        })
    return rows


class TestStreamingCore(unittest.TestCase):
    def test_alias_and_minute_alignment(self) -> None:
        self.assertIs(RealtimeFeaturePipeline, MinuteFeatureProcessor)
        proc = MinuteFeatureProcessor()
        rows = make_second_rows("2026-11-07T10:00:05Z", 40, cpu_temp=55.5)
        emitted = proc.push_many(rows)
        self.assertEqual(emitted, [])
        flushed = proc.flush()
        self.assertEqual(len(flushed), 1)
        rec = flushed[0]
        self.assertEqual(rec.timestamp, "2026-11-07T10:00:00Z")
        self.assertEqual(rec.sample_count, 40)
        self.assertAlmostEqual(rec.cpu_temp_c or 0.0, 55.5, places=9)
        # Idempotent flush
        self.assertEqual(proc.flush(), [])

    def test_min_samples_threshold_30(self) -> None:
        proc = MinuteFeatureProcessor()
        # 29 samples -> below MIN_SAMPLES_PER_MIN (30) -> all sensor fields None
        rows_29 = make_second_rows("2026-11-07T10:00:00Z", 29, cpu_temp=60.0)
        # 30 samples -> meets threshold -> aggregated
        rows_30 = make_second_rows("2026-11-07T10:01:00Z", 30, cpu_temp=62.5)
        out = proc.push_many(rows_29 + rows_30) + proc.flush()
        self.assertEqual(len(out), 2)

        r0, r1 = out
        self.assertEqual(r0.timestamp, "2026-11-07T10:00:00Z")
        self.assertEqual(r0.sample_count, 29)
        self.assertIsNone(r0.cpu_temp_c)
        self.assertIsNone(r0.cpu_throttle_cnt)
        self.assertIsNone(r0.gpu_throttle_reasons)
        self.assertFalse(r0.is_filled)

        self.assertEqual(r1.timestamp, "2026-11-07T10:01:00Z")
        self.assertEqual(r1.sample_count, 30)
        self.assertAlmostEqual(r1.cpu_temp_c or 0.0, 62.5, places=9)
        self.assertIsNone(r1.cpu_temp_delta_1m)  # previous minute had None

    def test_aggregation_rules_mean_sum_or_mode(self) -> None:
        proc = MinuteFeatureProcessor()
        rows = make_second_rows("2026-11-07T10:00:00Z", 40, stage="idle", cpu_temp=40.0, cpu_throttle=0, gpu_throttle=0x01)
        # Override second half: 15 rows normal, 25 rows idle -> mode must be "idle"
        for i in range(25, 40):
            rows[i]["stage"] = "normal"
            rows[i]["cpu_temp_c"] = 60.0
            rows[i]["cpu_throttle_cnt"] = 2
        rows[5]["gpu_throttle_reasons"] = 0x20
        rows[10]["gpu_throttle_reasons"] = 0x40
        rows[15]["cpu_freq_mhz"] = 2001

        out = proc.push_many(rows) + proc.flush()
        self.assertEqual(len(out), 1)
        rec = out[0]
        self.assertEqual(rec.stage, "idle")
        expected_cpu = (25 * 40.0 + 15 * 60.0) / 40.0
        self.assertAlmostEqual(rec.cpu_temp_c or 0.0, expected_cpu, places=9)
        self.assertEqual(rec.cpu_throttle_cnt, 30)  # 15 * 2 summed
        self.assertEqual(rec.gpu_throttle_reasons, 0x01 | 0x20 | 0x40)
        self.assertIsInstance(rec.cpu_freq_mhz, int)
        self.assertIsInstance(rec.gpu_clock_mhz, int)

    def test_derived_features_relative_temp_and_1m_5m_deltas(self) -> None:
        proc = MinuteFeatureProcessor()
        proc.set_baseline("pc2", DeviceBaseline(cpu_temp_base_c=50.0, gpu_temp_base_c=40.0))

        # 7 minutes with linear ramp: cpu_temp = 50 + 2*m, cpu_util = 10 + 5*m, mem = 40 + m, gpu_temp = 42 + m, gpu_util = 10 + 3*m
        all_rows: list[dict[str, object]] = []
        base_dt = dt.datetime(2026, 11, 7, 10, 0, 0, tzinfo=dt.timezone.utc)
        for m in range(7):
            start_iso = (base_dt + dt.timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ")
            all_rows.extend(
                make_second_rows(
                    start_iso,
                    60,
                    cpu_temp=50.0 + 2.0 * m,
                    cpu_util=10.0 + 5.0 * m,
                    mem_used=40.0 + 1.0 * m,
                    gpu_temp=42.0 + 1.0 * m,
                    gpu_util=10.0 + 3.0 * m,
                )
            )
        out = proc.push_many(all_rows) + proc.flush()
        self.assertEqual(len(out), 7)

        # Minute 0: rel available, deltas None
        self.assertAlmostEqual(out[0].cpu_temp_rel_c or 0.0, 0.0, places=9)
        self.assertAlmostEqual(out[0].gpu_temp_rel_c or 0.0, 2.0, places=9)
        self.assertIsNone(out[0].cpu_temp_delta_1m)
        self.assertIsNone(out[0].cpu_temp_delta_5m)

        # Minute 1: delta_1m available, delta_5m still None
        self.assertAlmostEqual(out[1].cpu_temp_delta_1m or 0.0, 2.0, places=9)
        self.assertAlmostEqual(out[1].cpu_util_delta_1m or 0.0, 5.0, places=9)
        self.assertAlmostEqual(out[1].mem_used_delta_1m or 0.0, 1.0, places=9)
        self.assertAlmostEqual(out[1].gpu_temp_delta_1m or 0.0, 1.0, places=9)
        self.assertAlmostEqual(out[1].gpu_util_delta_1m or 0.0, 3.0, places=9)
        self.assertIsNone(out[1].cpu_temp_delta_5m)

        # Minute 5: first minute with delta_5m
        r5 = out[5]
        self.assertAlmostEqual(r5.cpu_temp_rel_c or 0.0, 10.0, places=9)
        self.assertAlmostEqual(r5.cpu_temp_delta_1m or 0.0, 2.0, places=9)
        self.assertAlmostEqual(r5.cpu_temp_delta_5m or 0.0, 10.0, places=9)
        self.assertAlmostEqual(r5.cpu_util_delta_5m or 0.0, 25.0, places=9)
        self.assertAlmostEqual(r5.mem_used_delta_5m or 0.0, 5.0, places=9)
        self.assertAlmostEqual(r5.gpu_temp_delta_5m or 0.0, 5.0, places=9)
        self.assertAlmostEqual(r5.gpu_util_delta_5m or 0.0, 15.0, places=9)

        # Check model dict schemas and unified row format
        core_dict = r5.to_model_dict()
        self.assertEqual(tuple(core_dict.keys()), CORE_MODEL_FEATURES)
        full_model_dict = r5.to_model_dict(include_gpu=True)
        self.assertEqual(tuple(full_model_dict.keys()), CORE_MODEL_FEATURES + GPU_MODEL_FEATURES)
        unified = r5.to_unified_row()
        self.assertEqual(tuple(unified.keys()), FIELDS)
        self.assertEqual(unified["cpu_temp_c"], "60.0")
        self.assertEqual(unified["gpu_clock_mhz"], "210")

    def test_accepts_unix_epoch_and_datetime_and_rejects_nan(self) -> None:
        proc = MinuteFeatureProcessor(ProcessorConfig(min_samples_per_min=2))
        base = dt.datetime(2026, 11, 7, 10, 0, 0, tzinfo=dt.timezone.utc)
        proc.push({"timestamp": int(base.timestamp()), "device_id": "pc2", "cpu_temp_c": 45.0, "cpu_util_pct": 10.0, "mem_used_pct": 50.0})
        proc.push({"timestamp": base + dt.timedelta(seconds=1), "device_id": "pc2", "cpu_temp_c": 47.0, "cpu_util_pct": 12.0, "mem_used_pct": 52.0})
        flushed = proc.flush()
        self.assertEqual(len(flushed), 1)
        self.assertEqual(flushed[0].source, "pc")
        self.assertAlmostEqual(flushed[0].cpu_temp_c or 0.0, 46.0, places=9)

        with self.assertRaises(ValueError):
            proc.push({"timestamp": "2026-11-07T10:01:00Z", "device_id": "pc2", "cpu_temp_c": float("nan")})


if __name__ == "__main__":
    unittest.main()
