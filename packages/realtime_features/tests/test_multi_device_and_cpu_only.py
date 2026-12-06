"""Tests for multi-device isolation, CPU-only PCs (no GPU), and online baseline fallback."""
from __future__ import annotations

import datetime as dt
import unittest

from realtime_features import (
    CORE_MODEL_FEATURES,
    DeviceBaseline,
    MinuteFeatureProcessor,
    ProcessorConfig,
    compare_streaming_vs_batch,
    process_batch,
)
try:
    from .test_streaming_core import make_second_rows
except ImportError:
    from test_streaming_core import make_second_rows


class TestMultiDeviceAndCpuOnly(unittest.TestCase):
    def test_interleaved_multi_device_zero_crosstalk(self) -> None:
        base = dt.datetime(2026, 11, 7, 10, 0, 0, tzinfo=dt.timezone.utc)
        pc1_rows: list[dict[str, object]] = []
        pc2_rows: list[dict[str, object]] = []

        # pc1: 6 continuous minutes (40..45 °C)
        # pc2: 2 minutes (70..71 °C), then 5-min gap (>3m reset!), then 2 minutes (80..81 °C)
        for m in range(6):
            ts = (base + dt.timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ")
            pc1_rows.extend(make_second_rows(ts, 60, device_id="pc1", cpu_temp=40.0 + m, cpu_util=10.0 + m))
        for m in (0, 1, 7, 8):
            ts = (base + dt.timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ")
            pc2_rows.extend(make_second_rows(ts, 60, device_id="pc2", cpu_temp=70.0 + m, cpu_util=50.0 + m))

        # Interleave row-by-row
        interleaved: list[dict[str, object]] = []
        for i in range(max(len(pc1_rows), len(pc2_rows))):
            if i < len(pc1_rows):
                interleaved.append(pc1_rows[i])
            if i < len(pc2_rows):
                interleaved.append(pc2_rows[i])

        baselines = {
            "pc1": DeviceBaseline(cpu_temp_base_c=40.0, gpu_temp_base_c=35.0),
            "pc2": DeviceBaseline(cpu_temp_base_c=65.0, gpu_temp_base_c=50.0),
        }

        # Combined interleaved processor
        proc_mix = MinuteFeatureProcessor(baselines=baselines)
        mix_out = proc_mix.push_many(interleaved) + proc_mix.flush()

        # Separate independent single-device processors
        proc_1 = MinuteFeatureProcessor(baselines={"pc1": baselines["pc1"]})
        out_1 = proc_1.push_many(pc1_rows) + proc_1.flush()

        proc_2 = MinuteFeatureProcessor(baselines={"pc2": baselines["pc2"]})
        out_2 = proc_2.push_many(pc2_rows) + proc_2.flush()

        mix_pc1 = [r for r in mix_out if r.device_id == "pc1"]
        mix_pc2 = [r for r in mix_out if r.device_id == "pc2"]
        self.assertEqual(mix_pc1, out_1)
        self.assertEqual(mix_pc2, out_2)

        # pc2's >3m gap reset MUST NOT affect pc1's 5m delta!
        self.assertFalse(any(r.history_reset for r in mix_pc1))
        self.assertAlmostEqual(mix_pc1[5].cpu_temp_delta_5m or 0.0, 5.0, places=9)
        self.assertTrue(mix_pc2[2].history_reset)
        self.assertEqual(mix_pc2[2].reset_reason, "gap_exceeded")

        # Full batch parity on interleaved stream
        batch_out = process_batch(interleaved, baselines=baselines)
        report = compare_streaming_vs_batch(mix_out, batch_out)
        self.assertTrue(report.passed, report.format_text())
        self.assertEqual(report.max_abs_diff, 0.0)

    def test_cpu_only_pc_without_gpu(self) -> None:
        proc = MinuteFeatureProcessor()
        proc.set_baseline("pc3", DeviceBaseline(cpu_temp_base_c=48.0, gpu_temp_base_c=None))

        base = dt.datetime(2026, 11, 7, 12, 0, 0, tzinfo=dt.timezone.utc)
        rows: list[dict[str, object]] = []
        for m in range(6):
            ts = (base + dt.timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.extend(
                make_second_rows(
                    ts,
                    60,
                    device_id="pc3",
                    cpu_temp=48.0 + 1.5 * m,
                    cpu_util=15.0 + 4.0 * m,
                    mem_used=55.0 + 0.5 * m,
                    gpu_temp=None,
                    gpu_power=None,
                    gpu_util=None,
                    gpu_clock=None,
                    gpu_throttle=None,
                )
            )
        out = proc.push_many(rows) + proc.flush()
        self.assertEqual(len(out), 6)

        last = out[-1]
        self.assertFalse(last.has_gpu())
        self.assertFalse(last.history_reset)
        # Core CPU+RAM model features are 100% populated
        core = last.to_model_dict()
        self.assertEqual(tuple(core.keys()), CORE_MODEL_FEATURES)
        for k, v in core.items():
            self.assertIsNotNone(v, f"Core feature {k} should not be None on CPU-only PC")

        # GPU fields & GPU derived features are cleanly None (no NaN / crash)
        for attr in (
            "gpu_temp_c",
            "gpu_power_w",
            "gpu_util_pct",
            "gpu_clock_mhz",
            "gpu_throttle_reasons",
            "gpu_temp_rel_c",
            "gpu_temp_delta_1m",
            "gpu_temp_delta_5m",
            "gpu_util_delta_1m",
            "gpu_util_delta_5m",
        ):
            self.assertIsNone(getattr(last, attr), f"{attr} must be None on CPU-only PC")

        # Unified CSV row has empty strings for GPU columns
        unified = last.to_unified_row()
        self.assertEqual(unified["gpu_temp_c"], "")
        self.assertEqual(unified["gpu_throttle_reasons"], "")

        # Parity with batch on CPU-only PC
        batch_out = process_batch(rows, baselines={"pc3": DeviceBaseline(cpu_temp_base_c=48.0, gpu_temp_base_c=None)})
        report = compare_streaming_vs_batch(out, batch_out)
        self.assertTrue(report.passed, report.format_text())
        self.assertEqual(report.max_abs_diff, 0.0)

    def test_m100_source_and_reset_without_keeping_baseline(self) -> None:
        proc = MinuteFeatureProcessor()
        proc.set_baseline("m100-30", DeviceBaseline(cpu_temp_base_c=42.0, gpu_temp_base_c=38.0))
        rows = make_second_rows(
            "2022-04-01T00:00:00Z",
            60,
            device_id="m100-30",
            source="m100",
            stage="",
            cpu_temp=45.0,
            cpu_freq=None,
            cpu_throttle=None,
        )
        out = proc.push_many(rows) + proc.flush()
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].source, "m100")
        self.assertEqual(out[0].stage, "")
        self.assertAlmostEqual(out[0].cpu_temp_rel_c or 0.0, 3.0, places=9)
        self.assertIsNone(out[0].cpu_freq_mhz)
        self.assertIsNone(out[0].cpu_throttle_cnt)

        proc.reset_device("m100-30", keep_baseline=False, reason="manual_reset")
        self.assertIsNone(proc.get_baseline("m100-30"))
        out2 = proc.push_many(
            make_second_rows("2022-04-01T00:05:00Z", 60, device_id="m100-30", source="m100", stage="", cpu_temp=46.0)
        ) + proc.flush()
        self.assertTrue(out2[0].history_reset)
        self.assertEqual(out2[0].reset_reason, "manual_reset")
        self.assertIsNone(out2[0].cpu_temp_rel_c)

    def test_online_baseline_fallback_parity(self) -> None:
        cfg = ProcessorConfig(
            enable_online_baseline_fallback=True,
            online_baseline_min_minutes=3,
            online_baseline_method="median",
        )
        proc = MinuteFeatureProcessor(config=cfg)
        base = dt.datetime(2026, 11, 7, 13, 0, 0, tzinfo=dt.timezone.utc)
        rows: list[dict[str, object]] = []
        temps = [44.0, 46.0, 48.0, 72.0, 75.0]
        stages = ["idle", "idle", "normal", "cpu_stress", "cpu_stress"]
        for m, (temp, stg) in enumerate(zip(temps, stages)):
            ts = (base + dt.timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.extend(make_second_rows(ts, 60, device_id="pc4", stage=stg, cpu_temp=temp, gpu_temp=40.0 + m))

        stream_out = proc.push_many(rows) + proc.flush()
        # First 2 minutes: still calibrating -> cpu_temp_rel_c is None
        self.assertIsNone(stream_out[0].cpu_temp_rel_c)
        self.assertIsNone(stream_out[1].cpu_temp_rel_c)
        # From minute 2 (3rd calm minute): median([44, 46, 48]) = 46.0 frozen!
        self.assertAlmostEqual(stream_out[2].cpu_temp_base_c or 0.0, 46.0, places=9)
        self.assertAlmostEqual(stream_out[2].cpu_temp_rel_c or 0.0, 2.0, places=9)
        self.assertAlmostEqual(stream_out[4].cpu_temp_base_c or 0.0, 46.0, places=9)
        self.assertAlmostEqual(stream_out[4].cpu_temp_rel_c or 0.0, 29.0, places=9)

        batch_out = process_batch(rows, config=cfg)
        report = compare_streaming_vs_batch(stream_out, batch_out)
        self.assertTrue(report.passed, report.format_text())
        self.assertEqual(report.max_abs_diff, 0.0)


if __name__ == "__main__":
    unittest.main()
