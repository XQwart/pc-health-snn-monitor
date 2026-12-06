"""Tests for bounded forward-fill (<= 3 min) and history resets (> 3 min gap, restart, rollback)."""
from __future__ import annotations

import datetime as dt
import unittest

from realtime_features import (
    DeviceBaseline,
    MinuteFeatureProcessor,
    compare_streaming_vs_batch,
    process_batch,
)
try:
    from .test_streaming_core import make_second_rows
except ImportError:
    from test_streaming_core import make_second_rows


class TestGapsAndResets(unittest.TestCase):
    def test_short_gap_1_to_3_min_forward_fills_without_reset_and_never_fills_throttle(self) -> None:
        proc = MinuteFeatureProcessor()
        proc.set_baseline("pc2", DeviceBaseline(cpu_temp_base_c=50.0, gpu_temp_base_c=40.0))

        # Minute 10:00 (real, with non-zero throttle count and GPU throttle mask!)
        m0 = make_second_rows("2026-11-07T10:00:00Z", 60, cpu_temp=60.0, cpu_throttle=1, gpu_throttle=0x40)
        # Gap of EXACTLY 3 missing minutes: 10:01, 10:02, 10:03 missing
        # Minute 10:04 (real)
        m4 = make_second_rows("2026-11-07T10:04:00Z", 60, cpu_temp=65.0, cpu_throttle=0, gpu_throttle=0x01)
        # Minute 10:05 (real) -> should still have valid 5-minute delta vs 10:00!
        m5 = make_second_rows("2026-11-07T10:05:00Z", 60, cpu_temp=68.0, cpu_throttle=0, gpu_throttle=0x01)

        raw = m0 + m4 + m5
        stream_out = proc.push_many(raw) + proc.flush()
        self.assertEqual(len(stream_out), 6)  # 10:00, 10:01, 10:02, 10:03, 10:04, 10:05

        for idx in (1, 2, 3):
            r = stream_out[idx]
            self.assertTrue(r.is_filled)
            self.assertEqual(r.sample_count, 0)
            self.assertFalse(r.history_reset)
            self.assertIsNone(r.reset_reason)
            self.assertAlmostEqual(r.cpu_temp_c or 0.0, 60.0, places=9)
            self.assertAlmostEqual(r.cpu_temp_rel_c or 0.0, 10.0, places=9)
            # CRITICAL: throttle counters and GPU bitmasks MUST NEVER be forward-filled!
            self.assertIsNone(r.cpu_throttle_cnt)
            self.assertIsNone(r.gpu_throttle_reasons)
            self.assertEqual(r.stage, "")

        # Minute 10:04 resumed smoothly with delta_1m = 65 - 60 = 5.0
        self.assertFalse(stream_out[4].is_filled)
        self.assertFalse(stream_out[4].history_reset)
        self.assertAlmostEqual(stream_out[4].cpu_temp_delta_1m or 0.0, 5.0, places=9)

        # Minute 10:05 has delta_5m = 68 - 60 = 8.0 (continuity preserved across <= 3 min gap)
        self.assertAlmostEqual(stream_out[5].cpu_temp_delta_5m or 0.0, 8.0, places=9)

        # Verify exact parity with batch
        batch_out = process_batch(raw, baselines={"pc2": DeviceBaseline(cpu_temp_base_c=50.0, gpu_temp_base_c=40.0)})
        report = compare_streaming_vs_batch(stream_out, batch_out)
        self.assertTrue(report.passed, report.format_text())
        self.assertEqual(report.max_abs_diff, 0.0)

    def test_long_gap_gt_3_min_resets_history_and_clears_stale_deltas(self) -> None:
        proc = MinuteFeatureProcessor()
        bl = DeviceBaseline(cpu_temp_base_c=50.0, gpu_temp_base_c=40.0)
        proc.set_baseline("pc2", bl)

        # 6 minutes before outage: 10:00..10:05
        pre: list[dict[str, object]] = []
        base = dt.datetime(2026, 11, 7, 10, 0, 0, tzinfo=dt.timezone.utc)
        for m in range(6):
            pre.extend(make_second_rows((base + dt.timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ"), 60, cpu_temp=50.0 + m))

        # 4 missing minutes: 10:06, 10:07, 10:08, 10:09 (> 3 min gap!) -> resume at 10:10..10:15
        post: list[dict[str, object]] = []
        for m in range(10, 16):
            post.extend(make_second_rows((base + dt.timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ"), 60, cpu_temp=70.0 + (m - 10)))

        raw = pre + post
        stream_out = proc.push_many(raw) + proc.flush()
        # Should emit 6 pre + 6 post = 12 records (does NOT fabricate empty outage rows)
        self.assertEqual(len(stream_out), 12)

        first_after = stream_out[6]
        self.assertEqual(first_after.timestamp, "2026-11-07T10:10:00Z")
        self.assertTrue(first_after.history_reset)
        self.assertEqual(first_after.reset_reason, "gap_exceeded")
        self.assertIsNone(first_after.cpu_temp_delta_1m)
        self.assertIsNone(first_after.cpu_temp_delta_5m)
        # Baseline T_base is preserved across gap!
        self.assertAlmostEqual(first_after.cpu_temp_rel_c or 0.0, 20.0, places=9)

        # Minute 10:11 has delta_1m = 1.0, but delta_5m MUST still be None
        self.assertFalse(stream_out[7].history_reset)
        self.assertAlmostEqual(stream_out[7].cpu_temp_delta_1m or 0.0, 1.0, places=9)
        self.assertIsNone(stream_out[7].cpu_temp_delta_5m)

        # Minute 10:15 (5 minutes after reset) restores delta_5m = 5.0
        self.assertAlmostEqual(stream_out[11].cpu_temp_delta_5m or 0.0, 5.0, places=9)

        # Exact parity with batch even across >3m gap!
        batch_out = process_batch(raw, baselines={"pc2": bl})
        report = compare_streaming_vs_batch(stream_out, batch_out)
        self.assertTrue(report.passed, report.format_text())
        self.assertEqual(report.max_abs_diff, 0.0)

    def test_four_consecutive_undersampled_minutes_trigger_gap_reset(self) -> None:
        proc = MinuteFeatureProcessor()
        bl = DeviceBaseline(cpu_temp_base_c=50.0, gpu_temp_base_c=40.0)
        proc.set_baseline("pc2", bl)
        base = dt.datetime(2026, 11, 7, 10, 0, 0, tzinfo=dt.timezone.utc)

        raw: list[dict[str, object]] = []
        # 10:00 full
        raw.extend(make_second_rows("2026-11-07T10:00:00Z", 60, cpu_temp=60.0))
        # 10:01, 10:02, 10:03, 10:04 each have only 5 samples (< 30)
        for m in range(1, 5):
            raw.extend(make_second_rows((base + dt.timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ"), 5, cpu_temp=61.0))
        # 10:05 full again -> must NOT leak delta_5m from 10:00!
        raw.extend(make_second_rows("2026-11-07T10:05:00Z", 60, cpu_temp=75.0))

        stream_out = proc.push_many(raw) + proc.flush()
        self.assertEqual(len(stream_out), 6)
        # 10:01..10:03 ffilled
        for idx in (1, 2, 3):
            self.assertTrue(stream_out[idx].is_filled)
            self.assertFalse(stream_out[idx].history_reset)
        # 10:04 -> 4th missing minute exceeds fill_limit_min=3 -> None + history_reset
        self.assertIsNone(stream_out[4].cpu_temp_c)
        self.assertTrue(stream_out[4].history_reset)
        self.assertEqual(stream_out[4].reset_reason, "gap_exceeded")
        # 10:05 -> real data, delta_1m=None and delta_5m=None (stale 10:00 was cleared!)
        self.assertAlmostEqual(stream_out[5].cpu_temp_c or 0.0, 75.0, places=9)
        self.assertIsNone(stream_out[5].cpu_temp_delta_1m)
        self.assertIsNone(stream_out[5].cpu_temp_delta_5m)

        batch_out = process_batch(raw, baselines={"pc2": bl})
        report = compare_streaming_vs_batch(stream_out, batch_out)
        self.assertTrue(report.passed, report.format_text())
        self.assertEqual(report.max_abs_diff, 0.0)

    def test_timestamp_rollback_restart_and_explicit_reset(self) -> None:
        proc = MinuteFeatureProcessor()
        bl = DeviceBaseline(cpu_temp_base_c=50.0, gpu_temp_base_c=40.0)
        proc.set_baseline("pc2", bl)

        m0 = make_second_rows("2026-11-07T10:00:00Z", 60, cpu_temp=55.0)
        m1 = make_second_rows("2026-11-07T10:01:00Z", 60, cpu_temp=58.0)
        # Partial minute interrupted by replay restart from 10:00:00Z
        m2_partial = make_second_rows("2026-11-07T10:02:00Z", 20, cpu_temp=60.0)
        restarted_m0 = make_second_rows("2026-11-07T10:00:00Z", 60, cpu_temp=48.0)

        raw = m0 + m1 + m2_partial + restarted_m0
        stream_out = proc.push_many(raw) + proc.flush()
        self.assertEqual(len(stream_out), 3)
        self.assertTrue(stream_out[2].history_reset)
        self.assertEqual(stream_out[2].reset_reason, "timestamp_rollback")
        self.assertIsNone(stream_out[2].cpu_temp_delta_1m)
        self.assertAlmostEqual(stream_out[2].cpu_temp_rel_c or 0.0, -2.0, places=9)

        batch_out = process_batch(raw, baselines={"pc2": bl})
        report = compare_streaming_vs_batch(stream_out, batch_out)
        self.assertTrue(report.passed, report.format_text())

        # Explicit reset_device preserves baseline by default and clears deltas
        proc.reset_device("pc2", reason="manual_reset")
        after = proc.push_many(make_second_rows("2026-11-07T10:01:00Z", 60, cpu_temp=52.0)) + proc.flush()
        self.assertEqual(len(after), 1)
        self.assertTrue(after[0].history_reset)
        self.assertEqual(after[0].reset_reason, "manual_reset")
        self.assertIsNone(after[0].cpu_temp_delta_1m)
        self.assertAlmostEqual(after[0].cpu_temp_rel_c or 0.0, 2.0, places=9)

    def test_advance_clock_closes_minute_and_detects_outage(self) -> None:
        proc = MinuteFeatureProcessor()
        proc.push_many(make_second_rows("2026-11-07T10:00:00Z", 60, cpu_temp=55.0))
        # Wall clock ticks to 10:02:00Z -> emits 10:00 (real) and 10:01 (filled)
        emitted = proc.advance_clock("pc2", "2026-11-07T10:02:00Z")
        self.assertEqual([r.timestamp for r in emitted], ["2026-11-07T10:00:00Z", "2026-11-07T10:01:00Z"])
        self.assertTrue(emitted[1].is_filled)
        # Wall clock jumps to 10:10:00Z -> outage > 3m -> next real sample has history_reset
        self.assertEqual(proc.advance_clock("pc2", "2026-11-07T10:10:00Z"), [])
        resumed = proc.push_many(make_second_rows("2026-11-07T10:10:00Z", 60, cpu_temp=60.0)) + proc.flush()
        self.assertTrue(resumed[0].history_reset)
        self.assertEqual(resumed[0].reset_reason, "gap_exceeded")


if __name__ == "__main__":
    unittest.main()
