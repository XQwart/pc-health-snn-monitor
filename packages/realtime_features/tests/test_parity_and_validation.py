"""End-to-end parity tests on real pc2 (and pc1) recordings + unified_format.py check_rows validation + CLI tests."""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType

from realtime_features import (
    MinuteFeatureProcessor,
    compare_streaming_vs_batch,
    fit_baseline_from_csv,
    process_batch,
    process_csv_batch,
)
from realtime_features.cli import main as cli_main

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = PACKAGE_ROOT / "examples"
PC2_CALIBRATION_CSV = EXAMPLES_DIR / "pc2_20261107_104939.csv"
PC2_EXPERIMENT_CSV = EXAMPLES_DIR / "pc2_20261107_100734.csv"


def _find_workspace_root() -> Path | None:
    for parent in PACKAGE_ROOT.parents:
        candidate = parent / "Материалы Team Project/Распаковано/287568/138632/unified_format/unified_format.py"
        if candidate.exists():
            return parent
    return None


def _load_unified_format() -> ModuleType | None:
    candidates: list[Path] = [
        PACKAGE_ROOT.parents[1] / "unified_format" / "unified_format.py",
    ]
    ws = _find_workspace_root()
    if ws is not None:
        candidates.append(ws / "Материалы Team Project/Распаковано/287568/138632/unified_format/unified_format.py")
    for uf_path in candidates:
        if uf_path.exists():
            spec = importlib.util.spec_from_file_location("unified_format", uf_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    return None


class TestParityAndValidation(unittest.TestCase):
    def test_real_pc2_experiment_streaming_vs_batch_exact_parity(self) -> None:
        self.assertTrue(PC2_CALIBRATION_CSV.exists(), f"Missing {PC2_CALIBRATION_CSV}")
        self.assertTrue(PC2_EXPERIMENT_CSV.exists(), f"Missing {PC2_EXPERIMENT_CSV}")

        # 1. Calibrate pc2 baseline from real 30-min calibration CSV
        baseline = fit_baseline_from_csv(PC2_CALIBRATION_CSV, method="median")
        self.assertEqual(baseline.device_id, "pc2")
        self.assertEqual(baseline.minutes_used, 30)
        self.assertEqual(baseline.stages_used, ("idle", "normal"))
        self.assertIsNotNone(baseline.cpu_temp_base_c)
        self.assertIsNotNone(baseline.gpu_temp_base_c)

        # 2. Stream real 42-min pc2 experiment CSV row-by-row through push()
        proc = MinuteFeatureProcessor()
        proc.set_baseline("pc2", baseline)
        stream_records = proc.process_csv(PC2_EXPERIMENT_CSV)
        self.assertEqual(len(stream_records), 43)

        # Verify first partial minute (26 samples < 30) has None sensors and subsequent minutes are populated
        self.assertEqual(stream_records[0].timestamp, "2026-11-07T10:07:00Z")
        self.assertEqual(stream_records[0].sample_count, 26)
        self.assertIsNone(stream_records[0].cpu_temp_c)
        self.assertIsNotNone(stream_records[1].cpu_temp_c)
        self.assertIsNotNone(stream_records[1].cpu_temp_rel_c)
        self.assertIsNone(stream_records[1].cpu_temp_delta_1m)  # 10:07 was None
        self.assertIsNotNone(stream_records[2].cpu_temp_delta_1m)
        self.assertIsNone(stream_records[5].cpu_temp_delta_5m)
        self.assertIsNotNone(stream_records[6].cpu_temp_delta_5m)  # 10:13 - 10:08

        # 3. Run independent batch reference pipeline
        batch_records = process_csv_batch(PC2_EXPERIMENT_CSV, baselines={"pc2": baseline})

        # 4. If reference unified_format.py is present, also verify 100% match with unified_format.to_minute()
        #    and 0 errors in unified_format.check_rows(step_s=60)!
        uf = _load_unified_format()
        uf_ref_rows = None
        if uf is not None:
            _, raw_rows = uf.read_csv(PC2_EXPERIMENT_CSV)
            uf_ref_rows = uf.to_minute(raw_rows)
            emitted_unified = [r.to_unified_row() for r in stream_records]
            errors = uf.check_rows(emitted_unified, step_s=60)
            self.assertEqual(errors, [], f"unified_format.check_rows errors: {errors}")

        report = compare_streaming_vs_batch(
            stream_records,
            batch_records,
            tol=1e-9,
            unified_reference_rows=uf_ref_rows,
        )
        self.assertTrue(report.passed, report.format_text())
        self.assertLessEqual(report.max_abs_diff, 1e-9)
        self.assertEqual(report.max_abs_diff, 0.0)
        if uf is not None:
            self.assertTrue(report.unified_format_exact_match)

    def test_real_pc1_and_interleaved_pc1_pc2_if_workspace_available(self) -> None:
        ws = _find_workspace_root()
        if ws is None:
            self.skipTest("Workspace run_pc1 files not mounted in standalone package run")

        pc1_cal = ws / "Материалы Team Project/Распаковано/287570/138639/Записанные данные/run_pc1/calibration/pc1_20261107_144238.csv"
        pc1_exp = ws / "Материалы Team Project/Распаковано/287570/138639/Записанные данные/run_pc1/experiment/pc1_20261107_140336.csv"
        if not (pc1_cal.exists() and pc1_exp.exists()):
            self.skipTest("run_pc1 CSV files not found")

        bl1 = fit_baseline_from_csv(pc1_cal)
        bl2 = fit_baseline_from_csv(PC2_CALIBRATION_CSV)

        with pc1_exp.open("r", encoding="utf-8", newline="") as f1, PC2_EXPERIMENT_CSV.open("r", encoding="utf-8", newline="") as f2:
            rows1 = list(csv.DictReader(f1))
            rows2 = list(csv.DictReader(f2))

        interleaved: list[dict[str, str]] = []
        for i in range(max(len(rows1), len(rows2))):
            if i < len(rows1):
                interleaved.append(rows1[i])
            if i < len(rows2):
                interleaved.append(rows2[i])

        baselines = {"pc1": bl1, "pc2": bl2}
        proc = MinuteFeatureProcessor(baselines=baselines)
        stream_out = proc.push_many(interleaved) + proc.flush()
        batch_out = process_batch(interleaved, baselines=baselines)

        uf = _load_unified_format()
        uf_ref = uf.to_minute(interleaved) if uf is not None else None
        report = compare_streaming_vs_batch(stream_out, batch_out, tol=1e-9, unified_reference_rows=uf_ref)
        self.assertTrue(report.passed, report.format_text())
        self.assertEqual(report.max_abs_diff, 0.0)
        if uf is not None:
            self.assertEqual(uf.check_rows([r.to_unified_row() for r in stream_out], step_s=60), [])

    def test_cli_calibrate_replay_and_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cal_json = tmp / "baseline.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["calibrate", str(PC2_CALIBRATION_CSV), "--out", str(cal_json)])
            self.assertEqual(rc, 0)
            bl_data = json.loads(cal_json.read_text(encoding="utf-8"))
            self.assertEqual(bl_data["device_id"], "pc2")
            self.assertEqual(bl_data["minutes_used"], 30)

            out_unified = tmp / "pc2_min.csv"
            out_features = tmp / "pc2_features.csv"
            out_jsonl = tmp / "pc2_features.jsonl"

            for fmt, path in (
                ("unified-csv", out_unified),
                ("features-csv", out_features),
                ("jsonl", out_jsonl),
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main([
                        "replay",
                        str(PC2_EXPERIMENT_CSV),
                        "--calibration",
                        str(PC2_CALIBRATION_CSV),
                        "--format",
                        fmt,
                        "--out",
                        str(path),
                    ])
                self.assertEqual(rc, 0)
                self.assertTrue(path.exists())

            # Validate CLI unified-csv output via unified_format.py if available
            uf = _load_unified_format()
            if uf is not None:
                _, cli_rows = uf.read_csv(out_unified)
                self.assertEqual(uf.check_rows(cli_rows, step_s=60), [])

            # CLI parity command
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "parity",
                    str(PC2_EXPERIMENT_CSV),
                    "--calibration",
                    str(PC2_CALIBRATION_CSV),
                    "--json",
                ])
            self.assertEqual(rc, 0)
            parity_data = json.loads(buf.getvalue())
            self.assertTrue(parity_data["passed"])
            self.assertEqual(parity_data["compared_records"], 43)
            self.assertEqual(parity_data["max_abs_diff"], 0.0)

            # Fit baseline directly from pre-aggregated 1-minute unified CSV (both median and mean)
            bl_med = fit_baseline_from_csv(out_unified, method="median")
            bl_mean = fit_baseline_from_csv(out_unified, method="mean")
            self.assertEqual(bl_med.device_id, "pc2")
            self.assertIsNotNone(bl_med.cpu_temp_base_c)
            self.assertIsNotNone(bl_mean.cpu_temp_base_c)
            self.assertNotEqual(bl_med.cpu_temp_base_c, bl_mean.cpu_temp_base_c)

    def test_cpu_only_emitted_rows_pass_unified_format_check(self) -> None:
        uf = _load_unified_format()
        if uf is None:
            self.skipTest("Reference unified_format.py not mounted in standalone package run")
        try:
            from .test_streaming_core import make_second_rows
        except ImportError:
            from test_streaming_core import make_second_rows

        proc = MinuteFeatureProcessor()
        rows = (
            make_second_rows("2026-11-07T10:00:00Z", 60, device_id="pc3", gpu_temp=None, gpu_power=None, gpu_util=None, gpu_clock=None, gpu_throttle=None)
            + make_second_rows("2026-11-07T10:01:00Z", 60, device_id="pc3", gpu_temp=None, gpu_power=None, gpu_util=None, gpu_clock=None, gpu_throttle=None)
        )
        out = proc.push_many(rows) + proc.flush()
        errors = uf.check_rows([r.to_unified_row() for r in out], step_s=60)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
