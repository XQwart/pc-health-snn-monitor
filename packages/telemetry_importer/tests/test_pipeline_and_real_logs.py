"""End-to-end tests: real captured logs, extensibility, sanitization, CLI, unified_format.py checks."""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Iterator

from telemetry_importer import (
    AdapterMetadata,
    AdapterRegistry,
    BaseAdapter,
    ColumnMapping,
    ConversionError,
    MappingPlan,
    PipelineConfig,
    TelemetryPipeline,
    convert_file,
)
from telemetry_importer.adapters.base import ParseStats, RawTable
from telemetry_importer.cli import main as cli_main
from telemetry_importer.models import ParsedRow

ROOT = Path(__file__).resolve().parents[1]
RAW_GLANCES = ROOT / "examples/raw/glances_pc2_live.csv"
RAW_NVIDIA = ROOT / "examples/raw/nvidia_smi_pc2_live.csv"
RAW_HWINFO = ROOT / "examples/raw/hwinfo64_pc2_win.csv"
RAW_AIDA = ROOT / "examples/raw/aida64_pc2_win.csv"
UNIFIED_DIR = ROOT.parent / "Материалы Team Project/Распаковано/287568/138632/unified_format"
if str(UNIFIED_DIR) not in sys.path:
    sys.path.insert(0, str(UNIFIED_DIR))
import unified_format  # type: ignore  # noqa: E402


class _MockCustomAdapter(BaseAdapter):
    """Proves new third-party loggers can be plugged into AdapterRegistry without modifying pipeline core."""

    metadata = AdapterMetadata("custom_mock", "Custom Mock Logger", ("Linux",), "Test plugin adapter")

    def probe(self, table: RawTable) -> float:
        return 1.0 if table.lines and table.lines[0].startswith("ts_mock,") else 0.0

    def build_plan(self, table: RawTable, config: PipelineConfig) -> MappingPlan:
        return MappingPlan(
            adapter_name="custom_mock",
            tool_name="CustomMock",
            tool_version="0.1",
            encoding=table.encoding,
            delimiter=table.delimiter,
            timestamp_columns=["ts_mock"],
            mappings=[
                ColumnMapping("cpu_temp_c", ["temp"], "direct"),
                ColumnMapping("cpu_util_pct", ["load"], "direct"),
                ColumnMapping("mem_used_pct", ["mem"], "direct"),
            ],
        )

    def iter_rows(self, table: RawTable, plan: MappingPlan, tz: dt.tzinfo, config: PipelineConfig, stats: ParseStats) -> Iterator[ParsedRow]:
        for i, line in enumerate(table.lines[1:], start=2):
            parts = line.split(",")
            stats.raw_rows_read += 1
            ts = dt.datetime.fromisoformat(parts[0]).replace(tzinfo=tz).astimezone(dt.timezone.utc)
            yield ParsedRow(ts, {"cpu_temp_c": float(parts[1]), "cpu_util_pct": float(parts[2]), "mem_used_pct": float(parts[3])}, i)


class TestPipelineAndRealLogs(unittest.TestCase):
    def _assert_unified_ok(self, csv_path: Path) -> list[dict[str, str]]:
        _, rows = unified_format.read_csv(csv_path)
        meta = json.loads(csv_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        errors = unified_format.check_rows(rows, meta["step_s"], meta)
        self.assertEqual(errors, [], f"unified_format.py check errors: {errors}")
        return rows

    def test_real_glances_and_nvidia_merge_and_minute_aggregation(self) -> None:
        self.assertTrue(RAW_GLANCES.exists(), "Real live Glances log missing")
        self.assertTrue(RAW_NVIDIA.exists(), "Real live NVIDIA-SMI log missing")

        with tempfile.TemporaryDirectory() as tmp:
            res = convert_file(
                RAW_GLANCES,
                PipelineConfig(
                    source="auto",
                    device_id="pc2",
                    timezone="Asia/Yekaterinburg",
                    out_dir=Path(tmp),
                    enrich_gpu_path=RAW_NVIDIA,
                    gpu_power_limit_w=60.0,
                    device_model="GIGABYTE G6 MF",
                ),
            )
            self.assertEqual(res.report.adapter_name, "glances")
            self.assertGreaterEqual(res.rows_written, 60)
            self.assertEqual(res.report.enriched_matched_rows, res.rows_written)
            rows = self._assert_unified_ok(res.csv_path)
            self.assertTrue(all(r["cpu_temp_c"] != "" for r in rows))
            self.assertTrue(all(r["gpu_temp_c"] != "" for r in rows))

            # Also verify minute aggregation works cleanly via unified_format.to_minute
            minute_rows = unified_format.to_minute(rows, targets=False)
            self.assertGreaterEqual(len(minute_rows), 1)
            self.assertTrue(any(m["cpu_temp_c"] != "" for m in minute_rows))

    def test_real_nvidia_sanitizes_590w_wakeup_spike_and_rejects_without_allow_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConversionError) as ctx:
                convert_file(RAW_NVIDIA, PipelineConfig(source="auto", device_id="pc2", timezone="Asia/Yekaterinburg", out_dir=Path(tmp)))
            self.assertIn("cpu_temp_c", str(ctx.exception))

            res = convert_file(
                RAW_NVIDIA,
                PipelineConfig(
                    source="auto",
                    device_id="pc2",
                    timezone="Asia/Yekaterinburg",
                    out_dir=Path(tmp),
                    gpu_power_limit_w=60.0,
                    allow_partial=True,
                ),
            )
            self.assertEqual(res.report.sanitized_cells.get("gpu_power_w"), 1)
            rows = self._assert_unified_ok(res.csv_path)
            # First row had 590.01 W -> sanitized to empty string
            self.assertEqual(rows[0]["gpu_power_w"], "")
            self.assertNotEqual(rows[1]["gpu_power_w"], "")

    def test_deduplicate_same_second_and_sanitize_out_of_range(self) -> None:
        content = (
            'Date,Time,"Core #0 [°C]","Total CPU Usage [%]","Physical Memory Load [%]"\n'
            '03.12.2026,01:00:00.100,50.0,20.0,40.0\n'
            '03.12.2026,01:00:00.600,54.0,30.0,42.0\n'
            '03.12.2026,01:00:01.100,999.0,25.0,41.0\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "dup.csv"
            p.write_text(content, encoding="utf-8")
            res = convert_file(p, PipelineConfig(source="hwinfo", device_id="pc2", timezone="UTC", out_dir=Path(tmp) / "out"))
            self.assertEqual(res.rows_written, 2)
            self.assertEqual(res.report.rows_deduplicated_timestamp, 1)
            self.assertEqual(res.report.sanitized_cells.get("cpu_temp_c"), 1)
            rows = self._assert_unified_ok(res.csv_path)
            self.assertEqual(rows[0]["cpu_temp_c"], "52.0")
            self.assertEqual(rows[1]["cpu_temp_c"], "")

    def test_custom_plugin_adapter_extensibility(self) -> None:
        reg = AdapterRegistry()
        reg.register(_MockCustomAdapter)
        pipe = TelemetryPipeline(registry=reg)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "custom.csv"
            p.write_text("ts_mock,temp,load,mem\n2026-12-03T01:00:00,51.0,15.0,44.0\n", encoding="utf-8")
            res = pipe.run(p, PipelineConfig(source="auto", device_id="pc4", timezone="UTC", out_dir=Path(tmp) / "out"))
            self.assertEqual(res.report.adapter_name, "custom_mock")
            self._assert_unified_ok(res.csv_path)

    def test_cli_commands(self) -> None:
        self.assertEqual(cli_main(["list-adapters"]), 0)
        self.assertEqual(cli_main(["inspect", str(RAW_GLANCES), "--json"]), 0)
        for src_path in (RAW_GLANCES, RAW_HWINFO, RAW_AIDA):
            with tempfile.TemporaryDirectory() as tmp:
                rc = cli_main([
                    "convert", str(src_path),
                    "--source", "auto",
                    "--device-id", "pc2",
                    "--tz", "Asia/Yekaterinburg",
                    "--out-dir", tmp,
                    "--json",
                ])
                self.assertEqual(rc, 0)
                csvs = list(Path(tmp).glob("*.csv"))
                self.assertEqual(len(csvs), 1)
                self.assertEqual(len(list(Path(tmp).glob("*.meta.json"))), 1)
                self._assert_unified_ok(csvs[0])


if __name__ == "__main__":
    unittest.main()
