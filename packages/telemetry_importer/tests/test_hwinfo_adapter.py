"""Tests for HWiNFO64 CSV adapter (EN/RU, multi-GPU, Package guard, repeated sessions, summaries)."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

from telemetry_importer import ConversionError, PipelineConfig, convert_file

ROOT = Path(__file__).resolve().parents[1]
RAW_HWINFO = ROOT / "examples/raw/hwinfo64_pc2_win.csv"
UNIFIED_DIR = Path(__file__).resolve().parents[2] / "Материалы Team Project/Распаковано/287568/138632/unified_format"
if str(UNIFIED_DIR) not in sys.path:
    sys.path.insert(0, str(UNIFIED_DIR))
import unified_format  # type: ignore  # noqa: E402


class TestHWiNFOAdapter(unittest.TestCase):
    def _assert_passes_unified_format(self, csv_path: Path) -> None:
        _, rows = unified_format.read_csv(csv_path)
        meta = json.loads(csv_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        errors = unified_format.check_rows(rows, meta["step_s"], meta)
        self.assertEqual(errors, [], f"unified_format errors: {errors}")

    def test_hwinfo_en_full_with_repeated_header_and_summary(self) -> None:
        content = (
            'Date,Time,"Core #0 [°C]","Core #1 [°C]","Core #0 Distance to TjMAX [°C]",'
            '"Total CPU Usage [%]","Physical Memory Load [%]","CPU Package Power [W]",'
            '"Core Clocks (avg) [MHz]","Core Thermal Throttling [Yes/No]",'
            '"GPU Temperature [°C]","GPU Power [W]","GPU Core Load [%]","GPU Clock [MHz]"\n'
            '03.12.2026,01:00:00.120,50.0,54.0,46.0,25.5,61.2,28.4,3200,No,48.0,15.2,10.0,1800\n'
            '03.12.2026,01:00:01.125,52.0,56.0,44.0,40.0,61.5,35.1,3400,Yes,50.0,22.5,35.0,1950\n'
            'Date,Time,"Core #0 [°C]","Core #1 [°C]","Core #0 Distance to TjMAX [°C]",'
            '"Total CPU Usage [%]","Physical Memory Load [%]","CPU Package Power [W]",'
            '"Core Clocks (avg) [MHz]","Core Thermal Throttling [Yes/No]",'
            '"GPU Temperature [°C]","GPU Power [W]","GPU Core Load [%]","GPU Clock [MHz]"\n'
            '03.12.2026,01:00:02.130,54.0,58.0,42.0,55.0,62.0,40.0,3500,No,52.0,30.0,50.0,2100\n'
            'Average,,52.0,56.0,44.0,40.2,61.6,34.5,3366,0,50.0,22.6,31.7,1950\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hwinfo.csv"
            p.write_bytes(content.encode("cp1252"))
            res = convert_file(p, PipelineConfig(
                source="auto", device_id="pc2", timezone="Asia/Yekaterinburg", out_dir=Path(tmp) / "out"
            ))
            self.assertEqual(res.report.adapter_name, "hwinfo")
            self.assertEqual(res.rows_written, 3)
            self.assertEqual(res.report.rows_skipped_non_data, 2)  # repeated header + Average
            self._assert_passes_unified_format(res.csv_path)

            with res.csv_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["timestamp"], "2026-12-02T20:00:00Z")
            self.assertEqual(rows[0]["cpu_temp_c"], "52.0")
            self.assertEqual(rows[0]["cpu_temp_max_c"], "54.0")
            self.assertEqual(rows[1]["cpu_throttle_cnt"], "1")
            self.assertEqual(rows[2]["gpu_clock_mhz"], "2100")

    def test_hwinfo_ru_semicolon_decimal_comma_and_fahrenheit(self) -> None:
        content = (
            "Дата;Время;Ядро #0 [°F];Ядро #1 [°F];Общая загрузка ЦП [%];"
            "Используемая физическая память [MB];Доступная физическая память [MB]\n"
            "03.12.2026;01:10:00;122,0;140,0;33,5;8000;8000\n"
            "03.12.2026;01:10:01;131,0;149,0;45,0;8200;7800\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hwinfo_ru.csv"
            p.write_bytes(content.encode("cp1251"))
            res = convert_file(p, PipelineConfig(
                source="hwinfo", device_id="pc1", timezone="+05:00", out_dir=Path(tmp) / "out"
            ))
            self.assertEqual(res.report.encoding, "cp1251")
            self.assertEqual(res.report.delimiter, ";")
            self._assert_passes_unified_format(res.csv_path)
            with res.csv_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            # 122F = 50C, 140F = 60C -> mean 55.0, max 60.0
            self.assertEqual(rows[0]["cpu_temp_c"], "55.0")
            self.assertEqual(rows[0]["cpu_temp_max_c"], "60.0")
            self.assertEqual(rows[0]["mem_used_pct"], "50.0")
            # Missing GPU stays empty (not 0)
            self.assertEqual(rows[0]["gpu_temp_c"], "")

    def test_hwinfo_refuses_silent_package_fallback_and_allows_explicit(self) -> None:
        content = (
            'Date,Time,"CPU Package [°C]","Total CPU Usage [%]","Physical Memory Load [%]"\n'
            '03.12.2026,01:00:00,60.0,20.0,45.0\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pkg_only.csv"
            p.write_text(content, encoding="utf-8")
            with self.assertRaises(ConversionError):
                convert_file(p, PipelineConfig(source="hwinfo", device_id="pc2", timezone="UTC", out_dir=Path(tmp)))

            res = convert_file(p, PipelineConfig(
                source="hwinfo", device_id="pc2", timezone="UTC", out_dir=Path(tmp) / "ok",
                allow_package_temp_fallback=True,
            ))
            self.assertTrue(any(i.code == "CPU_PACKAGE_FALLBACK" for i in res.report.issues))
            self._assert_passes_unified_format(res.csv_path)

    def test_hwinfo_multi_gpu_ambiguity_and_selection(self) -> None:
        content = (
            'Date,Time,"Core #0 [°C]","Total CPU Usage [%]","Physical Memory Load [%]",'
            '"GPU Temperature [°C]","GPU Temperature [°C]"\n'
            '03.12.2026,01:00:00,50.0,10.0,40.0,41.0,68.0\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "multi_gpu.csv"
            p.write_text(content, encoding="utf-8")
            res = convert_file(p, PipelineConfig(
                source="hwinfo", device_id="pc2", timezone="UTC", out_dir=Path(tmp) / "out", gpu_index=1
            ))
            self.assertIn("gpu_temp_c", res.report.ambiguous_columns)
            with res.csv_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["gpu_temp_c"], "68.0")
            self._assert_passes_unified_format(res.csv_path)

    def test_hwinfo_trailing_group_row_single_digit_time_and_trailing_comma(self) -> None:
        content = (
            'Date,Time,"Core #0 [°C]","Core #1 [°C]","Total CPU Usage [%]","Physical Memory Load [%]","GPU Temperature [°C]",\n'
            '31.1.2026,9:06:2.286,44.0,48.0,15.0,42.0,39.0,\n'
            '31.1.2026,9:06:3.290,46.0,50.0,18.0,42.5,39.5,\n'
            'Date,Time,"Core #0 [°C]","Core #1 [°C]","Total CPU Usage [%]","Physical Memory Load [%]","GPU Temperature [°C]",\n'
            ',,Intel Core i5-13500H: Enhanced,Intel Core i5-13500H: Enhanced,System: GIGABYTE G6 MF,System: GIGABYTE G6 MF,GPU [#1]: NVIDIA GeForce RTX 4050 Laptop GPU,\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hwinfo_real_tail.csv"
            p.write_bytes(content.encode("cp1252"))
            res = convert_file(p, PipelineConfig(
                source="auto", device_id="pc2", timezone="Asia/Yekaterinburg", out_dir=Path(tmp) / "out"
            ))
            self.assertEqual(res.rows_written, 2)
            self.assertEqual(res.report.rows_skipped_bad_timestamp, 0)
            self.assertEqual(res.report.rows_skipped_non_data, 2)
            self.assertNotIn("", res.report.dropped_columns)
            meta = json.loads(res.meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["device"].get("gpu"), "NVIDIA GeForce RTX 4050 Laptop GPU")
            self._assert_passes_unified_format(res.csv_path)

    def test_hwinfo_core_temperatures_avg_fallback(self) -> None:
        content = (
            'Date,Time,"Core Temperatures (avg) [°C]","Core Max [°C]","Total CPU Usage [%]","Physical Memory Load [%]"\n'
            '03.12.2026,18:00:00.100,51.5,57.0,22.0,46.0\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hwinfo_avg.csv"
            p.write_text(content, encoding="utf-8")
            res = convert_file(p, PipelineConfig(source="hwinfo", device_id="pc2", timezone="UTC", out_dir=Path(tmp) / "out"))
            self._assert_passes_unified_format(res.csv_path)
            with res.csv_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["cpu_temp_c"], "51.5")
            self.assertEqual(rows[0]["cpu_temp_max_c"], "57.0")

    def test_hwinfo_windows_example_file_end_to_end(self) -> None:
        self.assertTrue(RAW_HWINFO.exists(), "Windows HWiNFO64 example log missing")
        with tempfile.TemporaryDirectory() as tmp:
            res = convert_file(RAW_HWINFO, PipelineConfig(
                source="auto", device_id="pc2", timezone="Asia/Yekaterinburg", out_dir=Path(tmp)
            ))
            self.assertEqual(res.report.adapter_name, "hwinfo")
            self.assertEqual(res.report.encoding, "cp1252")
            self.assertEqual(res.rows_written, 65)
            self.assertEqual(res.report.rows_skipped_bad_timestamp, 0)
            self._assert_passes_unified_format(res.csv_path)
            _, rows = unified_format.read_csv(res.csv_path)
            self.assertTrue(all(r["cpu_temp_c"] != "" and r["gpu_temp_c"] != "" and r["cpu_throttle_cnt"] != "" for r in rows))
            minute_rows = unified_format.to_minute(rows, targets=False)
            self.assertGreaterEqual(len(minute_rows), 1)


if __name__ == "__main__":
    unittest.main()
