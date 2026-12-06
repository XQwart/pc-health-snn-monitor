"""Tests for AIDA64 CSV adapter (preamble, units row, inline units, EN/RU, Used+Free memory)."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

from telemetry_importer import ConversionError, PipelineConfig, convert_file

ROOT = Path(__file__).resolve().parents[1]
RAW_AIDA = ROOT / "examples/raw/aida64_pc2_win.csv"
UNIFIED_DIR = Path(__file__).resolve().parents[2] / "Материалы Team Project/Распаковано/287568/138632/unified_format"
if str(UNIFIED_DIR) not in sys.path:
    sys.path.insert(0, str(UNIFIED_DIR))
import unified_format  # type: ignore  # noqa: E402


class TestAIDA64Adapter(unittest.TestCase):
    def _assert_passes_unified_format(self, csv_path: Path) -> None:
        _, rows = unified_format.read_csv(csv_path)
        meta = json.loads(csv_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        errors = unified_format.check_rows(rows, meta["step_s"], meta)
        self.assertEqual(errors, [], f"unified_format errors: {errors}")

    def test_aida64_en_with_preamble_and_units_row(self) -> None:
        content = (
            "AIDA64 Extreme v7.40.7100\n"
            "\n"
            "Date,Time,UpTime,CPU #1 / Core #1,CPU #1 / Core #2,CPU Utilization,Used Memory,Free Memory,GPU Diode,GPU Power,GPU Utilization,GPU Clock,CPU Clock\n"
            ",,s,°C,°C,%,MB,MB,°C,W,%,MHz,MHz\n"
            "2026-12-03,01:20:00,1200,50,54,22.5,6000,10000,45,14.5,5,1500,3200\n"
            "2026-12-03,01:20:01,1201,52,58,35.0,6400,9600,47,20.0,15,1750,3450\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "aida64_en.csv"
            p.write_text(content, encoding="utf-8-sig")
            res = convert_file(p, PipelineConfig(
                source="auto", device_id="pc3", timezone="Asia/Yekaterinburg", out_dir=Path(tmp) / "out"
            ))
            self.assertEqual(res.report.adapter_name, "aida64")
            self.assertIn("AIDA64 Extreme", res.report.tool_version or "")
            self.assertEqual(res.rows_written, 2)
            self._assert_passes_unified_format(res.csv_path)

            with res.csv_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["timestamp"], "2026-12-02T20:20:00Z")
            self.assertEqual(rows[0]["cpu_temp_c"], "52.0")
            self.assertEqual(rows[0]["cpu_temp_max_c"], "54.0")
            self.assertEqual(rows[0]["mem_used_pct"], "37.5")
            self.assertEqual(rows[1]["gpu_clock_mhz"], "1750")

    def test_aida64_ru_inline_units_and_decimal_comma(self) -> None:
        content = (
            "Дата;Время;ЦП #1 / Ядро #1;ЦП #1 / Ядро #2;Загрузка ЦП;Использование памяти;Частота ЦП\n"
            "03.12.2026;01:30:00;48 °C;52 °C;18,5 %;55,0 %;3,5 GHz\n"
            "03.12.2026;01:30:01;50 °C;56 °C;24,0 %;55,5 %;3,6 GHz\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "aida64_ru.csv"
            p.write_bytes(content.encode("cp1251"))
            res = convert_file(p, PipelineConfig(
                source="aida64", device_id="pc1", timezone="Europe/Moscow", out_dir=Path(tmp) / "out"
            ))
            self._assert_passes_unified_format(res.csv_path)
            with res.csv_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["timestamp"], "2026-12-02T22:30:00Z")
            self.assertEqual(rows[0]["cpu_temp_c"], "50.0")
            self.assertEqual(rows[0]["cpu_freq_mhz"], "3500")
            self.assertEqual(rows[0]["gpu_temp_c"], "")

    def test_aida64_section_row_duplicate_names_and_appended_session(self) -> None:
        content = (
            "AIDA64 Extreme v7.40.7100\n"
            "Version,AIDA64 Extreme v7.40.7100\n"
            "\n"
            ",,System,Temperatures,Temperatures,Temperatures,Temperatures,Cooling Fans,Power Values,Power Values,Utilization,Memory,Memory,Clocks\n"
            "Date,Time,UpTime,CPU,CPU Package,CPU #1 / Core #1,CPU #1 / Core #2,CPU,CPU Package,GPU Power,CPU,Used Memory,Free Memory,GPU\n"
            ",,s,°C,°C,°C,°C,RPM,W,W,%,MB,MB,MHz\n"
            "2026-12-03,18:00:00,500,51,55,48,52,2100,22.5,14.0,25.0,8000,8000,1500\n"
            "AIDA64 Extreme v7.40.7100\n"
            ",,System,Temperatures,Temperatures,Temperatures,Temperatures,Cooling Fans,Power Values,Power Values,Utilization,Memory,Memory,Clocks\n"
            "Date,Time,UpTime,CPU,CPU Package,CPU #1 / Core #1,CPU #1 / Core #2,CPU,CPU Package,GPU Power,CPU,Used Memory,Free Memory,GPU\n"
            ",,s,°C,°C,°C,°C,RPM,W,W,%,MB,MB,MHz\n"
            "2026-12-03,18:00:01,501,53,58,50,56,2250,28.0,19.5,40.0,8200,7800,1800\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "aida64_sections.csv"
            p.write_text(content, encoding="utf-8-sig")
            res = convert_file(p, PipelineConfig(
                source="auto", device_id="pc2", timezone="Asia/Yekaterinburg", out_dir=Path(tmp) / "out"
            ))
            self.assertEqual(res.report.adapter_name, "aida64")
            self.assertEqual(res.rows_written, 2)
            self.assertEqual(res.report.rows_skipped_bad_timestamp, 0)
            self._assert_passes_unified_format(res.csv_path)
            with res.csv_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["cpu_temp_c"], "50.0")
            self.assertEqual(rows[0]["cpu_temp_max_c"], "52.0")
            self.assertEqual(rows[0]["cpu_util_pct"], "25.0")
            self.assertEqual(rows[0]["cpu_power_w"], "22.5")
            self.assertEqual(rows[0]["gpu_power_w"], "14.0")
            self.assertEqual(rows[0]["gpu_clock_mhz"], "1500")
            self.assertEqual(rows[1]["cpu_power_w"], "28.0")

    def test_aida64_combined_datetime_mixed_mem_units_and_pkg_guard(self) -> None:
        pkg_only = (
            "Date/Time;CPU Package [°C];CPU Utilization [%];Memory Utilization [%]\n"
            "2026-12-03 18:10:00;61,0;30,0;50,0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p_pkg = Path(tmp) / "aida_pkg.csv"
            p_pkg.write_text(pkg_only, encoding="utf-8")
            with self.assertRaises(ConversionError):
                convert_file(p_pkg, PipelineConfig(source="aida64", device_id="pc2", timezone="UTC", out_dir=Path(tmp)))
            res_ok = convert_file(p_pkg, PipelineConfig(
                source="aida64", device_id="pc2", timezone="UTC", out_dir=Path(tmp) / "ok",
                allow_package_temp_fallback=True,
            ))
            self._assert_passes_unified_format(res_ok.csv_path)

            mixed = (
                "Date/Time;Core #1 [°C];Core #2 [°C];CPU Utilization [%];Used Memory [GB];Free Memory [MB]\n"
                "2026-12-03 18:10:00;48,0;52,0;20,0;4,0;12288\n"
            )
            p_mix = Path(tmp) / "aida_mix.csv"
            p_mix.write_text(mixed, encoding="utf-8")
            res_mix = convert_file(p_mix, PipelineConfig(source="aida64", device_id="pc2", timezone="UTC", out_dir=Path(tmp) / "mix"))
            self._assert_passes_unified_format(res_mix.csv_path)
            with res_mix.csv_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            # 4 GB = 4096 MB; 4096 / (4096 + 12288) = 25.0%
            self.assertEqual(rows[0]["mem_used_pct"], "25.0")

    def test_aida64_windows_example_file_end_to_end(self) -> None:
        self.assertTrue(RAW_AIDA.exists(), "Windows AIDA64 example log missing")
        with tempfile.TemporaryDirectory() as tmp:
            res = convert_file(RAW_AIDA, PipelineConfig(
                source="auto", device_id="pc2", timezone="Asia/Yekaterinburg", out_dir=Path(tmp)
            ))
            self.assertEqual(res.report.adapter_name, "aida64")
            self.assertEqual(res.rows_written, 65)
            self.assertEqual(res.report.rows_skipped_bad_timestamp, 0)
            self._assert_passes_unified_format(res.csv_path)
            _, rows = unified_format.read_csv(res.csv_path)
            self.assertTrue(all(r["cpu_temp_c"] != "" and r["gpu_temp_c"] != "" and r["cpu_power_w"] != "" for r in rows))
            minute_rows = unified_format.to_minute(rows, targets=False)
            self.assertGreaterEqual(len(minute_rows), 1)


if __name__ == "__main__":
    unittest.main()
