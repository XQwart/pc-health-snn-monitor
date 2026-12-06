"""Tests for low-level decoding, delimiter, number, unit, and timestamp parsing."""
from __future__ import annotations

import datetime as dt
import unittest

from telemetry_importer.parsing import (
    decode_bytes,
    detect_delimiter,
    normalize_unit,
    parse_number,
    parse_timestamp_to_utc,
    resolve_timezone,
)


class TestParsing(unittest.TestCase):
    def test_decode_utf8_bom_cp1251_cp1252(self) -> None:
        text, enc = decode_bytes("\ufeffDate,Time\n".encode("utf-8"))
        self.assertEqual(enc, "utf-8-sig")
        self.assertEqual(text, "Date,Time\n")

        ru_sample = "Дата;Время;Температура процессора Ядро 0;Загрузка процессора;Память\n".encode("cp1251")
        text_ru, enc_ru = decode_bytes(ru_sample)
        self.assertEqual(enc_ru, "cp1251")
        self.assertIn("Температура", text_ru)

        win_sample = "Date,Time,Core #0 [°C]\n03.12.2026,01:00:00,45.0\n".encode("cp1252")
        text_en, enc_en = decode_bytes(win_sample)
        self.assertEqual(enc_en, "cp1252")
        self.assertIn("°C", text_en)

    def test_detect_delimiter(self) -> None:
        self.assertEqual(detect_delimiter(["Date,Time,A,B", "01.12.2026,10:00:00,1.2,3.4"]), ",")
        self.assertEqual(detect_delimiter(["Дата;Время;A;B", "01.12.2026;10:00:00;1,2;3,4"]), ";")
        self.assertEqual(detect_delimiter(["Date\tTime\tA", "01.12.2026\t10:00:00\t1.2"]), "\t")
        # Multi-line preamble before semicolon table must still detect ';'
        preamble_lines = [
            "AIDA64 Extreme v7.40.7100",
            "Computer: WIN-PC2",
            "OS: Windows 11 Pro",
            "Sensor Log",
            "Дата;Время;ЦП #1 / Ядро #1;Загрузка ЦП",
            "03.12.2026;18:00:00;48,0;20,0",
        ]
        self.assertEqual(detect_delimiter(preamble_lines), ";")

    def test_parse_number_and_units(self) -> None:
        self.assertEqual(parse_number("42,5"), (42.5, None))
        self.assertEqual(parse_number("590.01 W"), (590.01, "W"))
        self.assertEqual(parse_number("0x0000000000000024"), (36.0, None))
        self.assertEqual(parse_number("[N/A]"), (None, None))
        self.assertEqual(parse_number("NaN"), (None, None))
        self.assertEqual(parse_number("Yes"), (1.0, None))
        self.assertEqual(parse_number("No"), (0.0, None))
        with self.assertRaises(ValueError):
            parse_number("garbage")

        c_val, conv = normalize_unit(122.0, "°F", "°C")
        self.assertAlmostEqual(c_val, 50.0, places=3)
        self.assertEqual(conv, "°F -> °C")

        mhz_val, conv2 = normalize_unit(3.6, "GHz", "МГц")
        self.assertAlmostEqual(mhz_val, 3600.0, places=1)
        self.assertEqual(conv2, "GHz -> MHz")

        w_val, conv3 = normalize_unit(15000.0, "mW", "Вт")
        self.assertAlmostEqual(w_val, 15.0, places=2)
        self.assertEqual(conv3, "mW -> W")

    def test_timestamp_local_to_utc(self) -> None:
        tz = resolve_timezone("Asia/Yekaterinburg")
        t1 = parse_timestamp_to_utc(date_part="03.12.2026", time_part="01:45:15.589", tz=tz)
        self.assertEqual(t1, dt.datetime(2026, 12, 2, 20, 45, 15, tzinfo=dt.timezone.utc))

        t2 = parse_timestamp_to_utc(combined="2026/12/03 01:45:16.593", tz=resolve_timezone("+05:00"))
        self.assertEqual(t2, dt.datetime(2026, 12, 2, 20, 45, 16, tzinfo=dt.timezone.utc))

        # Single-digit day/month/hour/second with milliseconds (typical HWiNFO64 Windows output)
        t3 = parse_timestamp_to_utc(date_part="31.1.2026", time_part="9:06:2.286", tz=tz)
        self.assertEqual(t3, dt.datetime(2026, 1, 31, 4, 6, 2, tzinfo=dt.timezone.utc))

        with self.assertRaises(ValueError):
            resolve_timezone("Mars/Olympus")


if __name__ == "__main__":
    unittest.main()
