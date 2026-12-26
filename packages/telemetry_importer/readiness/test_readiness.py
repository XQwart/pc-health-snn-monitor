import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from readiness import assess, check

META = {"device_id": "pc2", "file": "pc2.csv", "temperature_rule": "core_mean"}
SCRIPT = Path(__file__).resolve().with_name("readiness.py")
COLUMNS = [
    "minute_utc",
    "usable",
    "issues",
    "measured_temp_s",
    "measured_util_s",
    "mean_temp_c",
    "mean_util_pct",
]


def row(i, **kwargs):
    data = {
        "minute_utc": f"2026-12-26T15:{i:02}:00Z",
        "usable": "1",
        "issues": "",
        "measured_temp_s": "60",
        "measured_util_s": "60",
        "mean_temp_c": "50",
        "mean_util_pct": "0",
    }
    data.update(kwargs)
    return data


def write_case(directory, rows, meta=META, fieldnames=COLUMNS):
    csv_path = directory / "minutes.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if meta is not None:
        meta_text = meta if isinstance(meta, str) else json.dumps(meta, ensure_ascii=False)
        (directory / "quality.json").write_text(meta_text, encoding="utf-8")
    return csv_path


class ReadinessTests(unittest.TestCase):
    def test_ready(self):
        self.assertEqual(
            assess([row(0), row(1), row(2)], META),
            {
                "status": "ready",
                "usable_minutes": 3,
                "pairs": 2,
                "issues": [],
                "file": "pc2.csv",
            },
        )

    def test_no_temperature_has_no_false_gap(self):
        rows = [
            row(
                i,
                usable="0",
                measured_temp_s="0",
                mean_temp_c="",
                mean_util_pct="",
                issues="cpu_temp_c_under_30",
            )
            for i in range(3)
        ]
        result = assess(rows, META)
        self.assertEqual(result["status"], "not_ready")
        self.assertEqual((result["usable_minutes"], result["pairs"]), (0, 0))
        self.assertEqual(result["issues"], ["missing_temperature", "too_short"])

    def test_no_usage_has_no_false_gap(self):
        result = assess([row(0), row(1, measured_util_s="0", mean_util_pct="")], META)
        self.assertEqual(result["status"], "not_ready")
        self.assertEqual((result["usable_minutes"], result["pairs"]), (1, 0))
        self.assertEqual(result["issues"], ["missing_usage", "too_short"])

    def test_sensor_drop_between_valid_minutes_emits_gap(self):
        rows = [row(0), row(1, measured_util_s="0", mean_util_pct=""), row(2)]
        result = assess(rows, META)
        self.assertEqual(result["status"], "not_ready")
        self.assertEqual((result["usable_minutes"], result["pairs"]), (2, 0))
        self.assertEqual(result["issues"], ["gap", "missing_usage"])

    def test_gap_on_time_device_or_session_change(self):
        for later in [row(3), row(1, device_id="pc3"), row(1, session_id="new")]:
            result = assess([row(0), later], META)
            self.assertEqual(result["issues"], ["gap"])
            self.assertEqual((result["usable_minutes"], result["pairs"]), (2, 0))
            self.assertEqual(result["status"], "not_ready")

    def test_filled_minute_breaks_pair(self):
        rows = [row(0), row(1, issues="cpu_temp_c_filled"), row(2), row(3)]
        result = assess(rows, META)
        self.assertEqual((result["usable_minutes"], result["pairs"]), (3, 1))
        self.assertEqual(result["issues"], ["gap"])
        self.assertEqual(result["status"], "ready")

    def test_short_with_unfinished_tail(self):
        rows = [
            row(0),
            row(
                1,
                usable="0",
                measured_util_s="5",
                measured_temp_s="5",
                issues="unfinished_minute|cpu_temp_c_filled",
            ),
        ]
        result = assess(rows, META)
        self.assertEqual(result["issues"], ["too_short"])
        self.assertEqual((result["usable_minutes"], result["pairs"]), (1, 0))
        self.assertEqual(result["status"], "not_ready")

    def test_unknown_sensor(self):
        result = assess([row(0), row(1)], {**META, "temperature_rule": "unconfirmed"})
        self.assertEqual(result["issues"], ["unconfirmed_sensor"])
        self.assertEqual((result["usable_minutes"], result["pairs"]), (2, 1))
        self.assertEqual(result["status"], "not_ready")

    def test_empty_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = write_case(Path(tmp), [])
            result = check(csv_path)
            self.assertEqual(
                result,
                {
                    "status": "not_ready",
                    "usable_minutes": 0,
                    "pairs": 0,
                    "issues": ["too_short"],
                    "file": "pc2.csv",
                },
            )

    def test_non_finite_floats(self):
        result_nan = assess([row(0), row(1, mean_temp_c="NaN")], META)
        self.assertEqual(result_nan["issues"], ["missing_temperature", "too_short"])
        self.assertEqual((result_nan["usable_minutes"], result_nan["pairs"]), (1, 0))

        result_inf = assess([row(0), row(1, mean_util_pct="inf")], META)
        self.assertEqual(result_inf["issues"], ["missing_usage", "too_short"])
        self.assertEqual((result_inf["usable_minutes"], result_inf["pairs"]), (1, 0))

    def test_out_of_range_sample_count_raises(self):
        for bad_row in [
            row(0, measured_temp_s="-1"),
            row(0, measured_temp_s="61"),
            row(0, measured_util_s="65"),
        ]:
            with self.assertRaises(ValueError):
                assess([bad_row], META)

    def test_whitespace_and_empty_id_cells(self):
        padded = [
            row(0, minute_utc=" 2026-12-26T15:00:00Z ", issues=" ", device_id=" pc2 ", session_id=" s1 "),
            row(1, minute_utc=" 2026-12-26T15:01:00Z ", device_id="pc2", session_id="s1"),
        ]
        result = assess(padded, META)
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["pairs"], 1)

        with self.assertRaises(ValueError):
            assess([row(0, device_id="")], META)
        with self.assertRaises(ValueError):
            assess([row(0, session_id="   ")], META)

    def test_invalid_meta_raises_clear_error(self):
        for bad_meta in [[], "not-an-object", None, 42]:
            with self.assertRaisesRegex(ValueError, "JSON-объект"):
                assess([row(0)], bad_meta)

        for incomplete in [
            {"device_id": "   ", "file": "pc2.csv"},
            {"device_id": "pc2", "file": ""},
            {"device_id": "pc2"},
        ]:
            with self.assertRaises(ValueError):
                assess([row(0)], incomplete)

    def test_cli_stdout_out_file_and_invalid_json_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = write_case(root, [row(0), row(1), row(2)])

            proc = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), "--file", str(csv_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(
                json.loads(proc.stdout),
                {
                    "status": "ready",
                    "usable_minutes": 3,
                    "pairs": 2,
                    "issues": [],
                    "file": "pc2.csv",
                },
            )

            out_path = root / "report.json"
            proc_out = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(SCRIPT),
                    "--file",
                    str(csv_path),
                    "--out",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_out.returncode, 0, proc_out.stderr)
            raw_bytes = out_path.read_bytes()
            self.assertNotIn(b"\r", raw_bytes)
            self.assertEqual(json.loads(raw_bytes.decode("utf-8"))["pairs"], 2)

            proc_exists = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(SCRIPT),
                    "--file",
                    str(csv_path),
                    "--out",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_exists.returncode, 2)

            bad_dir = root / "bad_meta"
            bad_dir.mkdir()
            bad_csv = write_case(bad_dir, [row(0)], meta="[]")
            proc_bad = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), "--file", str(bad_csv)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 2)
            self.assertIn("JSON-объект", proc_bad.stderr)

            broken_json_dir = root / "broken_json"
            broken_json_dir.mkdir()
            broken_csv = write_case(broken_json_dir, [row(0)], meta="{not json")
            proc_broken = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), "--file", str(broken_csv)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_broken.returncode, 2)


if __name__ == "__main__":
    unittest.main()
