"""Command-line interface for realtime_features (replay, parity, calibrate)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

from .baseline import fit_baseline_from_csv
from .batch import compare_streaming_vs_batch, process_csv_batch
from .models import DeviceBaseline, MinuteFeatureRecord, ProcessorConfig
from .processor import MinuteFeatureProcessor
from .schema import DERIVED_FLOAT_FIELDS, FIELDS


FEATURE_CSV_COLUMNS: tuple[str, ...] = (
    FIELDS
    + (
        "sample_count",
        "is_filled",
        "history_reset",
        "reset_reason",
    )
    + DERIVED_FLOAT_FIELDS
)


def _format_csv_cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _write_records(records: list[MinuteFeatureRecord], out_path: Path, fmt: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "unified-csv":
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(FIELDS), lineterminator="\n")
            writer.writeheader()
            for rec in records:
                writer.writerow(rec.to_unified_row())
    elif fmt == "features-csv":
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(FEATURE_CSV_COLUMNS), lineterminator="\n")
            writer.writeheader()
            for rec in records:
                raw = rec.to_dict()
                writer.writerow({col: _format_csv_cell(raw.get(col)) for col in FEATURE_CSV_COLUMNS})
    elif fmt == "jsonl":
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in records:
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    else:
        raise ValueError(f"Unsupported output format: {fmt!r}")


def _build_processor(
    *,
    calibration: str | None,
    baseline_cpu: float | None,
    baseline_gpu: float | None,
    device_id: str | None,
    method: str,
    online_fallback: bool,
) -> tuple[MinuteFeatureProcessor, dict[str, DeviceBaseline]]:
    cfg = ProcessorConfig(enable_online_baseline_fallback=online_fallback)
    proc = MinuteFeatureProcessor(config=cfg)
    baselines: dict[str, DeviceBaseline] = {}

    if calibration:
        bl = proc.fit_baseline_from_csv(calibration, device_id=device_id, method=method)
        baselines[bl.device_id] = bl

    if baseline_cpu is not None or baseline_gpu is not None:
        if not device_id:
            raise SystemExit("--device-id is required when specifying --baseline-cpu or --baseline-gpu")
        bl = DeviceBaseline(
            cpu_temp_base_c=baseline_cpu,
            gpu_temp_base_c=baseline_gpu,
            device_id=device_id,
            method="manual",
        )
        proc.set_baseline(device_id, bl)
        baselines[device_id] = bl

    return proc, baselines


def _cmd_calibrate(args: argparse.Namespace) -> int:
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    bl = fit_baseline_from_csv(
        args.csv,
        device_id=args.device_id,
        method=args.method,
        stages=stages,
    )
    payload = json.dumps(bl.to_dict(), ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    proc, _ = _build_processor(
        calibration=args.calibration,
        baseline_cpu=args.baseline_cpu,
        baseline_gpu=args.baseline_gpu,
        device_id=args.device_id,
        method=args.method,
        online_fallback=args.online_baseline,
    )
    records = proc.process_csv(args.csv)
    if args.out:
        _write_records(records, Path(args.out), args.format)
        print(f"Emitted {len(records)} minute records -> {args.out} ({args.format})")
    else:
        for rec in records:
            print(json.dumps(rec.to_dict(), ensure_ascii=False))
    return 0


def _cmd_parity(args: argparse.Namespace) -> int:
    proc, baselines = _build_processor(
        calibration=args.calibration,
        baseline_cpu=args.baseline_cpu,
        baseline_gpu=args.baseline_gpu,
        device_id=args.device_id,
        method=args.method,
        online_fallback=args.online_baseline,
    )
    stream_records = proc.process_csv(args.csv)
    batch_records = process_csv_batch(
        args.csv,
        baselines=baselines,
        config=proc.config,
    )
    report = compare_streaming_vs_batch(stream_records, batch_records, tol=args.tol)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.format_text())
    return 0 if report.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="realtime-features",
        description="Real-time 1-second -> 1-minute telemetry feature processor (Unified Format v1.0).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate", help="Compute device baseline T_base from a calibration CSV.")
    p_cal.add_argument("csv", help="Path to Unified Format calibration CSV (1s or 1m).")
    p_cal.add_argument("--device-id", default=None, help="Filter specific device_id.")
    p_cal.add_argument("--method", choices=("median", "mean"), default="median")
    p_cal.add_argument("--stages", default="idle,normal", help="Comma-separated calm stages.")
    p_cal.add_argument("--out", default=None, help="Optional path to save baseline JSON.")
    p_cal.set_defaults(func=_cmd_calibrate)

    for cmd_name, help_text in (
        ("replay", "Stream a 1-second CSV through MinuteFeatureProcessor.push()."),
        ("parity", "Verify streaming push() equals full batch aggregation on a CSV."),
    ):
        p = sub.add_parser(cmd_name, help=help_text)
        p.add_argument("csv", help="Path to 1-second Unified Format CSV.")
        p.add_argument("--calibration", default=None, help="Calibration CSV for T_base.")
        p.add_argument("--device-id", default=None, help="Device ID (required with manual baseline).")
        p.add_argument("--baseline-cpu", type=float, default=None, help="Manual CPU T_base (°C).")
        p.add_argument("--baseline-gpu", type=float, default=None, help="Manual GPU T_base (°C).")
        p.add_argument("--method", choices=("median", "mean"), default="median")
        p.add_argument("--online-baseline", action="store_true", help="Enable online fallback T_base.")
        if cmd_name == "replay":
            p.add_argument("--out", default=None, help="Output file path (prints JSONL to stdout if omitted).")
            p.add_argument(
                "--format",
                choices=("unified-csv", "features-csv", "jsonl"),
                default="features-csv",
            )
            p.set_defaults(func=_cmd_replay)
        else:
            p.add_argument("--tol", type=float, default=1e-9, help="Max allowed absolute difference.")
            p.add_argument("--json", action="store_true", help="Print parity report as JSON.")
            p.set_defaults(func=_cmd_parity)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
