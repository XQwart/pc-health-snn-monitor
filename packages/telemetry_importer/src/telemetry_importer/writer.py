"""Atomic writer for Unified Format v1.0 CSV, .meta.json, and conversion reports."""
from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from telemetry_importer.models import ConversionReport, ParsedRow, PipelineConfig
from telemetry_importer.schema import (
    FEATURE_FIELDS,
    FIELDS,
    FORMAT_VERSION,
    format_feature_value,
    format_utc_timestamp,
)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def build_output_stem(device_id: str, first_row: ParsedRow) -> str:
    ts = first_row.timestamp_utc.strftime("%Y%m%d_%H%M%S")
    return f"{device_id}_{ts}"


def write_unified_csv(path: Path, rows: list[ParsedRow], device_id: str, stage: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(FIELDS), lineterminator="\n")
            writer.writeheader()
            for r in rows:
                out_row: dict[str, str] = {
                    "timestamp": format_utc_timestamp(r.timestamp_utc),
                    "device_id": device_id,
                    "source": "pc",
                    "stage": stage,
                }
                for f in FEATURE_FIELDS:
                    out_row[f] = format_feature_value(f, r.values.get(f))
                writer.writerow(out_row)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def build_meta_dict(
    *,
    config: PipelineConfig,
    report: ConversionReport,
    extra_meta: dict[str, Any],
    gpu_power_limit_w: float | None,
) -> dict[str, Any]:
    thresholds: dict[str, Any] = {
        "cpu_crit_c": None,
        "cpu_warn_c": None,
        "gpu_crit_c": None,
        "gpu_warn_c": None,
    }
    if gpu_power_limit_w is not None:
        thresholds["gpu_power_limit_w"] = round(gpu_power_limit_w, 1)

    device_info: dict[str, Any] = {}
    if config.device_model:
        device_info["model"] = config.device_model
    if extra_meta.get("gpu_name"):
        device_info["gpu"] = extra_meta["gpu_name"]

    return {
        "format_version": FORMAT_VERSION,
        "source": "pc",
        "device_id": config.device_id,
        "step_s": report.step_s,
        "admin_rights": None,
        "device": device_info,
        "fields_available": list(report.fields_available),
        "thresholds": thresholds,
        "conditions": {
            "source_timezone": config.timezone,
            "imported_from_third_party": True,
        },
        "stages": [],
        "recorder": {
            "name": "telemetry_importer",
            "version": "1.0.0",
            "mode": "import",
            "third_party_tool": report.tool_name,
            "third_party_version": report.tool_version,
            "adapter": report.adapter_name,
            "enriched_from": report.enriched_from,
        },
        "import_summary": {
            "input_file": Path(report.input_path).name,
            "encoding": report.encoding,
            "delimiter": report.delimiter,
            "rows_written": report.rows_written,
            "sanitized_cells": dict(report.sanitized_cells),
            "mappings": [m.to_dict() for m in report.mappings],
            "missing_mandatory_fields": list(report.missing_mandatory_fields),
            "ambiguous_columns": dict(report.ambiguous_columns),
        },
    }


def write_meta_json(path: Path, meta: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


def write_report_json(path: Path, report: ConversionReport) -> None:
    _atomic_write_text(path, json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n")
