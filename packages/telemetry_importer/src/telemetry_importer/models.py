"""Typed domain models for the telemetry import pipeline."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class AdapterMetadata:
    name: str
    display_name: str
    supported_os: tuple[str, ...]
    description: str
    file_extensions: tuple[str, ...] = (".csv", ".txt")


@dataclass(slots=True)
class ColumnMapping:
    target_field: str
    source_columns: list[str]
    rule: str
    unit_conversion: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_field": self.target_field,
            "source_columns": list(self.source_columns),
            "rule": self.rule,
            "unit_conversion": self.unit_conversion,
            "notes": self.notes,
        }


@dataclass(slots=True)
class Issue:
    severity: str  # "error" | "warning" | "info"
    code: str
    message: str
    row_number: int | None = None
    column: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }
        if self.row_number is not None:
            out["row_number"] = self.row_number
        if self.column is not None:
            out["column"] = self.column
        return out


@dataclass(slots=True)
class MappingPlan:
    adapter_name: str
    tool_name: str
    tool_version: str | None
    encoding: str
    delimiter: str
    timestamp_columns: list[str]
    mappings: list[ColumnMapping] = field(default_factory=list)
    dropped_columns: list[str] = field(default_factory=list)
    ambiguous_columns: dict[str, list[str]] = field(default_factory=dict)
    detected_gpu_power_limit_w: float | None = None
    issues: list[Issue] = field(default_factory=list)
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def mapped_targets(self) -> set[str]:
        return {m.target_field for m in self.mappings}

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_name": self.adapter_name,
            "tool_name": self.tool_name,
            "tool_version": self.tool_version,
            "encoding": self.encoding,
            "delimiter": self.delimiter,
            "timestamp_columns": list(self.timestamp_columns),
            "mappings": [m.to_dict() for m in self.mappings],
            "dropped_columns_count": len(self.dropped_columns),
            "dropped_columns_sample": self.dropped_columns[:25],
            "ambiguous_columns": self.ambiguous_columns,
            "detected_gpu_power_limit_w": self.detected_gpu_power_limit_w,
            "issues": [i.to_dict() for i in self.issues],
        }


@dataclass(slots=True)
class ParsedRow:
    timestamp_utc: dt.datetime
    values: dict[str, float | int | None]
    raw_row_number: int


@dataclass(slots=True)
class PipelineConfig:
    source: str = "auto"
    device_id: str = "pc1"
    timezone: str = "UTC"
    out_dir: Path | None = None
    stage: str = ""
    gpu_index: int = 0
    gpu_power_limit_w: float | None = None
    allow_package_temp_fallback: bool = False
    allow_partial: bool = False
    enrich_gpu_path: Path | None = None
    enrich_gpu_source: str = "nvidia_smi"
    merge_tolerance_s: int = 1
    device_model: str | None = None
    tool_version: str | None = None
    write_report_json: bool = True


@dataclass(slots=True)
class ConversionReport:
    input_path: str
    adapter_name: str
    tool_name: str
    tool_version: str | None
    device_id: str
    timezone: str
    encoding: str
    delimiter: str
    step_s: int
    raw_rows_read: int
    rows_written: int
    rows_skipped_non_data: int
    rows_skipped_bad_timestamp: int
    rows_deduplicated_timestamp: int
    fields_available: list[str]
    missing_mandatory_fields: list[str]
    mappings: list[ColumnMapping]
    dropped_columns: list[str]
    ambiguous_columns: dict[str, list[str]]
    sanitized_cells: dict[str, int]
    empty_cells: dict[str, int]
    issues: list[Issue]
    enriched_from: str | None = None
    enriched_matched_rows: int = 0
    output_csv: str | None = None
    output_meta: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_path": self.input_path,
            "adapter_name": self.adapter_name,
            "tool_name": self.tool_name,
            "tool_version": self.tool_version,
            "device_id": self.device_id,
            "timezone": self.timezone,
            "encoding": self.encoding,
            "delimiter": self.delimiter,
            "step_s": self.step_s,
            "raw_rows_read": self.raw_rows_read,
            "rows_written": self.rows_written,
            "rows_skipped_non_data": self.rows_skipped_non_data,
            "rows_skipped_bad_timestamp": self.rows_skipped_bad_timestamp,
            "rows_deduplicated_timestamp": self.rows_deduplicated_timestamp,
            "fields_available": self.fields_available,
            "missing_mandatory_fields": self.missing_mandatory_fields,
            "mappings": [m.to_dict() for m in self.mappings],
            "dropped_columns_count": len(self.dropped_columns),
            "dropped_columns": self.dropped_columns,
            "ambiguous_columns": self.ambiguous_columns,
            "sanitized_cells": self.sanitized_cells,
            "empty_cells": self.empty_cells,
            "enriched_from": self.enriched_from,
            "enriched_matched_rows": self.enriched_matched_rows,
            "output_csv": self.output_csv,
            "output_meta": self.output_meta,
            "issues": [i.to_dict() for i in self.issues],
        }

    def format_text(self) -> str:
        lines = [
            f"Отчёт преобразования: {self.tool_name} (адаптер: {self.adapter_name})",
            f"Входной файл: {self.input_path}",
            f"Кодировка: {self.encoding} | Разделитель: {self.delimiter!r} | Часовой пояс: {self.timezone} -> UTC",
            f"Устройство: {self.device_id} | Шаг опроса: {self.step_s} с",
            (
                f"Строки: прочитано {self.raw_rows_read}, записано {self.rows_written}, "
                f"пропущено служебных {self.rows_skipped_non_data}, "
                f"ошибок времени {self.rows_skipped_bad_timestamp}, "
                f"дубликатов времени {self.rows_deduplicated_timestamp}"
            ),
        ]
        if self.enriched_from:
            lines.append(
                f"Обогащение GPU из {self.enriched_from}: сопоставлено строк {self.enriched_matched_rows}/{self.rows_written}"
            )
        lines.append("")
        lines.append("Сопоставленные поля:")
        for m in self.mappings:
            src_preview = (
                ", ".join(m.source_columns[:3]) + (f" (+{len(m.source_columns) - 3})" if len(m.source_columns) > 3 else "")
            )
            conv = f" [{m.unit_conversion}]" if m.unit_conversion else ""
            note = f" ({m.notes})" if m.notes else ""
            lines.append(f"  - {m.target_field}: {src_preview} -> {m.rule}{conv}{note}")
        lines.append(f"Отброшено столбцов: {len(self.dropped_columns)}")
        if self.missing_mandatory_fields:
            lines.append("Отсутствуют обязательные поля: " + ", ".join(self.missing_mandatory_fields))
        if self.ambiguous_columns:
            lines.append("Неоднозначные столбцы:")
            for field_name, cols in self.ambiguous_columns.items():
                lines.append(f"  - {field_name}: {', '.join(cols)}")
        if self.sanitized_cells:
            summary = ", ".join(f"{k}: {v}" for k, v in sorted(self.sanitized_cells.items()))
            lines.append(f"Очищено невозможных значений (заменены пустой ячейкой): {summary}")
        if self.issues:
            lines.append("Замечания и предупреждения:")
            for iss in self.issues[:25]:
                loc = f" [строка {iss.row_number}]" if iss.row_number else ""
                lines.append(f"  [{iss.severity.upper()}] {iss.code}{loc}: {iss.message}")
            if len(self.issues) > 25:
                lines.append(f"  ... и ещё {len(self.issues) - 25}")
        if self.output_csv:
            lines.append("")
            lines.append(f"Результат CSV:  {self.output_csv}")
        if self.output_meta:
            lines.append(f"Результат META: {self.output_meta}")
        return "\n".join(lines)


@dataclass(slots=True)
class ConversionResult:
    csv_path: Path
    meta_path: Path
    report_path: Path | None
    report: ConversionReport
    rows_written: int
