"""Composable telemetry import pipeline: Decode -> Adapt -> Enrich -> Sanitize -> Validate -> Write."""
from __future__ import annotations

import datetime as dt
from collections import Counter
from pathlib import Path
from typing import Any

import telemetry_importer.adapters  # noqa: F401  (ensures built-in adapters are registered)
from telemetry_importer.adapters.base import BaseAdapter, ParseStats, RawTable
from telemetry_importer.models import (
    ColumnMapping,
    ConversionReport,
    ConversionResult,
    Issue,
    MappingPlan,
    ParsedRow,
    PipelineConfig,
)
from telemetry_importer.parsing import decode_bytes, detect_delimiter, infer_step_seconds, resolve_timezone
from telemetry_importer.registry import AdapterRegistry, default_registry
from telemetry_importer.schema import (
    FEATURE_FIELDS,
    MANDATORY_FIELDS,
    SPEC_BY_NAME,
    is_in_valid_range,
    validate_device_id,
    validate_stage,
)
from telemetry_importer.writer import (
    build_meta_dict,
    build_output_stem,
    write_meta_json,
    write_report_json,
    write_unified_csv,
)


class ConversionError(RuntimeError):
    """Raised when conversion cannot produce a valid Unified Format v1.0 dataset."""

    def __init__(self, message: str, *, report: ConversionReport | None = None) -> None:
        super().__init__(message)
        self.report = report


def load_raw_table(path: Path) -> RawTable:
    if not path.exists():
        raise FileNotFoundError(f"Входной файл не найден: {path}")
    raw = path.read_bytes()
    if not raw.strip():
        raise ValueError(f"Входной файл пуст: {path}")
    text, encoding = decode_bytes(raw)
    lines = text.splitlines()
    delimiter = detect_delimiter(lines)
    return RawTable(lines=lines, encoding=encoding, delimiter=delimiter)


def resolve_adapter(table: RawTable, source: str, registry: AdapterRegistry) -> BaseAdapter:
    if source.strip().lower() == "auto":
        adapter, _ = registry.auto_detect(table)
        return adapter
    return registry.get(source)


def inspect_file(
    input_path: Path,
    *,
    source: str = "auto",
    config: PipelineConfig | None = None,
    registry: AdapterRegistry = default_registry,
) -> MappingPlan:
    """Inspect a log file without writing output and return its full MappingPlan."""
    cfg = config or PipelineConfig(source=source)
    table = load_raw_table(input_path)
    adapter = resolve_adapter(table, source if source != "auto" else cfg.source, registry)
    return adapter.build_plan(table, cfg)


def _merge_same_second_rows(rows: list[ParsedRow]) -> tuple[list[ParsedRow], int, int]:
    """Ensure strictly increasing UTC timestamps; aggregate duplicate whole seconds."""
    if not rows:
        return [], 0, 0
    out_of_order = 0
    for a, b in zip(rows, rows[1:]):
        if b.timestamp_utc < a.timestamp_utc:
            out_of_order += 1
    ordered = sorted(rows, key=lambda r: (r.timestamp_utc, r.raw_row_number)) if out_of_order else rows

    grouped: list[ParsedRow] = []
    deduped = 0
    i = 0
    n = len(ordered)
    while i < n:
        ts = ordered[i].timestamp_utc
        j = i + 1
        while j < n and ordered[j].timestamp_utc == ts:
            j += 1
        if j - i == 1:
            grouped.append(ordered[i])
        else:
            deduped += (j - i - 1)
            merged_vals: dict[str, float | int | None] = {}
            for f in FEATURE_FIELDS:
                vals = [ordered[k].values.get(f) for k in range(i, j) if ordered[k].values.get(f) is not None]
                if not vals:
                    merged_vals[f] = None
                elif SPEC_BY_NAME[f].minute_agg == "sum":
                    merged_vals[f] = int(sum(vals))
                elif SPEC_BY_NAME[f].minute_agg == "or":
                    acc = 0
                    for v in vals:
                        acc |= int(v)
                    merged_vals[f] = acc
                else:
                    avg = sum(float(v) for v in vals) / len(vals)
                    merged_vals[f] = int(round(avg)) if SPEC_BY_NAME[f].kind == "int" else avg
            grouped.append(ParsedRow(timestamp_utc=ts, values=merged_vals, raw_row_number=ordered[i].raw_row_number))
        i = j
    return grouped, deduped, out_of_order


def _enrich_with_gpu(
    primary_rows: list[ParsedRow],
    gpu_rows: list[ParsedRow],
    tolerance_s: int,
) -> tuple[int, list[str]]:
    """Enrich primary rows with GPU fields from a secondary stream by nearest UTC timestamp."""
    if not primary_rows or not gpu_rows:
        return 0, []
    gpu_fields = ("gpu_temp_c", "gpu_power_w", "gpu_util_pct", "gpu_clock_mhz", "gpu_throttle_reasons")
    matched = 0
    added_fields: set[str] = set()
    g_idx = 0
    g_len = len(gpu_rows)

    for row in primary_rows:
        ts = row.timestamp_utc
        while g_idx + 1 < g_len and abs((gpu_rows[g_idx + 1].timestamp_utc - ts).total_seconds()) <= abs(
            (gpu_rows[g_idx].timestamp_utc - ts).total_seconds()
        ):
            g_idx += 1
        delta = abs((gpu_rows[g_idx].timestamp_utc - ts).total_seconds())
        if delta <= tolerance_s:
            matched += 1
            for f in gpu_fields:
                gval = gpu_rows[g_idx].values.get(f)
                if gval is not None:
                    row.values[f] = gval
                    added_fields.add(f)

    return matched, sorted(added_fields)


def _sanitize_rows(
    rows: list[ParsedRow],
    gpu_power_limit_w: float | None,
    issues: list[Issue],
) -> tuple[dict[str, int], dict[str, int]]:
    """Replace impossible/out-of-range values with None (empty cell) and tally stats."""
    sanitized: Counter[str] = Counter()
    empty: Counter[str] = Counter()
    logged_per_field: Counter[str] = Counter()

    for r in rows:
        for f in FEATURE_FIELDS:
            val = r.values.get(f)
            if val is None:
                empty[f] += 1
                continue
            ok, reason = is_in_valid_range(f, val, gpu_power_limit_w=gpu_power_limit_w)
            if not ok:
                r.values[f] = None
                sanitized[f] += 1
                empty[f] += 1
                if logged_per_field[f] < 3:
                    issues.append(Issue("warning", "VALUE_SANITIZED", f"{f}: {reason}", row_number=r.raw_row_number, column=f))
                    logged_per_field[f] += 1
    return dict(sanitized), dict(empty)


class TelemetryPipeline:
    """Modular, reusable conversion pipeline from third-party CSV logs to Unified Format v1.0."""

    def __init__(self, registry: AdapterRegistry = default_registry) -> None:
        self.registry = registry

    def run(self, input_path: Path, config: PipelineConfig) -> ConversionResult:
        device_id = validate_device_id(config.device_id, source="pc")
        stage = validate_stage(config.stage)
        tz = resolve_timezone(config.timezone)

        # Stage 1: Load & decode raw CSV
        table = load_raw_table(input_path)

        # Stage 2: Resolve adapter & build auditable mapping plan
        adapter = resolve_adapter(table, config.source, self.registry)
        plan = adapter.build_plan(table, config)
        issues: list[Issue] = list(plan.issues)

        # Fail fast if adapter detected blocking errors (e.g. missing timestamp or CPU Package ambiguity)
        fatal_plan_errors = [i for i in issues if i.severity == "error"]
        if fatal_plan_errors and not config.allow_partial:
            err_msg = "; ".join(i.message for i in fatal_plan_errors)
            raise ConversionError(f"Ошибка сопоставления столбцов: {err_msg}")

        # Stage 3: Stream-parse rows
        stats = ParseStats()
        parsed_rows = list(adapter.iter_rows(table, plan, tz, config, stats))
        issues.extend(stats.issues or [])

        # Stage 4: Sort/deduplicate timestamps to guarantee strict monotonicity
        rows, deduped, out_of_order = _merge_same_second_rows(parsed_rows)
        if out_of_order:
            issues.append(Issue(
                "warning",
                "OUT_OF_ORDER_TIMESTAMPS",
                f"Обнаружено {out_of_order} нарушений порядка времени; строки отсортированы по UTC",
            ))
        if deduped:
            issues.append(Issue(
                "info",
                "DEDUPLICATED_TIMESTAMPS",
                f"Объединено {deduped} строк с одинаковой секундой UTC (усреднение показаний)",
            ))

        # Stage 5: Optional secondary GPU stream enrichment (e.g. Glances + NVIDIA-SMI)
        enriched_from: str | None = None
        enriched_matched = 0
        gpu_power_limit = config.gpu_power_limit_w or plan.detected_gpu_power_limit_w
        extra_meta: dict[str, Any] = dict(plan.extra_meta)
        all_mappings: list[ColumnMapping] = list(plan.mappings)

        if config.enrich_gpu_path is not None:
            gpu_table = load_raw_table(config.enrich_gpu_path)
            gpu_adapter = resolve_adapter(gpu_table, config.enrich_gpu_source, self.registry)
            gpu_plan = gpu_adapter.build_plan(gpu_table, config)
            gpu_stats = ParseStats()
            gpu_parsed = list(gpu_adapter.iter_rows(gpu_table, gpu_plan, tz, config, gpu_stats))
            gpu_rows, _, _ = _merge_same_second_rows(gpu_parsed)
            enriched_matched, added_gpu_fields = _enrich_with_gpu(rows, gpu_rows, config.merge_tolerance_s)
            enriched_from = f"{gpu_plan.tool_name} ({config.enrich_gpu_path.name})"
            if gpu_power_limit is None:
                gpu_power_limit = gpu_plan.detected_gpu_power_limit_w
            if gpu_plan.extra_meta.get("gpu_name"):
                extra_meta["gpu_name"] = gpu_plan.extra_meta["gpu_name"]
            # Merge GPU mappings into report (overriding empty iGPU mappings if replaced)
            added_set = set(added_gpu_fields)
            all_mappings = [m for m in all_mappings if m.target_field not in added_set]
            for gm in gpu_plan.mappings:
                if gm.target_field in added_set:
                    gm.notes = (gm.notes + "; " if gm.notes else "") + f"обогащено из {gpu_plan.tool_name}"
                    all_mappings.append(gm)
            issues.extend(gpu_plan.issues)

        # Stage 6: Sanitize impossible/out-of-range values & compute availability
        sanitized_cells, empty_cells = _sanitize_rows(rows, gpu_power_limit, issues)
        fields_available = [f for f in FEATURE_FIELDS if any(r.values.get(f) is not None for r in rows)]
        missing_mandatory = [f for f in MANDATORY_FIELDS if f not in fields_available]

        # Infer sampling step (compatible with unified_format.py)
        step_s = infer_step_seconds([r.timestamp_utc for r in rows])
        if step_s == 60 and any(r.timestamp_utc.second != 0 for r in rows):
            # unified_format.py requires seconds == 00 when step_s == 60
            issues.append(Issue(
                "info",
                "STEP_UNALIGNED_60S",
                "Шаг близок к 60 с, но секунды не выровнены на :00; сохранён step_s=1 (исходный шаг без округления).",
            ))
            step_s = 1

        report = ConversionReport(
            input_path=str(input_path),
            adapter_name=plan.adapter_name,
            tool_name=plan.tool_name,
            tool_version=plan.tool_version,
            device_id=device_id,
            timezone=config.timezone,
            encoding=plan.encoding,
            delimiter=plan.delimiter,
            step_s=step_s,
            raw_rows_read=stats.raw_rows_read,
            rows_written=len(rows),
            rows_skipped_non_data=stats.rows_skipped_non_data,
            rows_skipped_bad_timestamp=stats.rows_skipped_bad_timestamp,
            rows_deduplicated_timestamp=deduped,
            fields_available=fields_available,
            missing_mandatory_fields=missing_mandatory,
            mappings=all_mappings,
            dropped_columns=plan.dropped_columns,
            ambiguous_columns=plan.ambiguous_columns,
            sanitized_cells=sanitized_cells,
            empty_cells=empty_cells,
            issues=issues,
            enriched_from=enriched_from,
            enriched_matched_rows=enriched_matched,
        )

        if not rows:
            raise ConversionError(
                "После разбора не осталось ни одной корректной строки данных (проверьте формат даты/времени и разделитель).",
                report=report,
            )

        if missing_mandatory and not config.allow_partial:
            raise ConversionError(
                f"Отсутствуют обязательные поля единого формата: {', '.join(missing_mandatory)}. "
                "Проверьте настройки логирования программы (или передайте --allow-partial для частичного экспорта).",
                report=report,
            )

        # Stage 7: Write atomic CSV + .meta.json + optional .report.json
        out_dir = config.out_dir or input_path.parent
        stem = build_output_stem(device_id, rows[0])
        csv_path = out_dir / f"{stem}.csv"
        meta_path = out_dir / f"{stem}.meta.json"
        report_path = (out_dir / f"{stem}.report.json") if config.write_report_json else None

        report.output_csv = str(csv_path)
        report.output_meta = str(meta_path)

        write_unified_csv(csv_path, rows, device_id=device_id, stage=stage)
        meta = build_meta_dict(
            config=config,
            report=report,
            extra_meta=extra_meta,
            gpu_power_limit_w=gpu_power_limit,
        )
        write_meta_json(meta_path, meta)
        if report_path is not None:
            write_report_json(report_path, report)

        return ConversionResult(
            csv_path=csv_path,
            meta_path=meta_path,
            report_path=report_path,
            report=report,
            rows_written=len(rows),
        )


def convert_file(input_path: str | Path, config: PipelineConfig) -> ConversionResult:
    """Convenience entry point to convert a single third-party log file."""
    return TelemetryPipeline().run(Path(input_path), config)
