"""Adapter for NVIDIA-SMI CSV logs (`nvidia-smi --query-gpu=... --format=csv -l 1`).

Supports both standalone conversion (with `--allow-partial`) and GPU enrichment
of another telemetry source (e.g., Glances) via `--enrich-gpu`.
"""
from __future__ import annotations

import csv
import datetime as dt
from typing import Iterator

from telemetry_importer.adapters.base import BaseAdapter, ParseStats, RawTable
from telemetry_importer.models import AdapterMetadata, ColumnMapping, Issue, MappingPlan, ParsedRow, PipelineConfig
from telemetry_importer.parsing import extract_unit_from_header, normalize_unit, parse_number, parse_timestamp_to_utc
from telemetry_importer.schema import SPEC_BY_NAME


class NvidiaSmiAdapter(BaseAdapter):
    metadata = AdapterMetadata(
        name="nvidia_smi",
        display_name="NVIDIA-SMI CSV",
        supported_os=("Linux", "Windows"),
        description="Логи утилиты nvidia-smi (`nvidia-smi --query-gpu=... --format=csv -l 1`)",
    )

    def probe(self, table: RawTable) -> float:
        header = self._read_header(table)
        if not header:
            return 0.0
        low = [h.lower() for h in header]
        score = 0.0
        if any(h == "timestamp" for h in low):
            score += 0.2
        if any("temperature.gpu" in h for h in low):
            score += 0.35
        if any("utilization.gpu" in h or "power.draw" in h for h in low):
            score += 0.25
        if any("clocks.current.sm" in h or "clocks_event_reasons" in h or "clocks_throttle_reasons" in h for h in low):
            score += 0.2
        return min(1.0, score)

    def _read_header(self, table: RawTable) -> list[str]:
        for ln in table.lines[:5]:
            if ln.strip():
                return [c.strip() for c in next(csv.reader([ln], delimiter=table.delimiter))]
        return []

    def build_plan(self, table: RawTable, config: PipelineConfig) -> MappingPlan:
        header = self._read_header(table)
        if not header:
            raise ValueError("Файл nvidia-smi пуст или не содержит заголовка")

        issues: list[Issue] = []
        mappings: list[ColumnMapping] = []
        used: set[str] = set()
        ts_col: str | None = None
        power_limit_col: str | None = None
        gpu_name_col: str | None = None

        for col in header:
            low = col.lower()
            if low == "timestamp":
                ts_col = col
                used.add(col)
            elif low == "name":
                gpu_name_col = col
            elif low.startswith("temperature.gpu"):
                mappings.append(ColumnMapping("gpu_temp_c", [col], "direct"))
                used.add(col)
            elif low.startswith("power.draw"):
                mappings.append(ColumnMapping("gpu_power_w", [col], "direct"))
                used.add(col)
            elif low.startswith("power.limit") or low.startswith("enforced.power.limit"):
                power_limit_col = col
            elif low.startswith("utilization.gpu"):
                mappings.append(ColumnMapping("gpu_util_pct", [col], "direct"))
                used.add(col)
            elif low.startswith("clocks.current.sm"):
                mappings.append(ColumnMapping("gpu_clock_mhz", [col], "direct"))
                used.add(col)
            elif low.startswith("clocks_event_reasons.active") or low.startswith("clocks_throttle_reasons.active"):
                mappings.append(ColumnMapping(
                    "gpu_throttle_reasons",
                    [col],
                    "hex_bitmask",
                    notes="битовая маска NVML ClocksEventReasons",
                ))
                used.add(col)

        if not ts_col:
            issues.append(Issue("error", "MISSING_TIMESTAMP", "В логе nvidia-smi отсутствует столбец timestamp"))

        # Peek at first data rows for GPU name and power limit
        detected_limit = config.gpu_power_limit_w
        detected_gpu_name = None
        col_idx = {name: i for i, name in enumerate(header)}
        reader = csv.reader(table.lines[1:15], delimiter=table.delimiter)
        for row in reader:
            if not any(c.strip() for c in row):
                continue
            if gpu_name_col and detected_gpu_name is None:
                gi = col_idx[gpu_name_col]
                if gi < len(row) and row[gi].strip():
                    detected_gpu_name = row[gi].strip()
            if power_limit_col and detected_limit is None:
                pi = col_idx[power_limit_col]
                if pi < len(row):
                    try:
                        val, unit = parse_number(row[pi])
                        if val is not None and val > 0:
                            val, _ = normalize_unit(val, unit or extract_unit_from_header(power_limit_col), "Вт")
                            detected_limit = val
                    except ValueError:
                        pass

        if power_limit_col and detected_limit is None:
            issues.append(Issue(
                "info",
                "GPU_POWER_LIMIT_NA",
                f"Столбец '{power_limit_col}' вернул [N/A] (типично для мобильных GPU). "
                "Для отсечения аномальных всплесков мощности (> 1.5 x лимит) можно задать --gpu-power-limit.",
                column=power_limit_col,
            ))

        dropped = [c for c in header if c not in used]
        return MappingPlan(
            adapter_name=self.metadata.name,
            tool_name="NVIDIA-SMI",
            tool_version=config.tool_version,
            encoding=table.encoding,
            delimiter=table.delimiter,
            timestamp_columns=[ts_col] if ts_col else [],
            mappings=mappings,
            dropped_columns=dropped,
            detected_gpu_power_limit_w=detected_limit,
            issues=issues,
            extra_meta={"gpu_name": detected_gpu_name},
        )

    def iter_rows(
        self,
        table: RawTable,
        plan: MappingPlan,
        tz: dt.tzinfo,
        config: PipelineConfig,
        stats: ParseStats,
    ) -> Iterator[ParsedRow]:
        reader = csv.reader(table.lines, delimiter=table.delimiter)
        header: list[str] | None = None
        col_idx: dict[str, int] = {}
        ts_i: int | None = None

        for ln_num, row in enumerate(reader, start=1):
            if not any(cell.strip() for cell in row):
                stats.rows_skipped_non_data += 1
                continue
            if header is None:
                header = [c.strip() for c in row]
                col_idx = {name: i for i, name in enumerate(header)}
                ts_i = col_idx.get(plan.timestamp_columns[0]) if plan.timestamp_columns else None
                continue
            if row[0].strip().lower() == "timestamp":
                stats.rows_skipped_non_data += 1
                continue

            stats.raw_rows_read += 1
            if ts_i is None or ts_i >= len(row):
                stats.rows_skipped_bad_timestamp += 1
                continue
            try:
                ts_utc = parse_timestamp_to_utc(combined=row[ts_i], tz=tz)
            except ValueError as exc:
                stats.rows_skipped_bad_timestamp += 1
                stats.issues.append(Issue("warning", "BAD_TIMESTAMP", str(exc), row_number=ln_num))
                continue

            values: dict[str, float | int | None] = {}
            for m in plan.mappings:
                cname = m.source_columns[0]
                idx = col_idx[cname]
                if idx >= len(row):
                    values[m.target_field] = None
                    continue
                try:
                    v, inline_u = parse_number(row[idx])
                except ValueError as exc:
                    stats.issues.append(Issue("warning", "PARSE_ERROR", str(exc), row_number=ln_num, column=cname))
                    values[m.target_field] = None
                    continue
                if v is None:
                    values[m.target_field] = None
                    continue
                target_unit = SPEC_BY_NAME[m.target_field].unit
                if target_unit:
                    header_u = extract_unit_from_header(cname)
                    v, conv = normalize_unit(v, inline_u or header_u, target_unit)
                    if conv and not m.unit_conversion:
                        m.unit_conversion = conv
                values[m.target_field] = int(round(v)) if SPEC_BY_NAME[m.target_field].kind == "int" else v

            yield ParsedRow(timestamp_utc=ts_utc, values=values, raw_row_number=ln_num)
