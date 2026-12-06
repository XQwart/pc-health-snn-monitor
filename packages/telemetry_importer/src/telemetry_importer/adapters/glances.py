"""Adapter for Glances CSV logs (`glances --export csv`).

Cross-platform (Linux / Windows / macOS). Real Glances 4.x exports wide CSV files
with columns like ``timestamp``, ``cpu.idle``, ``mem.free``, ``mem.total``,
``sensors.Core 0.value`` .. ``sensors.Core N.value``, ``gpu.<id>.temperature``, etc.
"""
from __future__ import annotations

import csv
import datetime as dt
import re
from typing import Iterator

from telemetry_importer.adapters.base import BaseAdapter, ParseStats, RawTable
from telemetry_importer.models import AdapterMetadata, ColumnMapping, Issue, MappingPlan, ParsedRow, PipelineConfig
from telemetry_importer.parsing import normalize_unit, parse_number, parse_timestamp_to_utc

_CORE_SENSOR_RE = re.compile(r"^sensors\.Core\s+(\d+)\.value$", re.IGNORECASE)
_AMD_CPU_SENSOR_RE = re.compile(r"^sensors\.(?:Tctl|Tdie|k10temp.*)\.value$", re.IGNORECASE)
_PKG_SENSOR_RE = re.compile(r"^sensors\.Package id\s*\d+\.value$", re.IGNORECASE)
_GPU_TEMP_RE = re.compile(r"^gpu\.([^.]+)\.temperature$", re.IGNORECASE)
_GPU_UTIL_RE = re.compile(r"^gpu\.([^.]+)\.proc$", re.IGNORECASE)


class GlancesAdapter(BaseAdapter):
    metadata = AdapterMetadata(
        name="glances",
        display_name="Glances CSV",
        supported_os=("Linux", "Windows", "macOS"),
        description="Логи утилиты Glances, записанные командой `glances --export csv --export-csv-file ...`",
    )

    def probe(self, table: RawTable) -> float:
        header = self._read_header(table)
        if not header:
            return 0.0
        col_set = set(header)
        score = 0.0
        if "timestamp" in col_set:
            score += 0.25
        if any(c in col_set for c in ("cpu.total", "cpu.idle", "cpu.user")):
            score += 0.35
        if any(c in col_set for c in ("mem.total", "mem.free", "mem.percent")):
            score += 0.25
        if any(c.startswith("sensors.") or c.startswith("percpu.") for c in header):
            score += 0.15
        return min(1.0, score)

    def _read_header(self, table: RawTable) -> list[str]:
        for ln in table.lines[:5]:
            if ln.strip():
                return [c.strip() for c in next(csv.reader([ln], delimiter=table.delimiter))]
        return []

    def build_plan(self, table: RawTable, config: PipelineConfig) -> MappingPlan:
        header = self._read_header(table)
        if not header:
            raise ValueError("Файл Glances пуст или не содержит заголовка")
        col_idx = {name: i for i, name in enumerate(header)}
        issues: list[Issue] = []
        mappings: list[ColumnMapping] = []
        used: set[str] = set()

        ts_col = "timestamp" if "timestamp" in col_idx else None
        if not ts_col:
            issues.append(Issue("error", "MISSING_TIMESTAMP", "Не найден столбец timestamp в логе Glances"))
        else:
            used.add(ts_col)

        # 1. CPU temperature: individual cores preferred
        core_cols = sorted(
            [c for c in header if _CORE_SENSOR_RE.match(c)],
            key=lambda c: int(_CORE_SENSOR_RE.match(c).group(1)),  # type: ignore[union-attr]
        )
        amd_cols = [c for c in header if _AMD_CPU_SENSOR_RE.match(c)]
        pkg_cols = [c for c in header if _PKG_SENSOR_RE.match(c)]

        if core_cols:
            mappings.append(ColumnMapping(
                target_field="cpu_temp_c",
                source_columns=core_cols,
                rule="mean",
                notes=f"среднее по {len(core_cols)} датчикам ядер Core N",
            ))
            mappings.append(ColumnMapping(
                target_field="cpu_temp_max_c",
                source_columns=core_cols,
                rule="max",
                notes=f"максимум по {len(core_cols)} датчикам ядер Core N",
            ))
            used.update(core_cols)
        elif amd_cols:
            mappings.append(ColumnMapping(
                target_field="cpu_temp_c",
                source_columns=[amd_cols[0]],
                rule="direct",
                notes="датчик AMD k10temp/Tctl (поядерные датчики отсутствуют)",
            ))
            mappings.append(ColumnMapping(
                target_field="cpu_temp_max_c",
                source_columns=[amd_cols[0]],
                rule="direct",
                notes="совпадает с Tctl (поядерные датчики отсутствуют)",
            ))
            used.add(amd_cols[0])
        elif pkg_cols:
            if config.allow_package_temp_fallback:
                mappings.append(ColumnMapping(
                    target_field="cpu_temp_c",
                    source_columns=[pkg_cols[0]],
                    rule="package_fallback",
                    notes="ВНИМАНИЕ: использован CPU Package вместо среднего по ядрам (--allow-package-temp-fallback)",
                ))
                used.add(pkg_cols[0])
                issues.append(Issue(
                    "warning",
                    "CPU_PACKAGE_FALLBACK",
                    f"Поядерные датчики Core N не найдены, использован '{pkg_cols[0]}' по флагу --allow-package-temp-fallback",
                    column=pkg_cols[0],
                ))
            else:
                issues.append(Issue(
                    "error",
                    "NO_CORE_TEMPS",
                    f"Найдена только температура корпуса '{pkg_cols[0]}', без отдельных ядер Core N. "
                    "В едином формате cpu_temp_c - это среднее по ядрам; если нужен fallback на Package, укажите --allow-package-temp-fallback.",
                    column=pkg_cols[0],
                ))
        else:
            issues.append(Issue("warning", "MISSING_CPU_TEMP", "Не найдены датчики температуры CPU (sensors.Core N.value)"))

        # 2. CPU utilization: prefer 100 - cpu.idle (matches M100 and linux_record.py)
        if "cpu.idle" in col_idx:
            mappings.append(ColumnMapping(
                target_field="cpu_util_pct",
                source_columns=["cpu.idle"],
                rule="100 - cpu.idle",
                notes="совпадает по формуле с M100 (100 - cpu_idle) и linux_record.py",
            ))
            used.add("cpu.idle")
        elif "cpu.total" in col_idx:
            mappings.append(ColumnMapping(
                target_field="cpu_util_pct",
                source_columns=["cpu.total"],
                rule="direct",
                notes="cpu.idle отсутствует, использован cpu.total",
            ))
            used.add("cpu.total")

        # 3. Memory utilization: prefer 100 * (1 - mem.free / mem.total) to match M100 & unified_format.py
        if "mem.free" in col_idx and "mem.total" in col_idx:
            mappings.append(ColumnMapping(
                target_field="mem_used_pct",
                source_columns=["mem.free", "mem.total"],
                rule="100 * (1 - mem.free / mem.total)",
                notes="совпадает по формуле с M100 и linux_record.py (включая кэш ОС; mem.percent не используется)",
            ))
            used.update(["mem.free", "mem.total"])
        elif "mem.percent" in col_idx:
            mappings.append(ColumnMapping(
                target_field="mem_used_pct",
                source_columns=["mem.percent"],
                rule="direct",
                notes="ВНИМАНИЕ: mem.free/mem.total отсутствуют, использован mem.percent (от доступной памяти)",
            ))
            used.add("mem.percent")
            issues.append(Issue(
                "warning",
                "MEM_FORMULA_DIFF",
                "Использован mem.percent вместо 100*(1-free/total): значение не включает файловый кэш ОС",
                column="mem.percent",
            ))

        # 4. Optional GPU: pick discrete nvidia GPU first, otherwise by gpu_index
        gpu_ids = self._discover_gpus(header)
        ambiguous: dict[str, list[str]] = {}
        if gpu_ids:
            if len(gpu_ids) > 1:
                ambiguous["gpu"] = [f"gpu.{gid}" for gid in gpu_ids]
                issues.append(Issue(
                    "info",
                    "MULTIPLE_GPUS",
                    f"Обнаружено несколько GPU ({', '.join(gpu_ids)}); выбрана #{config.gpu_index} (приоритет NVIDIA, если не указано иначе)",
                ))
            selected_gid = self._select_gpu(gpu_ids, config.gpu_index)
            if selected_gid:
                temp_col = f"gpu.{selected_gid}.temperature"
                util_col = f"gpu.{selected_gid}.proc"
                if temp_col in col_idx:
                    mappings.append(ColumnMapping(
                        target_field="gpu_temp_c",
                        source_columns=[temp_col],
                        rule="direct",
                        notes=f"GPU {selected_gid}",
                    ))
                    used.add(temp_col)
                if util_col in col_idx:
                    mappings.append(ColumnMapping(
                        target_field="gpu_util_pct",
                        source_columns=[util_col],
                        rule="direct",
                        notes=f"GPU {selected_gid}",
                    ))
                    used.add(util_col)
                if selected_gid.lower().startswith("intel"):
                    issues.append(Issue(
                        "info",
                        "IGPU_ONLY_IN_GLANCES",
                        "В логе Glances присутствует только встроенная графика Intel (температура обычно пуста). "
                        "Для показателей NVIDIA можно подключить --enrich-gpu с логом nvidia-smi.",
                    ))

        # Detect unit columns for Core sensors (usually 'C' or 'F')
        temp_unit_cols = [c.replace(".value", ".unit") for c in core_cols if c.replace(".value", ".unit") in col_idx]
        dropped = [c for c in header if c not in used]

        return MappingPlan(
            adapter_name=self.metadata.name,
            tool_name="Glances",
            tool_version=config.tool_version,
            encoding=table.encoding,
            delimiter=table.delimiter,
            timestamp_columns=[ts_col] if ts_col else [],
            mappings=mappings,
            dropped_columns=dropped,
            ambiguous_columns=ambiguous,
            issues=issues,
            extra_meta={"temp_unit_cols": temp_unit_cols},
        )

    def _discover_gpus(self, header: list[str]) -> list[str]:
        seen: list[str] = []
        for col in header:
            for pat in (_GPU_TEMP_RE, _GPU_UTIL_RE):
                m = pat.match(col)
                if m and m.group(1) not in seen:
                    seen.append(m.group(1))
        return seen

    def _select_gpu(self, gpu_ids: list[str], gpu_index: int) -> str | None:
        nvidia = [g for g in gpu_ids if "nvidia" in g.lower()]
        ordered = nvidia + [g for g in gpu_ids if g not in nvidia]
        if 0 <= gpu_index < len(ordered):
            return ordered[gpu_index]
        return ordered[0] if ordered else None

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
        for ln_num, row in enumerate(reader, start=1):
            if not any(cell.strip() for cell in row):
                stats.rows_skipped_non_data += 1
                continue
            if header is None:
                header = [c.strip() for c in row]
                col_idx = {name: i for i, name in enumerate(header)}
                ts_i = col_idx.get(plan.timestamp_columns[0]) if plan.timestamp_columns else None
                unit_cols = plan.extra_meta.get("temp_unit_cols", [])
                unit_indices = [col_idx[u] for u in unit_cols if u in col_idx]
                continue

            # Skip repeated header row if Glances appended to an existing CSV
            if row[0].strip() == "timestamp":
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

            temp_unit_hint = None
            for ui in unit_indices:
                if ui < len(row) and row[ui].strip():
                    temp_unit_hint = row[ui].strip()
                    break

            values: dict[str, float | int | None] = {}
            for m in plan.mappings:
                val = self._eval_mapping(m, row, col_idx, temp_unit_hint, ln_num, stats)
                values[m.target_field] = val

            yield ParsedRow(timestamp_utc=ts_utc, values=values, raw_row_number=ln_num)

    def _eval_mapping(
        self,
        m: ColumnMapping,
        row: list[str],
        col_idx: dict[str, int],
        temp_unit_hint: str | None,
        row_num: int,
        stats: ParseStats,
    ) -> float | None:
        if m.rule in ("mean", "max"):
            nums: list[float] = []
            for cname in m.source_columns:
                idx = col_idx.get(cname)
                if idx is None or idx >= len(row):
                    continue
                try:
                    v, inline_u = parse_number(row[idx])
                except ValueError as exc:
                    stats.issues.append(Issue("warning", "PARSE_ERROR", str(exc), row_number=row_num, column=cname))
                    continue
                if v is not None:
                    v, conv = normalize_unit(v, inline_u or temp_unit_hint, "°C")
                    if conv and not m.unit_conversion:
                        m.unit_conversion = conv
                    nums.append(v)
            if not nums:
                return None
            return (sum(nums) / len(nums)) if m.rule == "mean" else max(nums)

        if m.rule == "100 - cpu.idle":
            idx = col_idx[m.source_columns[0]]
            if idx >= len(row):
                return None
            try:
                v, _ = parse_number(row[idx])
            except ValueError:
                return None
            return (100.0 - v) if v is not None else None

        if m.rule == "100 * (1 - mem.free / mem.total)":
            i_free = col_idx[m.source_columns[0]]
            i_tot = col_idx[m.source_columns[1]]
            if i_free >= len(row) or i_tot >= len(row):
                return None
            try:
                v_free, _ = parse_number(row[i_free])
                v_tot, _ = parse_number(row[i_tot])
            except ValueError:
                return None
            if v_free is None or v_tot is None or v_tot <= 0:
                return None
            return 100.0 * (1.0 - v_free / v_tot)

        # Direct or package_fallback
        idx = col_idx[m.source_columns[0]]
        if idx >= len(row):
            return None
        try:
            v, inline_u = parse_number(row[idx])
        except ValueError as exc:
            stats.issues.append(Issue("warning", "PARSE_ERROR", str(exc), row_number=row_num, column=m.source_columns[0]))
            return None
        if v is None:
            return None
        if m.target_field.endswith("_c"):
            v, conv = normalize_unit(v, inline_u or temp_unit_hint, "°C")
            if conv and not m.unit_conversion:
                m.unit_conversion = conv
        return v
