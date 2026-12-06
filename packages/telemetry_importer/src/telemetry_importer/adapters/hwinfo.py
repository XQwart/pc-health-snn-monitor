"""Adapter for HWiNFO64 CSV sensor logs (Windows, EN/RU).

Handles real-world HWiNFO64 CSV specifics:
- Separate ``Date`` and ``Time`` columns (with milliseconds, e.g. ``31.1.2026,14:30:12.450``);
- Units in square brackets inside headers (``[°C]``, ``[°F]``, ``[%]``, ``[W]``, ``[MHz]``, ``[GHz]``);
- Individual core temperatures (``Core #0``, ``P-core 0``, ``E-core 0``, ``Ядро #0``)
  averaged into ``cpu_temp_c`` and maximized into ``cpu_temp_max_c``;
- Explicit guard against silently equating ``CPU Package`` to core average;
- Multi-GPU column selection via ``config.gpu_index`` with ambiguity reporting;
- Repeated header rows on appended sessions and trailing Average/Min/Max summary rows;
- Decimal comma and CP1252/CP1251/UTF-8-SIG encodings.
"""
from __future__ import annotations

import csv
import datetime as dt
import re
from typing import Iterator

from telemetry_importer.adapters.base import BaseAdapter, ParseStats, RawTable
from telemetry_importer.models import AdapterMetadata, ColumnMapping, Issue, MappingPlan, ParsedRow, PipelineConfig
from telemetry_importer.parsing import extract_unit_from_header, normalize_unit, parse_number, parse_timestamp_to_utc
from telemetry_importer.schema import SPEC_BY_NAME

_CORE_TEMP_RE = re.compile(
    r"^(?:(?:cpu\s+)?(?:core|p-core|e-core|ядро)\s*#?\d+(?:\s*\([^)]*\))?(?:\s+temp(?:erature)?)?|cpu\s*#?\d+\s*/\s*(?:core|ядро)\s*#?\d+)\s*[\[(]\s*°?[cfk]\s*[\])]$",
    re.IGNORECASE,
)
_CORE_EXCLUDE_RE = re.compile(
    r"(distance|tjmax|throttl|limit|effective|clock|usage|load|power|vid|ratio|c[0-9]+)",
    re.IGNORECASE,
)
_CORE_AVG_TEMP_RE = re.compile(
    r"^(?:core\s+temperatures?\s*\(avg\)|core\s+average|средняя\s+температура\s+ядер)\s*[\[(]\s*°?[cfk]\s*[\])]$",
    re.IGNORECASE,
)
_CORE_MAX_TEMP_RE = re.compile(
    r"^(?:core\s+max|core\s+temperatures?\s*\(max\)|макс(?:имальная)?\s+температура\s+ядер)\s*[\[(]\s*°?[cfk]\s*[\])]$",
    re.IGNORECASE,
)
_PKG_TEMP_RE = re.compile(
    r"^(?:cpu\s+package|cpu\s*\(tctl/tdie\)|cpu\s+die\s*\(average\)|cpu\s+tctl/tdie|корпус\s+цп)\s*[\[(]\s*°?[cfk]\s*[\])]$",
    re.IGNORECASE,
)
_CPU_UTIL_RE = re.compile(r"^(?:total\s+cpu\s+usage|общая\s+загрузка\s+цп)\s*[\[(]\s*%\s*[\])]$", re.IGNORECASE)
_MEM_LOAD_RE = re.compile(r"^(?:physical\s+memory\s+load|загрузка\s+физической\s+памяти)\s*[\[(]\s*%\s*[\])]$", re.IGNORECASE)
_MEM_USED_RE = re.compile(r"^(?:physical\s+memory\s+used|используемая\s+физическая\s+память)\s*[\[(]\s*(?:mb|mib|gb|gib|мб|гб)\s*[\])]$", re.IGNORECASE)
_MEM_AVAIL_RE = re.compile(r"^(?:physical\s+memory\s+available|доступная\s+физическая\s+память)\s*[\[(]\s*(?:mb|mib|gb|gib|мб|гб)\s*[\])]$", re.IGNORECASE)
_GPU_TEMP_RE = re.compile(r"^gpu\s+(?:temperature|core\s+temperature|температура)\s*[\[(]\s*°?[cfk]\s*[\])]$", re.IGNORECASE)
_GPU_POWER_RE = re.compile(r"^gpu\s+(?:power|core\s+power|total\s+board\s+power|board\s+power|мощность)(?:\s*\([^)]*\))?\s*[\[(]\s*(?:[mk]?w|вт)\s*[\])]$", re.IGNORECASE)
_GPU_UTIL_RE = re.compile(r"^gpu\s+(?:core\s+load|d3d\s+usage|utilization|загрузка(?:\s+ядра)?)\s*[\[(]\s*%\s*[\])]$", re.IGNORECASE)
_GPU_CLOCK_RE = re.compile(r"^gpu\s+(?:clock|core\s+clock|effective\s+clock|частота)\s*[\[(]\s*(?:mhz|ghz|мгц|ггц)\s*[\])]$", re.IGNORECASE)
_CPU_POWER_RE = re.compile(r"^cpu\s+package\s+power\s*[\[(]\s*(?:[mk]?w|вт)\s*[\])]$", re.IGNORECASE)
_CPU_CLOCK_AVG_RE = re.compile(r"^(?:core\s+clocks\s*\(avg\)|average\s+effective\s+clock|средняя\s+частота\s+ядер)\s*[\[(]\s*(?:mhz|ghz|мгц|ггц)\s*[\])]$", re.IGNORECASE)
_CPU_CORE_CLOCK_RE = re.compile(r"^(?:core|p-core|e-core)\s*#?\d+\s+clock\s*[\[(]\s*(?:mhz|ghz|мгц|ггц)\s*[\])]$", re.IGNORECASE)
_CPU_THROTTLE_RE = re.compile(r"^(?:core\s+thermal\s+throttling|cpu\s+package\s+thermal\s+throttling)\b", re.IGNORECASE)
_SUMMARY_TOKENS = frozenset({"average", "minimum", "maximum", "среднее", "минимум", "максимум"})


def _to_mb(value: float, unit: str | None) -> float:
    if not unit:
        return value
    u = unit.strip().lower()
    if u in ("gb", "gib", "гб"):
        return value * 1024.0
    if u in ("kb", "kib", "кб"):
        return value / 1024.0
    return value


class HWiNFOAdapter(BaseAdapter):
    metadata = AdapterMetadata(
        name="hwinfo",
        display_name="HWiNFO64 CSV",
        supported_os=("Windows",),
        description="Журналы датчиков HWiNFO64 (Logging Start -> CSV, EN/RU)",
    )

    def probe(self, table: RawTable) -> float:
        header = self._read_header(table)
        if not header or len(header) < 3:
            return 0.0
        low = [h.lower() for h in header]
        score = 0.0
        if low[0] in ("date", "дата") and low[1] in ("time", "время"):
            score += 0.4
        bracket_units = sum(1 for h in header[2:] if re.search(r"\[[^\]]{1,12}\]\s*$", h))
        if bracket_units >= 2:
            score += 0.35
        if any("total cpu usage" in h or "physical memory" in h or "cpu package" in h or "distance to tjmax" in h for h in low):
            score += 0.25
        return min(1.0, score)

    def _read_header(self, table: RawTable) -> list[str]:
        for ln in table.lines[:5]:
            if ln.strip():
                cols = [c.strip() for c in next(csv.reader([ln], delimiter=table.delimiter))]
                while cols and cols[-1] == "":
                    cols.pop()
                return cols
        return []

    def _read_trailing_group_row(self, table: RawTable) -> list[str] | None:
        """Read HWiNFO64's trailing hardware-group row (',,System: ...,GPU [#1]: ...') if present."""
        for ln in reversed(table.lines[-5:]):
            if not ln.strip():
                continue
            row = [c.strip() for c in next(csv.reader([ln], delimiter=table.delimiter))]
            if len(row) >= 3 and not row[0] and not row[1] and any(row[2:]):
                return row
            break
        return None

    def build_plan(self, table: RawTable, config: PipelineConfig) -> MappingPlan:
        header = self._read_header(table)
        if not header:
            raise ValueError("Файл HWiNFO пуст или не содержит заголовка")

        # HWiNFO can contain duplicate column names (e.g., two GPUs both named "GPU Temperature [°C]").
        # Track column indices explicitly via indexed labels `col#occ` only when needed.
        issues: list[Issue] = []
        mappings: list[ColumnMapping] = []
        ambiguous: dict[str, list[str]] = {}
        used_indices: set[int] = set()

        date_idx: int | None = None
        time_idx: int | None = None
        for i, h in enumerate(header):
            hl = h.lower()
            if hl in ("date", "дата") and date_idx is None:
                date_idx = i
                used_indices.add(i)
            elif hl in ("time", "время") and time_idx is None:
                time_idx = i
                used_indices.add(i)

        if date_idx is None or time_idx is None:
            issues.append(Issue("error", "MISSING_TIMESTAMP", "Не найдены столбцы Date и Time в заголовке HWiNFO"))

        # 1. CPU core temperatures
        core_temp_indices = [
            i for i, h in enumerate(header)
            if _CORE_TEMP_RE.match(h) and not _CORE_EXCLUDE_RE.search(h)
        ]
        core_avg_indices = [i for i, h in enumerate(header) if _CORE_AVG_TEMP_RE.match(h)]
        core_max_indices = [i for i, h in enumerate(header) if _CORE_MAX_TEMP_RE.match(h)]
        pkg_temp_indices = [i for i, h in enumerate(header) if _PKG_TEMP_RE.match(h)]

        if core_temp_indices:
            core_names = [header[i] for i in core_temp_indices]
            mappings.append(ColumnMapping(
                "cpu_temp_c", core_names, "mean",
                notes=f"среднее по {len(core_temp_indices)} ядрам CPU",
            ))
            mappings.append(ColumnMapping(
                "cpu_temp_max_c", core_names, "max",
                notes=f"максимум по {len(core_temp_indices)} ядрам CPU",
            ))
            used_indices.update(core_temp_indices)
        elif core_avg_indices:
            mappings.append(ColumnMapping(
                "cpu_temp_c", [header[core_avg_indices[0]]], "direct",
                notes="встроенное среднее по ядрам HWiNFO (Core Temperatures avg)",
            ))
            used_indices.add(core_avg_indices[0])
            if core_max_indices:
                mappings.append(ColumnMapping(
                    "cpu_temp_max_c", [header[core_max_indices[0]]], "direct",
                    notes="максимум по ядрам HWiNFO (Core Max)",
                ))
                used_indices.add(core_max_indices[0])
        elif pkg_temp_indices:
            pkg_col = header[pkg_temp_indices[0]]
            if config.allow_package_temp_fallback:
                mappings.append(ColumnMapping(
                    "cpu_temp_c", [pkg_col], "package_fallback",
                    notes="ВНИМАНИЕ: использован CPU Package вместо среднего по ядрам (--allow-package-temp-fallback)",
                ))
                used_indices.add(pkg_temp_indices[0])
                issues.append(Issue(
                    "warning", "CPU_PACKAGE_FALLBACK",
                    f"Поядерные датчики не найдены, использован '{pkg_col}' по флагу --allow-package-temp-fallback",
                    column=pkg_col,
                ))
            else:
                issues.append(Issue(
                    "error", "NO_CORE_TEMPS",
                    f"Найден только датчик '{pkg_col}' без отдельных ядер. "
                    "Чтобы не подменять среднюю температуру ядер корпусной без ведома, преобразование остановлено; "
                    "добавьте ядра в лог HWiNFO или передайте --allow-package-temp-fallback.",
                    column=pkg_col,
                ))
        else:
            issues.append(Issue("warning", "MISSING_CPU_TEMP", "Не найдены датчики температуры CPU"))

        # 2. CPU utilization
        cpu_util_indices = [i for i, h in enumerate(header) if _CPU_UTIL_RE.match(h)]
        if cpu_util_indices:
            mappings.append(ColumnMapping("cpu_util_pct", [header[cpu_util_indices[0]]], "direct"))
            used_indices.add(cpu_util_indices[0])

        # 3. Memory utilization
        mem_used_indices = [i for i, h in enumerate(header) if _MEM_USED_RE.match(h)]
        mem_avail_indices = [i for i, h in enumerate(header) if _MEM_AVAIL_RE.match(h)]
        mem_load_indices = [i for i, h in enumerate(header) if _MEM_LOAD_RE.match(h)]
        if mem_used_indices and mem_avail_indices:
            u_col, a_col = header[mem_used_indices[0]], header[mem_avail_indices[0]]
            mappings.append(ColumnMapping(
                "mem_used_pct", [u_col, a_col], "100 * used / (used + available)",
                notes="физическая память Windows (без файлового кэша ОС)",
            ))
            used_indices.update([mem_used_indices[0], mem_avail_indices[0]])
        elif mem_load_indices:
            mappings.append(ColumnMapping(
                "mem_used_pct", [header[mem_load_indices[0]]], "direct",
                notes="Physical Memory Load (физическая память Windows, без файлового кэша ОС)",
            ))
            used_indices.add(mem_load_indices[0])

        # 4. Optional GPU metrics (support multi-GPU index selection + ambiguity logging)
        gpu_specs = [
            ("gpu_temp_c", _GPU_TEMP_RE),
            ("gpu_power_w", _GPU_POWER_RE),
            ("gpu_util_pct", _GPU_UTIL_RE),
            ("gpu_clock_mhz", _GPU_CLOCK_RE),
        ]
        chosen_indices: dict[str, list[int]] = {}
        if core_temp_indices:
            chosen_indices["cpu_temp_c"] = core_temp_indices
            chosen_indices["cpu_temp_max_c"] = core_temp_indices
        elif core_avg_indices:
            chosen_indices["cpu_temp_c"] = [core_avg_indices[0]]
            if core_max_indices:
                chosen_indices["cpu_temp_max_c"] = [core_max_indices[0]]
        elif pkg_temp_indices and config.allow_package_temp_fallback:
            chosen_indices["cpu_temp_c"] = [pkg_temp_indices[0]]
        if cpu_util_indices:
            chosen_indices["cpu_util_pct"] = [cpu_util_indices[0]]
        if mem_used_indices and mem_avail_indices:
            chosen_indices["mem_used_pct"] = [mem_used_indices[0], mem_avail_indices[0]]
        elif mem_load_indices:
            chosen_indices["mem_used_pct"] = [mem_load_indices[0]]

        for target, pattern in gpu_specs:
            matches = [i for i, h in enumerate(header) if pattern.match(h)]
            if not matches:
                continue
            if len(matches) > 1:
                ambiguous[target] = [f"{header[i]} (столбец {i + 1})" for i in matches]
                issues.append(Issue(
                    "warning", "AMBIGUOUS_GPU_COLUMN",
                    f"Найдено несколько столбцов для {target}: {', '.join(ambiguous[target])}. "
                    f"Выбран индекс --gpu-index={config.gpu_index}.",
                ))
            pick = matches[config.gpu_index] if 0 <= config.gpu_index < len(matches) else matches[0]
            mappings.append(ColumnMapping(target, [header[pick]], "direct", notes=f"столбец #{pick + 1}"))
            chosen_indices[target] = [pick]
            used_indices.add(pick)

        # 5. Optional CPU power, frequency, throttling
        cpu_pwr_indices = [i for i, h in enumerate(header) if _CPU_POWER_RE.match(h)]
        if cpu_pwr_indices:
            mappings.append(ColumnMapping("cpu_power_w", [header[cpu_pwr_indices[0]]], "direct"))
            chosen_indices["cpu_power_w"] = [cpu_pwr_indices[0]]
            used_indices.add(cpu_pwr_indices[0])

        cpu_clk_avg = [i for i, h in enumerate(header) if _CPU_CLOCK_AVG_RE.match(h)]
        cpu_clk_cores = [i for i, h in enumerate(header) if _CPU_CORE_CLOCK_RE.match(h)]
        if cpu_clk_avg:
            mappings.append(ColumnMapping("cpu_freq_mhz", [header[cpu_clk_avg[0]]], "direct"))
            chosen_indices["cpu_freq_mhz"] = [cpu_clk_avg[0]]
            used_indices.add(cpu_clk_avg[0])
        elif cpu_clk_cores:
            mappings.append(ColumnMapping("cpu_freq_mhz", [header[i] for i in cpu_clk_cores], "mean"))
            chosen_indices["cpu_freq_mhz"] = cpu_clk_cores
            used_indices.update(cpu_clk_cores)

        thr_indices = [i for i, h in enumerate(header) if _CPU_THROTTLE_RE.match(h)]
        if thr_indices:
            mappings.append(ColumnMapping(
                "cpu_throttle_cnt", [header[thr_indices[0]]], "bool_flag",
                notes="HWiNFO отдаёт Yes/No вместо счётчика событий (1 при Yes, 0 при No)",
            ))
            chosen_indices["cpu_throttle_cnt"] = [thr_indices[0]]
            used_indices.add(thr_indices[0])

        dropped = [h for i, h in enumerate(header) if i not in used_indices and h]
        ts_cols = [header[i] for i in (date_idx, time_idx) if i is not None]

        extra_meta: dict[str, object] = {
            "date_idx": date_idx,
            "time_idx": time_idx,
            "chosen_indices": chosen_indices,
            "header": header,
        }
        group_row = self._read_trailing_group_row(table)
        if group_row and "gpu_temp_c" in chosen_indices:
            g_col = chosen_indices["gpu_temp_c"][0]
            if g_col < len(group_row) and group_row[g_col]:
                gpu_label = re.sub(r"^GPU\s*\[#\d+\]:\s*", "", group_row[g_col], flags=re.IGNORECASE).strip()
                if gpu_label:
                    extra_meta["gpu_name"] = gpu_label

        return MappingPlan(
            adapter_name=self.metadata.name,
            tool_name="HWiNFO64",
            tool_version=config.tool_version,
            encoding=table.encoding,
            delimiter=table.delimiter,
            timestamp_columns=ts_cols,
            mappings=mappings,
            dropped_columns=dropped,
            ambiguous_columns=ambiguous,
            detected_gpu_power_limit_w=config.gpu_power_limit_w,
            issues=issues,
            extra_meta=extra_meta,
        )

    def iter_rows(
        self,
        table: RawTable,
        plan: MappingPlan,
        tz: dt.tzinfo,
        config: PipelineConfig,
        stats: ParseStats,
    ) -> Iterator[ParsedRow]:
        date_idx: int | None = plan.extra_meta.get("date_idx")
        time_idx: int | None = plan.extra_meta.get("time_idx")
        chosen: dict[str, list[int]] = plan.extra_meta.get("chosen_indices", {})
        header: list[str] = plan.extra_meta.get("header", [])
        mapping_by_target = {m.target_field: m for m in plan.mappings}

        reader = csv.reader(table.lines, delimiter=table.delimiter)
        header_seen = False

        for ln_num, row in enumerate(reader, start=1):
            if not any(cell.strip() for cell in row):
                stats.rows_skipped_non_data += 1
                continue
            first = row[0].strip().lower()
            if not header_seen:
                header_seen = True
                continue
            # Skip repeated header rows, trailing hardware-group metadata row (',,System: ...'), or summary rows
            second = row[1].strip() if len(row) > 1 else ""
            if first in ("date", "дата") or first in _SUMMARY_TOKENS:
                stats.rows_skipped_non_data += 1
                continue
            if not first and not second and len(row) >= 3 and any(c.strip() for c in row[2:]):
                stats.rows_skipped_non_data += 1
                continue

            stats.raw_rows_read += 1
            if date_idx is None or time_idx is None or max(date_idx, time_idx) >= len(row):
                stats.rows_skipped_bad_timestamp += 1
                continue
            try:
                ts_utc = parse_timestamp_to_utc(date_part=row[date_idx], time_part=row[time_idx], tz=tz)
            except ValueError as exc:
                stats.rows_skipped_bad_timestamp += 1
                stats.issues.append(Issue("warning", "BAD_TIMESTAMP", str(exc), row_number=ln_num))
                continue

            values: dict[str, float | int | None] = {}
            for target, indices in chosen.items():
                m = mapping_by_target[target]
                target_unit = SPEC_BY_NAME[target].unit
                if m.rule in ("mean", "max"):
                    vals: list[float] = []
                    for idx in indices:
                        if idx >= len(row):
                            continue
                        try:
                            v, inline_u = parse_number(row[idx])
                        except ValueError as exc:
                            stats.issues.append(Issue("warning", "PARSE_ERROR", str(exc), row_number=ln_num, column=header[idx]))
                            continue
                        if v is not None:
                            if target_unit:
                                v, conv = normalize_unit(v, inline_u or extract_unit_from_header(header[idx]), target_unit)
                                if conv and not m.unit_conversion:
                                    m.unit_conversion = conv
                            vals.append(v)
                    if not vals:
                        values[target] = None
                    else:
                        agg = (sum(vals) / len(vals)) if m.rule == "mean" else max(vals)
                        values[target] = int(round(agg)) if SPEC_BY_NAME[target].kind == "int" else agg
                elif m.rule == "100 * used / (used + available)":
                    i_u, i_a = indices[0], indices[1]
                    if max(i_u, i_a) >= len(row):
                        values[target] = None
                        continue
                    try:
                        vu, uu = parse_number(row[i_u])
                        va, ua = parse_number(row[i_a])
                    except ValueError:
                        values[target] = None
                        continue
                    if vu is None or va is None:
                        values[target] = None
                        continue
                    vu_mb = _to_mb(vu, uu or extract_unit_from_header(header[i_u]))
                    va_mb = _to_mb(va, ua or extract_unit_from_header(header[i_a]))
                    if (vu_mb + va_mb) <= 0:
                        values[target] = None
                    else:
                        values[target] = 100.0 * vu_mb / (vu_mb + va_mb)
                else:
                    idx = indices[0]
                    if idx >= len(row):
                        values[target] = None
                        continue
                    try:
                        v, inline_u = parse_number(row[idx])
                    except ValueError as exc:
                        stats.issues.append(Issue("warning", "PARSE_ERROR", str(exc), row_number=ln_num, column=header[idx]))
                        values[target] = None
                        continue
                    if v is None:
                        values[target] = None
                    else:
                        if target_unit:
                            v, conv = normalize_unit(v, inline_u or extract_unit_from_header(header[idx]), target_unit)
                            if conv and not m.unit_conversion:
                                m.unit_conversion = conv
                        values[target] = int(round(v)) if SPEC_BY_NAME[target].kind == "int" else v

            yield ParsedRow(timestamp_utc=ts_utc, values=values, raw_row_number=ln_num)
