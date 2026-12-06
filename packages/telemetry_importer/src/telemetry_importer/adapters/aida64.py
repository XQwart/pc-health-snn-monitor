"""Adapter for AIDA64 CSV hardware monitoring logs (Windows, EN/RU).

Handles real-world AIDA64 CSV specifics:
- Optional preamble metadata lines (e.g. ``AIDA64 Extreme``, version/host lines) before the header row;
- Optional section/category header row right above column names (e.g. ``,,Temperatures,...,Power Values``);
- Optional separate units row immediately below column names (e.g. ``,,s,°C,%,MHz,W``);
- Two-column ``Date,Time`` (or ``Дата,Время`` / ``System.Date,System.Time``) and single-column ``Date/Time``;
- Inline units inside cells (``42 °C``, ``15.4 %``, ``3600 MHz``) or units in header brackets;
- Disambiguation of repeated names across sections (e.g. ``CPU`` in Temperatures vs Cooling Fans vs Utilization,
  ``CPU Package`` in Temperatures vs Power Values, ``GPU`` in Power Values vs Utilization vs Clocks);
- English and Russian sensor labels (``CPU #1 / Core #1`` or ``ЦП #1 / Ядро #1``);
- ``Used Memory`` + ``Free Memory`` conversion to ``mem_used_pct`` or direct ``Memory Utilization``;
- Explicit guard against silently equating ``CPU Diode``/``CPU Package`` to core average.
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
    r"^(?:(?:cpu|цп)\s*#?\d+\s*/\s*(?:p-|e-)?(?:core|ядро)\s*#?\d+|(?:(?:cpu|цп)\s+)?(?:p-|e-)?(?:core|ядро)\s*#?\d+)(?:\s*[\[(][^\]()]+[\])])?$",
    re.IGNORECASE,
)
_CORE_EXCLUDE_RE = re.compile(
    r"(clock|freq|util|load|power|vid|volt|ratio|thread|поток|частот|загруз|мощн|напряж)",
    re.IGNORECASE,
)
_PKG_TEMP_RE = re.compile(
    r"^(?:cpu\s+package|cpu\s+ia\s+cores|cpu\s+diode|диод\s+цп|корпус\s+цп|cpu|цп)(?:\s*[\[(][^\]()]+[\])])?$",
    re.IGNORECASE,
)
_CPU_UTIL_RE = re.compile(r"^(?:(?:total\s+)?cpu\s+utilization|(?:общая\s+)?загрузка\s+цп)(?:\s*[\[(][^\]()]+[\])])?$", re.IGNORECASE)
_MEM_UTIL_RE = re.compile(r"^(?:memory\s+utilization|использование\s+памяти|загрузка\s+памяти)(?:\s*[\[(][^\]()]+[\])])?$", re.IGNORECASE)
_MEM_USED_RE = re.compile(r"^(?:used\s+memory|используемая\s+память)(?:\s*[\[(][^\]()]+[\])])?$", re.IGNORECASE)
_MEM_FREE_RE = re.compile(r"^(?:free\s+memory|свободная\s+память)(?:\s*[\[(][^\]()]+[\])])?$", re.IGNORECASE)
_GPU_TEMP_RE = re.compile(r"^(?:gpu\s+diode|gpu\s+temp(?:erature)?|диод\s+гп|температура\s+гп)(?:\s*[\[(][^\]()]+[\])])?$", re.IGNORECASE)
_GPU_POWER_RE = re.compile(r"^(?:gpu\s+(?:power|tdp|board\s+power|core\s+power)|мощность\s+гп)(?:\s*[\[(][^\]()]+[\])])?$", re.IGNORECASE)
_GPU_UTIL_RE = re.compile(r"^(?:gpu\s+utilization|загрузка\s+гп)(?:\s*[\[(][^\]()]+[\])])?$", re.IGNORECASE)
_GPU_CLOCK_RE = re.compile(r"^(?:gpu\s+(?:core\s+)?clock|частота\s+гп)(?:\s*[\[(][^\]()]+[\])])?$", re.IGNORECASE)
_CPU_POWER_RE = re.compile(r"^(?:cpu\s+package\s+power|cpu\s+power|мощность\s+цп)(?:\s*[\[(][^\]()]+[\])])?$", re.IGNORECASE)
_CPU_CLOCK_RE = re.compile(r"^(?:cpu\s+clock|частота\s+цп)(?:\s*[\[(][^\]()]+[\])])?$", re.IGNORECASE)

_UNITS_ROW_TOKENS = frozenset({
    "°c", "c", "°с", "с", "°f", "f", "deg c", "deg f", "%",
    "mhz", "ghz", "khz", "w", "mw", "kw", "rpm", "v", "mv", "a",
    "mb", "gb", "kb", "s", "sec", "ms",
    "мгц", "ггц", "вт", "мвт", "об/мин", "мб", "гб", "кб", "в",
})
_SECTION_TOKENS = frozenset({
    "system", "temperatures", "cooling fans", "voltage values", "power values",
    "current values", "utilization", "clocks", "memory", "fans", "gpu",
    "система", "температуры", "вентиляторы", "напряжения", "мощность",
    "значения мощности", "загрузка", "частоты", "память",
})
_DATE_HEADERS = frozenset({"date", "дата", "system.date"})
_TIME_HEADERS = frozenset({"time", "время", "system.time", "system.time (hh:mm:ss)"})
_COMBINED_DT_HEADERS = frozenset({"date/time", "datetime", "timestamp", "дата/время"})


def _is_temp_unit(unit: str | None) -> bool:
    if not unit:
        return False
    u = unit.strip().lower().replace("°", "").replace("deg", "").strip()
    return u in ("c", "с", "f", "k", "celsius", "fahrenheit")


def _is_power_unit(unit: str | None) -> bool:
    if not unit:
        return False
    u = unit.strip().lower()
    return u in ("w", "mw", "kw", "вт", "мвт")


def _is_pct_unit(unit: str | None) -> bool:
    return bool(unit and unit.strip() == "%")


def _is_freq_unit(unit: str | None) -> bool:
    if not unit:
        return False
    u = unit.strip().lower()
    return u in ("mhz", "ghz", "khz", "мгц", "ггц")


def _is_section_row(row: list[str]) -> bool:
    hits = sum(1 for c in row if c.strip().lower() in _SECTION_TOKENS)
    return hits >= 2


def _is_units_row(row: list[str], start_col: int) -> bool:
    hits = sum(1 for c in row[start_col:] if c.strip().lower() in _UNITS_ROW_TOKENS)
    return hits >= 2


def _to_mb(value: float, unit: str | None) -> float:
    if not unit:
        return value
    u = unit.strip().lower()
    if u in ("gb", "gib", "гб"):
        return value * 1024.0
    if u in ("kb", "kib", "кб"):
        return value / 1024.0
    return value


class AIDA64Adapter(BaseAdapter):
    metadata = AdapterMetadata(
        name="aida64",
        display_name="AIDA64 CSV",
        supported_os=("Windows",),
        description="Логи мониторинга AIDA64 (Preferences -> Hardware Monitoring -> Logging -> CSV, EN/RU)",
    )

    def probe(self, table: RawTable) -> float:
        score = 0.0
        head_blob = "\n".join(table.lines[:12]).lower()
        if "aida64" in head_blob:
            score += 0.45
        header_idx, header, section_row, units_row, _, combined_dt = self._locate_header(table)
        if header_idx < 0 or not header:
            return score
        low = [h.lower() for h in header]
        if combined_dt:
            score += 0.2
        elif len(low) >= 2 and low[0] in _DATE_HEADERS and low[1] in _TIME_HEADERS:
            score += 0.25
        if any(
            "cpu utilization" in h or "загрузка цп" in h or "gpu diode" in h or "диод гп" in h
            or "cpu #1 / core" in h or "цп #1 / ядро" in h or "uptime" in h
            for h in low
        ):
            score += 0.35
        if units_row is not None:
            score += 0.15
        if section_row is not None:
            score += 0.15
        # Penalize if it looks strongly like HWiNFO
        if any("total cpu usage" in h or "physical memory load" in h for h in low):
            score -= 0.45
        return max(0.0, min(1.0, score))

    def _locate_header(
        self, table: RawTable
    ) -> tuple[int, list[str], list[str] | None, list[str] | None, str | None, bool]:
        """Locate header row, optional section row above, optional units row below, and version."""
        tool_version: str | None = None
        for idx, line in enumerate(table.lines[:25]):
            stripped = line.strip()
            if not stripped:
                continue
            if "aida64" in stripped.lower():
                parts = [c.strip() for c in next(csv.reader([line], delimiter=table.delimiter)) if c.strip()]
                for p in parts:
                    if "aida64" in p.lower():
                        tool_version = p
                        break
            row = [c.strip() for c in next(csv.reader([line], delimiter=table.delimiter))]
            while row and row[-1] == "":
                row.pop()
            if len(row) < 2:
                continue
            r0 = row[0].lower()
            r1 = row[1].lower()
            is_two_col_ts = len(row) >= 3 and r0 in _DATE_HEADERS and r1 in _TIME_HEADERS
            is_one_col_ts = r0 in _COMBINED_DT_HEADERS
            if is_two_col_ts or is_one_col_ts:
                section_row: list[str] | None = None
                if idx > 0 and table.lines[idx - 1].strip():
                    prev = [c.strip() for c in next(csv.reader([table.lines[idx - 1]], delimiter=table.delimiter))]
                    if _is_section_row(prev):
                        section_row = prev
                units_row: list[str] | None = None
                ts_cols_count = 1 if is_one_col_ts else 2
                if idx + 1 < len(table.lines) and table.lines[idx + 1].strip():
                    nxt = [c.strip() for c in next(csv.reader([table.lines[idx + 1]], delimiter=table.delimiter))]
                    if _is_units_row(nxt, ts_cols_count):
                        units_row = nxt
                return idx, row, section_row, units_row, tool_version, is_one_col_ts
        return -1, [], None, None, tool_version, False

    def build_plan(self, table: RawTable, config: PipelineConfig) -> MappingPlan:
        header_idx, header, section_row, units_row, detected_ver, combined_dt = self._locate_header(table)
        if header_idx < 0 or not header:
            raise ValueError("Не удалось найти строку заголовка Date/Time в логе AIDA64")

        issues: list[Issue] = []
        mappings: list[ColumnMapping] = []
        ambiguous: dict[str, list[str]] = {}
        ts_count = 1 if combined_dt else 2
        used_indices: set[int] = set(range(ts_count))
        chosen: dict[str, list[int]] = {}

        def unit_for(col_i: int) -> str | None:
            if units_row and col_i < len(units_row) and units_row[col_i]:
                return units_row[col_i]
            return extract_unit_from_header(header[col_i])

        def section_for(col_i: int) -> str:
            if section_row and col_i < len(section_row) and section_row[col_i]:
                return section_row[col_i].strip().lower()
            return ""

        def is_temp_col(col_i: int) -> bool:
            sec = section_for(col_i)
            u = unit_for(col_i)
            if sec and sec not in ("temperatures", "температуры"):
                return False
            if u is not None:
                return _is_temp_unit(u)
            return True

        def is_power_col(col_i: int) -> bool:
            sec = section_for(col_i)
            u = unit_for(col_i)
            if sec and sec in ("temperatures", "температуры", "cooling fans", "вентиляторы", "clocks", "частоты"):
                return False
            if u is not None:
                return _is_power_unit(u)
            return True

        def is_pct_col(col_i: int) -> bool:
            sec = section_for(col_i)
            u = unit_for(col_i)
            if sec and sec in ("temperatures", "температуры", "cooling fans", "вентиляторы", "power values", "мощность"):
                return False
            if u is not None:
                return _is_pct_unit(u)
            return True

        def is_freq_col(col_i: int) -> bool:
            sec = section_for(col_i)
            u = unit_for(col_i)
            if sec and sec in ("temperatures", "температуры", "power values", "мощность", "utilization", "загрузка"):
                return False
            if u is not None:
                return _is_freq_unit(u)
            return True

        # 1. CPU temperatures (ignore frequency/utilization/fan columns with core names)
        core_indices = [
            i for i, h in enumerate(header)
            if i >= ts_count and _CORE_TEMP_RE.match(h) and not _CORE_EXCLUDE_RE.search(h) and is_temp_col(i)
        ]
        pkg_indices = [
            i for i, h in enumerate(header)
            if i >= ts_count and _PKG_TEMP_RE.match(h) and is_temp_col(i)
        ]

        if core_indices:
            names = [header[i] for i in core_indices]
            mappings.append(ColumnMapping("cpu_temp_c", names, "mean", notes=f"среднее по {len(core_indices)} ядрам CPU"))
            mappings.append(ColumnMapping("cpu_temp_max_c", names, "max", notes=f"максимум по {len(core_indices)} ядрам CPU"))
            chosen["cpu_temp_c"] = core_indices
            chosen["cpu_temp_max_c"] = core_indices
            used_indices.update(core_indices)
        elif pkg_indices:
            pkg_col = header[pkg_indices[0]]
            if config.allow_package_temp_fallback:
                mappings.append(ColumnMapping(
                    "cpu_temp_c", [pkg_col], "package_fallback",
                    notes="ВНИМАНИЕ: использован CPU Package/Diode вместо среднего по ядрам (--allow-package-temp-fallback)",
                ))
                chosen["cpu_temp_c"] = [pkg_indices[0]]
                used_indices.add(pkg_indices[0])
                issues.append(Issue(
                    "warning", "CPU_PACKAGE_FALLBACK",
                    f"Поядерные датчики не найдены, использован '{pkg_col}' по флагу --allow-package-temp-fallback",
                    column=pkg_col,
                ))
            else:
                issues.append(Issue(
                    "error", "NO_CORE_TEMPS",
                    f"Найден только датчик '{pkg_col}' без отдельных ядер. "
                    "Включите логирование отдельных ядер в AIDA64 или передайте --allow-package-temp-fallback.",
                    column=pkg_col,
                ))
        else:
            issues.append(Issue("warning", "MISSING_CPU_TEMP", "Не найдены датчики температуры CPU в логе AIDA64"))

        # 2. CPU utilization (explicit "CPU Utilization" or compact "CPU" with % unit / Utilization section)
        cpu_util = [i for i, h in enumerate(header) if i >= ts_count and _CPU_UTIL_RE.match(h) and is_pct_col(i)]
        if not cpu_util:
            cpu_util = [
                i for i, h in enumerate(header)
                if i >= ts_count
                and h.lower() in ("cpu", "цп")
                and (_is_pct_unit(unit_for(i)) or section_for(i) in ("utilization", "загрузка"))
            ]
        if cpu_util:
            mappings.append(ColumnMapping("cpu_util_pct", [header[cpu_util[0]]], "direct"))
            chosen["cpu_util_pct"] = [cpu_util[0]]
            used_indices.add(cpu_util[0])

        # 3. Memory utilization
        mem_used = [i for i, h in enumerate(header) if i >= ts_count and _MEM_USED_RE.match(h)]
        mem_free = [i for i, h in enumerate(header) if i >= ts_count and _MEM_FREE_RE.match(h)]
        mem_util = [i for i, h in enumerate(header) if i >= ts_count and _MEM_UTIL_RE.match(h) and is_pct_col(i)]
        if not mem_util:
            mem_util = [
                i for i, h in enumerate(header)
                if i >= ts_count
                and h.lower() in ("memory", "память")
                and (_is_pct_unit(unit_for(i)) or section_for(i) in ("utilization", "загрузка"))
            ]
        if mem_used and mem_free:
            mappings.append(ColumnMapping(
                "mem_used_pct", [header[mem_used[0]], header[mem_free[0]]], "100 * used / (used + free)",
                notes="расчёт из Used Memory и Free Memory (физическая память Windows)",
            ))
            chosen["mem_used_pct"] = [mem_used[0], mem_free[0]]
            used_indices.update([mem_used[0], mem_free[0]])
        elif mem_util:
            mappings.append(ColumnMapping(
                "mem_used_pct", [header[mem_util[0]]], "direct",
                notes="физическая память Windows",
            ))
            chosen["mem_used_pct"] = [mem_util[0]]
            used_indices.add(mem_util[0])

        # 4. GPU fields (support both verbose names and compact "GPU" disambiguated by unit/section)
        gpu_temp_matches = [i for i, h in enumerate(header) if i >= ts_count and _GPU_TEMP_RE.match(h) and is_temp_col(i)]
        if not gpu_temp_matches:
            gpu_temp_matches = [
                i for i, h in enumerate(header)
                if i >= ts_count and h.lower() in ("gpu", "гп")
                and (_is_temp_unit(unit_for(i)) or section_for(i) in ("temperatures", "температуры"))
            ]
        gpu_power_matches = [i for i, h in enumerate(header) if i >= ts_count and _GPU_POWER_RE.match(h) and is_power_col(i)]
        if not gpu_power_matches:
            gpu_power_matches = [
                i for i, h in enumerate(header)
                if i >= ts_count and h.lower() in ("gpu", "гп")
                and (_is_power_unit(unit_for(i)) or section_for(i) in ("power values", "мощность", "значения мощности"))
            ]
        gpu_util_matches = [i for i, h in enumerate(header) if i >= ts_count and _GPU_UTIL_RE.match(h) and is_pct_col(i)]
        if not gpu_util_matches:
            gpu_util_matches = [
                i for i, h in enumerate(header)
                if i >= ts_count and h.lower() in ("gpu", "гп")
                and (_is_pct_unit(unit_for(i)) or section_for(i) in ("utilization", "загрузка"))
            ]
        gpu_clock_matches = [i for i, h in enumerate(header) if i >= ts_count and _GPU_CLOCK_RE.match(h) and is_freq_col(i)]
        if not gpu_clock_matches:
            gpu_clock_matches = [
                i for i, h in enumerate(header)
                if i >= ts_count and h.lower() in ("gpu", "гп")
                and (_is_freq_unit(unit_for(i)) or section_for(i) in ("clocks", "частоты"))
            ]

        for target, matches in (
            ("gpu_temp_c", gpu_temp_matches),
            ("gpu_power_w", gpu_power_matches),
            ("gpu_util_pct", gpu_util_matches),
            ("gpu_clock_mhz", gpu_clock_matches),
        ):
            if not matches:
                continue
            if len(matches) > 1:
                ambiguous[target] = [f"{header[i]} (столбец {i + 1})" for i in matches]
                issues.append(Issue(
                    "warning", "AMBIGUOUS_GPU_COLUMN",
                    f"Несколько столбцов для {target}: {', '.join(ambiguous[target])}. Выбран --gpu-index={config.gpu_index}.",
                ))
            pick = matches[config.gpu_index] if 0 <= config.gpu_index < len(matches) else matches[0]
            mappings.append(ColumnMapping(target, [header[pick]], "direct"))
            chosen[target] = [pick]
            used_indices.add(pick)

        # 5. Optional CPU power & clock (including compact "CPU Package" under Power Values / W)
        cpu_pwr = [i for i, h in enumerate(header) if i >= ts_count and _CPU_POWER_RE.match(h) and is_power_col(i)]
        if not cpu_pwr:
            cpu_pwr = [
                i for i, h in enumerate(header)
                if i >= ts_count
                and h.lower() in ("cpu package", "корпус цп")
                and (_is_power_unit(unit_for(i)) or section_for(i) in ("power values", "мощность", "значения мощности"))
            ]
        if cpu_pwr:
            mappings.append(ColumnMapping("cpu_power_w", [header[cpu_pwr[0]]], "direct"))
            chosen["cpu_power_w"] = [cpu_pwr[0]]
            used_indices.add(cpu_pwr[0])

        cpu_clk = [i for i, h in enumerate(header) if i >= ts_count and _CPU_CLOCK_RE.match(h) and is_freq_col(i)]
        if cpu_clk:
            mappings.append(ColumnMapping("cpu_freq_mhz", [header[cpu_clk[0]]], "direct"))
            chosen["cpu_freq_mhz"] = [cpu_clk[0]]
            used_indices.add(cpu_clk[0])

        dropped = [h for i, h in enumerate(header) if i not in used_indices and h]
        data_start_idx = header_idx + (2 if units_row is not None else 1)
        ts_columns = [header[0]] if combined_dt else [header[0], header[1]]

        return MappingPlan(
            adapter_name=self.metadata.name,
            tool_name="AIDA64",
            tool_version=config.tool_version or detected_ver,
            encoding=table.encoding,
            delimiter=table.delimiter,
            timestamp_columns=ts_columns,
            mappings=mappings,
            dropped_columns=dropped,
            ambiguous_columns=ambiguous,
            detected_gpu_power_limit_w=config.gpu_power_limit_w,
            issues=issues,
            extra_meta={
                "data_start_idx": data_start_idx,
                "header": header,
                "units_row": units_row,
                "chosen_indices": chosen,
                "combined_dt": combined_dt,
            },
        )

    def iter_rows(
        self,
        table: RawTable,
        plan: MappingPlan,
        tz: dt.tzinfo,
        config: PipelineConfig,
        stats: ParseStats,
    ) -> Iterator[ParsedRow]:
        start_idx: int = plan.extra_meta["data_start_idx"]
        header: list[str] = plan.extra_meta["header"]
        units_row: list[str] | None = plan.extra_meta.get("units_row")
        chosen: dict[str, list[int]] = plan.extra_meta["chosen_indices"]
        combined_dt: bool = bool(plan.extra_meta.get("combined_dt", False))
        ts_cols_count = 1 if combined_dt else 2
        mapping_by_target = {m.target_field: m for m in plan.mappings}

        stats.rows_skipped_non_data += start_idx
        reader = csv.reader(table.lines[start_idx:], delimiter=table.delimiter)

        for offset, row in enumerate(reader):
            ln_num = start_idx + offset + 1
            if not any(cell.strip() for cell in row):
                stats.rows_skipped_non_data += 1
                continue
            first = row[0].strip().lower()
            if (
                first in _DATE_HEADERS
                or first in _COMBINED_DT_HEADERS
                or "aida64" in first
                or first.startswith(("version", "версия", "computer", "компьютер"))
                or _is_section_row(row)
                or (len(row) > ts_cols_count and _is_units_row(row, ts_cols_count))
            ):
                stats.rows_skipped_non_data += 1
                continue

            stats.raw_rows_read += 1
            if len(row) < ts_cols_count:
                stats.rows_skipped_bad_timestamp += 1
                continue
            try:
                if combined_dt:
                    ts_utc = parse_timestamp_to_utc(combined=row[0], tz=tz)
                else:
                    ts_utc = parse_timestamp_to_utc(date_part=row[0], time_part=row[1], tz=tz)
            except ValueError as exc:
                stats.rows_skipped_bad_timestamp += 1
                stats.issues.append(Issue("warning", "BAD_TIMESTAMP", str(exc), row_number=ln_num))
                continue

            def col_unit(ci: int) -> str | None:
                if units_row and ci < len(units_row) and units_row[ci]:
                    return units_row[ci]
                return extract_unit_from_header(header[ci])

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
                                v, conv = normalize_unit(v, inline_u or col_unit(idx), target_unit)
                                if conv and not m.unit_conversion:
                                    m.unit_conversion = conv
                            vals.append(v)
                    if not vals:
                        values[target] = None
                    else:
                        agg = (sum(vals) / len(vals)) if m.rule == "mean" else max(vals)
                        values[target] = int(round(agg)) if SPEC_BY_NAME[target].kind == "int" else agg
                elif m.rule == "100 * used / (used + free)":
                    iu, ifr = indices[0], indices[1]
                    if max(iu, ifr) >= len(row):
                        values[target] = None
                        continue
                    try:
                        vu, uu = parse_number(row[iu])
                        vf, uf = parse_number(row[ifr])
                    except ValueError:
                        values[target] = None
                        continue
                    if vu is None or vf is None:
                        values[target] = None
                        continue
                    vu_mb = _to_mb(vu, uu or col_unit(iu))
                    vf_mb = _to_mb(vf, uf or col_unit(ifr))
                    if (vu_mb + vf_mb) <= 0:
                        values[target] = None
                    else:
                        values[target] = 100.0 * vu_mb / (vu_mb + vf_mb)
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
                            v, conv = normalize_unit(v, inline_u or col_unit(idx), target_unit)
                            if conv and not m.unit_conversion:
                                m.unit_conversion = conv
                        values[target] = int(round(v)) if SPEC_BY_NAME[target].kind == "int" else v

            yield ParsedRow(timestamp_utc=ts_utc, values=values, raw_row_number=ln_num)
