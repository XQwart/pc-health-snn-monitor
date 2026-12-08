from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from telemetry_importer.schema import validate_device_id

from unified_format import unified_format as uf

from ..core.constants import (
    HEADER_PROBE_ROWS,
    SIDECAR_SUFFIX,
    SUPPORTED_STEP_SECONDS,
)
from ..core.time_utils import parse_utc_iso
from ..schemas.health_schemas import DeviceInfoOut, RecordingOut
from ..schemas.recording_metadata import RecordingMetadata
from ..schemas.threshold_schemas import ThresholdsOut

_UTC_TIMEZONE = "UTC"


@dataclass(slots=True)
class RecordingRecord:
    """Catalog entry combining file paths, inferred device metadata, and thresholds."""

    file_id: str
    filename: str
    path: Path
    meta_path: Path | None
    info: RecordingOut
    device: DeviceInfoOut
    hardware_thresholds: ThresholdsOut
    fields_available: list[str]
    step_s: int
    is_uploaded: bool = False
    source_tool: str | None = None
    first_timestamp: str | None = None
    last_timestamp: str | None = None


@dataclass(frozen=True, slots=True)
class _RecordingTarget:
    csv_path: Path
    file_id: str
    filename: str
    is_uploaded: bool


@dataclass(frozen=True, slots=True)
class _LoadedSidecar:
    meta: RecordingMetadata | None
    meta_path: Path | None


@dataclass(frozen=True, slots=True)
class _CsvStats:
    device_id: str
    source: str
    rows: int
    step_s: int
    first_ts: str
    last_ts: str
    fields_present: list[str]


def _load_sidecar(csv_path: Path) -> _LoadedSidecar:
    meta_path = csv_path.with_suffix(SIDECAR_SUFFIX)
    if not meta_path.is_file():
        return _LoadedSidecar(meta=None, meta_path=None)
    meta = RecordingMetadata.model_validate_json(
        meta_path.read_text(encoding="utf-8-sig"),
        strict=True,
    )
    return _LoadedSidecar(meta=meta, meta_path=meta_path)


def _validate_header(header: list[str]) -> None:
    expected_len = len(uf.FIELDS)
    extra = set(header[expected_len:]) - set(uf.TARGETS)
    if header[:expected_len] != uf.FIELDS or extra:
        raise ValueError("Ожидается заголовок Unified Format v1.0")


def _validate_first_row(
    first: dict[str, str], meta: RecordingMetadata | None
) -> None:
    if validate_device_id(first["device_id"], first["source"]) != first["device_id"]:
        raise ValueError("device_id содержит пробельные символы")
    if (
        meta is not None
        and meta.device_id is not None
        and meta.device_id != first["device_id"]
    ):
        raise ValueError("meta.device_id отличается от CSV")


def _resolve_step_seconds(
    batch: list[dict[str, str]], meta: RecordingMetadata | None
) -> int:
    if meta is not None and "step_s" in meta.model_fields_set:
        step_s = meta.step_s
    else:
        step_s = uf.detect_step(batch)
    if step_s not in SUPPORTED_STEP_SECONDS:
        supported = ", ".join(str(s) for s in sorted(SUPPORTED_STEP_SECONDS))
        raise ValueError(
            f"Неподдерживаемый шаг записи step_s={step_s}; допустимо: {supported}"
        )
    return step_s


def _validate_batch_rows(
    batch: list[dict[str, str]],
    device_id: str,
    prev_ts: str | None,
    fields_seen: set[str],
) -> str:
    if prev_ts is not None and prev_ts >= batch[0]["timestamp"]:
        raise ValueError("Нарушен порядок UTC-меток")
    for row in batch:
        if (
            None in row
            or None in row.values()
            or row["device_id"] != device_id
        ):
            raise ValueError(
                "Ожидается запись одного устройства с полными строками CSV"
            )
        fields_seen.update(field for field in uf.FEATURES if row[field])
    return batch[-1]["timestamp"]


def _probe_csv_header_and_stats(
    csv_path: Path, meta: RecordingMetadata | None
) -> _CsvStats:
    fields_seen: set[str] = set()
    row_count = 0
    step_s = 1
    first_row: dict[str, str] | None = None
    last_ts: str | None = None
    validation_meta = meta.model_dump(exclude_unset=True) if meta is not None else None

    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
        _validate_header(header)
        reader = csv.DictReader(stream, fieldnames=header)
        while batch := list(islice(reader, HEADER_PROBE_ROWS)):
            if first_row is None:
                first_row = batch[0]
                _validate_first_row(first_row, meta)
                step_s = _resolve_step_seconds(batch, meta)
                if validation_meta is not None:
                    validation_meta["step_s"] = step_s
            last_ts = _validate_batch_rows(
                batch, first_row["device_id"], last_ts, fields_seen
            )
            errors = uf.check_rows(batch, step_s, validation_meta)
            if errors:
                raise ValueError(errors[0])
            row_count += len(batch)

    if first_row is None or last_ts is None or row_count == 0:
        raise ValueError("CSV не содержит строк данных")

    return _CsvStats(
        device_id=first_row["device_id"],
        source=first_row["source"],
        rows=row_count,
        step_s=step_s,
        first_ts=first_row["timestamp"],
        last_ts=last_ts,
        fields_present=[field for field in uf.FEATURES if field in fields_seen],
    )


def _build_record(
    target: _RecordingTarget,
    sidecar: _LoadedSidecar,
    stats: _CsvStats,
) -> RecordingRecord:
    if not isinstance(target.filename, str) or not target.filename.strip():
        raise ValueError("Имя файла записи должно быть непустой строкой")

    delta_s = int(
        (parse_utc_iso(stats.last_ts) - parse_utc_iso(stats.first_ts)).total_seconds()
    )
    duration_s = max(stats.step_s, delta_s + stats.step_s)
    has_gpu = any(field.startswith("gpu_") for field in stats.fields_present)
    meta = sidecar.meta
    source_tool = (
        (meta.recorder.third_party_tool or meta.recorder.name)
        if meta is not None
        else None
    )

    device = DeviceInfoOut.from_metadata(
        meta,
        device_id=stats.device_id,
        fields_available=stats.fields_present,
        default_timezone=_UTC_TIMEZONE,
    )
    hardware_thresholds = ThresholdsOut().apply_hardware_overrides(
        meta.thresholds.model_dump() if meta is not None else None
    )
    info = RecordingOut.model_validate(
        {
            "file_id": target.file_id,
            "filename": target.filename,
            "device_id": stats.device_id,
            "rows": stats.rows,
            "duration_s": duration_s,
            "step_s": stats.step_s,
            "has_gpu": has_gpu,
            "has_meta": meta is not None,
            "source_tool": source_tool,
        },
        strict=True,
    )
    return RecordingRecord(
        file_id=target.file_id,
        filename=target.filename,
        path=target.csv_path,
        meta_path=sidecar.meta_path,
        info=info,
        device=device,
        hardware_thresholds=hardware_thresholds,
        fields_available=stats.fields_present,
        step_s=stats.step_s,
        is_uploaded=target.is_uploaded,
        source_tool=source_tool,
        first_timestamp=stats.first_ts,
        last_timestamp=stats.last_ts,
    )


def inspect_recording(
    path: Path,
    *,
    file_id: str,
    filename: str | None = None,
    is_uploaded: bool = False,
) -> RecordingRecord:
    """Validate a Unified Format v1.0 CSV and sidecar into a RecordingRecord."""
    sidecar = _load_sidecar(path)
    stats = _probe_csv_header_and_stats(path, sidecar.meta)
    target = _RecordingTarget(
        csv_path=path,
        file_id=file_id,
        filename=path.name if filename is None else filename,
        is_uploaded=is_uploaded,
    )
    return _build_record(target, sidecar, stats)
